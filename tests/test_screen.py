"""Tests for core.screen: the PNG codec, the luminance map, and the capture runner.

The runner is tested entirely on fake backends (tests/util.fake_capture): no test
touches a real display or starts a capture tool. The codec and the map are pure
functions, so they are pinned directly — the PNG round trip, the row filters the
system capture tools may produce, the refusal of formats outside that, the grid's
fit into its caps, and the runner's approval ask, validation, wait, shot
numbering and its absence-of-backend gate.
"""

import base64
import io
import os
import struct
import sys
import unittest
import zlib
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
from unittest import mock

import tests.util  # noqa: F401  turns colors off, so printed text is plain

from core.screen import (
    MAX_FRAME_PIXELS,
    MAX_GRID_COLS,
    MAX_GRID_ROWS,
    MAX_WAIT_SECONDS,
    MAX_WINDOW_CHARS,
    LUMA_RAMP,
    SPECTACLE_ARGV,
    _file_tool,
    _pipe_tool,
    decode_png,
    encode_png,
    render_grid,
    screen_backend,
)
from core.workspace import ToolError

from tests.util import fake_capture, gray_frame, make_screen_runner, recording_approver

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def hand_png(width, height, depth, color_type, interlace, raw):
    """A hand-built PNG with the pieces the tests craft (the real encoder only
    writes 8-bit RGB non-interlaced; the decoder must take what system tools emit
    and refuse the rest, and these tests cover both directions)."""
    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    ihdr = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, interlace)
    return _PNG_MAGIC + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


class PngCodecTest(unittest.TestCase):
    def test_encode_then_decode_round_trips(self) -> None:
        # Every byte distinct, so a channel mix-up (BGR/RGBA) cannot hide.
        rgb = bytearray()
        for i in range(6):  # 3x2 pixels
            rgb += bytes((i % 256, (i * 3) % 256, (i * 7) % 256))
        self.assertEqual(decode_png(encode_png(3, 2, bytes(rgb))), (3, 2, bytes(rgb)))

    def test_gray_png_decodes(self) -> None:
        # A capture tool may emit gray: one channel, tripled into RGB.
        rows = b"\x00" + bytes((10, 200))
        self.assertEqual(decode_png(hand_png(2, 1, 8, 0, 0, rows)), (2, 1, bytes((10, 10, 10, 200, 200, 200))))

    def test_rgba_png_drops_the_alpha(self) -> None:
        rows = b"\x00" + bytes((1, 2, 3, 255, 4, 5, 6, 0))
        self.assertEqual(decode_png(hand_png(2, 1, 8, 6, 0, rows)), (2, 1, bytes((1, 2, 3, 4, 5, 6))))

    def test_up_and_sub_filters_decode(self) -> None:
        # Row 1 uses filter 2 (Up) against row 0; row 0 plain. Row 2 uses Sub,
        # whose left neighbour is its own recovered pixel: deltas (0,0,5,5,10,10)
        # recover (0,0,5, 5,10,15) — the chain shows in the last byte (5+10).
        row0 = bytes((10, 20, 30, 40, 50, 60))
        self.assertEqual(
            decode_png(
                hand_png(2, 3, 8, 2, 0, b"\x00" + row0 + b"\x02" + bytes((5, 5, 5, 5, 5, 5)) + b"\x01" + bytes((0, 0, 5, 5, 10, 10)))
            ),
            (2, 3, row0 + bytes((15, 25, 35, 45, 55, 65)) + bytes((0, 0, 5, 5, 10, 15))),
        )

    def test_paeth_filter_decodes(self) -> None:
        # One 2x2 RGB image, row 1 filter 4 (Paeth): the predictor is computed
        # per channel, so pin one full row against a hand computation.
        row0 = bytes((10, 10, 10, 40, 40, 40))
        deltas = bytes((0, 0, 0, 0, 0, 0))  # every prediction holds, row 1 == row 0
        # Paeth for each channel: a=0 (first), b=up, c=0 -> predictor = b.
        self.assertEqual(
            decode_png(hand_png(2, 2, 8, 2, 0, b"\x00" + row0 + b"\x04" + deltas)),
            (2, 2, row0 + row0),
        )

    def test_unsupported_pngs_are_refused(self) -> None:
        good_rows = b"\x00" + bytes((1, 2, 3))
        with self.assertRaises(ValueError):
            decode_png(hand_png(1, 1, 16, 2, 0, good_rows))  # depth 16
        with self.assertRaises(ValueError):
            decode_png(hand_png(1, 1, 8, 2, 1, good_rows))  # Adam7 interlace
        with self.assertRaises(ValueError):
            decode_png(hand_png(1, 1, 8, 3, 0, good_rows))  # palette indexes
        with self.assertRaises(ValueError):
            decode_png(b"not a png at all")
        with self.assertRaises(ValueError):  # truncated after the header
            decode_png(_PNG_MAGIC + struct.pack(">I", 0) + b"IENDx")

    def test_oversized_png_refused_before_decompression(self) -> None:
        # The pixel-cap check must fire on the header's word, not after
        # inflating whatever the header claims: a huge ihdr with no idat.
        with self.assertRaises(ValueError) as cm:
            decode_png(hand_png(200_000_000, 1, 8, 2, 0, b""))
        self.assertIn("pixel cap", str(cm.exception))
        self.assertEqual(MAX_FRAME_PIXELS, 40_000_000)  # the cap the note names


class GridTest(unittest.TestCase):
    def test_black_is_dark_and_white_is_light(self) -> None:
        cols, rows, text = render_grid(gray_frame(200, 100, 0))
        self.assertEqual(rows * cols, len(text.replace("\n", "")))
        for line in text.split("\n"):
            self.assertEqual(line, " ")
        cols, rows, text = render_grid(gray_frame(200, 100, 255))
        for line in text.split("\n"):
            self.assertEqual(line, LUMA_RAMP[-1] * cols)

    def test_midtone_lands_mid_ramp(self) -> None:
        # Rec. 709 luminance of a gray pixel is its value: 128 of 255 lands
        # on ramp index 128*9//255 = 4.
        cols, _, text = render_grid(gray_frame(20, 10, 128))
        for line in text.split("\n"):
            self.assertEqual(line, LUMA_RAMP[4] * cols)

    def test_fit_keeps_the_shape(self) -> None:
        # A 16:9 desktop fills the columns and rows out at the halved vertical
        # scale; a portrait frame rows out first; a small frame is never upsampled.
        self.assertEqual(render_grid((1920, 1080, bytes(1920 * 1080 * 3)))[:2], (100, 28))
        self.assertEqual(render_grid((800, 1200, bytes(800 * 1200 * 3)))[:2], (48, 36))
        self.assertEqual(render_grid((50, 20, bytes(50 * 20 * 3)))[:2], (50, 10))
        self.assertLessEqual(
            render_grid((1920, 1080, bytes(1920 * 1080 * 3)))[2].count("\n") + 1, MAX_GRID_ROWS
        )
        self.assertLessEqual(len(render_grid((1920, 1080, bytes(1920 * 1080 * 3)))[2].split("\n")[0]), MAX_GRID_COLS)

    def test_every_line_is_the_full_width(self) -> None:
        cols, rows, text = render_grid(gray_frame(133, 71, 64))
        lines = text.split("\n")
        self.assertEqual(len(lines), rows)
        for line in lines:
            self.assertEqual(len(line), cols)

    def test_broken_frames_are_refused(self) -> None:
        with self.assertRaises(ToolError):
            render_grid((0, 10, b""))
        with self.assertRaises(ToolError):
            render_grid((10, 10, b""))  # data too short for the dimensions


class ScreenRunnerTest(unittest.TestCase):
    """The runner over fake backends: approval, validation, wait, save, gate."""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_shot(self, window=None, wait=0, **runner_kwargs):
        """A shot run over the helpers' fake backend, with stdout captured.

        window= and wait= are run() arguments; everything else goes to the
        runner's constructor (the helpers' frame=/fail=/sleep=/send_images=).
        """
        runner = make_screen_runner(self.root, **runner_kwargs)
        approver = recording_approver(True)
        with redirect_stdout(io.StringIO()) as out:
            result = runner.run(window, wait, approver)
        return result, out.getvalue(), runner

    def test_a_declined_capture_starts_nothing(self) -> None:
        calls = recording_approver(False)
        capture = fake_capture()
        runner = make_screen_runner(self.root, capture=capture)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(ToolError) as cm:
                runner.run(None, 0, calls)
        self.assertIn("the user declined this capture", str(cm.exception))
        self.assertEqual(capture.recorded, [])  # never reached the backend
        self.assertEqual(list((self.root / ".shots").glob("shot-*.png")), [])

    def test_the_ask_message_pinned(self) -> None:
        calls = recording_approver(True)
        runner = make_screen_runner(self.root, sleep=lambda _s: None)  # no real wait here
        with redirect_stdout(io.StringIO()):
            runner.run("My App", 2, calls)
        message, diff_lines, risk_note, ask = calls.calls[0]
        self.assertEqual(message, "Model wants to capture the screen (window 'My App', after waiting 2s)")
        self.assertEqual(diff_lines, ())  # a capture prompt shows no diff
        self.assertIsNone(risk_note)
        self.assertEqual(ask, "Capture this screen? [Y/n] ")

    def test_result_names_scope_dimensions_and_saved_shot(self) -> None:
        result, _, _ = self.run_shot()
        self.assertTrue(result.startswith("the whole screen captured: 100x50 pixels."))
        self.assertIn(".loom-temp/shots/shot-0001.png", result)
        self.assertIn("luminance map", result)
        self.assertIn(LUMA_RAMP, result)  # the ramp is named for the model
        # The grid itself: 100x50 gray lands at 100x25, all mid-ramp '='.
        grid = result.split("\n")[2:]
        self.assertEqual(len(grid), 25)
        for line in grid:
            self.assertEqual(len(line), 100)
            self.assertEqual(set(line), {"="})

    def test_window_result_names_the_window(self) -> None:
        result, _, _ = self.run_shot(window="My App")
        self.assertTrue(result.startswith("window 'My App' captured:"))

    def test_the_png_is_saved_and_numbered(self) -> None:
        self.run_shot()
        self.run_shot()
        first, second = sorted((self.root / ".shots").glob("shot-*.png"))
        self.assertEqual(first.name, "shot-0001.png")
        self.assertEqual(second.name, "shot-0002.png")
        self.assertTrue(first.read_bytes().startswith(_PNG_MAGIC))

    def test_numbering_continues_from_existing_shots(self) -> None:
        shots = self.root / ".shots"
        shots.mkdir(parents=True)
        (shots / "shot-0005.png").write_bytes(b"an older session's PNG")
        self.run_shot()
        self.assertTrue((shots / "shot-0006.png").exists())
        self.assertEqual((shots / "shot-0005.png").read_bytes(), b"an older session's PNG")

    def test_the_wait_sleeps_when_positive(self) -> None:
        slept: list = []
        runner = make_screen_runner(self.root, sleep=slept.append)
        with redirect_stdout(io.StringIO()):
            result = runner.run(None, 3, recording_approver(True))
        self.assertEqual(slept, [3])
        self.assertTrue(result.startswith("the whole screen captured:"))

    def test_the_wait_is_validated_before_the_ask(self) -> None:
        runner = make_screen_runner(self.root)
        calls = recording_approver(False)
        for bad in ("3", True, -1, MAX_WAIT_SECONDS + 1):
            with self.subTest(bad=bad):
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(ToolError):
                        runner.run(None, bad, calls)
        # Nothing was approved: validation precedes the ask entirely.
        self.assertEqual(calls.calls, [])
        # The cap itself is allowed (slept through the injected no-op sleep).
        runner2 = make_screen_runner(self.root, sleep=lambda _s: None)
        with redirect_stdout(io.StringIO()):
            runner2.run(None, MAX_WAIT_SECONDS, recording_approver(True))
        self.assertEqual(len(list((self.root / ".shots").glob("shot-*.png"))), 1)

    def test_the_window_title_is_validated_before_the_ask(self) -> None:
        runner = make_screen_runner(self.root)
        calls = recording_approver(False)
        for bad in ("", "   ", 3, None if False else "x" * (MAX_WINDOW_CHARS + 1)):
            with self.subTest(name=repr(bad)[:20]):
                with redirect_stdout(io.StringIO()):
                    with self.assertRaises(ToolError):
                        runner.run(bad, 0, calls)
        self.assertEqual(calls.calls, [])

    def test_a_backend_failure_is_a_failed_result(self) -> None:
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(ToolError) as cm:
                make_screen_runner(self.root, fail="the compositor refused").run(None, 0, recording_approver(True))
        self.assertIn("the compositor refused", str(cm.exception))
        self.assertEqual(list((self.root / ".shots").glob("shot-*.png")), [])

    def test_no_backend_refuses(self) -> None:
        runner = make_screen_runner(self.root, capture=None)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(ToolError) as cm:
                runner.run(None, 0, recording_approver(True))
        self.assertIn("no backend", str(cm.exception))
        self.assertNotIn("declined", str(cm.exception))  # refused before the ask

    def test_the_console_line_prints_the_real_path(self) -> None:
        _, out, _ = self.run_shot()
        self.assertIn("shot-0001.png", out)
        self.assertIn(".shots", out)  # the injected directory, the real one


class ScreenRunnerImageModeTest(unittest.TestCase):
    """The runner on an image-capable endpoint (send_images=True, loom.py's
    Anthropic shape): the capture itself rides along as an image block beside a
    text note, the block carries the saved PNG byte for byte, and a PNG over
    the per-image cap falls back to the luminance map with a note — the shot
    is saved for the user either way."""

    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_shot(self, **runner_kwargs):
        runner = make_screen_runner(self.root, send_images=True, **runner_kwargs)
        with redirect_stdout(io.StringIO()):
            result = runner.run(None, 0, recording_approver(True))
        return result

    def test_the_capture_arrives_as_an_image_block(self) -> None:
        result = self.run_shot()
        self.assertEqual([block["type"] for block in result], ["text", "image"])
        self.assertIn("The captured image follows", result[0]["text"])
        self.assertIn("the whole screen captured: 100x50 pixels", result[0]["text"])
        source = result[1]["source"]
        self.assertEqual(source["type"], "base64")
        self.assertEqual(source["media_type"], "image/png")
        # The block carries exactly the PNG saved for the user.
        saved = (self.root / ".shots" / "shot-0001.png").read_bytes()
        self.assertTrue(saved.startswith(_PNG_MAGIC))
        self.assertEqual(base64.b64decode(source["data"]), saved)

    def test_an_oversized_png_falls_back_to_the_map(self) -> None:
        with mock.patch("core.screen.MAX_IMAGE_BYTES", 64):
            result = self.run_shot()
        self.assertIsInstance(result, str)
        self.assertIn("image cap", result)
        self.assertIn("luminance map", result)
        # The fallback is about the wire only: the shot is still saved.
        self.assertTrue((self.root / ".shots" / "shot-0001.png").exists())

    def test_a_window_capture_also_carries_the_image(self) -> None:
        runner = make_screen_runner(self.root, send_images=True)
        with redirect_stdout(io.StringIO()):
            result = runner.run("My App", 0, recording_approver(True))
        self.assertEqual([block["type"] for block in result], ["text", "image"])
        self.assertIn("window 'My App' captured", result[0]["text"])

    def test_text_mode_never_carries_an_image(self) -> None:
        # The same fake backend with send_images left off (Ollama's shape):
        # the result is the map string, exactly as it always was.
        runner = make_screen_runner(self.root)
        with redirect_stdout(io.StringIO()):
            result = runner.run(None, 0, recording_approver(True))
        self.assertIsInstance(result, str)
        self.assertIn("luminance map", result)


class BackendDetectionTest(unittest.TestCase):
    """screen_backend()'s discovery: the candidate order per branch and the
    name it reports. shutil.which and the environment are patched, so no test
    looks at the machine it runs on — and the order is the contract: grim only
    serves wlroots, spectacle is what Fedora KDE ships, and the session's own
    tool outranks the ones the user has to install."""

    def backend(self, platform: str, tools: set, wayland: bool = False):
        env = {"WAYLAND_DISPLAY": "wayland-0"} if wayland else {}
        with (
            mock.patch.object(sys, "platform", platform),
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("core.screen.shutil.which", side_effect=lambda name: f"/usr/bin/{name}" if name in tools else None),
        ):
            return screen_backend()

    def test_wayland_order_spectacle_then_grim_then_gnome(self) -> None:
        # spectacle wins wherever it is installed: it captures through
        # xdg-desktop-portal on KWin and GNOME, while grim is installed-but-
        # uncapturable outside wlroots (a Fedora KDE box with both must not
        # pick grim and fail every capture).
        self.assertEqual(self.backend("linux", {"grim", "spectacle", "gnome-screenshot"}, wayland=True)[0], "spectacle")
        self.assertEqual(self.backend("linux", {"grim", "spectacle"}, wayland=True)[0], "spectacle")
        # Without spectacle, grim serves the wlroots compositors it actually
        # works on, and gnome-screenshot is the last candidate.
        self.assertEqual(self.backend("linux", {"grim", "gnome-screenshot"}, wayland=True)[0], "grim")
        self.assertEqual(self.backend("linux", {"spectacle", "gnome-screenshot"}, wayland=True)[0], "spectacle")
        self.assertEqual(self.backend("linux", {"gnome-screenshot"}, wayland=True)[0], "gnome-screenshot")
        # grim alone is still picked — wlroots machines without spectacle.
        self.assertEqual(self.backend("linux", {"grim"}, wayland=True)[0], "grim")

    def test_x11_order_spectacle_then_import_then_gnome(self) -> None:
        self.assertEqual(self.backend("linux", {"spectacle", "import", "gnome-screenshot"})[0], "spectacle")
        self.assertEqual(self.backend("linux", {"import", "gnome-screenshot"})[0], "import")
        self.assertEqual(self.backend("linux", {"gnome-screenshot"})[0], "gnome-screenshot")

    def test_nothing_installed_is_none(self) -> None:
        self.assertIsNone(self.backend("linux", set(), wayland=True))
        self.assertIsNone(self.backend("linux", set()))

    def test_windows_and_macos_report_their_tool(self) -> None:
        self.assertEqual(self.backend("win32", set())[0], "GDI")
        self.assertEqual(self.backend("darwin", {"screencapture"})[0], "screencapture")
        self.assertIsNone(self.backend("darwin", set()))

    def test_the_unix_backends_carry_a_callable(self) -> None:
        # The pair loom.py unpacks: the name for the messages, the callable for
        # the runner. (Only the name is asserted elsewhere; calling one here
        # would touch a real display, which no test does.)
        name, capture = self.backend("linux", {"spectacle"})
        self.assertEqual(name, "spectacle")
        self.assertTrue(callable(capture))


class ToolErrorNamesTest(unittest.TestCase):
    """A capture failure names the tool that failed: the anonymous "the capture
    tool failed …" left grim-on-GNOME, a portal-blocked tool and a broken
    session indistinguishable. subprocess.run is patched — no process starts."""

    def failing_run(self, returncode: int = 1, stderr: bytes = b"boom"):
        return mock.Mock(returncode=returncode, stdout=b"", stderr=stderr)

    def test_a_failing_pipe_tool_names_itself(self) -> None:
        capture = _pipe_tool(["grim", "-t", "png", "-"], "grim", "Linux (Wayland)")
        with mock.patch("core.screen.subprocess.run", return_value=self.failing_run(stderr=b"unable to capture output")):
            with self.assertRaises(ToolError) as cm:
                capture(None)
        self.assertIn("grim failed (exit status 1): unable to capture output", str(cm.exception))

    def test_a_failing_file_tool_names_itself(self) -> None:
        capture = _file_tool(SPECTACLE_ARGV, "spectacle", "Linux (Wayland)")
        with mock.patch("core.screen.subprocess.run", return_value=self.failing_run(stderr=b"portal refused")):
            with self.assertRaises(ToolError) as cm:
                capture(None)
        self.assertIn("spectacle failed (exit status 1): portal refused", str(cm.exception))

    def test_a_timeout_names_itself(self) -> None:
        import subprocess

        capture = _pipe_tool(["import", "-window", "root", "png:-"], "import", "Linux (X11)")
        with mock.patch("core.screen.subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="import", timeout=10)):
            with self.assertRaises(ToolError) as cm:
                capture(None)
        self.assertIn("import did not finish within", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
