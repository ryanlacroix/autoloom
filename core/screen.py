"""Screen capture: the second deliberate capability of autoloom, next to shell commands.

The model can run commands (core/commands.py) but could only read their text output: a
program with a window — a GUI app under test, a browser, a game — produced pixels the harness
never delivered. This module closes that gap. One tool, `screenshot`, captures the screen (or,
on Windows, one window found by title) and returns the image to the model two ways at once:

  - a downsampled luminance map, a grid of about 100x36 characters from the ramp
    " .:-=+*#%@" — text, so it flows down the harness's existing pipeline (redaction,
    output caps, sanitization) and works with every model and both endpoints. On an
    endpoint that carries images (Anthropic), the runner's send_images mode sends
    the capture itself as an image block instead, and only falls back to the map
    when the PNG is over the per-image cap; and
  - the full-resolution PNG, saved in the harness's .loom-temp/shots/ directory, outside the
    workspace, numbered shot-0001.png upward, so the user can look at exactly what the model
    saw (the model itself cannot read the file: read_file refuses binary, and the directory is
    protected like config/ for the repo-as-workspace case).

Like commands.py, this runner is honest about what it is not: a privacy boundary. Pixels
bypass the text redaction filter — a capture sees every window on the display, not just this
project's windows, and whatever it holds reaches the conversation as the map. The guardrails
it does add for the common path: an approved ask on every capture (the same one approver, the
command text replaced by the capture's scope), a bounded wait before the shot, bounded output
(the grid is capped in cells, the frame in pixels), and a capture that names its platform
limits rather than guessing — window scoping is Windows-only in this version, the macOS
backend needs the user to have granted Screen Recording permission, and the Linux backends
depend on one of a few capture tools being installed (spectacle for KDE Plasma,
import for X11, gnome-screenshot for GNOME, grim for wlroots Wayland — the one
screen_backend() finds is named at startup and in every failure it produces). On a headless machine (the deployment
target's VM), there is nothing to capture until a display server runs — Xvfb provides one.

Nothing here starts a subprocess on Windows (the GDI capture is ctypes alone); the macOS and
Linux backends are fixed-argv system tools, never given model input except the window title
refused outright on those platforms. Every subprocess in the codebase is still findable:
core/commands.py, this module's non-Windows backends, and the /paste editor launcher.
"""

import shutil
import struct
import os
import subprocess
import sys
import tempfile
import time
import zlib
from collections.abc import Callable
from pathlib import Path

from core.workspace import MAX_IMAGE_BYTES, Approver, ToolError, image_block

from ui import style

# The wait before a capture: a window the model just launched needs a moment to
# render, so a call may pause first. A call that asks for no wait captures at
# once; nothing may wait longer than the cap, and a capture itself is bounded
# by CAPTURE_TIMEOUT_SECONDS per backend.
MAX_WAIT_SECONDS = 30
CAPTURE_TIMEOUT_SECONDS = 10

# A frame larger than this many pixels is refused rather than handled: raw RGB
# for an 8K screen is still under 100 MB, but anything much larger is neither a
# real display nor worth a pure-Python walk, and the cap keeps one crafted
# image from exhausting memory (decode_png enforces it before decompression too).
MAX_FRAME_PIXELS = 40_000_000

# The grid the model sees. Fitted to the frame to keep its shape (a terminal
# cell is about twice as tall as wide, so the fit halves the vertical scale),
# and capped in both directions, which caps the result text too: at most about
# 3.7 KB of map, regardless of the display's resolution.
MAX_GRID_COLS = 100
MAX_GRID_ROWS = 36
MAX_SAMPLES_PER_AXIS = 8  # the stride grid in each cell: ≤ 64 pixels sampled

# A window title is capped so one call cannot carry an enormous string.
MAX_WINDOW_CHARS = 200

# The fixed relative spellings of the shots directory, next to loom.py — used in
# results because they are stable however the paths resolve (loom.py builds the
# real directory from core/session.py's TEMP_DIR and passes it in). The model
# cannot read these files; the header is the pointer the user needs.
SHOTS_DIR = "shots"
SHOTS_DISPLAY = ".loom-temp/shots"

# Dark to light, no repeats, every character visible on any terminal.
LUMA_RAMP = " .:-=+*#%@"

# A decoded image: (width, height), then width*height*3 bytes of RGB, row-major.
Frame = tuple[int, int, bytes]

# One capture: window title (None for the whole screen) in, Frame out.
Capture = Callable[[str | None], Frame]

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def encode_png(width: int, height: int, rgb: bytes) -> bytes:
    """The frame's PNG: 8-bit RGB, filter-free rows, one zlib-compressed IDAT."""
    if len(rgb) < width * height * 3:
        raise ToolError("the image data is too short for its dimensions")
    stride = width * 3
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # filter type 0: none, the rows are stored as-is
        rows += rgb[y * stride : (y + 1) * stride]

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # truecolor RGB
    return _PNG_MAGIC + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b"")


def _chunks(data: bytes) -> tuple[tuple, bytes]:
    """The IHDR fields and concatenated IDAT payload of a PNG, or a reason."""
    if not data.startswith(_PNG_MAGIC):
        raise ValueError("not a PNG")
    pos = 8
    ihdr = None
    idat: list[bytes] = []
    while pos + 8 <= len(data):
        (length,) = struct.unpack_from(">I", data, pos)
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif tag == b"IDAT":
            idat.append(payload)
        elif tag == b"IEND":
            break
    if ihdr is None:
        raise ValueError("the PNG has no IHDR")
    return ihdr, b"".join(idat)


def decode_png(data: bytes) -> Frame:
    """Decode the PNG formats the system capture tools produce (8-bit, non-interlaced,
    gray / gray+alpha / RGB / RGBA) into a frame.

    A small decoder by design: these files come from fixed system tools (screencapture,
    grim, spectacle, import, gnome-screenshot) — the PNG the harness itself writes is decoded here too,
    which is how the codec tests round-trip — so unknown color types, other bit depths and
    interlacing are refused with a note rather than half-implemented. The size cap fires
    before decompression, so nothing is inflated to whatever its header claims.
    """
    (width, height, depth, color_type, compression, filter_method, interlace), idat = _chunks(data)
    if width < 1 or height < 1:
        raise ValueError("the PNG has no pixels")
    if depth != 8:
        raise ValueError(f"unsupported bit depth {depth}: only 8-bit PNGs are decoded")
    if compression != 0 or filter_method != 0:
        raise ValueError("unsupported PNG compression or filter method")
    if interlace != 0:
        raise ValueError("interlaced PNGs are not decoded")
    if color_type == 6 or color_type == 4:
        channels = 4 if color_type == 6 else 2
    elif color_type == 2:
        channels = 3
    elif color_type == 0:
        channels = 1
    else:
        raise ValueError(f"unsupported PNG color type {color_type}: expected 0, 2, 4 or 6")
    if width * height > MAX_FRAME_PIXELS:
        raise ValueError(
            f"the image is {width:,}x{height:,}, over the {MAX_FRAME_PIXELS:,}-pixel cap on frames"
        )
    try:
        raw = zlib.decompress(idat)
    except zlib.error as e:
        raise ValueError(f"the PNG's image data does not decompress: {e}") from None
    stride = width * channels
    if len(raw) < (stride + 1) * height:
        raise ValueError("the PNG's image data is truncated")
    # The unfiltered scanlines come back still carrying their filter type byte;
    # slice the recovered rows out of the stride+1 layout below.
    rows = _unfilter(raw, height, stride, channels)
    plain = bytearray(stride * height)
    for y in range(height):
        plain[y * stride : (y + 1) * stride] = rows[(stride + 1) * y + 1 : (stride + 1) * (y + 1)]
    return width, height, _to_rgb(bytes(plain), width * height, channels, color_type)


def _unfilter(raw: bytes, height: int, stride: int, channels: int) -> bytearray:
    """A PNG's zlib-decompressed scanlines with their row filters undone.

    Each input row is one filter-type byte followed by the filtered bytes; each
    output row keeps that layout — (stride + 1) * height — with the byte now the
    (unused) filter tag and the data rows recovered. bpp is the filter's left
    neighbour distance in bytes (one whole pixel: PNG filters never split one).
    """
    bpp = channels
    out = bytearray((stride + 1) * height)
    prev = bytes(stride)
    for y in range(height):
        source = y * (stride + 1)
        filter_type = raw[source]
        row = bytearray(raw[source + 1 : source + 1 + stride])
        if filter_type == 1:  # Sub
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif filter_type == 2:  # Up
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif filter_type == 3:  # Average
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:  # Paeth
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                predictor = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                row[i] = (row[i] + predictor) & 0xFF
        out[source + 1 : source + 1 + stride] = row
        prev = bytes(row)
    return out


def _to_rgb(pixels: bytes, count: int, channels: int, color_type: int) -> bytes:
    """The unfiltered scanlines as RGB, by whole-channel slice assignment.

    Stride tricks instead of a per-pixel loop: RGB is already channel-separated,
    RGBA and gray+alpha drop their extra channel with an every-4th/2nd slice, and
    gray spreads across all three. (This is also the Windows capture's shape: its
    GetDIBits buffer is BGRA, filtered with the same slices below.)
    """
    rgb = bytearray(count * 3)
    if color_type == 2:
        rgb[:] = pixels[: count * 3]
    elif color_type == 6:
        rgb[0::3] = pixels[0::4]
        rgb[1::3] = pixels[1::4]
        rgb[2::3] = pixels[2::4]
    elif color_type == 0:
        gray = pixels[:count]
        rgb[0::3] = gray
        rgb[1::3] = gray
        rgb[2::3] = gray
    else:  # 4: gray + alpha
        gray = pixels[0::2]
        rgb[0::3] = gray
        rgb[1::3] = gray
        rgb[2::3] = gray
    return bytes(rgb)


def render_grid(frame: Frame) -> tuple[int, int, str]:
    """The frame as a downsampled luminance map: cols x rows characters.

    The grid is fitted to the frame inside the cell caps so the map keeps the
    image's shape on a terminal, whose cells are about twice as tall as wide:
    the vertical scale is halved. A wider-than-tall desktop (1920x1080) lands
    at the full 100 cols and 28 rows; a portrait window rows out first. Each
    cell averages an even stride grid of up to MAX_SAMPLES_PER_AXIS² pixels,
    so a huge frame costs the same walk as a small one; the average's Rec.
    709 luminance picks the ramp character: dark to light, ' ' to '@'.
    """
    width, height, rgb = frame
    if width < 1 or height < 1:
        raise ToolError("the capture has no pixels")
    if len(rgb) < width * height * 3:
        raise ToolError("the image data is too short for its dimensions")
    scale = min(MAX_GRID_COLS / width, (MAX_GRID_ROWS * 2) / height, 1.0)
    cols = max(1, min(MAX_GRID_COLS, round(width * scale)))
    rows = max(1, min(MAX_GRID_ROWS, round(height * scale / 2)))
    high = len(LUMA_RAMP) - 1
    view = memoryview(rgb)
    cells: list[str] = []
    for gy in range(rows):
        y0 = (gy * height) // rows
        y1 = ((gy + 1) * height) // rows
        sy = max(1, min(MAX_SAMPLES_PER_AXIS, (y1 - y0 + MAX_SAMPLES_PER_AXIS - 1) // MAX_SAMPLES_PER_AXIS))
        row_cells = []
        for gx in range(cols):
            x0 = (gx * width) // cols
            x1 = ((gx + 1) * width) // cols
            sx = max(1, min(MAX_SAMPLES_PER_AXIS, (x1 - x0 + MAX_SAMPLES_PER_AXIS - 1) // MAX_SAMPLES_PER_AXIS))
            total_r = total_g = total_b = 0
            for yi in range(sy):
                y = y0 + (y1 - 1 - y0) * yi // max(1, sy - 1) if sy > 1 else y0
                x1m = x1 - 1 - x0
                for xi in range(sx):
                    x = x0 + x1m * xi // (sx - 1) if sx > 1 else x0
                    index = (y * width + x) * 3
                    total_r += view[index]
                    total_g += view[index + 1]
                    total_b += view[index + 2]
            n = sx * sy
            luma = (2126 * total_r + 7152 * total_g + 722 * total_b) // (10000 * n)
            row_cells.append(LUMA_RAMP[luma * high // 255])
        cells.append("".join(row_cells))
    return cols, rows, "\n".join(cells)


# --- Platform backends -------------------------------------------------------
#
# Each backend takes the window title (or None for the whole screen) and returns
# a Frame, raising ToolError for a failure the model could act on ("no such
# window") and converting unexpected platform failures into ToolError too — one
# bad call must come back as a failed result, never end the session.


def _no_window_scoping(window: str | None, platform: str) -> None:
    """The refusal each non-Windows backend gives a window capture (or None)."""
    if window is None:
        return
    raise ToolError(
        f"window capture is not supported on {platform} (only Windows finds a window by title in this "
        "version); call screenshot without 'window' to capture the whole screen"
    )


def _run_writes_png(argv: list, png_path: str, tool: str) -> bytes:
    """A fixed-argv capture tool writing a PNG file; the bytes, or a reason.
    `tool` is the tool's name for the failure messages, as in _pipe_tool."""
    try:
        completed = subprocess.run(
            argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=CAPTURE_TIMEOUT_SECONDS, check=False,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(f"{tool} did not finish within {CAPTURE_TIMEOUT_SECONDS}s") from None
    except OSError as e:
        raise ToolError(f"{tool} could not run: {e}") from None
    if completed.returncode != 0:
        detail = (completed.stderr or b"").decode("utf-8", errors="replace").strip() or "no stderr"
        raise ToolError(f"{tool} failed (exit status {completed.returncode}): {detail}"[:500])
    from_file = Path(png_path)
    try:
        data = from_file.read_bytes()
    finally:
        from_file.unlink(missing_ok=True)
    if not data.startswith(_PNG_MAGIC):
        raise ToolError(f"{tool} did not write a PNG")
    return data


def _windows_capture(window: str | None) -> Frame:
    """The Windows capture: a GDI BitBlt through ctypes, no subprocess anywhere.

    The whole virtual desktop — every monitor — by default; with a title, the
    first visible top-level window containing it (case-insensitive) is captured
    by its rectangle, blitted from the screen DC, so occluding windows show and
    an off-screen window returns the empty part of its rectangle. The process's
    DPI awareness decides the pixel scale, as for any screen access this way.
    """
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    SRCCOPY = 0x00CC0020
    SM_XV, SM_YV, SM_CXV, SM_CYV = 76, 77, 78, 79

    user32.GetDesktopWindow.argtypes = []
    user32.GetDesktopWindow.restype = wintypes.HWND
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HBITMAP]
    gdi32.SelectObject.restype = wintypes.HBITMAP
    gdi32.DeleteObject.argtypes = [wintypes.HBITMAP]
    gdi32.BitBlt.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             wintypes.HDC, ctypes.c_int, ctypes.c_int, wintypes.DWORD]
    gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                                ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.EnumWindows.argtypes = [wintypes.WNDPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL

    if window is None:
        x, y = user32.GetSystemMetrics(SM_XV), user32.GetSystemMetrics(SM_YV)
        width, height = user32.GetSystemMetrics(SM_CXV), user32.GetSystemMetrics(SM_CYV)
        if width < 1 or height < 1:
            raise ToolError("the desktop reports no usable size: is a display attached?")
        if width * height > MAX_FRAME_PIXELS:
            raise ToolError(
                f"the desktop is {width:,}x{height:,}, over the {MAX_FRAME_PIXELS:,}-pixel cap on frames"
            )
    else:
        needle = window.casefold()
        found: list = []

        def visit(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                text = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, text, length + 1)
                if needle in text.value.casefold():
                    found.append(hwnd)
                    return False  # first in z-order wins; stop the walk
            return True

        user32.EnumWindows(wintypes.WNDPROC(visit), 0)
        if not found:
            raise ToolError(f"no visible window whose title contains '{window}'")
        rect = wintypes.RECT()
        if not user32.GetWindowRect(found[0], ctypes.byref(rect)):
            raise ToolError("could not read the window's rectangle")
        x, y, width, height = rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top
        if width < 1 or height < 1:
            raise ToolError("the window has no visible area to capture")
        if width * height > MAX_FRAME_PIXELS:
            raise ToolError(
                f"the window is {width:,}x{height:,}, over the {MAX_FRAME_PIXELS:,}-pixel cap on frames"
            )

    # The blit source is always the screen DC (the desktop window's), so the
    # coordinates above — the virtual desktop's origin for a full capture, the
    # window's rectangle for a window capture — are the same coordinate space.
    hwnd = user32.GetDesktopWindow()
    screen_dc = user32.GetDC(hwnd)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    bitmap = gdi32.CreateCompatibleBitmap(screen_dc, width, height)
    previous = gdi32.SelectObject(mem_dc, bitmap)
    try:
        if not gdi32.BitBlt(mem_dc, 0, 0, width, height, screen_dc, x, y, SRCCOPY):
            raise ToolError("the GDI bit-block transfer failed")
        # 40-byte BITMAPINFOHEADER, biHeight negative for top-down rows, 32bpp BI_RGB
        header = ctypes.create_string_buffer(
            struct.pack("<IiiHHIIiiII", 40, width, -height, 1, 32, 0, 0, 0, 0, 0, 0)
        )
        buffer = ctypes.create_string_buffer(width * height * 4)
        if not gdi32.GetDIBits(mem_dc, bitmap, 0, height, buffer, header, 0):  # DIB_RGB_COLORS
            raise ToolError("the GDI pixel read failed")
        bgra = buffer.raw
        rgb = bytearray(width * height * 3)
        rgb[0::3] = bgra[2::4]  # the 32bpp layout is BGRA(ignored alpha)
        rgb[1::3] = bgra[1::4]
        rgb[2::3] = bgra[0::4]
        return width, height, bytes(rgb)
    finally:
        gdi32.SelectObject(mem_dc, previous)
        gdi32.DeleteObject(bitmap)
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, screen_dc)


def _macos_capture(window: str | None) -> Frame:
    """The macOS capture: the system screencapture tool, whole screen only.

    Needs Screen Recording permission for the terminal running the harness —
    without it, macOS delivers only the desktop wallpaper, which shows up as a
    near-empty map rather than an error.
    """
    _no_window_scoping(window, "macOS")
    png_path = _png_tmp()
    data = _run_writes_png(["screencapture", "-x", png_path], png_path, "screencapture")
    return _decode_png_bytes(data)


def _png_tmp() -> str:
    """An empty temporary .png file's path, for a capture tool to overwrite."""
    handle, path = tempfile.mkstemp(suffix=".png", prefix="loom-shot-")
    os.close(handle)
    return path


def _pipe_tool(argv: list, tool: str, platform: str) -> Capture:
    """A fixed-argv capture tool that writes its PNG to stdout, as a Capture.

    `tool` is the tool's own name, carried into every failure message: a capture
    that fails names the tool that failed ("grim failed (exit status 1): …"),
    so the model and the user can see which backend ran and why it balked —
    grim on a non-wlroots compositor and a portal-blocked tool are otherwise
    indistinguishable from a broken session.
    """

    def capture(window: str | None) -> Frame:
        _no_window_scoping(window, platform)
        try:
            completed = subprocess.run(
                argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=CAPTURE_TIMEOUT_SECONDS, check=False,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"{tool} did not finish within {CAPTURE_TIMEOUT_SECONDS}s") from None
        except OSError as e:
            raise ToolError(f"{tool} could not run: {e}") from None
        if completed.returncode != 0:
            detail = (completed.stderr or b"").decode("utf-8", errors="replace").strip() or "no stderr"
            raise ToolError(f"{tool} failed (exit status {completed.returncode}): {detail}"[:500])
        return _decode_png_bytes(completed.stdout)

    return capture


def _file_tool(argv_prefix: list, tool: str, platform: str) -> Capture:
    """A fixed-argv capture tool that writes its PNG to a path appended last;
    `tool` is its name for the failure messages, as in _pipe_tool."""

    def capture(window: str | None) -> Frame:
        _no_window_scoping(window, platform)
        png_path = _png_tmp()
        data = _run_writes_png([*argv_prefix, png_path], png_path, tool)
        return _decode_png_bytes(data)

    return capture


# Spectacle's silent whole-screen capture: -b keeps the GUI closed, -n the
# notification, and -o names the file. The default capture mode with -b is the
# whole screen, which is all this harness offers (window scoping is Windows-only
# in this version). The flags are stable across the Plasma releases the CLI is
# documented on; a session whose portal blocks even the background capture
# fails loudly — the error names the tool and carries spectacle's own stderr.
SPECTACLE_ARGV = ["spectacle", "-b", "-n", "-o"]


def _unix_backend() -> tuple[str, Capture] | None:
    """The first capture tool this system offers — its name and its Capture —
    or None with none installed.

    Discovery is one shutil.which check per candidate, in this fixed order.
    Wayland: spectacle first (KDE Plasma, Wayland and X11 alike, and what
    Fedora KDE ships by default — capturing through xdg-desktop-portal, so it
    works on KWin and GNOME where a portal exists), then grim (wlroots-based
    compositors, which have no portal and no spectacle to fall back on — and
    on non-wlroots desktops grim is installed-but-uncapturable, so a machine
    with both must pick the one its desktop actually serves: spectacle), then
    gnome-screenshot (GNOME). X11: spectacle first for the same reason, then
    import (ImageMagick), then gnome-screenshot. There is no fallback chain at
    capture time — the tool picked at startup is the one that runs, and a
    failure of its own comes back as the tool result, which names it and
    carries its stderr.
    """
    if os.environ.get("WAYLAND_DISPLAY"):
        if shutil.which("spectacle"):
            return "spectacle", _file_tool(SPECTACLE_ARGV, "spectacle", "Linux (Wayland)")
        if shutil.which("grim"):
            return "grim", _pipe_tool(["grim", "-t", "png", "-"], "grim", "Linux (Wayland)")
        if shutil.which("gnome-screenshot"):
            return "gnome-screenshot", _file_tool(["gnome-screenshot", "-f"], "gnome-screenshot", "Linux (GNOME)")
        return None
    if shutil.which("spectacle"):
        return "spectacle", _file_tool(SPECTACLE_ARGV, "spectacle", "Linux (X11)")
    if shutil.which("import"):
        return "import", _pipe_tool(["import", "-window", "root", "png:-"], "import", "Linux (X11)")
    if shutil.which("gnome-screenshot"):
        return "gnome-screenshot", _file_tool(["gnome-screenshot", "-f"], "gnome-screenshot", "Linux (GNOME)")
    return None


def screen_backend() -> tuple[str, Capture] | None:
    """The platform's capture backend — the tool's name and its Capture — or
    None when this system has none.

    loom.py calls this once at startup: a None result means the screenshot tool
    is not offered at all (the model is never offered a capture that cannot run),
    and the flag that enabled it is reported as a no-op instead. The name is
    what the startup line and every failure message call the backend by.
    """
    if sys.platform == "win32":
        return "GDI", _windows_capture
    if sys.platform == "darwin":
        return ("screencapture", _macos_capture) if shutil.which("screencapture") else None
    return _unix_backend()


def _decode_png_bytes(data: bytes) -> Frame:
    try:
        return decode_png(data)
    except (ValueError, ToolError) as e:
        raise ToolError(f"the capture tool's PNG could not be decoded: {e}") from None


class ScreenRunner:
    """Captures the screen for the model, on approval: one window or the desktop.

    The visual-output counterpart of CommandRunner (core/commands.py): a runner
    is only constructed by loom.py when screen capture is enabled AND the
    platform has a backend, and the Workspace hands it the approver per run, so
    capture approval stays the same one control as writes and command runs.
    The runner holds the shots directory (where the PNGs for the user go, in the
    harness's own .loom-temp, outside the workspace) and the numbering counter;
    everything else lives in the module's functions above.
    """

    def __init__(
        self,
        shots_dir: Path,
        capture: Capture | None,
        sleep: Callable = time.sleep,
        send_images: bool = False,
    ):
        self.shots_dir = Path(shots_dir)
        # The backend, picked by loom.py through screen_backend(): present only
        # when the session both enabled capture and found one. None here is
        # refused by run() — belt and braces beside the Workspace's gate.
        self.capture = capture
        # Injected so tests can pin the wait without sleeping for it.
        self.sleep = sleep
        # Whether the result carries the capture itself as an image block
        # instead of (only) the luminance map: loom.py sets it from the
        # endpoint's supports_images, so an Anthropic run's model sees the real
        # pixels and a text-only endpoint keeps the map it can read. A capture
        # whose PNG is over MAX_IMAGE_BYTES falls back to the map with a note,
        # whatever this says.
        self.send_images = send_images
        self._next_number: int | None = None

    def run(self, window: str | None, wait_seconds: int, approver: Approver) -> str:
        """Ask, wait, capture, save the PNG for the user, and return the result.

        The result names what was captured and where the full-res PNG landed,
        then — on an image-capable endpoint (send_images) — the capture itself
        as an image block, or otherwise the luminance map. Like a failed test
        run, a refused or failed capture is information for the model, not a
        crashed session.
        """
        if self.capture is None:
            raise ToolError("screen capture has no backend on this platform; this session should not offer it")
        if window is not None:
            if not isinstance(window, str) or not window.strip():
                raise ToolError("window must be a non-empty string, or omitted to capture the whole screen")
            if len(window) > MAX_WINDOW_CHARS:
                raise ToolError(f"window is too long ({len(window):,} characters, limit {MAX_WINDOW_CHARS:,})")
        wait = self._wait(wait_seconds)
        scope = f"window '{window}'" if window else "the whole screen"
        # A refused capture is never shown for approval: validation first, ask second.
        if not approver(
            f"Model wants to capture the screen ({scope}"
            + (f", after waiting {wait}s" if wait else "") + ")",
            [],
            None,
            ask="Capture this screen? [Y/n] ",
        ):
            raise ToolError("the user declined this capture")
        if wait:
            self.sleep(wait)
        try:
            frame = self.capture(window)
        except ToolError:
            raise
        except (OSError, ValueError, RuntimeError) as e:
            raise ToolError(f"the screen capture failed: {e}") from None
        width, height, rgb = frame
        if width < 1 or height < 1 or width * height > MAX_FRAME_PIXELS or len(rgb) < width * height * 3:
            raise ToolError(
                "the capture is unusable (no pixels, over the frame cap, or truncated)"
            )
        path = self._save(width, height, rgb)
        cols, rows, grid = render_grid(frame)
        print(
            f"  {style.success('✓')} shot {style.sanitize(path.name)} ({cols}x{rows} map) "
            f"saved for you at {style.sanitize(str(path))}"
        )
        # Image mode: the capture itself rides along as an image block beside a
        # text note. Over the endpoint's per-image cap the map takes over with
        # a note saying why, so the capture never fails just for being big.
        if self.send_images:
            data = path.read_bytes()
            if len(data) <= MAX_IMAGE_BYTES:
                return [
                    {
                        "type": "text",
                        "text": (
                            f"{scope} captured: {width}x{height} pixels. The captured image follows. "
                            f"The full-resolution PNG is saved at {SHOTS_DISPLAY}/{path.name}, outside "
                            "the workspace, for you."
                        ),
                    },
                    image_block(data, "image/png"),
                ]
            over_note = (
                f" (the PNG is {len(data):,} bytes, over the {MAX_IMAGE_BYTES:,}-byte image cap, so the "
                "luminance map follows instead)"
            )
        else:
            over_note = ""
        return (
            f"{scope} captured: {width}x{height} pixels. The full-resolution PNG is saved at "
            f"{SHOTS_DISPLAY}/{path.name}, outside the workspace, for you (the model cannot read it)."
            + over_note + "\n"
            f"A {cols}x{rows} luminance map follows, dark to light over the ramp '{LUMA_RAMP}' "
            "(downsampled: read layout, colors and large text, not small text)."
            + "\n"
            + grid
        )

    def _wait(self, wait_seconds: int) -> int:
        """0 or absent becomes no wait; anything else must be a plain int in the cap."""
        if wait_seconds in (None, 0):
            return 0
        if isinstance(wait_seconds, bool) or not isinstance(wait_seconds, int) or wait_seconds < 1:
            raise ToolError(
                "wait_seconds must be a positive whole number of seconds; omit it to capture at once"
            )
        if wait_seconds > MAX_WAIT_SECONDS:
            raise ToolError(
                f"wait_seconds must be at most {MAX_WAIT_SECONDS}s; for a longer wait, capture again later"
            )
        return wait_seconds

    def _save(self, width: int, height: int, rgb: bytes) -> Path:
        """The frame as shot-NNNN.png in the shots directory, numbered onward.

        The first save of a session scans the directory for the highest existing
        number and continues from there, so a restart does not overwrite. A shot
        directory that cannot be created or written is a failed result (a
        ToolError), on purpose: the user's PNG is part of the design — the map
        bypasses text redaction, so the human sees what entered the
        conversation — and a capture the user cannot verify must not look
        successful. The model gets the same failed result either way.
        """
        try:
            self.shots_dir.mkdir(parents=True, exist_ok=True)
            if self._next_number is None:
                highest = 0
                for entry in self.shots_dir.glob("shot-*.png"):
                    digits = entry.stem.removeprefix("shot-")
                    if digits.isdigit():
                        highest = max(highest, int(digits))
                self._next_number = highest
            self._next_number += 1
            path = self.shots_dir / f"shot-{self._next_number:04d}.png"
            path.write_bytes(encode_png(width, height, rgb))
        except OSError as e:
            raise ToolError(f"could not save the shot for the user: {e}") from None
        return path
