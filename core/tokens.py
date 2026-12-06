# This module was removed: the context figure is now the endpoint's exact
# usage (input + cache-creation + cache-read tokens, Usage.prompt_tokens in
# api/models.py) rather than a local estimate. Nothing imports this file —
# delete it (and core/__pycache__/tokens*.pyc) at your convenience.