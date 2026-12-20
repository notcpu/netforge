#!/usr/bin/env python3
"""
DSNA 3D brain viewer.

    python brain.py                      pick a file in the page
    python brain.py netforge_run.pt      open a trained checkpoint (interactive)
    python brain.py run_live.npz         open / follow a snapshot

On Windows you can also double-click "Brain Viewer.bat", or drop a .pt or
.npz file onto it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from netforge.brain.launch import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
