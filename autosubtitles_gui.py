#!/usr/bin/env python3
"""Thin launcher for the autosubtitles Tkinter GUI.

Lets you run the GUI without installing the package:

    python autosubtitles_gui.py

It adds ``src/`` to ``sys.path`` and delegates to ``autosubtitles.gui.main``.
Importing this module does not open a window (that only happens in ``main`` under
the ``__main__`` guard). After ``pip install .`` use ``autosubtitles-gui``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from autosubtitles.gui import main

if __name__ == "__main__":
    main()
