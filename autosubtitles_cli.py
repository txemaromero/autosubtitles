#!/usr/bin/env python3
"""Thin launcher for the autosubtitles CLI.

Lets you run the command line without installing the package:

    python autosubtitles_cli.py VIDEO [-o OUTPUT] [options]

It adds ``src/`` to ``sys.path`` and delegates to ``autosubtitles.cli.main``.
After ``pip install .`` you can use the installed ``autosubtitles`` command
instead.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from autosubtitles.cli import main

if __name__ == "__main__":
    sys.exit(main())
