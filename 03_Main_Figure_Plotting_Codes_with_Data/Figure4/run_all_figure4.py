#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run all Figure 4 panel scripts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PANELS = ("Figure4a", "Figure4b", "Figure4c", "Figure4f", "Figure4g")


def main() -> int:
    for panel in PANELS:
        script = ROOT / panel / f"{panel}.py"
        print(f"[RUN] {script}")
        subprocess.run([sys.executable, str(script)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
