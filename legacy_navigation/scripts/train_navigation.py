#!/usr/bin/env python3
"""Train a category-conditioned RGB-D navigation policy (torchrun entry point)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.train import main

if __name__ == "__main__":
    main()
