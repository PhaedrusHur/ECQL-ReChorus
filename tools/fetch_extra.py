# -*- coding: utf-8 -*-
"""Fetch the remaining lightweight wheels only."""
import sys

import fetch_wheels as fw

fw.PACKAGES = {
    "scikit-learn": "1.7.2",
    "tqdm": "4.67.1",
    "PyYAML": "6.0.3",
    "colorlog": "6.9.0",
}

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "pylibs"]
    fw.main()
