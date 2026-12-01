#!/usr/bin/env python
"""Entry point: python run.py --quick [--model core12]"""
import sys
from core12.run import main

if __name__ == "__main__":
    main(sys.argv[1:] or ["--quick"])
