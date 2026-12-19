#!/usr/bin/env python3
"""
==========================================================================
run_benchmarks.py
==========================================================================
Thin compatibility wrapper invoking `pymtl3_core.cli.run_benchmarks.main`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

import os
import sys

_REPO_ROOT = os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) )
if _REPO_ROOT not in sys.path:
  sys.path.insert( 0, _REPO_ROOT )

from pymtl3_core.cli.run_benchmarks import main

if __name__ == "__main__":
  main()
