"""
==========================================================================
OooProc_test.py
==========================================================================
Co-located Batten-style processor test suite for `OooProc`.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import OooProc
from pymtl3_core.test_utils import BaseProcTests


class TestOooProc( BaseProcTests ):
  ProcType = OooProc
