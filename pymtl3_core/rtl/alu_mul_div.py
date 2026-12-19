"""
==========================================================================
alu_mul_div.py
==========================================================================
Compatibility re-export shim for `pymtl3_core.units.IntAluMulDiv`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from ..units.IntAluMulDiv import IntAluMulDiv

AluMulDivRTL = IntAluMulDiv

__all__ = [ "IntAluMulDiv", "AluMulDivRTL" ]
