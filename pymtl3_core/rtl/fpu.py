"""
==========================================================================
fpu.py
==========================================================================
Compatibility re-export shim for `pymtl3_core.units.fpu.Fpu`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from ..units.fpu import Fpu

FpuRTL = Fpu

__all__ = [ "Fpu", "FpuRTL" ]
