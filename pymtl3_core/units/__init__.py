"""
==========================================================================
__init__.py
==========================================================================
Shared, reusable PyMTL3 hardware subunits for pymtl3-core processors.

RTL is the default modeling level, so canonical module and class names
omit the `RTL` suffix (`IntAluMulDiv`, `Fpu`, `RvcDecomp`, `Sv39Tlb`).
Existing implementations in `pymtl3_core.rtl` are aliased here while
Phase 2 extracts and decomposes shared subunits cleanly.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from ..rtl.alu_mul_div import AluMulDivRTL as IntAluMulDiv
from ..rtl.fpu import FpuRTL as Fpu
from ..rtl.rvc_decompressor import RvcDecompressorRTL as RvcDecomp
from ..rtl.tlb import Sv39TlbRTL as Sv39Tlb

__all__ = [
  "Fpu",
  "IntAluMulDiv",
  "RvcDecomp",
  "Sv39Tlb",
]
