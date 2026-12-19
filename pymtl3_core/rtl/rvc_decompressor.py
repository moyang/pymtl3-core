"""
==========================================================================
rvc_decompressor.py
==========================================================================
Compatibility re-export shim for `pymtl3_core.units.RvcDecomp`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from ..units.RvcDecomp import RvcDecomp

RvcDecompressorRTL = RvcDecomp

__all__ = [ "RvcDecomp", "RvcDecompressorRTL" ]
