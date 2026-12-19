"""
==========================================================================
tlb.py
==========================================================================
Compatibility re-export shim for `pymtl3_core.units.Sv39Tlb`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from ..units.Sv39Tlb import Sv39Tlb

Sv39TlbRTL = Sv39Tlb

__all__ = [ "Sv39Tlb", "Sv39TlbRTL" ]
