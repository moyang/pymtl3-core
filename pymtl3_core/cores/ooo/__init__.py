"""
==========================================================================
__init__.py
==========================================================================
Configurable superscalar out-of-order RV64GC processor (`ooo`, default
width = 5).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .core import OooRV64GCCoreRTL

OooProc = OooRV64GCCoreRTL

__all__ = [
  "OooProc",
  "OooRV64GCCoreRTL",
]
