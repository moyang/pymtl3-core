"""
==========================================================================
core.py
==========================================================================
Backward-compatibility shim re-exporting `OooProc` under the legacy class
name `OooRV64GCCoreRTL`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .OooProc import OooProc

OooRV64GCCoreRTL = OooProc

__all__ = [
  "OooProc",
  "OooRV64GCCoreRTL",
]
