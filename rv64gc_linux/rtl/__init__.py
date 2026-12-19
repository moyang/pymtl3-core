"""
========================================================================
rv64gc_linux/rtl/__init__.py
========================================================================
Shared, reusable pure PyMTL3 RTL functional subunits and ISA definitions
used across RV64GC CPU core implementations.

CPU core implementations themselves live under `rv64gc_linux.cores`
(`FsmRV64GCCoreRTL` and `RV64GCLinuxCoreRTL` remain lazily re-exported
here via PEP 562 `__getattr__` for backward compatibility without
creating circular imports).

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .alu_mul_div import AluMulDivRTL
from .fpu import FpuRTL
from .rvc_decompressor import RvcDecompressorRTL
from .tlb import Sv39TlbRTL

__all__ = [
    "AluMulDivRTL",
    "FpuRTL",
    "RvcDecompressorRTL",
    "Sv39TlbRTL",
]


def __getattr__(name: str):
  if name in ("FsmRV64GCCoreRTL", "RV64GCLinuxCoreRTL"):
    from ..cores.fsm import FsmRV64GCCoreRTL, RV64GCLinuxCoreRTL
    return FsmRV64GCCoreRTL if name == "FsmRV64GCCoreRTL" else RV64GCLinuxCoreRTL
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
