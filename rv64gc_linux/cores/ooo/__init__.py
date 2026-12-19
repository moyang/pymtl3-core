"""
========================================================================
rv64gc_linux/cores/ooo/__init__.py
========================================================================
Configurable superscalar out-of-order RV64GC CPU core package (`ooo`,
default width = 5).

Microarchitecture inspired by UC Berkeley's BOOM (Berkeley Out-of-Order
Machine).

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .core import OooRV64GCCoreRTL

__all__ = ["OooRV64GCCoreRTL"]
