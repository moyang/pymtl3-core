"""
========================================================================
rv64gc_linux/cores/inorder/__init__.py
========================================================================
5-stage pipelined in-order RV64GC CPU core package (`in-order`).

Microarchitecture inspired by UC Berkeley's Rocket scalar in-order core.

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .core import InOrderRV64GCCoreRTL

__all__ = ["InOrderRV64GCCoreRTL"]
