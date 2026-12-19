"""
========================================================================
rv64gc_linux/cores/fsm/__init__.py
========================================================================
Reference non-pipelined, single-issue, in-order multi-cycle FSM RV64GC
core implementation (`fsm`).

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .core import FsmRV64GCCoreRTL, RV64GCLinuxCoreRTL

__all__ = [
    "FsmRV64GCCoreRTL",
    "RV64GCLinuxCoreRTL",
]
