"""
==========================================================================
__init__.py
==========================================================================
Modular Batten-style RV64GC instruction assembly test suites.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from . import (
  inst_alu,
  inst_amo,
  inst_branch,
  inst_csr,
  inst_fp,
  inst_mem,
  inst_muldiv,
  inst_priv,
  inst_rvc,
)

__all__ = [
  "inst_alu",
  "inst_amo",
  "inst_branch",
  "inst_csr",
  "inst_fp",
  "inst_mem",
  "inst_muldiv",
  "inst_priv",
  "inst_rvc",
]
