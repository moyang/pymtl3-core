"""
==========================================================================
__init__.py
==========================================================================
Modular Batten-style RV64GC instruction and micro-kernel assembly test
suites driven by `mngr2proc` and `proc2mngr`.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

from . import (
  inst_alu,
  inst_amo,
  inst_apps,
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
  "inst_apps",
  "inst_branch",
  "inst_csr",
  "inst_fp",
  "inst_mem",
  "inst_muldiv",
  "inst_priv",
  "inst_rvc",
]
