"""
==========================================================================
__init__.py
==========================================================================
Reusable Batten-style `val`/`rdy` processor test harness
(`ProcTestHarness`, `SparseTestMemCL`, `run_proc_test`, `asm_test`) and
inheritable instruction verification suite (`BaseProcTests`).

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from .BaseProcTests import BaseProcTests
from .harness import (
  ProcTestHarness,
  SparseTestMemCL,
  asm_test,
  assert_zero_fallback,
  run_proc_test,
)
from .inst_utils import (
  gen_dword_data,
  gen_imm_value_test,
  gen_nops,
  gen_rr_dest_dep_test,
  gen_rr_src01_template,
  gen_rr_src0_dep_test,
  gen_rr_src1_dep_test,
  gen_rr_value_test,
  gen_word_data,
)

__all__ = [
  "BaseProcTests",
  "ProcTestHarness",
  "SparseTestMemCL",
  "asm_test",
  "assert_zero_fallback",
  "gen_dword_data",
  "gen_imm_value_test",
  "gen_nops",
  "gen_rr_dest_dep_test",
  "gen_rr_src01_template",
  "gen_rr_src0_dep_test",
  "gen_rr_src1_dep_test",
  "gen_rr_value_test",
  "gen_word_data",
  "run_proc_test",
]
