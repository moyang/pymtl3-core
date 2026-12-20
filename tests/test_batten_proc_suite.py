"""
==========================================================================
test_batten_proc_suite.py
==========================================================================
Cross-core `ProcTestHarness` backend equivalence check (`python` vs.
`rust_compiled`) across all registered RV64GC processor cores.

Per-core Batten `BaseProcTests` suites live next to each core under:
  - `pymtl3_core/cores/rv64/fsm/test/FsmProc_test.py`
  - `pymtl3_core/cores/rv64/inorder/test/InOrderProc_test.py`
  - `pymtl3_core/cores/rv64/ooo/test/OooProc_test.py`

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import get_core_spec
from pymtl3_core.test_utils import run_proc_test
from pymtl3_core.test_utils.inst import inst_csr


def test_python_backend_proc_harness_parity( core_name, cmdline_opts ):
  spec = get_core_spec( core_name )
  c_py, i_py, s_py = run_proc_test(
    spec.core_cls, inst_csr.gen_core_stats_test, cmdline_opts,
    backend = "python",
  )
  c_rs, i_rs, s_rs = run_proc_test(
    spec.core_cls, inst_csr.gen_core_stats_test, cmdline_opts,
    backend = "rust_compiled",
  )
  assert c_py == c_rs
  assert i_py == i_rs
  assert s_py == s_rs
  assert s_py > 0
