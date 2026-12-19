"""
==========================================================================
test_batten_proc_suite.py
==========================================================================
Executes the classic Batten-style `mngr2proc`/`proc2mngr` `BaseProcTests`
suite across all three RV64GC processors (`FsmProc`, `InOrderProc`,
`OooProc`) using the `val`/`rdy` `ProcTestHarness` and `rust_compiled`
backend (plus Python `DefaultPassGroup` spot checks).

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import FsmProc, InOrderProc, OooProc
from pymtl3_core.test_utils import BaseProcTests, run_proc_test
from pymtl3_core.test_utils.inst import inst_csr

#-------------------------------------------------------------------------
# TestFsmProc
#-------------------------------------------------------------------------

class TestFsmProc( BaseProcTests ):

  @classmethod
  def setup_class( cls ):
    cls.ProcType   = FsmProc
    cls.ProcKwargs = {}
    cls.Backend    = "rust_compiled"

#-------------------------------------------------------------------------
# TestInOrderProc
#-------------------------------------------------------------------------

class TestInOrderProc( BaseProcTests ):

  @classmethod
  def setup_class( cls ):
    cls.ProcType   = InOrderProc
    cls.ProcKwargs = {}
    cls.Backend    = "rust_compiled"

#-------------------------------------------------------------------------
# TestOooProc
#-------------------------------------------------------------------------

class TestOooProc( BaseProcTests ):

  @classmethod
  def setup_class( cls ):
    cls.ProcType   = OooProc
    cls.ProcKwargs = { "width": 5 }
    cls.Backend    = "rust_compiled"

#-------------------------------------------------------------------------
# test_python_backend_proc_harness_parity
#-------------------------------------------------------------------------
# Verify `ProcTestHarness` produces bit-exact cycle counts across pure
# Python (`DefaultPassGroup`) and Rust (`RustCompiledPassGroup`) backends.

def test_python_backend_proc_harness_parity( core_name, cmdline_opts ):
  from pymtl3_core.cores import get_core_spec

  proc_cls = get_core_spec( core_name ).core_cls
  c_py, i_py, s_py = run_proc_test(
    proc_cls,
    inst_csr.gen_core_stats_test,
    cmdline_opts,
    backend        = "python",
    src_delay      = 2,
    sink_delay     = 2,
    mem_stall_prob = 0.25,
    mem_latency    = 2,
  )
  c_rs, i_rs, s_rs = run_proc_test(
    proc_cls,
    inst_csr.gen_core_stats_test,
    cmdline_opts,
    backend        = "rust_compiled",
    src_delay      = 2,
    sink_delay     = 2,
    mem_stall_prob = 0.25,
    mem_latency    = 2,
  )
  assert ( c_py, i_py, s_py ) == ( c_rs, i_rs, s_rs )
  assert s_py > 0
