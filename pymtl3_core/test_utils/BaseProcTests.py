"""
==========================================================================
BaseProcTests.py
==========================================================================
Inheritable Batten-style processor test suite (modeled on
`cornell-brg/pymtl3-proc`'s `BaseProc_Tests`).

Subclass `BaseProcTests`, override `setup_class` to set `ProcType` (and
optionally `ProcKwargs` / `Backend`), and pytest automatically executes
every directed, dependency, value, random, and random-delay test.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import pytest

from .harness import asm_test, run_proc_test
from .inst import (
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

#-------------------------------------------------------------------------
# BaseProcTests
#-------------------------------------------------------------------------

class BaseProcTests:

  ProcType   = None
  ProcKwargs = {}
  Backend    = "rust_compiled"

  @classmethod
  def setup_class( cls ):
    pass

  def run_sim( s, gen_test, cmdline_opts, *, add_delays: bool = False ):
    assert s.ProcType is not None
    if add_delays:
      return run_proc_test(
        s.ProcType,
        gen_test,
        cmdline_opts,
        backend        = s.Backend,
        src_delay      = 3,
        sink_delay     = 3,
        mem_stall_prob = 0.35,
        mem_latency    = 3,
        max_cycles     = 40_000,
        proc_kwargs    = s.ProcKwargs,
      )
    return run_proc_test(
      s.ProcType,
      gen_test,
      cmdline_opts,
      backend     = s.Backend,
      proc_kwargs = s.ProcKwargs,
    )

  #-----------------------------------------------------------------------
  # CSR (mngr2proc / proc2mngr / stats_en / coreid / numcores)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_csr.gen_basic_test      ),
    asm_test( inst_csr.gen_bypass_test     ),
    asm_test( inst_csr.gen_value_test      ),
    asm_test( inst_csr.gen_core_stats_test ),
    asm_test( inst_csr.gen_random_test     ),
  ] )
  def test_csr( s, name, gen_test, cmdline_opts ):
    _cyc, _ins, stats_cyc = s.run_sim( gen_test, cmdline_opts )
    if name == "core_stats":
      assert stats_cyc > 0

  def test_csr_rand_delays( s, cmdline_opts ):
    s.run_sim( inst_csr.gen_random_test, cmdline_opts, add_delays=True )

  #-----------------------------------------------------------------------
  # RV64I ALU & Immediates
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_alu.gen_add_deps_test   ),
    asm_test( inst_alu.gen_rv64i_rr_test   ),
    asm_test( inst_alu.gen_rv64i_imm_test  ),
    asm_test( inst_alu.gen_random_alu_test ),
  ] )
  def test_alu( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_alu_rand_delays( s, cmdline_opts ):
    s.run_sim( inst_alu.gen_random_alu_test, cmdline_opts, add_delays=True )

  #-----------------------------------------------------------------------
  # RV64I Memory (Widths, Load-Use, STLF, Misaligned)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_mem.gen_ld_st_widths_test        ),
    asm_test( inst_mem.gen_stlf_and_misaligned_test ),
  ] )
  def test_mem( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_mem_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_mem.gen_stlf_and_misaligned_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64I Branches & Jumps (BTB / GShare / RAS)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_branch.gen_branches_test         ),
    asm_test( inst_branch.gen_loop_and_call_ret_test ),
  ] )
  def test_branch( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_branch_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_branch.gen_loop_and_call_ret_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64M Multiply / Divide
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_muldiv.gen_mul_test     ),
    asm_test( inst_muldiv.gen_div_rem_test ),
  ] )
  def test_muldiv( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  #-----------------------------------------------------------------------
  # RV64A Atomics (LR / SC / AMO)
  #-----------------------------------------------------------------------

  def test_amo( s, cmdline_opts ):
    s.run_sim( inst_amo.gen_lr_sc_and_amo_test, cmdline_opts )

  def test_amo_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_amo.gen_lr_sc_and_amo_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64FD Floating-Point
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_fp.gen_fp_arith_and_div_test ),
    asm_test( inst_fp.gen_fp_fflags_test        ),
  ] )
  def test_fp( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  #-----------------------------------------------------------------------
  # RV64C Compressed Instructions
  #-----------------------------------------------------------------------

  def test_rvc( s, cmdline_opts ):
    s.run_sim( inst_rvc.gen_rvc_mixed_test, cmdline_opts )

  def test_rvc_rand_delays( s, cmdline_opts ):
    s.run_sim( inst_rvc.gen_rvc_mixed_test, cmdline_opts, add_delays=True )

  #-----------------------------------------------------------------------
  # Privileged v1.12 Traps, Delegation & Sv39 MMU / PTW
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_priv.gen_trap_delegation_test ),
    asm_test( inst_priv.gen_sv39_mmu_test        ),
  ] )
  def test_priv( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_priv_rand_delays( s, cmdline_opts ):
    s.run_sim( inst_priv.gen_sv39_mmu_test, cmdline_opts, add_delays=True )
