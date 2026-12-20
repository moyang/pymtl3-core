"""
==========================================================================
BaseProcTests.py
==========================================================================
Inheritable Batten-style processor test suite (modeled on
`cornell-brg/pymtl3-proc`'s `BaseProc_Tests`).

Subclass `BaseProcTests`, override `setup_class` to set `ProcType` (and
optionally `ProcKwargs` / `Backend`), and pytest automatically executes
every directed, dependency, value, edge-case, streaming-kernel, random,
and random-delay test through `mngr2proc` and `proc2mngr`.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

import pytest

from .harness import asm_test, run_proc_test
from .inst import (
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
  # CSR (mngr2proc / proc2mngr / stats_en / coreid / numcores / RMW)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_csr.gen_basic_test             ),
    asm_test( inst_csr.gen_bypass_test            ),
    asm_test( inst_csr.gen_value_test             ),
    asm_test( inst_csr.gen_core_stats_test        ),
    asm_test( inst_csr.gen_csr_rmw_and_imm_test   ),
    asm_test( inst_csr.gen_stream_interleave_test ),
    asm_test( inst_csr.gen_random_test            ),
  ] )
  def test_csr( s, name, gen_test, cmdline_opts ):
    _cyc, _ins, stats_cyc = s.run_sim( gen_test, cmdline_opts )
    if name in ( "core_stats", "stream_interleave" ):
      assert stats_cyc > 0

  def test_csr_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_csr.gen_stream_interleave_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64I ALU, Immediates, Aliasing & Edge Cases
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_alu.gen_add_deps_test            ),
    asm_test( inst_alu.gen_rv64i_rr_test            ),
    asm_test( inst_alu.gen_rv64i_imm_test           ),
    asm_test( inst_alu.gen_reg_spec_and_x0_test     ),
    asm_test( inst_alu.gen_shift_and_word_edge_test ),
    asm_test( inst_alu.gen_random_alu_test          ),
  ] )
  def test_alu( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_alu_rand_delays( s, cmdline_opts ):
    s.run_sim( inst_alu.gen_random_alu_test, cmdline_opts, add_delays=True )

  #-----------------------------------------------------------------------
  # RV64I Memory (Widths, Load-Use, Offsets, STLF, Misaligned)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_mem.gen_ld_st_widths_test          ),
    asm_test( inst_mem.gen_stlf_and_misaligned_test   ),
    asm_test( inst_mem.gen_mem_deps_and_offsets_test  ),
    asm_test( inst_mem.gen_misaligned_all_widths_test ),
  ] )
  def test_mem( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_mem_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_mem.gen_misaligned_all_widths_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64I Branches & Jumps (BTB / GShare / RAS / Squash)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_branch.gen_branches_test             ),
    asm_test( inst_branch.gen_branch_edge_and_deps_test ),
    asm_test( inst_branch.gen_loop_and_call_ret_test    ),
    asm_test( inst_branch.gen_jal_jalr_ras_test         ),
  ] )
  def test_branch( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_branch_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_branch.gen_jal_jalr_ras_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64M Multiply / Divide
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_muldiv.gen_mul_test                 ),
    asm_test( inst_muldiv.gen_div_rem_test             ),
    asm_test( inst_muldiv.gen_muldiv_edges_and_deps_test ),
    asm_test( inst_muldiv.gen_random_muldiv_test       ),
  ] )
  def test_muldiv( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_muldiv_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_muldiv.gen_random_muldiv_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64A Atomics (LR / SC / AMO)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_amo.gen_lr_sc_and_amo_test ),
    asm_test( inst_amo.gen_amo_all_ops_test   ),
  ] )
  def test_amo( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_amo_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_amo.gen_amo_all_ops_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64FD Floating-Point
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_fp.gen_fp_arith_and_div_test     ),
    asm_test( inst_fp.gen_fp_single_and_nanbox_test ),
    asm_test( inst_fp.gen_fp_cvt_fma_rm_test        ),
    asm_test( inst_fp.gen_fp_fflags_test            ),
  ] )
  def test_fp( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_fp_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_fp.gen_fp_single_and_nanbox_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # RV64C Compressed Instructions
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_rvc.gen_rvc_mixed_test        ),
    asm_test( inst_rvc.gen_rvc_alu_mem_ctrl_test ),
  ] )
  def test_rvc( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_rvc_rand_delays( s, cmdline_opts ):
    s.run_sim(
      inst_rvc.gen_rvc_alu_mem_ctrl_test, cmdline_opts, add_delays=True
    )

  #-----------------------------------------------------------------------
  # Privileged v1.12 Traps, Delegation, Sv39 MMU & Self-Modifying Code
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_priv.gen_trap_delegation_test            ),
    asm_test( inst_priv.gen_sv39_mmu_test                   ),
    asm_test( inst_priv.gen_priv_exceptions_and_fencei_test ),
  ] )
  def test_priv( s, name, gen_test, cmdline_opts ):
    s.run_sim( gen_test, cmdline_opts )

  def test_priv_rand_delays( s, cmdline_opts ):
    s.run_sim( inst_priv.gen_sv39_mmu_test, cmdline_opts, add_delays=True )

  #-----------------------------------------------------------------------
  # Streaming Micro-Kernels (VVADD, BSearch, Sort, FP Dot Product)
  #-----------------------------------------------------------------------

  @pytest.mark.parametrize( "name,gen_test", [
    asm_test( inst_apps.gen_vvadd_test          ),
    asm_test( inst_apps.gen_bsearch_test        ),
    asm_test( inst_apps.gen_insertion_sort_test ),
    asm_test( inst_apps.gen_fp_dot_product_test ),
  ] )
  def test_apps( s, name, gen_test, cmdline_opts ):
    _cyc, _ins, stats_cyc = s.run_sim( gen_test, cmdline_opts )
    assert stats_cyc > 0

  def test_apps_rand_delays( s, cmdline_opts ):
    _cyc, _ins, stats_cyc = s.run_sim(
      inst_apps.gen_insertion_sort_test, cmdline_opts, add_delays=True
    )
    assert stats_cyc > 0
