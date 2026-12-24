"""
==========================================================================
HpOooProc.py
==========================================================================
High-Performance 10-Wide Superscalar Out-of-Order **RV64GCV** Supercore
(`RV64IMAFDCV` + `Zicsr` + `Zifencei` + Privileged v1.12 M/S/U + Sv39)
written in 100% pure, synthesizable PyMTL3 RTL.

Targets Apple M6 Super Core / ARM Neoverse V4 (Cortex-X925) microarchitectural
class while plugging seamlessly into the shared 20-port `val`/`rdy`
`pymtl3-core` harness, Linux SoC, and all 6 simulation backends:

  - **Front-End**: 10-wide fetch/decode (`width=10`, configurable `4..12`),
    192 KiB 6-way 8-word (64 B/cycle) `HpL1ICache`, 4-table geometric
    `TageBranchPred` (24-bit GHR) + 16-entry Hardware Loop Predictor +
    128-entry 2-way BTB + 32-entry history-indexed Indirect BTB (`iBTB`) +
    16-entry RAS, and 16-entry decoupled circular `HpFetchQueue`.
  - **Rename & Reorder**: 512-entry circular `HpReorderBuffer` (O(1) reset,
    O(1) circular squash, 30 tag-indexed read ports) + `HpRenameTable` with
    **16-Slot Hardware Branch Checkpoint Table** for O(32) 1-cycle recovery.
  - **Distributed 112-Entry Scheduler (12-Wide Peak Scalar Issue)**:
    `4 × 16`-entry `HpIntIqBank` (64 entries, 8 ALU/Branch issue) +
    `32`-entry `HpMemIq` (2 Load/Store-AGU issue) + `16`-entry `HpFpIq`
    (2 independent IEEE-754 FPU issue).
  - **Execution & Memory**: `8 × IntAluMulDiv` + `2 × Fpu` + Dual-Port OOO
    `HpLsuUnit` with 128 KiB 8-way 2-read-port write-through `HpL1DCache`
    (2 loads/cycle in 1 cycle!), 1.5 MiB 12-way Private Unified `HpL2Cache`,
    32-entry 2-port `HpStoreQueue` (dual STLF + non-speculative MMIO guard),
    coherent dual DTLB, and shared Sv39 PTW.
  - **512-Bit RVV 1.0 (`Zve64d`) Vector Engine**: `VLEN=512`, `ELEN=64`,
    `vlenb=64`, `32 × 512`-bit VRF, `8` parallel IEEE-754 `Fpu` SIMD lanes
    (16 FP64 FLOPs/cycle), integer/FP SIMD/MAC/compares/reductions/masking/
    `LMUL=1..8`, and Sv39 unit-stride/strided vector loads & stores.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

from .HpCommitUnit import HpCommitUnit
from .HpDecodeRename import HpDecodeRename
from .HpExecCluster import HpExecCluster
from .HpFetchFrontend import HpFetchFrontend
from .HpIssueCluster import HpIssueCluster
from ....structures.HpL2Cache import HpL2Cache
from .HpLsuUnit import HpLsuUnit
from .HpReorderBuffer import HpReorderBuffer

#-------------------------------------------------------------------------
# HpOooProc
#-------------------------------------------------------------------------

class HpOooProc( Component ):

  def construct(
    s,
    default_reset_pc : int = 0x00001000,
    width            : int = 10,
    rob_size         : int = 512,
    l1i_nsets        : int = 512,
    l1i_nways        : int = 6,
    l1d_nsets        : int = 256,
    l1d_nways        : int = 8,
    l2_nsets         : int = 2048,
    l2_nways         : int = 12,
  ):
    if not isinstance( width, int ) or width < 4 or width > 12:
      raise ValueError(
        f"HpOooProc superscalar width must be an int in [4, 12], got {width!r}"
      )
    if rob_size not in ( 256, 512 ):
      raise ValueError(
        f"HpOooProc rob_size must be 256 or 512, got {rob_size!r}"
      )

    s.default_reset_pc = default_reset_pc
    s.width            = width
    s.rob_size         = rob_size
    sq_size            = 32

    req_cls, resp_cls  = mk_mem_msg( 8, 64, 64 )

    #---------------------------------------------------------------------
    # Top-Level Ports (Standard 20-Port Pluggable Contract)
    #---------------------------------------------------------------------

    s.imem             = MasterIfcRTL( req_cls, resp_cls )
    s.dmem             = MasterIfcRTL( req_cls, resp_cls )
    s.mngr2proc        = RecvIfcRTL( Bits64 )
    s.proc2mngr        = SendIfcRTL( Bits64 )
    s.core_id          = InPort ( Bits64 )
    s.reset_pc         = InPort ( Bits64 )
    s.mtime            = InPort ( Bits64 )
    s.meip             = InPort ( Bits1  )
    s.seip             = InPort ( Bits1  )
    s.mtip             = InPort ( Bits1  )
    s.msip             = InPort ( Bits1  )

    s.commit_inst      = OutPort( Bits1  )
    s.commit_pc        = OutPort( Bits64 )
    s.commit_inst_bits = OutPort( Bits32 )
    s.pc_out           = OutPort( Bits64 )
    s.priv_out         = OutPort( Bits2  )
    s.minstret_out     = OutPort( Bits64 )
    s.mcycle_out       = OutPort( Bits64 )
    s.stats_en         = OutPort( Bits1  )
    s.halted           = OutPort( Bits1  )

    #---------------------------------------------------------------------
    # Modular Pipeline Subunits
    #---------------------------------------------------------------------

    s.fe     = HpFetchFrontend(
      width=width, fq_depth=16, default_reset_pc=default_reset_pc,
      l1i_nsets=l1i_nsets, l1i_nways=l1i_nways,
    )
    s.rename = HpDecodeRename(
      width=width, rob_size=rob_size, sq_size=sq_size,
    )
    s.rob    = HpReorderBuffer(
      width=width, rob_size=rob_size, nalu=8, nfpu=2, nmem=2,
    )
    s.iq     = HpIssueCluster(
      width=width, rob_size=rob_size, sq_size=sq_size, nwake=14,
    )
    s.exec_u = HpExecCluster( rob_size=rob_size, nalu=8, nfpu=2 )
    s.lsu    = HpLsuUnit(
      width=width, rob_size=rob_size, sq_size=sq_size,
      l1d_nsets=l1d_nsets, l1d_nways=l1d_nways,
    )
    s.l2     = HpL2Cache(
      nsets=l2_nsets, nways=l2_nways,
    )
    s.commit = HpCommitUnit(
      width=width, rob_size=rob_size, default_reset_pc=default_reset_pc,
    )

    #---------------------------------------------------------------------
    # Top-Level External & Observability Connections
    #---------------------------------------------------------------------

    s.fe.reset_pc        //= s.reset_pc
    s.commit.reset_pc    //= s.reset_pc
    s.commit.core_id     //= s.core_id
    s.commit.mtime       //= s.mtime
    s.commit.meip        //= s.meip
    s.commit.seip        //= s.seip
    s.commit.mtip        //= s.mtip
    s.commit.msip        //= s.msip

    s.commit_inst        //= s.commit.commit_inst
    s.commit_pc          //= s.commit.commit_pc
    s.commit_inst_bits   //= s.commit.commit_inst_bits
    s.pc_out             //= s.commit.arch_pc_out
    s.priv_out           //= s.commit.priv_out
    s.minstret_out       //= s.commit.minstret_out
    s.mcycle_out         //= s.commit.mcycle_out
    s.stats_en           //= s.commit.stats_en
    s.halted             //= b1( 0 )

    #---------------------------------------------------------------------
    # HpFetchFrontend <-> Pipeline Connections
    #---------------------------------------------------------------------

    s.fe.priv                //= s.commit.priv_out
    s.fe.satp                //= s.commit.satp_out
    s.fe.mstatus             //= s.commit.mstatus_out
    s.fe.wfi_stall           //= s.commit.wfi_stall_out
    s.fe.commit_trap         //= s.rob.commit_trap
    s.fe.take_irq            //= s.commit.take_irq
    s.fe.br_mispred          //= s.exec_u.br_mispred
    s.fe.br_mispred_tgt      //= s.exec_u.br_mispred_tgt
    s.fe.exec_serial         //= s.commit.exec_serial
    s.fe.launch_amo          //= s.commit.launch_amo
    s.fe.launch_vec          //= s.commit.launch_vec
    s.fe.vec_busy            //= s.commit.vec_busy_out
    s.fe.flush_all           //= s.commit.flush_all
    s.fe.flush_icache        //= s.commit.flush_icache
    s.fe.flush_tlb           //= s.commit.flush_tlb
    s.fe.trap_en             //= s.commit.trap_en_out
    s.fe.trap_pc             //= s.commit.trap_pc_out
    s.fe.redirect_en         //= s.commit.redirect_en_out
    s.fe.redirect_pc         //= s.commit.redirect_pc_out
    s.fe.disp_cnt            //= s.rename.disp_cnt

    for k in range( width ):
      s.fe.bpu_upd_en[ k ]      //= s.commit.bpu_upd_en[ k ]
      s.fe.bpu_upd_pc[ k ]      //= s.commit.bpu_upd_pc[ k ]
      s.fe.bpu_upd_is_br[ k ]   //= s.commit.bpu_upd_is_br[ k ]
      s.fe.bpu_upd_is_jalr[ k ] //= s.commit.bpu_upd_is_jalr[ k ]
      s.fe.bpu_upd_taken[ k ]   //= s.commit.bpu_upd_taken[ k ]
      s.fe.bpu_upd_target[ k ]  //= s.commit.bpu_upd_target[ k ]
      s.fe.bpu_upd_br_type[ k ] //= s.commit.bpu_upd_br_type[ k ]
      s.fe.bpu_upd_ghr[ k ]     //= s.commit.bpu_upd_ghr[ k ]
      s.fe.bpu_upd_meta[ k ]    //= s.commit.bpu_upd_meta[ k ]
      s.fe.bpu_upd_mispred[ k ] //= s.commit.bpu_upd_mispred[ k ]

    s.fe.bpu_restore_is_br   //= s.exec_u.br_mispred_isbr
    s.fe.bpu_restore_taken   //= s.exec_u.br_mispred_tkn
    s.fe.bpu_restore_br_type //= s.exec_u.br_mispred_type
    s.fe.bpu_restore_ghr     //= s.exec_u.br_mispred_ghr
    s.fe.bpu_restore_ras_sp  //= s.exec_u.br_mispred_rsp
    s.fe.bpu_restore_link    //= s.exec_u.br_mispred_link

    s.fe.ic_snoop_en         //= s.lsu.ic_snoop_en
    s.fe.ic_snoop_paddr      //= s.lsu.ic_snoop_paddr
    s.fe.itlb_refill_en      //= s.lsu.itlb_refill_en
    s.fe.itlb_refill_vpn     //= s.lsu.itlb_refill_vpn
    s.fe.itlb_refill_asid    //= s.lsu.itlb_refill_asid
    s.fe.itlb_refill_ppn     //= s.lsu.itlb_refill_ppn
    s.fe.itlb_refill_flags   //= s.lsu.itlb_refill_flags
    s.fe.itlb_refill_level   //= s.lsu.itlb_refill_level
    s.fe.ptw_imem_fault      //= s.lsu.ptw_imem_fault
    s.fe.ptw_fault_cause     //= s.lsu.ptw_fault_cause
    s.fe.ptw_fault_tval      //= s.lsu.ptw_fault_tval

    #---------------------------------------------------------------------
    # HpDecodeRename <-> Fetch / ROB / SQ / IQ / ARF / 13 CDBs
    #---------------------------------------------------------------------

    s.rename.f2d_cnt         //= s.fe.f2d_cnt
    for k in range( width ):
      s.rename.f2d_pc[ k ]          //= s.fe.f2d_pc[ k ]
      s.rename.f2d_raw[ k ]         //= s.fe.f2d_raw[ k ]
      s.rename.f2d_pred_taken[ k ]  //= s.fe.f2d_pred_taken[ k ]
      s.rename.f2d_pred_target[ k ] //= s.fe.f2d_pred_target[ k ]
      s.rename.f2d_ghr[ k ]         //= s.fe.f2d_ghr[ k ]
      s.rename.f2d_ras_sp[ k ]      //= s.fe.f2d_ras_sp[ k ]
      s.rename.f2d_meta[ k ]        //= s.fe.f2d_meta[ k ]
      s.rename.f2d_exc[ k ]         //= s.fe.f2d_exc[ k ]

    s.rename.fs_on           //= s.commit.fs_on_out
    s.rename.frm             //= s.commit.frm_out
    s.rename.flush_all       //= s.commit.flush_all
    s.rename.br_mispred      //= s.exec_u.br_mispred
    s.rename.br_mispred_rob  //= s.exec_u.br_mispred_rob
    s.rename.br_mispred_cid  //= s.exec_u.br_mispred_cid
    s.rename.rob_head        //= s.rob.head
    s.rename.rob_tail        //= s.rob.tail
    s.rename.rob_next_head   //= s.rob.next_head
    s.rename.rob_next_cnt    //= s.rob.next_cnt
    s.rename.commit_cnt      //= s.rob.commit_cnt
    s.rename.head_pop_ld     //= s.lsu.head_pop_ld
    s.rename.head_pop_is_fp  //= s.lsu.head_retire_is_fp
    s.rename.head_pop_rd     //= s.lsu.head_retire_rd
    s.rename.sq_tail         //= s.lsu.sq_tail_out
    s.rename.sq_next_cnt     //= s.lsu.sq_next_cnt_out

    for b in range( 4 ):
      s.rename.int_iq_free[ b ] //= s.iq.int_free_cnt[ b ]
    s.rename.mem_iq_free     //= s.iq.mem_free_cnt
    s.rename.fp_iq_free      //= s.iq.fp_free_cnt

    for i in range( 3 * width ):
      s.rob.src_tag[ i ]     //= s.rename.rob_src_tag[ i ]
      s.rename.rob_src_done[ i ] //= s.rob.src_done[ i ]
      s.rename.rob_src_val[ i ]  //= s.rob.src_val[ i ]

    for k in range( width ):
      s.rename.rob_head_rd[ k ]   //= s.rob.head_rd[ k ]
      s.rename.rob_head_we_x[ k ] //= s.rob.head_we_x[ k ]
      s.rename.rob_head_we_f[ k ] //= s.rob.head_we_f[ k ]
      s.rename.rob_head_val[ k ]  //= s.rob.head_val[ k ]

    for i in range( 2 * width ):
      s.commit.xrf_raddr[ i ] //= s.rename.xrf_raddr[ i ]
      s.rename.xrf_rdata[ i ] //= s.commit.xrf_rdata[ i ]
    for i in range( 3 * width ):
      s.commit.frf_raddr[ i ] //= s.rename.frf_raddr[ i ]
      s.rename.frf_rdata[ i ] //= s.commit.frf_rdata[ i ]

    for p in range( 8 ):
      s.rename.alu_cdb_v[ p ]   //= s.exec_u.alu_cdb_v[ p ]
      s.rename.alu_cdb_rob[ p ] //= s.exec_u.alu_cdb_rob[ p ]
      s.rename.alu_cdb_val[ p ] //= s.exec_u.alu_cdb_val[ p ]
    for p in range( 2 ):
      s.rename.ld_fast_cdb_v[ p ]   //= s.lsu.ld_fast_cdb_v[ p ]
      s.rename.ld_fast_cdb_rob[ p ] //= s.lsu.ld_fast_cdb_rob[ p ]
      s.rename.ld_fast_cdb_val[ p ] //= s.lsu.ld_fast_cdb_val[ p ]
      s.rename.fpu_cdb_v[ p ]       //= s.exec_u.fpu_cdb_v[ p ]
      s.rename.fpu_cdb_rob[ p ]     //= s.exec_u.fpu_cdb_rob[ p ]
      s.rename.fpu_cdb_val[ p ]     //= s.exec_u.fpu_cdb_val[ p ]
    s.rename.lsu_resp_cdb_v   //= s.lsu.lsu_resp_cdb_v
    s.rename.lsu_resp_cdb_rob //= s.lsu.lsu_resp_cdb_rob
    s.rename.lsu_resp_cdb_val //= s.lsu.lsu_resp_cdb_val

    #---------------------------------------------------------------------
    # HpReorderBuffer Connections
    #---------------------------------------------------------------------

    s.rob.head_idle         //= s.lsu.head_idle_out
    s.rob.dmem_is_commit_st //= s.lsu.dmem_is_commit_st_out
    s.rob.sq_head_vaddr     //= s.lsu.sq_head_vaddr_out
    s.rob.arch_pc           //= s.commit.arch_pc_out
    s.rob.head_pop_one      //= s.lsu.head_pop_one
    s.rob.flush             //= s.commit.flush_all
    s.rob.squash_en         //= s.exec_u.br_mispred
    s.rob.squash_rob        //= s.exec_u.br_mispred_rob

    for p in range( 8 ):
      s.rob.alu_wb_v[ p ]       //= s.exec_u.alu_cdb_v[ p ]
      s.rob.alu_wb_rob[ p ]     //= s.exec_u.alu_cdb_rob[ p ]
      s.rob.alu_wb_val[ p ]     //= s.exec_u.alu_cdb_val[ p ]
      s.rob.alu_wb_br_tkn[ p ]  //= s.exec_u.alu_br_tkn[ p ]
      s.rob.alu_wb_next_pc[ p ] //= s.exec_u.alu_br_tgt[ p ]
      s.rob.alu_wb_mispred[ p ] //= s.exec_u.alu_br_mispred[ p ]

    for p in range( 2 ):
      s.rob.ld_fast_v[ p ]      //= s.lsu.ld_fast_cdb_v[ p ]
      s.rob.ld_fast_rob[ p ]    //= s.lsu.ld_fast_cdb_rob[ p ]
      s.rob.ld_fast_val[ p ]    //= s.lsu.ld_fast_cdb_val[ p ]
      s.rob.fpu_wb_v[ p ]       //= s.exec_u.fpu_cdb_v[ p ]
      s.rob.fpu_wb_rob[ p ]     //= s.exec_u.fpu_cdb_rob[ p ]
      s.rob.fpu_wb_val[ p ]     //= s.exec_u.fpu_cdb_val[ p ]
      s.rob.fpu_wb_fflags[ p ]  //= s.exec_u.fpu_cdb_fflags[ p ]
      s.rob.st_agu_v[ p ]       //= s.lsu.st_agu_fire[ p ]
      s.rob.st_agu_rob[ p ]     //= s.iq.sel_mem_rob[ p ]
      s.rob.mem_mis_v[ p ]      //= s.lsu.mem_iq_mis_fire[ p ]
      s.rob.mem_mis_rob[ p ]    //= s.iq.sel_mem_rob[ p ]
      s.rob.mem_mis_vaddr[ p ]  //= s.lsu.mem_iq_va_out[ p ]
      s.rob.mem_mis_wdata[ p ]  //= s.iq.sel_mem_s2_val[ p ]
      s.rob.mem_flt_v[ p ]      //= s.lsu.mem_iq_flt_fire[ p ]
      s.rob.mem_flt_rob[ p ]    //= s.iq.sel_mem_rob[ p ]
      s.rob.mem_flt_cause[ p ]  //= s.lsu.mem_iq_flt_cause[ p ]
      s.rob.mem_flt_tval[ p ]   //= s.lsu.mem_iq_va_out[ p ]

    s.rob.ld_resp_v         //= s.lsu.lsu_resp_cdb_v
    s.rob.ld_resp_rob       //= s.lsu.lsu_resp_cdb_rob
    s.rob.ld_resp_val       //= s.lsu.lsu_resp_cdb_val
    s.rob.ld_resp_exc       //= s.lsu.lsu_resp_exc
    s.rob.ld_resp_exc_cause //= s.lsu.lsu_resp_exc_c
    s.rob.ld_resp_exc_tval  //= s.lsu.lsu_resp_exc_tv

    s.rob.ptw_flt_v         //= s.lsu.ptw_iq_flt_v
    s.rob.ptw_flt_rob       //= s.lsu.ptw_iq_flt_rob
    s.rob.ptw_flt_cause     //= s.lsu.ptw_fault_cause
    s.rob.ptw_flt_tval      //= s.lsu.ptw_fault_tval

    s.rob.disp_cnt          //= s.rename.disp_cnt
    for k in range( width ):
      s.rob.disp_pc[ k ]        //= s.rename.disp_pc[ k ]
      s.rob.disp_next_pc[ k ]   //= s.rename.disp_next_pc[ k ]
      s.rob.disp_raw[ k ]       //= s.rename.disp_raw[ k ]
      s.rob.disp_is_rvc[ k ]    //= s.rename.disp_is_rvc[ k ]
      s.rob.disp_rd[ k ]        //= s.rename.disp_rd[ k ]
      s.rob.disp_we_x[ k ]      //= s.rename.disp_we_x[ k ]
      s.rob.disp_we_f[ k ]      //= s.rename.disp_we_f[ k ]
      s.rob.disp_is_store[ k ]  //= s.rename.disp_is_store[ k ]
      s.rob.disp_is_ctrl[ k ]   //= s.rename.disp_is_ctrl[ k ]
      s.rob.disp_is_br[ k ]     //= s.rename.disp_is_br[ k ]
      s.rob.disp_is_jalr[ k ]   //= s.rename.disp_is_jalr[ k ]
      s.rob.disp_br_type[ k ]   //= s.rename.disp_br_type[ k ]
      s.rob.disp_ghr[ k ]       //= s.rename.disp_ghr[ k ]
      s.rob.disp_bpu_meta[ k ]  //= s.rename.disp_bpu_meta[ k ]
      s.rob.disp_mem_is_fp[ k ] //= s.rename.disp_is_fp_mem[ k ]
      s.rob.disp_mem_size[ k ]  //= s.rename.disp_mem_size[ k ]
      s.rob.disp_mem_uns[ k ]   //= s.rename.disp_mem_uns[ k ]

    #---------------------------------------------------------------------
    # HpIssueCluster Connections (112-Entry Distributed Scheduler)
    #---------------------------------------------------------------------

    s.iq.rob_head          //= s.rob.head
    s.iq.has_unr_st        //= s.lsu.sq_has_unr_st
    s.iq.oldest_unr_st_age //= s.lsu.sq_oldest_unr_st_age
    s.iq.fpu_busy[ 0 ]     //= s.exec_u.fpu_busy_out[ 0 ]
    s.iq.fpu_busy[ 1 ]     //= s.exec_u.fpu_busy_out[ 1 ]
    s.iq.flush             //= s.commit.flush_all
    s.iq.squash_en         //= s.exec_u.br_mispred
    s.iq.squash_rob        //= s.exec_u.br_mispred_rob
    s.iq.mem_dealloc_en[ 0 ] //= s.lsu.mem_dealloc_en[ 0 ]
    s.iq.mem_dealloc_en[ 1 ] //= s.lsu.mem_dealloc_en[ 1 ]
    s.iq.ptw_flt_dealloc   //= s.lsu.ptw_iq_flt_v
    s.iq.ptw_flt_iq_idx    //= s.lsu.ptw_iq_flt_iq

    # 14 Wakeup CDBs: 8 ALU + 2 Fast Load + 1 Slow Load + 2 FPU + 1 Head Split
    for p in range( 8 ):
      s.iq.wake_v[ p ]   //= s.exec_u.alu_cdb_v[ p ]
      s.iq.wake_rob[ p ] //= s.exec_u.alu_cdb_rob[ p ]
      s.iq.wake_val[ p ] //= s.exec_u.alu_cdb_val[ p ]
    for p in range( 2 ):
      s.iq.wake_v[ 8 + p ]   //= s.lsu.ld_fast_cdb_v[ p ]
      s.iq.wake_rob[ 8 + p ] //= s.lsu.ld_fast_cdb_rob[ p ]
      s.iq.wake_val[ 8 + p ] //= s.lsu.ld_fast_cdb_val[ p ]
    s.iq.wake_v[ 10 ]   //= s.lsu.lsu_resp_cdb_v
    s.iq.wake_rob[ 10 ] //= s.lsu.lsu_resp_cdb_rob
    s.iq.wake_val[ 10 ] //= s.lsu.lsu_resp_cdb_val
    for p in range( 2 ):
      s.iq.wake_v[ 11 + p ]   //= s.exec_u.fpu_cdb_v[ p ]
      s.iq.wake_rob[ 11 + p ] //= s.exec_u.fpu_cdb_rob[ p ]
      s.iq.wake_val[ 11 + p ] //= s.exec_u.fpu_cdb_val[ p ]
    s.iq.wake_v[ 13 ]   //= s.lsu.head_pop_ld
    s.iq.wake_rob[ 13 ] //= s.rob.head
    s.iq.wake_val[ 13 ] //= s.lsu.head_retire_val

    for k in range( width ):
      s.iq.disp_en[ k ]        //= s.rename.disp_en[ k ]
      s.iq.disp_fu[ k ]        //= s.rename.disp_fu[ k ]
      s.iq.disp_int_bank[ k ]  //= s.rename.disp_int_bank[ k ]
      s.iq.disp_rob[ k ]       //= s.rename.disp_rob[ k ]
      s.iq.disp_pc[ k ]        //= s.rename.disp_pc[ k ]
      s.iq.disp_inst_len[ k ]  //= s.rename.disp_inst_len[ k ]
      s.iq.disp_imm[ k ]       //= s.rename.disp_imm[ k ]
      s.iq.disp_alu_op[ k ]    //= s.rename.disp_alu_op[ k ]
      s.iq.disp_alu_a_pc[ k ]  //= s.rename.disp_alu_a_pc[ k ]
      s.iq.disp_alu_b_imm[ k ] //= s.rename.disp_alu_b_imm[ k ]
      s.iq.disp_is_br[ k ]     //= s.rename.disp_is_br[ k ]
      s.iq.disp_br_f3[ k ]     //= s.rename.disp_br_f3[ k ]
      s.iq.disp_is_jal[ k ]    //= s.rename.disp_is_jal[ k ]
      s.iq.disp_is_jalr[ k ]   //= s.rename.disp_is_jalr[ k ]
      s.iq.disp_br_type[ k ]   //= s.rename.disp_br_type[ k ]
      s.iq.disp_pred_tkn[ k ]  //= s.rename.disp_pred_tkn[ k ]
      s.iq.disp_pred_tgt[ k ]  //= s.rename.disp_pred_tgt[ k ]
      s.iq.disp_ghr[ k ]       //= s.rename.disp_ghr[ k ]
      s.iq.disp_ras_sp[ k ]    //= s.rename.disp_ras_sp[ k ]
      s.iq.disp_chk_cid[ k ]   //= s.rename.disp_chk_cid[ k ]
      s.iq.disp_is_store[ k ]  //= s.rename.disp_is_store[ k ]
      s.iq.disp_is_fp_mem[ k ] //= s.rename.disp_is_fp_mem[ k ]
      s.iq.disp_mem_size[ k ]  //= s.rename.disp_mem_size[ k ]
      s.iq.disp_mem_uns[ k ]   //= s.rename.disp_mem_uns[ k ]
      s.iq.disp_sq_idx[ k ]    //= s.rename.disp_sq_idx[ k ]
      s.iq.disp_fpu_op[ k ]    //= s.rename.disp_fpu_op[ k ]
      s.iq.disp_fpu_dbl[ k ]   //= s.rename.disp_fpu_dbl[ k ]
      s.iq.disp_fpu_rm[ k ]    //= s.rename.disp_fpu_rm[ k ]
      s.iq.disp_s1_rdy[ k ]    //= s.rename.disp_s1_rdy[ k ]
      s.iq.disp_s1_tag[ k ]    //= s.rename.disp_s1_tag[ k ]
      s.iq.disp_s1_val[ k ]    //= s.rename.disp_s1_val[ k ]
      s.iq.disp_s2_rdy[ k ]    //= s.rename.disp_s2_rdy[ k ]
      s.iq.disp_s2_tag[ k ]    //= s.rename.disp_s2_tag[ k ]
      s.iq.disp_s2_val[ k ]    //= s.rename.disp_s2_val[ k ]
      s.iq.disp_s3_rdy[ k ]    //= s.rename.disp_s3_rdy[ k ]
      s.iq.disp_s3_tag[ k ]    //= s.rename.disp_s3_tag[ k ]
      s.iq.disp_s3_val[ k ]    //= s.rename.disp_s3_val[ k ]

    #---------------------------------------------------------------------
    # HpExecCluster Connections (8 ALU/BR + 2 FPU)
    #---------------------------------------------------------------------

    s.exec_u.rob_head  //= s.rob.head
    s.exec_u.flush_all //= s.commit.flush_all
    for p in range( 8 ):
      s.exec_u.sel_alu_v[ p ]        //= s.iq.sel_alu_v[ p ]
      s.exec_u.sel_alu_rob[ p ]      //= s.iq.sel_alu_rob[ p ]
      s.exec_u.sel_alu_pc[ p ]       //= s.iq.sel_alu_pc[ p ]
      s.exec_u.sel_alu_inst_len[ p ] //= s.iq.sel_alu_inst_len[ p ]
      s.exec_u.sel_alu_imm[ p ]      //= s.iq.sel_alu_imm[ p ]
      s.exec_u.sel_alu_op[ p ]       //= s.iq.sel_alu_op[ p ]
      s.exec_u.sel_alu_a_pc[ p ]     //= s.iq.sel_alu_a_pc[ p ]
      s.exec_u.sel_alu_b_imm[ p ]    //= s.iq.sel_alu_b_imm[ p ]
      s.exec_u.sel_alu_is_br[ p ]    //= s.iq.sel_alu_is_br[ p ]
      s.exec_u.sel_alu_br_f3[ p ]    //= s.iq.sel_alu_br_f3[ p ]
      s.exec_u.sel_alu_is_jal[ p ]   //= s.iq.sel_alu_is_jal[ p ]
      s.exec_u.sel_alu_is_jalr[ p ]  //= s.iq.sel_alu_is_jalr[ p ]
      s.exec_u.sel_alu_br_type[ p ]  //= s.iq.sel_alu_br_type[ p ]
      s.exec_u.sel_alu_pred_tkn[ p ] //= s.iq.sel_alu_pred_tkn[ p ]
      s.exec_u.sel_alu_pred_tgt[ p ] //= s.iq.sel_alu_pred_tgt[ p ]
      s.exec_u.sel_alu_ghr[ p ]      //= s.iq.sel_alu_ghr[ p ]
      s.exec_u.sel_alu_ras_sp[ p ]   //= s.iq.sel_alu_ras_sp[ p ]
      s.exec_u.sel_alu_chk_cid[ p ]  //= s.iq.sel_alu_chk_cid[ p ]
      s.exec_u.sel_alu_s1_val[ p ]   //= s.iq.sel_alu_s1_val[ p ]
      s.exec_u.sel_alu_s2_val[ p ]   //= s.iq.sel_alu_s2_val[ p ]

    for p in range( 2 ):
      s.exec_u.sel_fpu_v[ p ]      //= s.iq.sel_fpu_v[ p ]
      s.exec_u.sel_fpu_rob[ p ]    //= s.iq.sel_fpu_rob[ p ]
      s.exec_u.sel_fpu_op[ p ]     //= s.iq.sel_fpu_op[ p ]
      s.exec_u.sel_fpu_dbl[ p ]    //= s.iq.sel_fpu_dbl[ p ]
      s.exec_u.sel_fpu_rm[ p ]     //= s.iq.sel_fpu_rm[ p ]
      s.exec_u.sel_fpu_s1_val[ p ] //= s.iq.sel_fpu_s1_val[ p ]
      s.exec_u.sel_fpu_s2_val[ p ] //= s.iq.sel_fpu_s2_val[ p ]
      s.exec_u.sel_fpu_s3_val[ p ] //= s.iq.sel_fpu_s3_val[ p ]

    #---------------------------------------------------------------------
    # HpLsuUnit Connections (Dual-Port LSU + 128 KiB L1D + 32 SQ + VecBridge)
    #---------------------------------------------------------------------

    s.lsu.priv             //= s.commit.priv_out
    s.lsu.dmem_eff_priv    //= s.commit.dmem_eff_priv
    s.lsu.satp             //= s.commit.satp_out
    s.lsu.mstatus          //= s.commit.mstatus_out
    s.lsu.rob_head         //= s.rob.head
    s.lsu.commit_trap      //= s.rob.commit_trap
    s.lsu.take_irq         //= s.commit.take_irq
    s.lsu.exec_serial      //= s.commit.exec_serial
    s.lsu.launch_amo       //= s.commit.launch_amo
    s.lsu.launch_amo_ok    //= s.commit.launch_amo_ok
    s.lsu.vec_busy         //= s.commit.vec_busy_out
    s.lsu.wfi_stall        //= s.commit.wfi_stall_out
    s.lsu.flush_pre        //= s.commit.flush_pre
    s.lsu.flush_all        //= s.commit.flush_all
    s.lsu.flush_tlb        //= s.commit.flush_tlb
    s.lsu.lr_clear_ctrl    //= s.commit.lr_clear_ctrl
    s.lsu.br_mispred       //= s.exec_u.br_mispred
    s.lsu.br_mispred_rob   //= s.exec_u.br_mispred_rob

    for p in range( 2 ):
      s.lsu.sel_mem_v[ p ]        //= s.iq.sel_mem_v[ p ]
      s.lsu.sel_mem_iq[ p ]       //= s.iq.sel_mem_iq[ p ]
      s.lsu.sel_mem_rob[ p ]      //= s.iq.sel_mem_rob[ p ]
      s.lsu.sel_mem_imm[ p ]      //= s.iq.sel_mem_imm[ p ]
      s.lsu.sel_mem_is_store[ p ] //= s.iq.sel_mem_is_store[ p ]
      s.lsu.sel_mem_is_fp[ p ]    //= s.iq.sel_mem_is_fp[ p ]
      s.lsu.sel_mem_size[ p ]     //= s.iq.sel_mem_size[ p ]
      s.lsu.sel_mem_uns[ p ]      //= s.iq.sel_mem_uns[ p ]
      s.lsu.sel_mem_sq_idx[ p ]   //= s.iq.sel_mem_sq_idx[ p ]
      s.lsu.sel_mem_s1_val[ p ]   //= s.iq.sel_mem_s1_val[ p ]
      s.lsu.sel_mem_s2_val[ p ]   //= s.iq.sel_mem_s2_val[ p ]

    s.lsu.st_head_issue    //= s.rob.st_head_issue
    s.lsu.st_head_done     //= s.rob.st_head_done
    s.lsu.head_split_start //= s.rob.head_split_start
    s.lsu.rob_head_vaddr   //= s.rob.head0_mem_vaddr
    s.lsu.rob_head_wdata   //= s.rob.head0_mem_wdata
    s.lsu.rob_head_size    //= s.rob.head0_mem_size
    s.lsu.rob_head_is_st   //= s.rob.head0_is_store
    s.lsu.rob_head_is_fp   //= s.rob.head0_mem_is_fp
    s.lsu.rob_head_is_uns  //= s.rob.head0_mem_uns
    s.lsu.rob_head_rd      //= s.rob.head_rd[ 0 ]
    s.lsu.rob_head_pc      //= s.rob.head_pc[ 0 ]
    s.lsu.rob_head_next_pc //= s.rob.head_next_pc[ 0 ]
    s.lsu.rob_head_raw     //= s.rob.head_raw[ 0 ]
    s.lsu.rob_head_is_rvc  //= s.rob.head_is_rvc[ 0 ]

    s.lsu.amo_vaddr        //= s.commit.xrf_rdata[ 0 ]
    s.lsu.amo_wdata        //= s.commit.xrf_rdata[ 1 ]
    s.lsu.amo_size         //= s.rename.lane0_mem_size
    s.lsu.amo_is_lr        //= s.rename.lane0_is_lr
    s.lsu.amo_is_sc        //= s.rename.lane0_is_sc
    s.lsu.amo_is_amo       //= s.rename.lane0_is_amo
    s.lsu.amo_op           //= s.rename.lane0_amo_op
    s.lsu.amo_is_w32       //= s.rename.lane0_is_w32
    s.lsu.amo_rd           //= s.rename.lane0_rd
    s.lsu.amo_pc           //= s.fe.f2d_pc[ 0 ]
    s.lsu.amo_raw          //= s.fe.f2d_raw[ 0 ]
    s.lsu.amo_is_rvc       //= s.rename.lane0_is_rvc

    # Vector unit <-> LSU memory bridge
    s.lsu.vec_mem_req_val  //= s.commit.vec_mem_req_val
    s.commit.vec_mem_req_rdy //= s.lsu.vec_mem_req_rdy
    s.lsu.vec_mem_req_st   //= s.commit.vec_mem_req_st
    s.lsu.vec_mem_req_va   //= s.commit.vec_mem_req_va
    s.lsu.vec_mem_req_size //= s.commit.vec_mem_req_size
    s.lsu.vec_mem_req_data //= s.commit.vec_mem_req_data
    s.commit.vec_mem_resp_val  //= s.lsu.vec_mem_resp_val
    s.commit.vec_mem_resp_data //= s.lsu.vec_mem_resp_data
    s.commit.vec_mem_resp_exc  //= s.lsu.vec_mem_resp_exc
    s.commit.vec_mem_resp_ec   //= s.lsu.vec_mem_resp_ec
    s.commit.vec_mem_resp_etv  //= s.lsu.vec_mem_resp_etv

    for k in range( width ):
      s.lsu.disp_en[ k ]       //= s.rename.disp_en[ k ]
      s.lsu.disp_is_store[ k ] //= s.rename.disp_is_store[ k ]
      s.lsu.disp_rob[ k ]      //= s.rename.disp_rob[ k ]
      s.lsu.disp_size[ k ]     //= s.rename.disp_mem_size[ k ]

    s.lsu.f2d_cnt          //= s.fe.f2d_cnt
    s.lsu.if_exc_hold      //= s.fe.if_exc_hold_out
    s.lsu.if_wait_imem     //= s.fe.if_wait_imem_out
    s.lsu.if_fault         //= s.fe.if_fault
    s.lsu.if_need_walk     //= s.fe.if_need_walk
    s.lsu.if_va            //= s.fe.if_va_out

    #---------------------------------------------------------------------
    # HpCommitUnit Connections
    #---------------------------------------------------------------------

    s.commit.rob_head         //= s.rob.head
    s.commit.rob_cnt          //= s.rob.cnt
    s.commit.head_state       //= s.lsu.head_state_out
    s.commit.head_idle        //= s.lsu.head_idle_out
    s.commit.dmem_owner       //= s.lsu.dmem_owner_out
    s.commit.ptw_busy         //= s.lsu.ptw_busy_out
    s.commit.fpu_busy         //= s.exec_u.fpu_any_busy_out
    s.commit.f2d_cnt          //= s.fe.f2d_cnt
    s.commit.f2d_pc0          //= s.fe.f2d_pc[ 0 ]
    s.commit.f2d_raw0         //= s.fe.f2d_raw[ 0 ]
    s.commit.f2d_exc0         //= s.fe.f2d_exc[ 0 ]
    s.commit.f2d_exc_cause0   //= s.fe.f2d_exc_cause[ 0 ]
    s.commit.f2d_exc_tval0    //= s.fe.f2d_exc_tval[ 0 ]

    s.commit.lane0_inst        //= s.rename.lane0_inst
    s.commit.lane0_inst_len    //= s.rename.lane0_inst_len
    s.commit.lane0_is_rvc      //= s.rename.lane0_is_rvc
    s.commit.lane0_illegal     //= s.rename.lane0_illegal
    s.commit.lane0_rvc_illegal //= s.rename.lane0_rvc_illegal
    s.commit.lane0_is_serial   //= s.rename.dec_is_serial[ 0 ]
    s.commit.lane0_is_lr       //= s.rename.lane0_is_lr
    s.commit.lane0_is_sc       //= s.rename.lane0_is_sc
    s.commit.lane0_is_amo      //= s.rename.lane0_is_amo
    s.commit.lane0_is_w32      //= s.rename.lane0_is_w32
    s.commit.lane0_is_vec      //= s.rename.lane0_is_vec
    s.commit.lane0_vec_is_cfg  //= s.rename.lane0_vec_is_cfg

    s.commit.commit_cnt        //= s.rob.commit_cnt
    s.commit.commit_trap       //= s.rob.commit_trap
    s.commit.commit_trap_cause //= s.rob.commit_trap_cause
    s.commit.commit_trap_tval  //= s.rob.commit_trap_tval
    s.commit.commit_trap_epc   //= s.rob.commit_trap_epc
    s.commit.st_head_done      //= s.rob.st_head_done
    s.commit.head_split_start  //= s.rob.head_split_start

    for k in range( width ):
      s.commit.rob_head_pc[ k ]       //= s.rob.head_pc[ k ]
      s.commit.rob_head_next_pc[ k ]  //= s.rob.head_next_pc[ k ]
      s.commit.rob_head_raw[ k ]      //= s.rob.head_raw[ k ]
      s.commit.rob_head_is_rvc[ k ]   //= s.rob.head_is_rvc[ k ]
      s.commit.rob_head_rd[ k ]       //= s.rob.head_rd[ k ]
      s.commit.rob_head_we_x[ k ]     //= s.rob.head_we_x[ k ]
      s.commit.rob_head_we_f[ k ]     //= s.rob.head_we_f[ k ]
      s.commit.rob_head_val[ k ]      //= s.rob.head_val[ k ]
      s.commit.rob_head_fflags[ k ]   //= s.rob.head_fflags[ k ]
      s.commit.rob_head_is_ctrl[ k ]  //= s.rob.head_is_ctrl[ k ]
      s.commit.rob_head_is_br[ k ]    //= s.rob.head_is_br[ k ]
      s.commit.rob_head_is_jalr[ k ]  //= s.rob.head_is_jalr[ k ]
      s.commit.rob_head_br_type[ k ]  //= s.rob.head_br_type[ k ]
      s.commit.rob_head_br_taken[ k ] //= s.rob.head_br_taken[ k ]
      s.commit.rob_head_mispred[ k ]  //= s.rob.head_mispred[ k ]
      s.commit.rob_head_ghr[ k ]      //= s.rob.head_ghr[ k ]
      s.commit.rob_head_bpu_meta[ k ] //= s.rob.head_bpu_meta[ k ]

    s.commit.head_trap_en        //= s.lsu.head_trap_en
    s.commit.head_trap_epc       //= s.lsu.head_trap_epc
    s.commit.head_trap_cause     //= s.lsu.head_trap_cause
    s.commit.head_trap_tval      //= s.lsu.head_trap_tval
    s.commit.head_retire_en      //= s.lsu.head_retire_en
    s.commit.head_retire_is_st   //= s.lsu.head_retire_is_st
    s.commit.head_retire_is_fp   //= s.lsu.head_retire_is_fp
    s.commit.head_retire_rd      //= s.lsu.head_retire_rd
    s.commit.head_retire_val     //= s.lsu.head_retire_val
    s.commit.head_retire_pc      //= s.lsu.head_retire_pc
    s.commit.head_retire_next_pc //= s.lsu.head_retire_next_pc
    s.commit.head_retire_raw     //= s.lsu.head_retire_raw
    s.commit.head_retire_is_rvc  //= s.lsu.head_retire_is_rvc
    s.commit.ptw_head_fault      //= s.lsu.ptw_head_fault
    s.commit.ptw_head_epc        //= s.lsu.ptw_head_epc
    s.commit.ptw_fault_cause     //= s.lsu.ptw_fault_cause
    s.commit.ptw_fault_tval      //= s.lsu.ptw_fault_tval

    #---------------------------------------------------------------------
    # 1.5 MiB Private Unified L2 Cache Connections (FE / LSU <-> L2 <-> SoC)
    #---------------------------------------------------------------------

    s.l2_flush_w = Wire( Bits1 )

    @update
    def up_l2_flush():
      s.l2_flush_w @= s.commit.flush_tlb | s.commit.flush_icache

    s.l2.flush_all          //= s.l2_flush_w
    s.l2.fe_imem_req_val    //= s.fe.imem_req_val
    s.fe.imem_req_rdy       //= s.l2.fe_imem_req_rdy
    s.l2.fe_imem_req_addr   //= s.fe.imem_req_addr
    s.l2.fe_imem_req_opaque //= s.fe.imem_req_opaque
    s.fe.imem_resp_val      //= s.l2.fe_imem_resp_val
    s.fe.imem_resp_opaque   //= s.l2.fe_imem_resp_opaque
    s.fe.imem_resp_data     //= s.l2.fe_imem_resp_data
    s.fe.imem_resp_err      //= s.l2.fe_imem_resp_err

    s.l2.lsu_dmem_req_val   //= s.lsu.dmem_req_val
    s.lsu.dmem_req_rdy      //= s.l2.lsu_dmem_req_rdy
    s.l2.lsu_dmem_req_type  //= s.lsu.dmem_req_type
    s.l2.lsu_dmem_req_addr  //= s.lsu.dmem_req_addr
    s.l2.lsu_dmem_req_len   //= s.lsu.dmem_req_len
    s.l2.lsu_dmem_req_data  //= s.lsu.dmem_req_data
    s.l2.lsu_dmem_cacheable //= s.lsu.dmem_req_cacheable
    s.lsu.dmem_resp_val     //= s.l2.lsu_dmem_resp_val
    s.lsu.dmem_resp_data    //= s.l2.lsu_dmem_resp_data
    s.lsu.dmem_resp_err     //= s.l2.lsu_dmem_resp_err
    s.rob.dmem_resp_val     //= s.l2.lsu_dmem_resp_val
    s.rob.dmem_resp_err     //= s.l2.lsu_dmem_resp_err
    s.commit.dmem_resp_val  //= s.l2.lsu_dmem_resp_val

    #---------------------------------------------------------------------
    # Glue Blocks (Split by Direction to Keep All Top-Level Ports Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_glue():
      s.lsu.amo_next_pc @= s.fe.f2d_pc[ 0 ] + s.rename.lane0_inst_len
      s.rename.stop_disp @= (
        ( ~s.lsu.head_idle_out ) |
        s.commit.launch_amo |
        s.commit.launch_vec |
        s.commit.vec_busy_out
      )

    @update
    def up_imem_req_out():
      s.imem.req.val        @= s.l2.ext_imem_req_val
      s.imem.req.msg.type_  @= b4( MemMsgType.READ )
      s.imem.req.msg.opaque @= s.l2.ext_imem_req_opaque
      s.imem.req.msg.addr   @= s.l2.ext_imem_req_addr
      s.imem.req.msg.len    @= b3( 0 )
      s.imem.req.msg.data   @= b64( 0 )
      s.imem.resp.rdy       @= b1( 1 )

    @update
    def up_imem_resp_in():
      s.l2.ext_imem_req_rdy     @= s.imem.req.rdy
      s.l2.ext_imem_resp_val    @= s.imem.resp.val
      s.l2.ext_imem_resp_opaque @= s.imem.resp.msg.opaque
      s.l2.ext_imem_resp_data   @= s.imem.resp.msg.data
      s.l2.ext_imem_resp_err    @= (
        b1( 1 ) if s.imem.resp.msg.test != b2( 0 ) else b1( 0 )
      )

    @update
    def up_dmem_req_out():
      s.dmem.req.val        @= s.l2.ext_dmem_req_val
      s.dmem.req.msg.type_  @= s.l2.ext_dmem_req_type
      s.dmem.req.msg.opaque @= b8( 1 )
      s.dmem.req.msg.addr   @= s.l2.ext_dmem_req_addr
      s.dmem.req.msg.len    @= s.l2.ext_dmem_req_len
      s.dmem.req.msg.data   @= s.l2.ext_dmem_req_data
      s.dmem.resp.rdy       @= b1( 1 )

    @update
    def up_dmem_resp_in():
      d_err = b1( 1 ) if s.dmem.resp.msg.test != b2( 0 ) else b1( 0 )
      s.l2.ext_dmem_req_rdy  @= s.dmem.req.rdy
      s.l2.ext_dmem_resp_val @= s.dmem.resp.val
      s.l2.ext_dmem_resp_data @= s.dmem.resp.msg.data
      s.l2.ext_dmem_resp_err @= d_err

    @update
    def up_mngr_out():
      s.mngr2proc.rdy @= s.commit.mngr2proc_rdy
      s.proc2mngr.val @= s.commit.proc2mngr_val
      s.proc2mngr.msg @= s.commit.proc2mngr_msg

    @update
    def up_mngr_in():
      s.commit.mngr2proc_val @= s.mngr2proc.val
      s.commit.mngr2proc_msg @= s.mngr2proc.msg
      s.commit.proc2mngr_rdy @= s.proc2mngr.rdy

  #-----------------------------------------------------------------------
  # Compact ECE 4750 Supercore Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    misp  = bool( int( s.exec_u.br_mispred ) )
    trap  = bool( int( s.rob.commit_trap ) or int( s.commit.take_irq ) )
    f2d_n = int( s.fe.f2d_cnt )
    dcnt  = int( s.rename.disp_cnt )
    ccnt  = int( s.rob.commit_cnt )
    v_act = bool( int( s.commit.vec_busy_out ) )

    if misp or trap:
      f_s = "~".ljust( 8 )
    elif int( s.fe.if_wait_imem_out ):
      f_s = "#".ljust( 8 )
    else:
      f_s = f"{int( s.fe.fetch_pc_out ):08x}"

    alu_n = sum( int( s.iq.sel_alu_v[ i ] ) for i in range( 8 ) )
    mem_n = sum( int( s.iq.sel_mem_v[ i ] ) for i in range( 2 ) )
    fpu_n = sum( int( s.iq.sel_fpu_v[ i ] ) for i in range( 2 ) )
    v_s   = "VEC" if v_act else "   "

    rob_s = s.rob.line_trace()
    if trap:
      c_s = "~  "
    elif ccnt > 0:
      c_s = f"C{ccnt:02d}"
    else:
      c_s = "   "

    return (
      f"[{f_s}|FQ{f2d_n:02d}|D{dcnt:02d}|"
      f"A{alu_n}M{mem_n}F{fpu_n}|{v_s}|{rob_s}|{c_s}]"
    )
