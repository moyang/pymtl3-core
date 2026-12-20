"""
==========================================================================
InOrderProcDpath.py
==========================================================================
Datapath for the 5-stage pipelined single-issue RV64GC processor
(`InOrderProc`).

Structurally composes shared units and structures:
  - `RvcDecomp`, `InstDecode`, `IntRegFile`, `FpRegFile`
  - `IntAluMulDiv`, `Fpu`, `AmoAlu`, `LoadAlign` (x2), `AddrAlignCheck`
  - `CsrFile`, `Sv39Tlb` (ITLB + DTLB), `Sv39PermCheck` (x2), `Sv39Ptw`
  - `BranchPred` (64-entry BTB/GShare BHT + 8-entry RAS)
  - `L1ICache` (512 B direct-mapped with coherent store-snoop)

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg

from ...isa.defs import (
  CAUSE_INST_ACCESS_FAULT,
  CAUSE_INST_PAGE_FAULT,
  CAUSE_LOAD_ACCESS_FAULT,
  CAUSE_LOAD_MISALIGNED,
  CAUSE_LOAD_PAGE_FAULT,
  CAUSE_STORE_ACCESS_FAULT,
  CAUSE_STORE_MISALIGNED,
  CAUSE_STORE_PAGE_FAULT,
  MMU_ACCESS_FETCH,
  MMU_ACCESS_LOAD,
  MMU_ACCESS_STORE,
)
from ...structures import BranchPred, L1ICache
from ...units import (
  AddrAlignCheck,
  AmoAlu,
  CsrFile,
  FpRegFile,
  Fpu,
  InstDecode,
  IntAluMulDiv,
  IntRegFile,
  LoadAlign,
  RvcDecomp,
  Sv39PermCheck,
  Sv39Ptw,
  Sv39Tlb,
)
from ...units.Sv39Ptw import PTW_WAIT
from .InOrderProcCtrl import (
  DMEM_SEL_AMO_WR,
  DMEM_SEL_PTW,
  EPC_ID_PC,
  EPC_WB_NEXT_PC,
  EPC_WB_PC,
  REDIR_ID_NEXT,
  REDIR_MRET,
  REDIR_SRET,
  REDIR_TRAP,
  TVAL_ID_BAD,
  TVAL_ID_EXC,
  TVAL_ID_PC,
  TVAL_WB,
)

#-------------------------------------------------------------------------
# InOrderProcDpath
#-------------------------------------------------------------------------

class InOrderProcDpath( Component ):

  def construct( s, default_reset_pc=0x00001000 ):
    s.default_reset_pc = default_reset_pc
    req_cls, resp_cls  = mk_mem_msg( 8, 64, 64 )

    #---------------------------------------------------------------------
    # Interface — External Memory / System / Observability
    #---------------------------------------------------------------------

    s.imem_req_msg     = OutPort( req_cls  )
    s.imem_resp_msg    = InPort ( resp_cls )
    s.dmem_req_msg     = OutPort( req_cls  )
    s.dmem_resp_msg    = InPort ( resp_cls )
    s.dmem_req_rdy     = InPort ( Bits1    )
    s.dmem_resp_val    = InPort ( Bits1    )
    s.mngr2proc_msg    = InPort ( Bits64   )
    s.proc2mngr_msg    = OutPort( Bits64   )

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
    # Interface — Control Inputs from InOrderProcCtrl
    #---------------------------------------------------------------------

    s.if_id_valid      = InPort( Bits1 )
    s.id_ex_valid      = InPort( Bits1 )
    s.ex_mem_valid     = InPort( Bits1 )
    s.mem_wb_valid     = InPort( Bits1 )
    s.lsu_state        = InPort( Bits3 )
    s.ptw_for_dmem     = InPort( Bits1 )
    s.if_wait_imem     = InPort( Bits1 )
    s.if_hi_pending    = InPort( Bits1 )
    s.ex_fpu_use_reg   = InPort( Bits1 )

    s.wb_we_x          = InPort( Bits1 )
    s.wb_we_f          = InPort( Bits1 )

    s.dmem_req_sel     = InPort( Bits2 )
    s.fpu_req_val      = InPort( Bits1 )
    s.tlb_flush_all    = InPort( Bits1 )
    s.itlb_refill_en   = InPort( Bits1 )
    s.dtlb_refill_en   = InPort( Bits1 )
    s.ptw_start_dmem   = InPort( Bits1 )
    s.ptw_start_imem   = InPort( Bits1 )
    s.ptw_kill         = InPort( Bits1 )

    s.flush_all        = InPort( Bits1 )
    s.flush_icache     = InPort( Bits1 )
    s.redir_sel        = InPort( Bits3 )
    s.ex_fire_mispred  = InPort( Bits1 )

    s.csr_wen          = InPort( Bits1 )
    s.csr_mret_en      = InPort( Bits1 )
    s.csr_sret_en      = InPort( Bits1 )
    s.csr_fs_dirty     = InPort( Bits1 )
    s.csr_trap_en      = InPort( Bits1 )
    s.csr_trap_is_irq  = InPort( Bits1 )
    s.csr_trap_cause   = InPort( Bits6 )
    s.trap_epc_sel     = InPort( Bits2 )
    s.trap_tval_sel    = InPort( Bits3 )

    s.id_csr_xrf_wen   = InPort( Bits1 )
    s.wb_xrf_wen       = InPort( Bits1 )
    s.wb_frf_wen       = InPort( Bits1 )
    s.commit_wb_en     = InPort( Bits1 )
    s.commit_id_en     = InPort( Bits1 )
    s.arch_pc_wb_en    = InPort( Bits1 )
    s.arch_pc_id_sel   = InPort( Bits3 )

    s.ic_fill_en       = InPort( Bits1 )
    s.ic_snoop_en      = InPort( Bits1 )
    s.ic_snoop_lsu_pa  = InPort( Bits1 )

    s.bpu_upd_en       = InPort( Bits1 )
    s.bpu_spec_en      = InPort( Bits1 )

    s.if_id_load_en    = InPort( Bits1 )
    s.if_id_load_exc   = InPort( Bits1 )
    s.if_id_exc_src    = InPort( Bits2 )
    s.if_latch_lo16    = InPort( Bits1 )
    s.if_latch_fill_pa = InPort( Bits1 )
    s.fetch_pc_adv     = InPort( Bits1 )

    s.id_ex_load_en    = InPort( Bits1 )
    s.id_ex_hold_fwd   = InPort( Bits1 )
    s.ex_fpu_cap_en    = InPort( Bits1 )
    s.ex_mem_load_en   = InPort( Bits1 )
    s.mem_wb_load_en   = InPort( Bits1 )
    s.mem_wb_src       = InPort( Bits3 )

    s.lsu_latch_pa      = InPort( Bits1 )
    s.lsu_split_step    = InPort( Bits1 )
    s.lsu_reset_split   = InPort( Bits1 )
    s.amo_latch_old     = InPort( Bits1 )
    s.lr_set_en         = InPort( Bits1 )
    s.lr_clr_en         = InPort( Bits1 )
    s.lr_clr_if_match   = InPort( Bits1 )
    s.lr_clr_use_lsu_pa = InPort( Bits1 )

    #---------------------------------------------------------------------
    # Interface — Status Outputs to InOrderProcCtrl
    #---------------------------------------------------------------------

    s.imem_epoch_match = OutPort( Bits1 )
    s.if_tlb_ok        = OutPort( Bits1 )
    s.if_need_walk     = OutPort( Bits1 )
    s.if_fault         = OutPort( Bits1 )
    s.ic_hit           = OutPort( Bits1 )
    s.ic_byp_hit       = OutPort( Bits1 )
    s.if_straddle      = OutPort( Bits1 )

    s.if_id_exc_out    = OutPort( Bits1  )
    s.id_inst          = OutPort( Bits32 )
    s.id_illegal       = OutPort( Bits1  )
    s.id_is_serial     = OutPort( Bits1  )
    s.id_rs1           = OutPort( Bits5  )
    s.id_rs2           = OutPort( Bits5  )
    s.id_rs3           = OutPort( Bits5  )
    s.id_use_rs1_x     = OutPort( Bits1  )
    s.id_use_rs2_x     = OutPort( Bits1  )
    s.id_use_rs1_f     = OutPort( Bits1  )
    s.id_use_rs2_f     = OutPort( Bits1  )
    s.id_use_rs3_f     = OutPort( Bits1  )
    s.id_is_lr         = OutPort( Bits1  )
    s.id_is_sc         = OutPort( Bits1  )
    s.id_is_amo        = OutPort( Bits1  )

    s.id_ex_rd_out      = OutPort( Bits5 )
    s.id_ex_we_x_out    = OutPort( Bits1 )
    s.id_ex_we_f_out    = OutPort( Bits1 )
    s.id_ex_is_load_out = OutPort( Bits1 )
    s.id_ex_is_lr_out   = OutPort( Bits1 )
    s.id_ex_is_sc_out   = OutPort( Bits1 )
    s.id_ex_is_amo_out  = OutPort( Bits1 )
    s.id_ex_is_fpu_out  = OutPort( Bits1 )
    s.ex_mispred        = OutPort( Bits1 )
    s.fpu_resp_val      = OutPort( Bits1 )

    s.ex_mem_exc_out      = OutPort( Bits1 )
    s.ex_mem_is_load_out  = OutPort( Bits1 )
    s.ex_mem_is_store_out = OutPort( Bits1 )
    s.ex_mem_split_out    = OutPort( Bits1 )
    s.ex_mem_is_lr_out    = OutPort( Bits1 )
    s.ex_mem_is_sc_out    = OutPort( Bits1 )
    s.ex_mem_is_amo_out   = OutPort( Bits1 )
    s.mem_tlb_ok          = OutPort( Bits1 )
    s.mem_need_walk       = OutPort( Bits1 )
    s.mem_fault           = OutPort( Bits1 )
    s.mem_sc_fail         = OutPort( Bits1 )
    s.lsu_last_byte       = OutPort( Bits1 )

    s.mem_wb_rd_out        = OutPort( Bits5 )
    s.mem_wb_we_x_out      = OutPort( Bits1 )
    s.mem_wb_we_f_out      = OutPort( Bits1 )
    s.mem_wb_wait_dmem_out = OutPort( Bits1 )
    s.mem_wb_is_store_out  = OutPort( Bits1 )
    s.mem_wb_is_sc_out     = OutPort( Bits1 )
    s.mem_wb_exc_out       = OutPort( Bits1 )
    s.mem_wb_exc_cause_out = OutPort( Bits6 )

    s.csr_priv         = OutPort( Bits2 )
    s.csr_rvalid       = OutPort( Bits1 )
    s.csr_ro_csr       = OutPort( Bits1 )
    s.csr_tvm          = OutPort( Bits1 )
    s.csr_tw           = OutPort( Bits1 )
    s.csr_tsr          = OutPort( Bits1 )
    s.csr_irq_pending  = OutPort( Bits1 )
    s.csr_irq_cause    = OutPort( Bits6 )
    s.csr_wfi_wake     = OutPort( Bits1 )
    s.csr_satp_wr_ok   = OutPort( Bits1 )

    s.ptw_state        = OutPort( Bits2 )
    s.ptw_done_ok      = OutPort( Bits1 )
    s.ptw_done_fault   = OutPort( Bits1 )

    #---------------------------------------------------------------------
    # Shared Hardware Units & Structures
    #---------------------------------------------------------------------

    s.rvc            = RvcDecomp()
    s.dec            = InstDecode()
    s.xrf            = IntRegFile( nregs=32, nread=2, nwrite=1, bypass=False )
    s.frf            = FpRegFile ( nregs=32, nread=3, nwrite=1, bypass=False )
    s.alu            = IntAluMulDiv()
    s.fpu            = Fpu()
    s.amo            = AmoAlu()
    s.wb_ld_align    = LoadAlign()
    s.split_ld_align = LoadAlign()
    s.ex_align_chk   = AddrAlignCheck()
    s.csr            = CsrFile()
    s.itlb           = Sv39Tlb()
    s.dtlb           = Sv39Tlb()
    s.immu           = Sv39PermCheck()
    s.dmmu           = Sv39PermCheck()
    s.ptw            = Sv39Ptw()
    s.bpu            = BranchPred( npred=1, nupd=1 )
    s.icache         = L1ICache  ( nlines=64, nread=1 )

    #---------------------------------------------------------------------
    # Pipeline & Front-End / LSU Registers
    #---------------------------------------------------------------------

    s.arch_pc       = Wire( Bits64 )
    s.fetch_pc      = Wire( Bits64 )
    s.if_epoch      = Wire( Bits2  )
    s.if_fill_paddr = Wire( Bits64 )
    s.if_lo16       = Wire( Bits16 )
    s.lr_valid      = Wire( Bits1  )
    s.lr_addr       = Wire( Bits64 )

    # IF / ID
    s.if_id_pc          = Wire( Bits64 )
    s.if_id_raw         = Wire( Bits32 )
    s.if_id_pred_taken  = Wire( Bits1  )
    s.if_id_pred_target = Wire( Bits64 )
    s.if_id_ghr         = Wire( Bits6  )
    s.if_id_ras_sp      = Wire( Bits3  )
    s.if_id_exc         = Wire( Bits1  )
    s.if_id_exc_cause   = Wire( Bits6  )
    s.if_id_exc_tval    = Wire( Bits64 )

    # ID / EX
    s.id_ex_pc          = Wire( Bits64 )
    s.id_ex_raw         = Wire( Bits32 )
    s.id_ex_is_rvc      = Wire( Bits1  )
    s.id_ex_inst_len    = Wire( Bits64 )
    s.id_ex_rs1         = Wire( Bits5  )
    s.id_ex_rs2         = Wire( Bits5  )
    s.id_ex_rs3         = Wire( Bits5  )
    s.id_ex_rd          = Wire( Bits5  )
    s.id_ex_use_rs1_x   = Wire( Bits1  )
    s.id_ex_use_rs2_x   = Wire( Bits1  )
    s.id_ex_use_rs1_f   = Wire( Bits1  )
    s.id_ex_use_rs2_f   = Wire( Bits1  )
    s.id_ex_use_rs3_f   = Wire( Bits1  )
    s.id_ex_rs1_val     = Wire( Bits64 )
    s.id_ex_rs2_val     = Wire( Bits64 )
    s.id_ex_rs3_val     = Wire( Bits64 )
    s.id_ex_imm         = Wire( Bits64 )
    s.id_ex_alu_op      = Wire( Bits5  )
    s.id_ex_alu_a_pc    = Wire( Bits1  )
    s.id_ex_alu_b_imm   = Wire( Bits1  )
    s.id_ex_we_x        = Wire( Bits1  )
    s.id_ex_we_f        = Wire( Bits1  )
    s.id_ex_is_br       = Wire( Bits1  )
    s.id_ex_br_f3       = Wire( Bits3  )
    s.id_ex_is_jal      = Wire( Bits1  )
    s.id_ex_is_jalr     = Wire( Bits1  )
    s.id_ex_br_type     = Wire( Bits2  )
    s.id_ex_pred_taken  = Wire( Bits1  )
    s.id_ex_pred_target = Wire( Bits64 )
    s.id_ex_ghr         = Wire( Bits6  )
    s.id_ex_ras_sp      = Wire( Bits3  )
    s.id_ex_is_load     = Wire( Bits1  )
    s.id_ex_is_store    = Wire( Bits1  )
    s.id_ex_is_fp_mem   = Wire( Bits1  )
    s.id_ex_mem_size    = Wire( Bits4  )
    s.id_ex_mem_uns     = Wire( Bits1  )
    s.id_ex_is_lr       = Wire( Bits1  )
    s.id_ex_is_sc       = Wire( Bits1  )
    s.id_ex_is_amo      = Wire( Bits1  )
    s.id_ex_amo_op      = Wire( Bits5  )
    s.id_ex_is_w32      = Wire( Bits1  )
    s.id_ex_is_fpu      = Wire( Bits1  )
    s.id_ex_fpu_op      = Wire( Bits5  )
    s.id_ex_fpu_dbl     = Wire( Bits1  )
    s.id_ex_fpu_rm      = Wire( Bits3  )
    s.ex_fpu_res_r      = Wire( Bits64 )
    s.ex_fpu_fflags_r   = Wire( Bits5  )

    # EX / MEM
    s.ex_mem_pc         = Wire( Bits64 )
    s.ex_mem_next_pc    = Wire( Bits64 )
    s.ex_mem_raw        = Wire( Bits32 )
    s.ex_mem_is_rvc     = Wire( Bits1  )
    s.ex_mem_rd         = Wire( Bits5  )
    s.ex_mem_we_x       = Wire( Bits1  )
    s.ex_mem_we_f       = Wire( Bits1  )
    s.ex_mem_val        = Wire( Bits64 )
    s.ex_mem_fflags     = Wire( Bits5  )
    s.ex_mem_wdata      = Wire( Bits64 )
    s.ex_mem_is_load    = Wire( Bits1  )
    s.ex_mem_is_store   = Wire( Bits1  )
    s.ex_mem_is_fp_mem  = Wire( Bits1  )
    s.ex_mem_mem_size   = Wire( Bits4  )
    s.ex_mem_mem_uns    = Wire( Bits1  )
    s.ex_mem_split      = Wire( Bits1  )
    s.ex_mem_is_lr      = Wire( Bits1  )
    s.ex_mem_is_sc      = Wire( Bits1  )
    s.ex_mem_is_amo     = Wire( Bits1  )
    s.ex_mem_amo_op     = Wire( Bits5  )
    s.ex_mem_is_w32     = Wire( Bits1  )
    s.ex_mem_exc        = Wire( Bits1  )
    s.ex_mem_exc_cause  = Wire( Bits6  )
    s.ex_mem_exc_tval   = Wire( Bits64 )

    # LSU split / AMO registers
    s.lsu_byte_idx      = Wire( Bits4  )
    s.lsu_rdata_acc     = Wire( Bits64 )
    s.lsu_paddr_r       = Wire( Bits64 )
    s.amo_old_r         = Wire( Bits64 )

    # MEM / WB
    s.mem_wb_pc         = Wire( Bits64 )
    s.mem_wb_next_pc    = Wire( Bits64 )
    s.mem_wb_raw        = Wire( Bits32 )
    s.mem_wb_is_rvc     = Wire( Bits1  )
    s.mem_wb_rd         = Wire( Bits5  )
    s.mem_wb_we_x       = Wire( Bits1  )
    s.mem_wb_we_f       = Wire( Bits1  )
    s.mem_wb_val        = Wire( Bits64 )
    s.mem_wb_fflags     = Wire( Bits5  )
    s.mem_wb_wait_dmem  = Wire( Bits1  )
    s.mem_wb_is_store   = Wire( Bits1  )
    s.mem_wb_is_sc      = Wire( Bits1  )
    s.mem_wb_is_lr      = Wire( Bits1  )
    s.mem_wb_is_fp_mem  = Wire( Bits1  )
    s.mem_wb_mem_size   = Wire( Bits4  )
    s.mem_wb_mem_uns    = Wire( Bits1  )
    s.mem_wb_vaddr      = Wire( Bits64 )
    s.mem_wb_exc        = Wire( Bits1  )
    s.mem_wb_exc_cause  = Wire( Bits6  )
    s.mem_wb_exc_tval   = Wire( Bits64 )

    # Commit observability registers
    s.commit_r          = Wire( Bits1  )
    s.commit_pc_r       = Wire( Bits64 )
    s.commit_inst_r     = Wire( Bits32 )

    # Internal combinational wires
    s.if_va             = Wire( Bits64 )
    s.mem_cur_va        = Wire( Bits64 )
    s.mem_cur_len       = Wire( Bits3  )
    s.mem_cur_wdata     = Wire( Bits64 )
    s.wb_final_val      = Wire( Bits64 )
    s.ex_fflags_w       = Wire( Bits5  )
    s.id_inst_len       = Wire( Bits64 )
    s.id_rs1_val        = Wire( Bits64 )
    s.id_rs2_val        = Wire( Bits64 )
    s.id_rs3_val        = Wire( Bits64 )
    s.id_csr_src        = Wire( Bits64 )
    s.ex_rs1_fwd        = Wire( Bits64 )
    s.ex_rs2_fwd        = Wire( Bits64 )
    s.ex_rs3_fwd        = Wire( Bits64 )
    s.ex_actual_taken   = Wire( Bits1  )
    s.ex_actual_tgt     = Wire( Bits64 )
    s.ex_val_w          = Wire( Bits64 )
    s.split_acc_next    = Wire( Bits64 )
    s.if_raw32_w        = Wire( Bits32 )
    s.if_lo16_w         = Wire( Bits16 )
    s.if_ilen_w         = Wire( Bits64 )

    #---------------------------------------------------------------------
    # Structural Subunit Connections
    #---------------------------------------------------------------------

    # RVC -> InstDecode -> RegFiles
    s.rvc.inst_in     //= s.if_id_raw
    s.dec.inst        //= s.rvc.inst_out
    s.dec.rvc_illegal //= s.rvc.illegal
    s.dec.fs_on       //= s.csr.fs_on
    s.dec.frm         //= s.csr.fcsr_out[ 5:8 ]

    s.xrf.raddr[ 0 ]  //= s.dec.rs1
    s.xrf.raddr[ 1 ]  //= s.dec.rs2
    s.frf.raddr[ 0 ]  //= s.dec.rs1
    s.frf.raddr[ 1 ]  //= s.dec.rs2
    s.frf.raddr[ 2 ]  //= s.dec.rs3

    # ALU & FPU & AMO fixed wiring
    s.alu.op          //= s.id_ex_alu_op
    s.fpu.req_val     //= s.fpu_req_val
    s.fpu.op          //= s.id_ex_fpu_op
    s.fpu.is_double   //= s.id_ex_fpu_dbl
    s.fpu.rm          //= s.id_ex_fpu_rm
    s.fpu.a           //= s.ex_rs1_fwd
    s.fpu.b           //= s.ex_rs2_fwd
    s.fpu.c           //= s.ex_rs3_fwd

    s.amo.amo_op      //= s.ex_mem_amo_op
    s.amo.is_w32      //= s.ex_mem_is_w32
    s.amo.old_val     //= s.amo_old_r
    s.amo.src_val     //= s.ex_mem_wdata

    # WB LoadAlign
    s.wb_ld_align.raw_data //= s.dmem_resp_msg.data
    s.wb_ld_align.size     //= s.mem_wb_mem_size
    s.wb_ld_align.is_uns   //= s.mem_wb_mem_uns
    s.wb_ld_align.is_fp    //= s.mem_wb_is_fp_mem

    # Split LoadAlign
    s.split_ld_align.raw_data //= s.split_acc_next
    s.split_ld_align.size     //= s.ex_mem_mem_size
    s.split_ld_align.is_uns   //= s.ex_mem_mem_uns
    s.split_ld_align.is_fp    //= s.ex_mem_is_fp_mem

    # EX AlignCheck
    s.ex_align_chk.addr //= s.ex_val_w
    s.ex_align_chk.size //= s.id_ex_mem_size

    # ITLB + IMMU
    s.itlb.lookup_vpn   //= s.if_va[ 12:39 ]
    s.itlb.lookup_asid  //= s.csr.satp_out[ 44:60 ]
    s.itlb.flush_all    //= s.tlb_flush_all
    s.itlb.refill_en    //= s.itlb_refill_en
    s.itlb.refill_vpn   //= s.ptw.refill_vpn
    s.itlb.refill_asid  //= s.ptw.refill_asid
    s.itlb.refill_ppn   //= s.ptw.refill_ppn
    s.itlb.refill_flags //= s.ptw.refill_flags
    s.itlb.refill_level //= s.ptw.refill_level

    s.immu.vaddr        //= s.if_va
    s.immu.access_kind  //= b2( MMU_ACCESS_FETCH )
    s.immu.eff_priv     //= s.csr.priv_out
    s.immu.satp         //= s.csr.satp_out
    s.immu.mstatus      //= s.csr.mstatus_out
    s.immu.tlb_hit      //= s.itlb.hit
    s.immu.tlb_ppn      //= s.itlb.hit_ppn
    s.immu.tlb_flags    //= s.itlb.hit_flags
    s.immu.tlb_level    //= s.itlb.hit_level

    # DTLB + DMMU
    s.dtlb.lookup_vpn   //= s.mem_cur_va[ 12:39 ]
    s.dtlb.lookup_asid  //= s.csr.satp_out[ 44:60 ]
    s.dtlb.flush_all    //= s.tlb_flush_all
    s.dtlb.refill_en    //= s.dtlb_refill_en
    s.dtlb.refill_vpn   //= s.ptw.refill_vpn
    s.dtlb.refill_asid  //= s.ptw.refill_asid
    s.dtlb.refill_ppn   //= s.ptw.refill_ppn
    s.dtlb.refill_flags //= s.ptw.refill_flags
    s.dtlb.refill_level //= s.ptw.refill_level

    s.dmmu.vaddr        //= s.mem_cur_va
    s.dmmu.eff_priv     //= s.csr.dmem_eff_priv
    s.dmmu.satp         //= s.csr.satp_out
    s.dmmu.mstatus      //= s.csr.mstatus_out
    s.dmmu.tlb_hit      //= s.dtlb.hit
    s.dmmu.tlb_ppn      //= s.dtlb.hit_ppn
    s.dmmu.tlb_flags    //= s.dtlb.hit_flags
    s.dmmu.tlb_level    //= s.dtlb.hit_level

    # Shared Sv39 PTW
    s.ptw.satp          //= s.csr.satp_out
    s.ptw.mstatus       //= s.csr.mstatus_out
    s.ptw.kill          //= s.ptw_kill
    s.ptw.mem_resp_data //= s.dmem_resp_msg.data

    # L1 I-Cache (64 x 8 B, scalar)
    s.icache.lookup_paddr //= s.immu.paddr
    s.icache.fill_en      //= s.ic_fill_en
    s.icache.fill_paddr   //= s.if_fill_paddr
    s.icache.fill_data    //= s.imem_resp_msg.data
    s.icache.snoop_en     //= s.ic_snoop_en
    s.icache.flush_all    //= s.flush_icache

    # BranchPred (scalar: npred=1, nupd=1)
    s.bpu.pred_valid[ 0 ]  //= 1
    s.bpu.pred_pc[ 0 ]     //= s.fetch_pc
    s.bpu.pred_ilen[ 0 ]   //= s.if_ilen_w
    s.bpu.spec_en          //= s.bpu_spec_en
    s.bpu.upd_pc[ 0 ]      //= s.id_ex_pc
    s.bpu.upd_is_br[ 0 ]   //= s.id_ex_is_br
    s.bpu.upd_taken[ 0 ]   //= s.ex_actual_taken
    s.bpu.upd_target[ 0 ]  //= s.ex_actual_tgt
    s.bpu.upd_br_type[ 0 ] //= s.id_ex_br_type
    s.bpu.upd_ghr[ 0 ]     //= s.id_ex_ghr
    s.bpu.restore_en       //= s.ex_fire_mispred
    s.bpu.restore_is_br    //= s.id_ex_is_br
    s.bpu.restore_taken    //= s.ex_actual_taken
    s.bpu.restore_br_type  //= s.id_ex_br_type
    s.bpu.restore_ghr      //= s.id_ex_ghr
    s.bpu.restore_ras_sp   //= s.id_ex_ras_sp

    # CSR File
    s.csr.core_id       //= s.core_id
    s.csr.numcores      //= 1
    s.csr.mtime         //= s.mtime
    s.csr.meip          //= s.meip
    s.csr.seip          //= s.seip
    s.csr.mtip          //= s.mtip
    s.csr.msip          //= s.msip
    s.csr.mngr2proc_msg //= s.mngr2proc_msg
    s.csr.raddr         //= s.rvc.inst_out[ 20:32 ]
    s.csr.wen           //= s.csr_wen
    s.csr.waddr         //= s.rvc.inst_out[ 20:32 ]
    s.csr.wop           //= s.rvc.inst_out[ 12:14 ]
    s.csr.wsrc          //= s.id_csr_src
    s.csr.fs_set_dirty  //= s.csr_fs_dirty
    s.csr.fflags_in     //= s.mem_wb_fflags
    s.csr.mret_en       //= s.csr_mret_en
    s.csr.sret_en       //= s.csr_sret_en
    s.csr.trap_en       //= s.csr_trap_en
    s.csr.trap_is_irq   //= s.csr_trap_is_irq
    s.csr.trap_cause    //= s.csr_trap_cause

    # Direct status pass-throughs to Ctrl & Top
    s.if_tlb_ok         //= s.immu.tlb_ok
    s.if_need_walk      //= s.immu.need_walk
    s.if_fault          //= s.immu.fault
    s.ic_hit            //= s.icache.hit[ 0 ]
    s.ic_byp_hit        //= s.icache.byp_hit[ 0 ]

    s.if_id_exc_out     //= s.if_id_exc
    s.id_inst           //= s.rvc.inst_out
    s.id_illegal        //= s.dec.illegal
    s.id_rs1            //= s.dec.rs1
    s.id_rs2            //= s.dec.rs2
    s.id_rs3            //= s.dec.rs3
    s.id_use_rs1_x      //= s.dec.use_rs1_x
    s.id_use_rs2_x      //= s.dec.use_rs2_x
    s.id_use_rs1_f      //= s.dec.use_rs1_f
    s.id_use_rs2_f      //= s.dec.use_rs2_f
    s.id_use_rs3_f      //= s.dec.use_rs3_f
    s.id_is_lr          //= s.dec.is_lr
    s.id_is_sc          //= s.dec.is_sc
    s.id_is_amo         //= s.dec.is_amo

    s.id_ex_rd_out      //= s.id_ex_rd
    s.id_ex_we_x_out    //= s.id_ex_we_x
    s.id_ex_we_f_out    //= s.id_ex_we_f
    s.id_ex_is_load_out //= s.id_ex_is_load
    s.id_ex_is_lr_out   //= s.id_ex_is_lr
    s.id_ex_is_sc_out   //= s.id_ex_is_sc
    s.id_ex_is_amo_out  //= s.id_ex_is_amo
    s.id_ex_is_fpu_out  //= s.id_ex_is_fpu
    s.fpu_resp_val      //= s.fpu.resp_val

    s.ex_mem_exc_out      //= s.ex_mem_exc
    s.ex_mem_is_load_out  //= s.ex_mem_is_load
    s.ex_mem_is_store_out //= s.ex_mem_is_store
    s.ex_mem_split_out    //= s.ex_mem_split
    s.ex_mem_is_lr_out    //= s.ex_mem_is_lr
    s.ex_mem_is_sc_out    //= s.ex_mem_is_sc
    s.ex_mem_is_amo_out   //= s.ex_mem_is_amo
    s.mem_tlb_ok          //= s.dmmu.tlb_ok
    s.mem_need_walk       //= s.dmmu.need_walk
    s.mem_fault           //= s.dmmu.fault

    s.mem_wb_rd_out        //= s.mem_wb_rd
    s.mem_wb_we_x_out      //= s.mem_wb_we_x
    s.mem_wb_we_f_out      //= s.mem_wb_we_f
    s.mem_wb_wait_dmem_out //= s.mem_wb_wait_dmem
    s.mem_wb_is_store_out  //= s.mem_wb_is_store
    s.mem_wb_is_sc_out     //= s.mem_wb_is_sc
    s.mem_wb_exc_out       //= s.mem_wb_exc
    s.mem_wb_exc_cause_out //= s.mem_wb_exc_cause

    s.csr_priv          //= s.csr.priv_out
    s.csr_rvalid        //= s.csr.rvalid
    s.csr_ro_csr        //= s.csr.ro_csr
    s.csr_tvm           //= s.csr.tvm
    s.csr_tw            //= s.csr.tw
    s.csr_tsr           //= s.csr.tsr
    s.csr_irq_pending   //= s.csr.irq_pending
    s.csr_irq_cause     //= s.csr.irq_cause
    s.csr_wfi_wake      //= s.csr.wfi_wake
    s.csr_satp_wr_ok    //= s.csr.satp_wr_valid

    s.ptw_state         //= s.ptw.state_out
    s.ptw_done_ok       //= s.ptw.done_ok
    s.ptw_done_fault    //= s.ptw.done_fault

    s.commit_inst       //= s.commit_r
    s.commit_pc         //= s.commit_pc_r
    s.commit_inst_bits  //= s.commit_inst_r
    s.pc_out            //= s.arch_pc
    s.priv_out          //= s.csr.priv_out
    s.minstret_out      //= s.csr.minstret_out
    s.mcycle_out        //= s.csr.mcycle_out
    s.stats_en          //= s.csr.stats_en_out
    s.halted            //= 0

    #---------------------------------------------------------------------
    # 1. Layer 1: MMU Target Selection & LSU Current Beat
    #---------------------------------------------------------------------

    @update
    def up_mmu_targets():
      s.if_va @= (
        ( s.fetch_pc + b64( 2 ) ) if s.if_hi_pending == b1( 1 )
        else s.fetch_pc
      )

      if s.ex_mem_split == b1( 1 ):
        cur_va  = s.ex_mem_val + zext( s.lsu_byte_idx, 64 )
        cur_len = b3( 1 )
        sh_w    = zext( s.lsu_byte_idx, 64 ) << b64( 3 )
        cur_wd  = ( s.ex_mem_wdata >> sh_w ) & b64( 0xFF )
      else:
        cur_va  = s.ex_mem_val
        cur_len = (
          b3( 0 ) if s.ex_mem_mem_size == b4( 8 )
          else trunc( s.ex_mem_mem_size, 3 )
        )
        cur_wd  = s.ex_mem_wdata

      s.mem_cur_va    @= cur_va
      s.mem_cur_len   @= cur_len
      s.mem_cur_wdata @= cur_wd
      s.lsu_last_byte @= (
        b1( 1 ) if ( s.lsu_byte_idx + b4( 1 ) ) >= s.ex_mem_mem_size
        else b1( 0 )
      )
      is_st_k = s.ex_mem_is_store | s.ex_mem_is_sc | s.ex_mem_is_amo
      s.dmmu.access_kind @= (
        b2( MMU_ACCESS_STORE ) if is_st_k else b2( MMU_ACCESS_LOAD )
      )

      s.id_is_serial @= s.if_id_exc | s.dec.is_serial
      s.id_inst_len  @= b64( 2 ) if s.rvc.is_compressed else b64( 4 )

    @update
    def up_mem_sc_and_epoch():
      s.mem_sc_fail      @= (
        s.ex_mem_is_sc & ( ~( s.lr_valid & ( s.lr_addr == s.dmmu.paddr ) ) )
      )
      s.imem_epoch_match @= (
        b1( 1 ) if s.imem_resp_msg.opaque[ 0:2 ] == s.if_epoch else b1( 0 )
      )

    #---------------------------------------------------------------------
    # 2. Layer 2: WB Value, ID/EX Bypass, ALU, Branch, & PTW Memory Ifc
    #---------------------------------------------------------------------

    @update
    def up_wb_val():
      if s.mem_wb_valid & ( ~s.mem_wb_exc ) & s.mem_wb_wait_dmem:
        if s.mem_wb_is_sc == b1( 1 ):
          s.wb_final_val @= b64( 0 )
        elif s.mem_wb_is_store == b1( 0 ):
          s.wb_final_val @= s.wb_ld_align.out
        else:
          s.wb_final_val @= s.mem_wb_val
      else:
        s.wb_final_val @= s.mem_wb_val

      # Split byte accumulator
      raw_b = s.dmem_resp_msg.data & b64( 0xFF )
      sh_b  = zext( s.lsu_byte_idx, 64 ) << b64( 3 )
      s.split_acc_next @= s.lsu_rdata_acc | ( raw_b << sh_b )

    @update
    def up_ptw_mem_ifc():
      in_ptw_wait = s.ptw.state_out == b2( PTW_WAIT )
      s.ptw.mem_req_rdy  @= (
        s.dmem_req_rdy & ( s.dmem_req_sel == b2( DMEM_SEL_PTW ) )
      )
      s.ptw.mem_resp_val @= s.dmem_resp_val & in_ptw_wait
      s.ptw.mem_resp_err @= (
        b1( 1 ) if s.dmem_resp_msg.test != b2( 0 ) else b1( 0 )
      )

    @update
    def up_id_ex_fwd():
      # WB-to-ID register bypass
      rs1 = s.dec.rs1
      rs2 = s.dec.rs2
      rs3 = s.dec.rs3
      rx1 = (
        b64( 0 ) if rs1 == b5( 0 )
        else ( s.wb_final_val if ( s.wb_we_x & ( s.mem_wb_rd == rs1 ) )
               else s.xrf.rdata[ 0 ] )
      )
      rx2 = (
        b64( 0 ) if rs2 == b5( 0 )
        else ( s.wb_final_val if ( s.wb_we_x & ( s.mem_wb_rd == rs2 ) )
               else s.xrf.rdata[ 1 ] )
      )
      rf1 = (
        s.wb_final_val if ( s.wb_we_f & ( s.mem_wb_rd == rs1 ) )
        else s.frf.rdata[ 0 ]
      )
      rf2 = (
        s.wb_final_val if ( s.wb_we_f & ( s.mem_wb_rd == rs2 ) )
        else s.frf.rdata[ 1 ]
      )
      rf3 = (
        s.wb_final_val if ( s.wb_we_f & ( s.mem_wb_rd == rs3 ) )
        else s.frf.rdata[ 2 ]
      )

      id_r1 = (
        rx1 if ( s.dec.use_rs1_x | s.dec.fpu_from_x | s.id_is_serial )
        else rf1
      )
      id_r2 = rx2 if ( s.dec.use_rs2_x | s.id_is_serial ) else rf2
      s.id_rs1_val @= id_r1
      s.id_rs2_val @= id_r2
      s.id_rs3_val @= rf3

      # CSR source operand & manager stream message
      csr_f3 = s.rvc.inst_out[ 12:15 ]
      csr_r1 = s.rvc.inst_out[ 15:20 ]
      c_src  = zext( csr_r1, 64 ) if csr_f3[ 2:3 ] == b1( 1 ) else id_r1
      s.id_csr_src    @= c_src
      s.proc2mngr_msg @= b64( 0 ) if csr_f3[ 0:2 ] == b2( 3 ) else c_src

      # EX Stage Forwarding Muxes (MEM > WB > ID/EX)
      mem_fwd_x = (
        s.ex_mem_valid & ( ~s.ex_mem_exc ) & s.ex_mem_we_x &
        ( ~s.ex_mem_is_load ) & ( ~s.ex_mem_is_lr ) &
        ( ~s.ex_mem_is_sc ) & ( ~s.ex_mem_is_amo ) &
        ( s.ex_mem_rd != b5( 0 ) )
      )
      mem_fwd_f = (
        s.ex_mem_valid & ( ~s.ex_mem_exc ) & s.ex_mem_we_f &
        ( ~s.ex_mem_is_load )
      )

      ex_r1 = s.id_ex_rs1_val
      if s.id_ex_use_rs1_x == b1( 1 ):
        if s.id_ex_rs1 == b5( 0 ):
          ex_r1 = b64( 0 )
        elif mem_fwd_x & ( s.ex_mem_rd == s.id_ex_rs1 ):
          ex_r1 = s.ex_mem_val
        elif s.wb_we_x & ( s.mem_wb_rd == s.id_ex_rs1 ):
          ex_r1 = s.wb_final_val
      elif s.id_ex_use_rs1_f == b1( 1 ):
        if mem_fwd_f & ( s.ex_mem_rd == s.id_ex_rs1 ):
          ex_r1 = s.ex_mem_val
        elif s.wb_we_f & ( s.mem_wb_rd == s.id_ex_rs1 ):
          ex_r1 = s.wb_final_val

      ex_r2 = s.id_ex_rs2_val
      if s.id_ex_use_rs2_x == b1( 1 ):
        if s.id_ex_rs2 == b5( 0 ):
          ex_r2 = b64( 0 )
        elif mem_fwd_x & ( s.ex_mem_rd == s.id_ex_rs2 ):
          ex_r2 = s.ex_mem_val
        elif s.wb_we_x & ( s.mem_wb_rd == s.id_ex_rs2 ):
          ex_r2 = s.wb_final_val
      elif s.id_ex_use_rs2_f == b1( 1 ):
        if mem_fwd_f & ( s.ex_mem_rd == s.id_ex_rs2 ):
          ex_r2 = s.ex_mem_val
        elif s.wb_we_f & ( s.mem_wb_rd == s.id_ex_rs2 ):
          ex_r2 = s.wb_final_val

      ex_r3 = s.id_ex_rs3_val
      if s.id_ex_use_rs3_f == b1( 1 ):
        if mem_fwd_f & ( s.ex_mem_rd == s.id_ex_rs3 ):
          ex_r3 = s.ex_mem_val
        elif s.wb_we_f & ( s.mem_wb_rd == s.id_ex_rs3 ):
          ex_r3 = s.wb_final_val

      s.ex_rs1_fwd @= ex_r1
      s.ex_rs2_fwd @= ex_r2
      s.ex_rs3_fwd @= ex_r3

      # Drive ALU
      s.alu.a @= s.id_ex_pc  if s.id_ex_alu_a_pc  == b1( 1 ) else ex_r1
      s.alu.b @= s.id_ex_imm if s.id_ex_alu_b_imm == b1( 1 ) else ex_r2

      # Branch & Jump Resolution
      a_neg = ex_r1[ 63:64 ]
      b_neg = ex_r2[ 63:64 ]
      if a_neg != b_neg:
        s_lt = b1( 1 ) if a_neg == b1( 1 ) else b1( 0 )
      else:
        s_lt = b1( 1 ) if ex_r1 < ex_r2 else b1( 0 )
      u_lt = b1( 1 ) if ex_r1 < ex_r2 else b1( 0 )

      br_cond = b1( 0 )
      f3      = s.id_ex_br_f3
      if   f3 == b3( 0 ): br_cond = b1( 1 ) if ex_r1 == ex_r2 else b1( 0 )
      elif f3 == b3( 1 ): br_cond = b1( 1 ) if ex_r1 != ex_r2 else b1( 0 )
      elif f3 == b3( 4 ): br_cond = s_lt
      elif f3 == b3( 5 ): br_cond = ~s_lt
      elif f3 == b3( 6 ): br_cond = u_lt
      elif f3 == b3( 7 ): br_cond = ~u_lt

      ex_seq_pc = s.id_ex_pc + s.id_ex_inst_len
      if s.id_ex_is_jal == b1( 1 ):
        act_tkn = b1( 1 )
        act_tgt = s.id_ex_pc + s.id_ex_imm
      elif s.id_ex_is_jalr == b1( 1 ):
        act_tkn = b1( 1 )
        act_tgt = ( ex_r1 + s.id_ex_imm ) & b64( 0xFFFFFFFFFFFFFFFE )
      elif s.id_ex_is_br == b1( 1 ):
        act_tkn = br_cond
        act_tgt = (
          ( s.id_ex_pc + s.id_ex_imm ) if br_cond == b1( 1 ) else ex_seq_pc
        )
      else:
        act_tkn = b1( 0 )
        act_tgt = ex_seq_pc

      s.ex_actual_taken    @= act_tkn
      s.ex_actual_tgt      @= act_tgt
      s.ex_mispred         @= s.id_ex_valid & (
        ( act_tkn != s.id_ex_pred_taken ) |
        ( ( act_tkn == b1( 1 ) ) & ( act_tgt != s.id_ex_pred_target ) )
      )
      s.bpu.restore_link   @= ex_seq_pc

    #---------------------------------------------------------------------
    # 3. Layer 3: EX Result Mux, IF Word Extractor, & Acyclic Req Payloads
    #---------------------------------------------------------------------

    @update
    def up_ex_result():
      ex_link    = s.id_ex_pc + s.id_ex_inst_len
      fpu_val    = s.ex_fpu_res_r    if s.ex_fpu_use_reg else s.fpu.out
      fpu_fflags = s.ex_fpu_fflags_r if s.ex_fpu_use_reg else s.fpu.fflags
      s.ex_fflags_w @= fpu_fflags if s.id_ex_is_fpu == b1( 1 ) else b5( 0 )
      if s.id_ex_is_jal | s.id_ex_is_jalr:
        s.ex_val_w @= ex_link
      elif s.id_ex_is_fpu == b1( 1 ):
        s.ex_val_w @= fpu_val
      elif s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo:
        s.ex_val_w @= s.ex_rs1_fwd
      else:
        s.ex_val_w @= s.alu.out

    @update
    def up_if_extract():
      word    = s.icache.byp_data[ 0 ]
      off     = s.immu.paddr[ 0:3 ]
      sh_bits = zext( off, 64 ) << b64( 3 )
      shifted = word >> sh_bits
      lo16    = trunc( shifted, 16 )

      s.if_lo16_w   @= lo16
      s.if_straddle @= ( off == b3( 6 ) ) & ( lo16[ 0:2 ] == b2( 3 ) )
      if s.if_hi_pending == b1( 1 ):
        s.if_raw32_w @= concat( trunc( word, 16 ), s.if_lo16 )
        s.if_ilen_w  @= b64( 4 )
      else:
        s.if_raw32_w @= trunc( shifted, 32 )
        s.if_ilen_w  @= b64( 2 ) if lo16[ 0:2 ] != b2( 3 ) else b64( 4 )

    @update
    def up_req_msgs():
      # Instruction memory request payload
      s.imem_req_msg.type_  @= b4( MemMsgType.READ )
      s.imem_req_msg.opaque @= zext( s.if_epoch, 8 )
      s.imem_req_msg.addr   @= s.immu.paddr & b64( 0xFFFFFFFFFFFFFFF8 )
      s.imem_req_msg.len    @= b3( 0 )
      s.imem_req_msg.data   @= b64( 0 )

      # Data memory request payload
      s.dmem_req_msg.opaque @= b8( 1 )
      if s.dmem_req_sel == b2( DMEM_SEL_PTW ):
        s.dmem_req_msg.type_ @= b4( MemMsgType.READ )
        s.dmem_req_msg.addr  @= s.ptw.mem_req_addr
        s.dmem_req_msg.len   @= b3( 0 )
        s.dmem_req_msg.data  @= b64( 0 )
      elif s.dmem_req_sel == b2( DMEM_SEL_AMO_WR ):
        s.dmem_req_msg.type_ @= b4( MemMsgType.WRITE )
        s.dmem_req_msg.addr  @= s.lsu_paddr_r
        s.dmem_req_msg.len   @= b3( 4 ) if s.ex_mem_is_w32 else b3( 0 )
        s.dmem_req_msg.data  @= s.amo.new_val
      else:
        s.dmem_req_msg.type_ @= (
          b4( MemMsgType.WRITE )
          if ( s.ex_mem_is_store | s.ex_mem_is_sc )
          else b4( MemMsgType.READ )
        )
        s.dmem_req_msg.addr  @= s.dmmu.paddr
        s.dmem_req_msg.len   @= s.mem_cur_len
        s.dmem_req_msg.data  @= s.mem_cur_wdata

    #---------------------------------------------------------------------
    # 4. Layer 4: Sequential Write Muxes (RF, CSR, PTW Start, BPU, Snoop)
    #---------------------------------------------------------------------

    @update
    def up_wr_muxes():
      # Integer & FP RF write ports
      s.xrf.wen[ 0 ]   @= s.wb_xrf_wen | s.id_csr_xrf_wen
      s.xrf.waddr[ 0 ] @= s.dec.rd if s.id_csr_xrf_wen else s.mem_wb_rd
      s.xrf.wdata[ 0 ] @= s.csr.rdata if s.id_csr_xrf_wen else s.wb_final_val

      s.frf.wen[ 0 ]   @= s.wb_frf_wen
      s.frf.waddr[ 0 ] @= s.mem_wb_rd
      s.frf.wdata[ 0 ] @= s.wb_final_val

      # CSR RMW wdata, trap_epc, trap_tval, and retire_cnt
      csr_op = s.rvc.inst_out[ 12:14 ]
      old_v  = s.csr.rdata
      if   csr_op == b2( 1 ): s.csr.wdata @= s.id_csr_src
      elif csr_op == b2( 2 ): s.csr.wdata @= old_v | s.id_csr_src
      else:                   s.csr.wdata @= old_v & ( ~s.id_csr_src )

      if   s.trap_epc_sel == b2( EPC_WB_PC      ): epc = s.mem_wb_pc
      elif s.trap_epc_sel == b2( EPC_ID_PC      ): epc = s.if_id_pc
      elif s.trap_epc_sel == b2( EPC_WB_NEXT_PC ): epc = s.mem_wb_next_pc
      else:                                        epc = s.arch_pc
      s.csr.trap_epc @= epc

      bad_tv = (
        zext( s.if_id_raw[ 0:16 ], 64 )
        if ( s.rvc.illegal | s.rvc.is_compressed )
        else zext( s.rvc.inst_out, 64 )
      )
      wb_tv = s.mem_wb_exc_tval if s.mem_wb_exc else s.mem_wb_vaddr
      if   s.trap_tval_sel == b3( TVAL_WB     ): tv = wb_tv
      elif s.trap_tval_sel == b3( TVAL_ID_EXC ): tv = s.if_id_exc_tval
      elif s.trap_tval_sel == b3( TVAL_ID_BAD ): tv = bad_tv
      elif s.trap_tval_sel == b3( TVAL_ID_PC  ): tv = s.if_id_pc
      else:                                      tv = b64( 0 )
      s.csr.trap_tval  @= tv
      s.csr.fflags_we  @= s.commit_wb_en & ( s.mem_wb_fflags != b5( 0 ) )
      s.csr.retire_cnt @= (
        b4( 1 ) if ( s.commit_wb_en | s.commit_id_en ) else b4( 0 )
      )

      # PTW launch mux (DTLB priority over ITLB)
      s.ptw.start @= s.ptw_start_dmem | s.ptw_start_imem
      if s.ptw_start_dmem == b1( 1 ):
        is_st_k = s.ex_mem_is_store | s.ex_mem_is_sc | s.ex_mem_is_amo
        s.ptw.vaddr       @= s.mem_cur_va
        s.ptw.access_kind @= (
          b2( MMU_ACCESS_STORE ) if is_st_k else b2( MMU_ACCESS_LOAD )
        )
        s.ptw.eff_priv    @= s.csr.dmem_eff_priv
      else:
        s.ptw.vaddr       @= s.if_va
        s.ptw.access_kind @= b2( MMU_ACCESS_FETCH )
        s.ptw.eff_priv    @= s.csr.priv_out

      # BPU training enable (only control-flow instructions)
      ex_is_ctrl = s.id_ex_is_br | s.id_ex_is_jal | s.id_ex_is_jalr
      s.bpu.upd_en[ 0 ] @= s.bpu_upd_en & ex_is_ctrl

      # I-Cache store-snoop address mux
      s.icache.snoop_paddr @= (
        s.lsu_paddr_r if s.ic_snoop_lsu_pa else s.dmmu.paddr
      )

    #---------------------------------------------------------------------
    # 5. Sequential Pipeline Registers
    #---------------------------------------------------------------------

    @update_ff
    def up_dpath_ff():
      if s.reset:
        init_pc = (
          s.reset_pc if s.reset_pc != b64( 0 )
          else b64( s.default_reset_pc )
        )
        s.arch_pc           <<= init_pc
        s.fetch_pc          <<= init_pc
        s.if_epoch          <<= b2( 0 )
        s.if_fill_paddr     <<= b64( 0 )
        s.if_lo16           <<= b16( 0 )
        s.lr_valid          <<= b1( 0 )
        s.lr_addr           <<= b64( 0 )
        s.if_id_pc          <<= b64( 0 )
        s.if_id_raw         <<= b32( 0 )
        s.if_id_pred_taken  <<= b1( 0 )
        s.if_id_pred_target <<= b64( 0 )
        s.if_id_ghr         <<= b6( 0 )
        s.if_id_ras_sp      <<= b3( 0 )
        s.if_id_exc         <<= b1( 0 )
        s.if_id_exc_cause   <<= b6( 0 )
        s.if_id_exc_tval    <<= b64( 0 )
        s.id_ex_pc          <<= b64( 0 )
        s.id_ex_raw         <<= b32( 0 )
        s.id_ex_is_rvc      <<= b1( 0 )
        s.id_ex_inst_len    <<= b64( 4 )
        s.id_ex_rs1         <<= b5( 0 )
        s.id_ex_rs2         <<= b5( 0 )
        s.id_ex_rs3         <<= b5( 0 )
        s.id_ex_rd          <<= b5( 0 )
        s.id_ex_use_rs1_x   <<= b1( 0 )
        s.id_ex_use_rs2_x   <<= b1( 0 )
        s.id_ex_use_rs1_f   <<= b1( 0 )
        s.id_ex_use_rs2_f   <<= b1( 0 )
        s.id_ex_use_rs3_f   <<= b1( 0 )
        s.id_ex_rs1_val     <<= b64( 0 )
        s.id_ex_rs2_val     <<= b64( 0 )
        s.id_ex_rs3_val     <<= b64( 0 )
        s.id_ex_imm         <<= b64( 0 )
        s.id_ex_alu_op      <<= b5( 0 )
        s.id_ex_alu_a_pc    <<= b1( 0 )
        s.id_ex_alu_b_imm   <<= b1( 0 )
        s.id_ex_we_x        <<= b1( 0 )
        s.id_ex_we_f        <<= b1( 0 )
        s.id_ex_is_br       <<= b1( 0 )
        s.id_ex_br_f3       <<= b3( 0 )
        s.id_ex_is_jal      <<= b1( 0 )
        s.id_ex_is_jalr     <<= b1( 0 )
        s.id_ex_br_type     <<= b2( 0 )
        s.id_ex_pred_taken  <<= b1( 0 )
        s.id_ex_pred_target <<= b64( 0 )
        s.id_ex_ghr         <<= b6( 0 )
        s.id_ex_ras_sp      <<= b3( 0 )
        s.id_ex_is_load     <<= b1( 0 )
        s.id_ex_is_store    <<= b1( 0 )
        s.id_ex_is_fp_mem   <<= b1( 0 )
        s.id_ex_mem_size    <<= b4( 8 )
        s.id_ex_mem_uns     <<= b1( 0 )
        s.id_ex_is_lr       <<= b1( 0 )
        s.id_ex_is_sc       <<= b1( 0 )
        s.id_ex_is_amo      <<= b1( 0 )
        s.id_ex_amo_op      <<= b5( 0 )
        s.id_ex_is_w32      <<= b1( 0 )
        s.id_ex_is_fpu      <<= b1( 0 )
        s.id_ex_fpu_op      <<= b5( 0 )
        s.id_ex_fpu_dbl     <<= b1( 0 )
        s.id_ex_fpu_rm      <<= b3( 0 )
        s.ex_fpu_res_r      <<= b64( 0 )
        s.ex_fpu_fflags_r   <<= b5( 0 )
        s.ex_mem_pc         <<= b64( 0 )
        s.ex_mem_next_pc    <<= b64( 0 )
        s.ex_mem_raw        <<= b32( 0 )
        s.ex_mem_is_rvc     <<= b1( 0 )
        s.ex_mem_rd         <<= b5( 0 )
        s.ex_mem_we_x       <<= b1( 0 )
        s.ex_mem_we_f       <<= b1( 0 )
        s.ex_mem_val        <<= b64( 0 )
        s.ex_mem_fflags     <<= b5( 0 )
        s.ex_mem_wdata      <<= b64( 0 )
        s.ex_mem_is_load    <<= b1( 0 )
        s.ex_mem_is_store   <<= b1( 0 )
        s.ex_mem_is_fp_mem  <<= b1( 0 )
        s.ex_mem_mem_size   <<= b4( 8 )
        s.ex_mem_mem_uns    <<= b1( 0 )
        s.ex_mem_split      <<= b1( 0 )
        s.ex_mem_is_lr      <<= b1( 0 )
        s.ex_mem_is_sc      <<= b1( 0 )
        s.ex_mem_is_amo     <<= b1( 0 )
        s.ex_mem_amo_op     <<= b5( 0 )
        s.ex_mem_is_w32     <<= b1( 0 )
        s.ex_mem_exc        <<= b1( 0 )
        s.ex_mem_exc_cause  <<= b6( 0 )
        s.ex_mem_exc_tval   <<= b64( 0 )
        s.lsu_byte_idx      <<= b4( 0 )
        s.lsu_rdata_acc     <<= b64( 0 )
        s.lsu_paddr_r       <<= b64( 0 )
        s.amo_old_r         <<= b64( 0 )
        s.mem_wb_pc         <<= b64( 0 )
        s.mem_wb_next_pc    <<= b64( 0 )
        s.mem_wb_raw        <<= b32( 0 )
        s.mem_wb_is_rvc     <<= b1( 0 )
        s.mem_wb_rd         <<= b5( 0 )
        s.mem_wb_we_x       <<= b1( 0 )
        s.mem_wb_we_f       <<= b1( 0 )
        s.mem_wb_val        <<= b64( 0 )
        s.mem_wb_fflags     <<= b5( 0 )
        s.mem_wb_wait_dmem  <<= b1( 0 )
        s.mem_wb_is_store   <<= b1( 0 )
        s.mem_wb_is_sc      <<= b1( 0 )
        s.mem_wb_is_lr      <<= b1( 0 )
        s.mem_wb_is_fp_mem  <<= b1( 0 )
        s.mem_wb_mem_size   <<= b4( 8 )
        s.mem_wb_mem_uns    <<= b1( 0 )
        s.mem_wb_vaddr      <<= b64( 0 )
        s.mem_wb_exc        <<= b1( 0 )
        s.mem_wb_exc_cause  <<= b6( 0 )
        s.mem_wb_exc_tval   <<= b64( 0 )
        s.commit_r          <<= b1( 0 )
        s.commit_pc_r       <<= b64( 0 )
        s.commit_inst_r     <<= b32( 0 )
      else:
        # Architectural PC & Redirect PC
        id_next_pc = s.if_id_pc + s.id_inst_len
        if s.redir_sel == b3( REDIR_TRAP ):
          s.arch_pc  <<= s.csr.trap_pc
          s.fetch_pc <<= s.csr.trap_pc
        elif s.redir_sel == b3( REDIR_MRET ):
          s.arch_pc  <<= s.csr.mret_pc
          s.fetch_pc <<= s.csr.mret_pc
        elif s.redir_sel == b3( REDIR_SRET ):
          s.arch_pc  <<= s.csr.sret_pc
          s.fetch_pc <<= s.csr.sret_pc
        elif s.redir_sel == b3( REDIR_ID_NEXT ):
          s.arch_pc  <<= id_next_pc
          s.fetch_pc <<= id_next_pc
        else:
          if s.arch_pc_wb_en == b1( 1 ):
            s.arch_pc <<= s.mem_wb_next_pc
          if s.ex_fire_mispred == b1( 1 ):
            s.fetch_pc <<= s.ex_actual_tgt
          elif s.fetch_pc_adv == b1( 1 ):
            s.fetch_pc <<= s.bpu.pred_target[ 0 ]

        # Epoch counter on full flush or branch misprediction
        if s.flush_all | s.ex_fire_mispred:
          s.if_epoch <<= s.if_epoch + b2( 1 )

        # LR/SC physical reservation
        if s.lr_clr_en == b1( 1 ):
          s.lr_valid <<= b1( 0 )
        elif s.lr_set_en == b1( 1 ):
          s.lr_valid <<= b1( 1 )
          s.lr_addr  <<= s.dmmu.paddr
        elif s.lr_clr_if_match == b1( 1 ):
          chk_pa = s.lsu_paddr_r if s.lr_clr_use_lsu_pa else s.dmmu.paddr
          if s.lr_valid & (
            ( s.lr_addr & b64( 0xFFFFFFFFFFFFFFF8 ) ) ==
            ( chk_pa    & b64( 0xFFFFFFFFFFFFFFF8 ) )
          ):
            s.lr_valid <<= b1( 0 )

        # LSU split / AMO datapath registers
        if s.flush_all | s.lsu_reset_split:
          s.lsu_byte_idx  <<= b4( 0 )
          s.lsu_rdata_acc <<= b64( 0 )
        elif s.lsu_split_step == b1( 1 ):
          s.lsu_rdata_acc <<= s.split_acc_next
          s.lsu_byte_idx  <<= s.lsu_byte_idx + b4( 1 )

        if s.lsu_latch_pa == b1( 1 ):
          s.lsu_paddr_r <<= s.dmmu.paddr
        if s.amo_latch_old == b1( 1 ):
          s.amo_old_r <<= s.dmem_resp_msg.data

        # MEM -> MEM/WB pipeline register
        if s.mem_wb_load_en == b1( 1 ):
          s.mem_wb_pc        <<= s.ex_mem_pc
          s.mem_wb_next_pc   <<= s.ex_mem_next_pc
          s.mem_wb_raw       <<= s.ex_mem_raw
          s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
          s.mem_wb_is_store  <<= s.ex_mem_is_store
          s.mem_wb_is_fp_mem <<= s.ex_mem_is_fp_mem
          s.mem_wb_mem_size  <<= s.ex_mem_mem_size
          s.mem_wb_mem_uns   <<= s.ex_mem_mem_uns
          s.mem_wb_fflags    <<= b5( 0 )

          if s.mem_wb_src == b3( 1 ):
            # DTLB PTW fault
            s.mem_wb_rd        <<= b5( 0 )
            s.mem_wb_we_x      <<= b1( 0 )
            s.mem_wb_we_f      <<= b1( 0 )
            s.mem_wb_val       <<= b64( 0 )
            s.mem_wb_wait_dmem <<= b1( 0 )
            s.mem_wb_is_sc     <<= s.ex_mem_is_sc
            s.mem_wb_is_lr     <<= s.ex_mem_is_lr
            s.mem_wb_vaddr     <<= s.ptw.fault_tval
            s.mem_wb_exc       <<= b1( 1 )
            s.mem_wb_exc_cause <<= s.ptw.fault_cause
            s.mem_wb_exc_tval  <<= s.ptw.fault_tval
          elif s.mem_wb_src == b3( 2 ):
            # Split load/store bus error
            s.mem_wb_rd        <<= b5( 0 )
            s.mem_wb_we_x      <<= b1( 0 )
            s.mem_wb_we_f      <<= b1( 0 )
            s.mem_wb_wait_dmem <<= b1( 0 )
            s.mem_wb_exc       <<= b1( 1 )
            s.mem_wb_exc_cause <<= (
              b6( CAUSE_STORE_ACCESS_FAULT ) if s.ex_mem_is_store
              else b6( CAUSE_LOAD_ACCESS_FAULT )
            )
            s.mem_wb_exc_tval  <<= s.mem_cur_va
          elif s.mem_wb_src == b3( 3 ):
            # Split load/store complete
            s.mem_wb_rd        <<= s.ex_mem_rd
            s.mem_wb_we_x      <<= s.ex_mem_we_x
            s.mem_wb_we_f      <<= s.ex_mem_we_f
            s.mem_wb_val       <<= (
              s.split_acc_next if s.ex_mem_is_store else s.split_ld_align.out
            )
            s.mem_wb_wait_dmem <<= b1( 0 )
            s.mem_wb_is_sc     <<= b1( 0 )
            s.mem_wb_is_lr     <<= b1( 0 )
            s.mem_wb_vaddr     <<= s.ex_mem_val
            s.mem_wb_exc       <<= b1( 0 )
          elif ( s.mem_wb_src == b3( 4 ) ) | ( s.mem_wb_src == b3( 5 ) ):
            # AMO read or write bus error
            s.mem_wb_rd        <<= b5( 0 )
            s.mem_wb_we_x      <<= b1( 0 )
            s.mem_wb_we_f      <<= b1( 0 )
            s.mem_wb_wait_dmem <<= b1( 0 )
            s.mem_wb_exc       <<= b1( 1 )
            s.mem_wb_exc_cause <<= b6( CAUSE_STORE_ACCESS_FAULT )
            s.mem_wb_exc_tval  <<= s.ex_mem_val
          elif s.mem_wb_src == b3( 6 ):
            # AMO write complete
            s.mem_wb_rd        <<= s.ex_mem_rd
            s.mem_wb_we_x      <<= s.ex_mem_we_x
            s.mem_wb_we_f      <<= b1( 0 )
            s.mem_wb_val       <<= (
              sext( s.amo_old_r[ 0:32 ], 64 ) if s.ex_mem_is_w32
              else s.amo_old_r
            )
            s.mem_wb_wait_dmem <<= b1( 0 )
            s.mem_wb_is_store  <<= b1( 0 )
            s.mem_wb_is_sc     <<= b1( 0 )
            s.mem_wb_is_lr     <<= b1( 0 )
            s.mem_wb_is_fp_mem <<= b1( 0 )
            s.mem_wb_mem_uns   <<= b1( 0 )
            s.mem_wb_vaddr     <<= s.ex_mem_val
            s.mem_wb_exc       <<= b1( 0 )
          else:
            # Fast-path MEM -> WB advance
            mem_op_now = ( ~s.ex_mem_exc ) & (
              s.ex_mem_is_load | s.ex_mem_is_store |
              s.ex_mem_is_lr   | s.ex_mem_is_sc    | s.ex_mem_is_amo
            )
            is_st_k = s.ex_mem_is_store | s.ex_mem_is_sc | s.ex_mem_is_amo
            s.mem_wb_rd    <<= s.ex_mem_rd
            s.mem_wb_we_x  <<= s.ex_mem_we_x
            s.mem_wb_we_f  <<= s.ex_mem_we_f
            s.mem_wb_is_sc <<= s.ex_mem_is_sc
            s.mem_wb_is_lr <<= s.ex_mem_is_lr
            s.mem_wb_vaddr <<= s.ex_mem_val
            if s.ex_mem_exc == b1( 1 ):
              s.mem_wb_val       <<= s.ex_mem_val
              s.mem_wb_wait_dmem <<= b1( 0 )
              s.mem_wb_exc       <<= b1( 1 )
              s.mem_wb_exc_cause <<= s.ex_mem_exc_cause
              s.mem_wb_exc_tval  <<= s.ex_mem_exc_tval
            elif mem_op_now & s.dmmu.fault:
              s.mem_wb_val       <<= s.ex_mem_val
              s.mem_wb_wait_dmem <<= b1( 0 )
              s.mem_wb_exc       <<= b1( 1 )
              s.mem_wb_exc_cause <<= (
                b6( CAUSE_STORE_PAGE_FAULT ) if is_st_k
                else b6( CAUSE_LOAD_PAGE_FAULT )
              )
              s.mem_wb_exc_tval  <<= s.mem_cur_va
            elif mem_op_now & s.mem_sc_fail:
              s.mem_wb_val       <<= b64( 1 )
              s.mem_wb_wait_dmem <<= b1( 0 )
              s.mem_wb_exc       <<= b1( 0 )
            elif mem_op_now == b1( 1 ):
              s.mem_wb_val       <<= s.ex_mem_val
              s.mem_wb_wait_dmem <<= b1( 1 )
              s.mem_wb_exc       <<= b1( 0 )
            else:
              s.mem_wb_val       <<= s.ex_mem_val
              s.mem_wb_fflags    <<= s.ex_mem_fflags
              s.mem_wb_wait_dmem <<= b1( 0 )
              s.mem_wb_exc       <<= b1( 0 )

        # EX -> EX/MEM pipeline register & FPU result capture
        if s.ex_fpu_cap_en == b1( 1 ):
          s.ex_fpu_res_r    <<= s.fpu.out
          s.ex_fpu_fflags_r <<= s.fpu.fflags

        if s.ex_mem_load_en == b1( 1 ):
          amo_mis   = ( s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo ) & \
                      s.ex_align_chk.misaligned
          mem_split = ( s.id_ex_is_load | s.id_ex_is_store ) & \
                      s.ex_align_chk.misaligned

          s.ex_mem_pc        <<= s.id_ex_pc
          s.ex_mem_next_pc   <<= s.ex_actual_tgt
          s.ex_mem_raw       <<= s.id_ex_raw
          s.ex_mem_is_rvc    <<= s.id_ex_is_rvc
          s.ex_mem_rd        <<= s.id_ex_rd
          s.ex_mem_we_x      <<= s.id_ex_we_x
          s.ex_mem_we_f      <<= s.id_ex_we_f
          s.ex_mem_val       <<= s.ex_val_w
          s.ex_mem_fflags    <<= s.ex_fflags_w
          s.ex_mem_wdata     <<= s.ex_rs2_fwd
          s.ex_mem_is_load   <<= s.id_ex_is_load
          s.ex_mem_is_store  <<= s.id_ex_is_store
          s.ex_mem_is_fp_mem <<= s.id_ex_is_fp_mem
          s.ex_mem_mem_size  <<= s.id_ex_mem_size
          s.ex_mem_mem_uns   <<= s.id_ex_mem_uns
          s.ex_mem_split     <<= mem_split
          s.ex_mem_is_lr     <<= s.id_ex_is_lr
          s.ex_mem_is_sc     <<= s.id_ex_is_sc
          s.ex_mem_is_amo    <<= s.id_ex_is_amo
          s.ex_mem_amo_op    <<= s.id_ex_amo_op
          s.ex_mem_is_w32    <<= s.id_ex_is_w32
          s.ex_mem_exc       <<= amo_mis
          s.ex_mem_exc_cause <<= (
            b6( CAUSE_LOAD_MISALIGNED ) if s.id_ex_is_lr
            else b6( CAUSE_STORE_MISALIGNED )
          )
          s.ex_mem_exc_tval  <<= s.ex_val_w

        # ID -> ID/EX pipeline register (capture bypass operands on stall)
        if s.id_ex_load_en == b1( 1 ):
          s.id_ex_pc          <<= s.if_id_pc
          s.id_ex_raw         <<= s.if_id_raw
          s.id_ex_is_rvc      <<= s.rvc.is_compressed
          s.id_ex_inst_len    <<= s.id_inst_len
          s.id_ex_rs1         <<= s.dec.rs1
          s.id_ex_rs2         <<= s.dec.rs2
          s.id_ex_rs3         <<= s.dec.rs3
          s.id_ex_rd          <<= s.dec.rd
          s.id_ex_use_rs1_x   <<= s.dec.use_rs1_x
          s.id_ex_use_rs2_x   <<= s.dec.use_rs2_x
          s.id_ex_use_rs1_f   <<= s.dec.use_rs1_f
          s.id_ex_use_rs2_f   <<= s.dec.use_rs2_f
          s.id_ex_use_rs3_f   <<= s.dec.use_rs3_f
          s.id_ex_rs1_val     <<= s.id_rs1_val
          s.id_ex_rs2_val     <<= s.id_rs2_val
          s.id_ex_rs3_val     <<= s.id_rs3_val
          s.id_ex_imm         <<= s.dec.imm
          s.id_ex_alu_op      <<= s.dec.alu_op
          s.id_ex_alu_a_pc    <<= s.dec.alu_a_pc
          s.id_ex_alu_b_imm   <<= s.dec.alu_b_imm
          s.id_ex_we_x        <<= s.dec.we_x
          s.id_ex_we_f        <<= s.dec.we_f
          s.id_ex_is_br       <<= s.dec.is_br
          s.id_ex_br_f3       <<= s.dec.br_f3
          s.id_ex_is_jal      <<= s.dec.is_jal
          s.id_ex_is_jalr     <<= s.dec.is_jalr
          s.id_ex_br_type     <<= s.dec.br_type
          s.id_ex_pred_taken  <<= s.if_id_pred_taken
          s.id_ex_pred_target <<= s.if_id_pred_target
          s.id_ex_ghr         <<= s.if_id_ghr
          s.id_ex_ras_sp      <<= s.if_id_ras_sp
          s.id_ex_is_load     <<= s.dec.is_load
          s.id_ex_is_store    <<= s.dec.is_store
          s.id_ex_is_fp_mem   <<= s.dec.is_fp_mem
          s.id_ex_mem_size    <<= s.dec.mem_size
          s.id_ex_mem_uns     <<= s.dec.mem_uns
          s.id_ex_is_lr       <<= s.dec.is_lr
          s.id_ex_is_sc       <<= s.dec.is_sc
          s.id_ex_is_amo      <<= s.dec.is_amo
          s.id_ex_amo_op      <<= s.dec.amo_op
          s.id_ex_is_w32      <<= s.dec.is_w32
          s.id_ex_is_fpu      <<= s.dec.is_fpu
          s.id_ex_fpu_op      <<= s.dec.fpu_op
          s.id_ex_fpu_dbl     <<= s.dec.fpu_dbl
          s.id_ex_fpu_rm      <<= s.dec.fpu_rm
        elif s.id_ex_hold_fwd == b1( 1 ):
          s.id_ex_rs1_val <<= s.ex_rs1_fwd
          s.id_ex_rs2_val <<= s.ex_rs2_fwd
          s.id_ex_rs3_val <<= s.ex_rs3_fwd

        # IF -> IF/ID pipeline register & fetch latches
        if s.if_latch_fill_pa == b1( 1 ):
          s.if_fill_paddr <<= s.immu.paddr & b64( 0xFFFFFFFFFFFFFFF8 )
        if s.if_latch_lo16 == b1( 1 ):
          s.if_lo16 <<= s.if_lo16_w

        if s.if_id_load_en == b1( 1 ):
          s.if_id_pc <<= s.fetch_pc
          if s.if_id_load_exc == b1( 1 ):
            s.if_id_raw         <<= b32( 0 )
            s.if_id_pred_taken  <<= b1( 0 )
            s.if_id_pred_target <<= s.fetch_pc
            s.if_id_ghr         <<= s.bpu.ghr_out
            s.if_id_ras_sp      <<= s.bpu.ras_sp_out
            s.if_id_exc         <<= b1( 1 )
            if s.if_id_exc_src == b2( 0 ):
              s.if_id_exc_cause <<= s.ptw.fault_cause
              s.if_id_exc_tval  <<= s.ptw.fault_tval
            elif s.if_id_exc_src == b2( 1 ):
              s.if_id_exc_cause <<= b6( CAUSE_INST_ACCESS_FAULT )
              s.if_id_exc_tval  <<= s.if_va
            else:
              s.if_id_exc_cause <<= b6( CAUSE_INST_PAGE_FAULT )
              s.if_id_exc_tval  <<= s.if_va
          else:
            s.if_id_raw         <<= s.if_raw32_w
            s.if_id_pred_taken  <<= s.bpu.pred_taken[ 0 ]
            s.if_id_pred_target <<= s.bpu.pred_target[ 0 ]
            s.if_id_ghr         <<= s.bpu.pred_ghr_snap[ 0 ]
            s.if_id_ras_sp      <<= s.bpu.pred_rsp_snap[ 0 ]
            s.if_id_exc         <<= b1( 0 )

        # Commit strobe & trace metadata
        if s.commit_wb_en == b1( 1 ):
          s.commit_r      <<= b1( 1 )
          s.commit_pc_r   <<= s.mem_wb_pc
          s.commit_inst_r <<= (
            zext( s.mem_wb_raw[ 0:16 ], 32 ) if s.mem_wb_is_rvc
            else s.mem_wb_raw
          )
        elif s.commit_id_en == b1( 1 ):
          s.commit_r      <<= b1( 1 )
          s.commit_pc_r   <<= s.if_id_pc
          s.commit_inst_r <<= (
            zext( s.if_id_raw[ 0:16 ], 32 ) if s.rvc.is_compressed
            else s.rvc.inst_out
          )
        else:
          s.commit_r <<= b1( 0 )
