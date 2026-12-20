"""
==========================================================================
OooLsuUnit.py
==========================================================================
Out-of-Order Load/Store Unit, Data MMU/PTW, Store Queue, Head-Serialized
Misaligned Split & RV64A AMO Engine, and `dmem` Bus Arbiter for `OooProc`.

Structurally composes:
  - `Sv39Tlb` + `Sv39PermCheck`: Data TLB & Sv39 permission checker.
  - `Sv39Ptw`: Shared 3-level Sv39 hardware Page Table Walker (serving
    head split/AMO, speculative IQ memory ops, and instruction fetch).
  - `StoreQueue( width=W, sq_size=8, rob_size=32 )`: Circular store queue
    with same-doubleword Store-to-Load Forwarding (STLF).
  - `AmoAlu`: RV64A 32/64-bit atomic read-modify-write ALU.
  - `LoadAlign` (x3) + `AddrAlignCheck`: Subword alignment & formatting.

Combinational blocks are strictly separated so:
  - Layer 0 (`up_lsu_status`): Registered `head_state`, `dmem_owner`,
    `ptw.busy`, and `sq` pointers — zero combinational inputs.
  - `up_dmem_req` NEVER reads `dmem_req_rdy` (`up_dmem_fire` is separate).
  - `up_ptw_resp_ifc` is separate from `up_dmem_req`.
  - `ptw.kill` uses `flush_pre` (never `ptw_head_fault`) to avoid any
    cycle through `Sv39Ptw.up_resp`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType

from ....isa.defs import (
  CAUSE_LOAD_ACCESS_FAULT,
  CAUSE_LOAD_PAGE_FAULT,
  CAUSE_STORE_ACCESS_FAULT,
  CAUSE_STORE_PAGE_FAULT,
  MMU_ACCESS_FETCH,
  MMU_ACCESS_LOAD,
  MMU_ACCESS_STORE,
)
from ....structures.StoreQueue import StoreQueue
from ....units.AmoAlu import AmoAlu
from ....units.MemAlign import AddrAlignCheck, LoadAlign
from ....units.Sv39PermCheck import Sv39PermCheck
from ....units.Sv39Ptw import PTW_IDLE, PTW_REQ, PTW_WAIT, Sv39Ptw
from ....units.Sv39Tlb import Sv39Tlb

#-------------------------------------------------------------------------
# OOO LSU Bus Owner, MMIO Range & Head Engine State Constants
#-------------------------------------------------------------------------

MMIO_LO = 0x00011000
MMIO_HI = 0x80000000

DM_NONE      = 0
DM_PTW       = 1
DM_COMMIT_ST = 2
DM_SPEC_LD   = 3
DM_SPLIT     = 4
DM_AMO_RD    = 5
DM_AMO_WR    = 6

HEAD_IDLE        = 0
HEAD_SPLIT_XLATE = 1
HEAD_SPLIT_WAIT  = 2
HEAD_AMO_XLATE   = 3
HEAD_AMO_RD_WAIT = 4
HEAD_AMO_WR_REQ  = 5
HEAD_AMO_WR_WAIT = 6

#-------------------------------------------------------------------------
# OooLsuUnit
#-------------------------------------------------------------------------

class OooLsuUnit( Component ):

  def construct(
    s,
    width    : int = 5,
    rob_size : int = 32,
    sq_size  : int = 8,
    iq_size  : int = 16,
  ):
    assert 1 <= width <= 8
    rob_bits    = rob_size.bit_length() - 1
    sq_idx_bits = sq_size.bit_length() - 1
    sq_cnt_bits = sq_size.bit_length()
    iq_idx_bits = iq_size.bit_length() - 1

    RobTagT = mk_bits( rob_bits )
    SqIdxT  = mk_bits( sq_idx_bits )
    SqCntT  = mk_bits( sq_cnt_bits )
    IqIdxT  = mk_bits( iq_idx_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Architectural CSR / privilege context
    s.priv             = InPort ( Bits2  )
    s.dmem_eff_priv    = InPort ( Bits2  )
    s.satp             = InPort ( Bits64 )
    s.mstatus          = InPort ( Bits64 )

    # Pipeline control & flush/squash signals
    s.rob_head         = InPort ( RobTagT )
    s.commit_trap      = InPort ( Bits1   )
    s.take_irq         = InPort ( Bits1   )
    s.exec_serial      = InPort ( Bits1   )
    s.launch_amo       = InPort ( Bits1   )
    s.launch_amo_ok    = InPort ( Bits1   )
    s.wfi_stall        = InPort ( Bits1   )
    s.flush_pre        = InPort ( Bits1   )
    s.flush_all        = InPort ( Bits1   )
    s.flush_tlb        = InPort ( Bits1   )
    s.lr_clear_ctrl    = InPort ( Bits1   )
    s.br_mispred       = InPort ( Bits1   )
    s.br_mispred_rob   = InPort ( RobTagT )

    # Selected Memory IQ entry (from IssueQueue)
    s.sel_mem_v        = InPort ( Bits1   )
    s.sel_mem_iq       = InPort ( IqIdxT  )
    s.sel_mem_rob      = InPort ( RobTagT )
    s.sel_mem_imm      = InPort ( Bits64  )
    s.sel_mem_is_store = InPort ( Bits1   )
    s.sel_mem_is_fp    = InPort ( Bits1   )
    s.sel_mem_size     = InPort ( Bits4   )
    s.sel_mem_uns      = InPort ( Bits1   )
    s.sel_mem_sq_idx   = InPort ( SqIdxT  )
    s.sel_mem_s1_val   = InPort ( Bits64  )
    s.sel_mem_s2_val   = InPort ( Bits64  )

    # ROB head-action & commit-store handshakes
    s.st_head_issue    = InPort ( Bits1   )
    s.st_head_done     = InPort ( Bits1   )
    s.head_split_start = InPort ( Bits1   )
    s.rob_head_vaddr   = InPort ( Bits64  )
    s.rob_head_wdata   = InPort ( Bits64  )
    s.rob_head_size    = InPort ( Bits4   )
    s.rob_head_is_st   = InPort ( Bits1   )
    s.rob_head_is_fp   = InPort ( Bits1   )
    s.rob_head_is_uns  = InPort ( Bits1   )
    s.rob_head_rd      = InPort ( Bits5   )
    s.rob_head_pc      = InPort ( Bits64  )
    s.rob_head_next_pc = InPort ( Bits64  )
    s.rob_head_raw     = InPort ( Bits32  )
    s.rob_head_is_rvc  = InPort ( Bits1   )

    # Serialized lane-0 AMO launch payload (from DecodeRenameUnit + ARF)
    s.amo_vaddr        = InPort ( Bits64  )
    s.amo_wdata        = InPort ( Bits64  )
    s.amo_size         = InPort ( Bits4   )
    s.amo_is_lr        = InPort ( Bits1   )
    s.amo_is_sc        = InPort ( Bits1   )
    s.amo_is_amo       = InPort ( Bits1   )
    s.amo_op           = InPort ( Bits5   )
    s.amo_is_w32       = InPort ( Bits1   )
    s.amo_rd           = InPort ( Bits5   )
    s.amo_pc           = InPort ( Bits64  )
    s.amo_next_pc      = InPort ( Bits64  )
    s.amo_raw          = InPort ( Bits32  )
    s.amo_is_rvc       = InPort ( Bits1   )

    # W-wide SQ dispatch allocation (from DecodeRenameUnit)
    s.disp_en          = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.disp_is_store    = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.disp_rob         = [ InPort ( RobTagT ) for _ in range( width ) ]
    s.disp_size        = [ InPort ( Bits4   ) for _ in range( width ) ]

    # Front-end ITLB miss info (for shared PTW)
    s.f2d_cnt          = InPort ( Bits4   )
    s.if_exc_hold      = InPort ( Bits1   )
    s.if_wait_imem     = InPort ( Bits1   )
    s.if_fault         = InPort ( Bits1   )
    s.if_need_walk     = InPort ( Bits1   )
    s.if_va            = InPort ( Bits64  )

    # Data memory channel
    s.dmem_req_val     = OutPort( Bits1   )
    s.dmem_req_rdy     = InPort ( Bits1   )
    s.dmem_req_type    = OutPort( Bits4   )
    s.dmem_req_addr    = OutPort( Bits64  )
    s.dmem_req_len     = OutPort( Bits3   )
    s.dmem_req_data    = OutPort( Bits64  )
    s.dmem_resp_val    = InPort ( Bits1   )
    s.dmem_resp_data   = InPort ( Bits64  )
    s.dmem_resp_err    = InPort ( Bits1   )

    # Layer-0 registered status & SQ exports
    s.head_state_out        = OutPort( Bits3   )
    s.head_idle_out         = OutPort( Bits1   )
    s.dmem_owner_out        = OutPort( Bits3   )
    s.dmem_is_commit_st_out = OutPort( Bits1   )
    s.ptw_busy_out          = OutPort( Bits1   )
    s.sq_head_vaddr_out     = OutPort( Bits64  )
    s.sq_tail_out           = OutPort( SqIdxT  )
    s.sq_next_cnt_out       = OutPort( SqCntT  )
    s.sq_has_unr_st         = OutPort( Bits1   )
    s.sq_oldest_unr_st_age  = OutPort( RobTagT )

    # Speculative Load CDB & STLF CDB outputs
    s.lsu_resp_cdb_v   = OutPort( Bits1   )
    s.lsu_resp_cdb_rob = OutPort( RobTagT )
    s.lsu_resp_cdb_val = OutPort( Bits64  )
    s.lsu_resp_exc     = OutPort( Bits1   )
    s.lsu_resp_exc_c   = OutPort( Bits6   )
    s.lsu_resp_exc_tv  = OutPort( Bits64  )

    s.lsu_fwd_cdb_v    = OutPort( Bits1   )
    s.lsu_fwd_cdb_rob  = OutPort( RobTagT )
    s.lsu_fwd_cdb_val  = OutPort( Bits64  )

    # IQ/ROB LSU completion & deallocation outputs
    s.st_agu_fire      = OutPort( Bits1   )
    s.mem_iq_mis_fire  = OutPort( Bits1   )
    s.mem_iq_flt_fire  = OutPort( Bits1   )
    s.mem_iq_va_out    = OutPort( Bits64  )
    s.mem_iq_flt_cause = OutPort( Bits6   )
    s.mem_dealloc_en   = OutPort( Bits1   )

    # PTW refill, IQ fault, head fault & ITLB fault outputs
    s.itlb_refill_en    = OutPort( Bits1   )
    s.itlb_refill_vpn   = OutPort( Bits27  )
    s.itlb_refill_asid  = OutPort( Bits16  )
    s.itlb_refill_ppn   = OutPort( Bits44  )
    s.itlb_refill_flags = OutPort( Bits8   )
    s.itlb_refill_level = OutPort( Bits2   )

    s.ptw_imem_fault   = OutPort( Bits1   )
    s.ptw_iq_flt_v     = OutPort( Bits1   )
    s.ptw_iq_flt_rob   = OutPort( RobTagT )
    s.ptw_iq_flt_iq    = OutPort( IqIdxT  )
    s.ptw_head_fault   = OutPort( Bits1   )
    s.ptw_head_epc     = OutPort( Bits64  )
    s.ptw_fault_cause  = OutPort( Bits6   )
    s.ptw_fault_tval   = OutPort( Bits64  )

    # Head-serialized split / AMO trap & retire outputs (to Commit/ROB/IQ)
    s.head_trap_en        = OutPort( Bits1   )
    s.head_trap_epc       = OutPort( Bits64  )
    s.head_trap_cause     = OutPort( Bits6   )
    s.head_trap_tval      = OutPort( Bits64  )

    s.head_retire_en      = OutPort( Bits1   )
    s.head_pop_one        = OutPort( Bits1   )
    s.head_pop_ld         = OutPort( Bits1   )
    s.head_retire_is_st   = OutPort( Bits1   )
    s.head_retire_is_fp   = OutPort( Bits1   )
    s.head_retire_rd      = OutPort( Bits5   )
    s.head_retire_val     = OutPort( Bits64  )
    s.head_retire_pc      = OutPort( Bits64  )
    s.head_retire_next_pc = OutPort( Bits64  )
    s.head_retire_raw     = OutPort( Bits32  )
    s.head_retire_is_rvc  = OutPort( Bits1   )

    # I-cache store snoop output (to FetchFrontend)
    s.ic_snoop_en      = OutPort( Bits1   )
    s.ic_snoop_paddr   = OutPort( Bits64  )

    #---------------------------------------------------------------------
    # Submodules
    #---------------------------------------------------------------------

    s.dtlb         = Sv39Tlb()
    s.dperm        = Sv39PermCheck()
    s.ptw          = Sv39Ptw()
    s.sq           = StoreQueue(
      width=width, sq_size=sq_size, rob_size=rob_size,
    )
    s.amo_alu      = AmoAlu()
    s.ld_align_rsp = LoadAlign()
    s.ld_align_fwd = LoadAlign()
    s.ld_align_spl = LoadAlign()
    s.addr_chk     = AddrAlignCheck()

    # Direct structural wiring
    s.dtlb.flush_all      //= s.flush_tlb
    s.dperm.tlb_hit       //= s.dtlb.hit
    s.dperm.tlb_ppn       //= s.dtlb.hit_ppn
    s.dperm.tlb_flags     //= s.dtlb.hit_flags
    s.dperm.tlb_level     //= s.dtlb.hit_level

    s.sq.rob_head         //= s.rob_head
    s.sq.flush            //= s.flush_all
    s.sq.squash_en        //= s.br_mispred
    s.sq.squash_rob       //= s.br_mispred_rob
    for k in range( width ):
      s.sq.disp_en[ k ]       //= s.disp_en[ k ]
      s.sq.disp_is_store[ k ] //= s.disp_is_store[ k ]
      s.sq.disp_rob[ k ]      //= s.disp_rob[ k ]
      s.sq.disp_size[ k ]     //= s.disp_size[ k ]

    s.sq_head_vaddr_out    //= s.sq.head_vaddr
    s.sq_tail_out          //= s.sq.tail
    s.sq_next_cnt_out      //= s.sq.next_cnt
    s.sq_has_unr_st        //= s.sq.has_unr_st
    s.sq_oldest_unr_st_age //= s.sq.oldest_unr_st_age

    s.itlb_refill_vpn   //= s.ptw.refill_vpn
    s.itlb_refill_asid  //= s.ptw.refill_asid
    s.itlb_refill_ppn   //= s.ptw.refill_ppn
    s.itlb_refill_flags //= s.ptw.refill_flags
    s.itlb_refill_level //= s.ptw.refill_level
    s.dtlb.refill_vpn   //= s.ptw.refill_vpn
    s.dtlb.refill_asid  //= s.ptw.refill_asid
    s.dtlb.refill_ppn   //= s.ptw.refill_ppn
    s.dtlb.refill_flags //= s.ptw.refill_flags
    s.dtlb.refill_level //= s.ptw.refill_level

    #---------------------------------------------------------------------
    # Internal Registers & Wires
    #---------------------------------------------------------------------

    s.dmem_owner     = Wire( Bits3   )
    s.dmem_ld_rob    = Wire( RobTagT )
    s.dmem_ld_vaddr  = Wire( Bits64  )
    s.dmem_ld_size   = Wire( Bits4   )
    s.dmem_ld_uns    = Wire( Bits1   )
    s.dmem_ld_fp     = Wire( Bits1   )
    s.dmem_ld_killed = Wire( Bits1   )

    s.ptw_for_dmem   = Wire( Bits1   )
    s.ptw_is_iq_mem  = Wire( Bits1   )
    s.ptw_rob        = Wire( RobTagT )
    s.ptw_iq_idx     = Wire( IqIdxT  )
    s.ptw_sq_idx     = Wire( SqIdxT  )
    s.ptw_is_st_op   = Wire( Bits1   )

    s.head_state     = Wire( Bits3   )
    s.head_vaddr     = Wire( Bits64  )
    s.head_wdata     = Wire( Bits64  )
    s.head_rdata_acc = Wire( Bits64  )
    s.head_paddr     = Wire( Bits64  )
    s.head_size      = Wire( Bits4   )
    s.head_byte_idx  = Wire( Bits4   )
    s.head_is_store  = Wire( Bits1   )
    s.head_is_fp     = Wire( Bits1   )
    s.head_is_uns    = Wire( Bits1   )
    s.head_is_lr     = Wire( Bits1   )
    s.head_is_sc     = Wire( Bits1   )
    s.head_is_amo    = Wire( Bits1   )
    s.head_amo_op    = Wire( Bits5   )
    s.head_is_w32    = Wire( Bits1   )
    s.head_rd        = Wire( Bits5   )
    s.head_pc        = Wire( Bits64  )
    s.head_next_pc   = Wire( Bits64  )
    s.head_raw       = Wire( Bits32  )
    s.head_is_rvc    = Wire( Bits1   )
    s.head_amo_old   = Wire( Bits64  )

    s.lr_valid       = Wire( Bits1   )
    s.lr_addr        = Wire( Bits64  )

    # Internal combinational wires
    s.mem_cur_va_w      = Wire( Bits64 )
    s.mem_is_st_k_w     = Wire( Bits1  )
    s.mem_iq_need_ptw_w = Wire( Bits1  )
    s.ld_can_issue_w    = Wire( Bits1  )
    s.head_sc_fail_w    = Wire( Bits1  )
    s.dmem_req_pre_w    = Wire( Bits3  )
    s.dmem_req_kind_w   = Wire( Bits3  )
    s.dmem_owner_next_w = Wire( Bits3  )
    s.ptw_start_dmem_w  = Wire( Bits1  )
    s.ptw_start_imem_w  = Wire( Bits1  )
    s.spl_acc_w         = Wire( Bits64 )

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered Status & AMO ALU Drive (Zero Comb Inputs)
    #---------------------------------------------------------------------

    @update
    def up_lsu_status():
      s.head_state_out        @= s.head_state
      s.head_idle_out         @= (
        b1( 1 ) if s.head_state == b3( HEAD_IDLE ) else b1( 0 )
      )
      s.dmem_owner_out        @= s.dmem_owner
      s.dmem_is_commit_st_out @= (
        b1( 1 ) if s.dmem_owner == b3( DM_COMMIT_ST ) else b1( 0 )
      )
      s.ptw_busy_out          @= s.ptw.busy

      s.amo_alu.old_val       @= s.head_amo_old
      s.amo_alu.src_val       @= s.head_wdata
      s.amo_alu.amo_op        @= s.head_amo_op
      s.amo_alu.is_w32        @= s.head_is_w32

    #---------------------------------------------------------------------
    # 1A. Layer-1 DTLB, Alignment & Speculative Load Response CDB
    #---------------------------------------------------------------------

    @update
    def up_dtlb_and_resp():
      iq_va = s.sel_mem_s1_val + s.sel_mem_imm
      s.mem_iq_va_out @= iq_va
      s.addr_chk.addr @= iq_va
      s.addr_chk.size @= s.sel_mem_size

      if s.head_state == b3( HEAD_SPLIT_XLATE ):
        dva   = s.head_vaddr + zext( s.head_byte_idx, 64 )
        d_stk = s.head_is_store
      elif s.head_state == b3( HEAD_AMO_XLATE ):
        dva   = s.head_vaddr
        d_stk = s.head_is_sc | s.head_is_amo
      else:
        dva   = iq_va
        d_stk = s.sel_mem_is_store if s.sel_mem_v == b1( 1 ) else b1( 0 )

      s.mem_cur_va_w      @= dva
      s.mem_is_st_k_w     @= d_stk
      s.dtlb.lookup_vpn   @= dva[ 12:39 ]
      s.dtlb.lookup_asid  @= s.satp[ 44:60 ]
      s.dperm.vaddr       @= dva
      s.dperm.access_kind @= (
        b2( MMU_ACCESS_STORE ) if d_stk == b1( 1 ) else b2( MMU_ACCESS_LOAD )
      )
      s.dperm.eff_priv    @= s.dmem_eff_priv
      s.dperm.satp        @= s.satp
      s.dperm.mstatus     @= s.mstatus

      # Returning speculative load response formatting
      s.ld_align_rsp.raw_data @= s.dmem_resp_data
      s.ld_align_rsp.size     @= s.dmem_ld_size
      s.ld_align_rsp.is_uns   @= s.dmem_ld_uns
      s.ld_align_rsp.is_fp    @= s.dmem_ld_fp

      lr_ok  = (
        ( s.dmem_owner == b3( DM_SPEC_LD ) ) &
        s.dmem_resp_val & ( ~s.dmem_ld_killed )
      )
      s.lsu_resp_cdb_v   @= lr_ok & ( ~s.dmem_resp_err )
      s.lsu_resp_cdb_rob @= s.dmem_ld_rob
      s.lsu_resp_cdb_val @= s.ld_align_rsp.out
      s.lsu_resp_exc     @= lr_ok & s.dmem_resp_err
      s.lsu_resp_exc_c   @= b6( CAUSE_LOAD_ACCESS_FAULT )
      s.lsu_resp_exc_tv  @= s.dmem_ld_vaddr

    #---------------------------------------------------------------------
    # 1B. PTW Memory Response Interface (Isolated from up_dmem_req!)
    #---------------------------------------------------------------------

    @update
    def up_ptw_resp_ifc():
      s.ptw.mem_resp_val  @= (
        ( s.dmem_owner == b3( DM_PTW ) ) & s.dmem_resp_val
      )
      s.ptw.mem_resp_data @= s.dmem_resp_data
      s.ptw.mem_resp_err  @= s.dmem_resp_err

    #---------------------------------------------------------------------
    # 2A. Out-of-Order Load Disambiguation, STLF & Store-AGU Signals
    #---------------------------------------------------------------------

    @update
    def up_lsu_disambig():
      iq_m_ok = (
        s.sel_mem_v &
        ( s.head_state == b3( HEAD_IDLE ) ) &
        ( ~s.ptw.busy )
      )
      m_mis   = s.addr_chk.misaligned
      m_is_st = s.sel_mem_is_store
      m_pa    = s.dperm.paddr
      is_mmio = ( m_pa >= b64( MMIO_LO ) ) & ( m_pa < b64( MMIO_HI ) )

      ld_q_en = iq_m_ok & ( ~m_is_st ) & ( ~m_mis ) & s.dperm.tlb_ok
      s.sq.ld_query_en @= ld_q_en
      s.sq.ld_rob      @= s.sel_mem_rob
      s.sq.ld_paddr    @= m_pa
      s.sq.ld_size     @= s.sel_mem_size
      s.sq.ld_is_mmio  @= is_mmio

      s.ld_align_fwd.raw_data @= s.sq.ld_sq_fwd_raw
      s.ld_align_fwd.size     @= s.sel_mem_size
      s.ld_align_fwd.is_uns   @= s.sel_mem_uns
      s.ld_align_fwd.is_fp    @= s.sel_mem_is_fp

      s.lsu_fwd_cdb_v    @= s.sq.ld_sq_fwd_hit
      s.lsu_fwd_cdb_rob  @= s.sel_mem_rob
      s.lsu_fwd_cdb_val  @= s.ld_align_fwd.out

      s.mem_iq_mis_fire  @= iq_m_ok & m_mis
      s.mem_iq_flt_fire  @= iq_m_ok & ( ~m_mis ) & s.dperm.fault
      s.mem_iq_flt_cause @= (
        b6( CAUSE_STORE_PAGE_FAULT ) if m_is_st
        else b6( CAUSE_LOAD_PAGE_FAULT )
      )
      s.mem_iq_need_ptw_w @= (
        iq_m_ok & ( ~m_mis ) & ( ~s.dperm.fault ) & s.dperm.need_walk
      )
      s.st_agu_fire      @= (
        iq_m_ok & m_is_st & ( ~m_mis ) & s.dperm.tlb_ok
      )
      s.ld_can_issue_w   @= (
        ld_q_en & ( ~s.sq.ld_sq_block ) & ( ~s.sq.ld_sq_fwd_hit ) &
        ( ( ~is_mmio ) | ( s.sel_mem_rob == s.rob_head ) )
      )

      # Head SC reservation check
      sc_fail = (
        ( s.head_state == b3( HEAD_AMO_XLATE ) ) &
        s.head_is_sc & s.dperm.tlb_ok &
        ( ~( s.lr_valid & ( s.lr_addr == m_pa ) ) )
      )
      s.head_sc_fail_w @= sc_fail

    #---------------------------------------------------------------------
    # 2B. Head-Serialized Misaligned Split & RV64A AMO Completion / Traps
    #---------------------------------------------------------------------

    @update
    def up_head_complete():
      raw_b = s.dmem_resp_data & b64( 0xFF )
      sh_b  = zext( s.head_byte_idx, 64 ) << b64( 3 )
      acc   = s.head_rdata_acc | ( raw_b << sh_b )
      s.spl_acc_w @= acc

      s.ld_align_spl.raw_data @= acc
      s.ld_align_spl.size     @= s.head_size
      s.ld_align_spl.is_uns   @= s.head_is_uns
      s.ld_align_spl.is_fp    @= s.head_is_fp

      h_trap = b1( 0 )
      h_tc   = b6( 0 )
      h_tv   = b64( 0 )
      h_ret  = b1( 0 )
      h_pop  = b1( 0 )
      h_popl = b1( 0 )
      h_st   = b1( 0 )
      h_fp   = b1( 0 )
      h_val  = b64( 0 )

      if s.head_state == b3( HEAD_SPLIT_XLATE ):
        if s.dperm.fault == b1( 1 ):
          h_trap = b1( 1 )
          h_tc   = (
            b6( CAUSE_STORE_PAGE_FAULT ) if s.head_is_store
            else b6( CAUSE_LOAD_PAGE_FAULT )
          )
          h_tv   = s.mem_cur_va_w
      elif s.head_state == b3( HEAD_SPLIT_WAIT ):
        if ( s.dmem_owner == b3( DM_SPLIT ) ) & s.dmem_resp_val:
          if s.dmem_resp_err == b1( 1 ):
            h_trap = b1( 1 )
            h_tc   = (
              b6( CAUSE_STORE_ACCESS_FAULT ) if s.head_is_store
              else b6( CAUSE_LOAD_ACCESS_FAULT )
            )
            h_tv   = s.head_vaddr + zext( s.head_byte_idx, 64 )
          elif ( s.head_byte_idx + b4( 1 ) ) >= s.head_size:
            h_ret  = b1( 1 )
            h_pop  = b1( 1 )
            h_popl = ~s.head_is_store
            h_st   = s.head_is_store
            h_fp   = s.head_is_fp
            h_val  = s.ld_align_spl.out
      elif s.head_state == b3( HEAD_AMO_XLATE ):
        if s.dperm.fault == b1( 1 ):
          h_trap = b1( 1 )
          h_tc   = (
            b6( CAUSE_STORE_PAGE_FAULT )
            if ( s.head_is_sc | s.head_is_amo )
            else b6( CAUSE_LOAD_PAGE_FAULT )
          )
          h_tv   = s.head_vaddr
        elif s.head_sc_fail_w == b1( 1 ):
          h_ret = b1( 1 )
          h_val = b64( 1 )
      elif s.head_state == b3( HEAD_AMO_RD_WAIT ):
        if ( s.dmem_owner == b3( DM_AMO_RD ) ) & s.dmem_resp_val:
          if s.dmem_resp_err == b1( 1 ):
            h_trap = b1( 1 )
            h_tc   = (
              b6( CAUSE_STORE_ACCESS_FAULT )
              if ( s.head_is_sc | s.head_is_amo )
              else b6( CAUSE_LOAD_ACCESS_FAULT )
            )
            h_tv   = s.head_vaddr
          elif s.head_is_amo == b1( 0 ):
            h_ret = b1( 1 )
            if s.head_is_lr == b1( 1 ):
              raw_d = s.dmem_resp_data
              h_val = (
                sext( raw_d[ 0:32 ], 64 ) if s.head_is_w32 == b1( 1 )
                else raw_d
              )
            else:
              h_val = b64( 0 )
      elif s.head_state == b3( HEAD_AMO_WR_WAIT ):
        if ( s.dmem_owner == b3( DM_AMO_WR ) ) & s.dmem_resp_val:
          if s.dmem_resp_err == b1( 1 ):
            h_trap = b1( 1 )
            h_tc   = b6( CAUSE_STORE_ACCESS_FAULT )
            h_tv   = s.head_vaddr
          else:
            h_ret = b1( 1 )
            h_val = (
              sext( s.head_amo_old[ 0:32 ], 64 )
              if s.head_is_w32 == b1( 1 )
              else s.head_amo_old
            )

      s.head_trap_en        @= h_trap
      s.head_trap_epc       @= s.head_pc
      s.head_trap_cause     @= h_tc
      s.head_trap_tval      @= h_tv

      s.head_retire_en      @= h_ret
      s.head_pop_one        @= h_pop
      s.head_pop_ld         @= h_popl
      s.head_retire_is_st   @= h_st
      s.head_retire_is_fp   @= h_fp
      s.head_retire_rd      @= s.head_rd
      s.head_retire_val     @= h_val
      s.head_retire_pc      @= s.head_pc
      s.head_retire_next_pc @= s.head_next_pc
      s.head_retire_raw     @= s.head_raw
      s.head_retire_is_rvc  @= s.head_is_rvc

    #---------------------------------------------------------------------
    # 3A. Shared PTW Launch/Kill & dmem Request Drive (No dmem_req_rdy!)
    #---------------------------------------------------------------------

    @update
    def up_dmem_req():
      dmem_free_next = ( s.dmem_owner == b3( DM_NONE ) ) | s.dmem_resp_val
      can_ptw = (
        ( ~s.reset ) & ( ~s.ptw.busy ) & dmem_free_next &
        ( ~s.commit_trap ) & ( ~s.take_irq ) &
        ( ~s.exec_serial ) & ( ~s.launch_amo )
      )
      head_wants_ptw = (
        (
          ( s.head_state == b3( HEAD_SPLIT_XLATE ) ) |
          ( s.head_state == b3( HEAD_AMO_XLATE ) )
        ) & ( ~s.dperm.fault ) & s.dperm.need_walk
      )
      iq_wants_ptw = (
        ( s.head_state == b3( HEAD_IDLE ) ) & s.mem_iq_need_ptw_w &
        ( ~s.st_head_issue ) & ( ~s.head_split_start ) & ( ~s.br_mispred )
      )
      st_d_ptw = can_ptw & ( head_wants_ptw | iq_wants_ptw )
      st_i_ptw = (
        can_ptw & ( ~st_d_ptw ) & ( ~s.st_head_issue ) &
        ( ~s.head_split_start ) & ( ~s.br_mispred ) &
        ( s.f2d_cnt == b4( 0 ) ) & ( ~s.wfi_stall ) & ( ~s.if_exc_hold ) &
        ( ~s.if_wait_imem ) & ( ~s.if_fault ) & s.if_need_walk
      )
      s.ptw_start_dmem_w @= st_d_ptw
      s.ptw_start_imem_w @= st_i_ptw

      ptw_br_squash = (
        ( ( ~s.ptw_for_dmem ) & s.br_mispred ) |
        (
          s.ptw_for_dmem & s.ptw_is_iq_mem & s.br_mispred &
          ( ( s.ptw_rob - s.rob_head ) > ( s.br_mispred_rob - s.rob_head ) )
        )
      )
      s.ptw.start       @= st_d_ptw | st_i_ptw
      s.ptw.vaddr       @= s.mem_cur_va_w if st_d_ptw else s.if_va
      s.ptw.access_kind @= (
        (
          b2( MMU_ACCESS_STORE ) if s.mem_is_st_k_w
          else b2( MMU_ACCESS_LOAD )
        )
        if st_d_ptw else b2( MMU_ACCESS_FETCH )
      )
      s.ptw.eff_priv    @= s.dmem_eff_priv if st_d_ptw else s.priv
      s.ptw.satp        @= s.satp
      s.ptw.mstatus     @= s.mstatus
      s.ptw.kill        @= s.flush_pre | ptw_br_squash

      # Strict Priority: PTW > Head Split/AMO > Commit Store > Spec Load
      req_v = b1( 0 )
      req_t = b4( MemMsgType.READ )
      req_a = b64( 0 )
      req_l = b3( 0 )
      req_d = b64( 0 )
      rk    = b3( DM_NONE )

      if (
        ( ~s.reset ) & dmem_free_next & ( ~s.commit_trap ) &
        ( ~s.take_irq ) & ( ~s.exec_serial )
      ):
        if s.ptw.mem_req_val == b1( 1 ):
          req_v = b1( 1 )
          req_t = b4( MemMsgType.READ )
          req_a = s.ptw.mem_req_addr
          req_l = b3( 0 )
          req_d = b64( 0 )
          rk    = b3( DM_PTW )
        elif s.ptw.busy == b1( 0 ):
          if (
            ( s.head_state == b3( HEAD_SPLIT_XLATE ) ) &
            ( ~s.dperm.fault ) & s.dperm.tlb_ok
          ):
            sh_w  = zext( s.head_byte_idx, 64 ) << b64( 3 )
            req_v = b1( 1 )
            req_t = (
              b4( MemMsgType.WRITE ) if s.head_is_store
              else b4( MemMsgType.READ )
            )
            req_a = s.dperm.paddr
            req_l = b3( 1 )
            req_d = ( s.head_wdata >> sh_w ) & b64( 0xFF )
            rk    = b3( DM_SPLIT )
          elif (
            ( s.head_state == b3( HEAD_AMO_XLATE ) ) &
            ( ~s.dperm.fault ) & s.dperm.tlb_ok & ( ~s.head_sc_fail_w )
          ):
            req_v = b1( 1 )
            req_t = (
              b4( MemMsgType.WRITE ) if s.head_is_sc
              else b4( MemMsgType.READ )
            )
            req_a = s.dperm.paddr
            req_l = b3( 4 ) if s.head_is_w32 == b1( 1 ) else b3( 0 )
            req_d = s.head_wdata
            rk    = b3( DM_AMO_RD )
          elif s.head_state == b3( HEAD_AMO_WR_REQ ):
            req_v = b1( 1 )
            req_t = b4( MemMsgType.WRITE )
            req_a = s.head_paddr
            req_l = b3( 4 ) if s.head_is_w32 == b1( 1 ) else b3( 0 )
            req_d = s.amo_alu.new_val
            rk    = b3( DM_AMO_WR )
          elif ( s.head_state == b3( HEAD_IDLE ) ) & s.st_head_issue:
            ssz   = s.sq.head_size
            req_v = b1( 1 )
            req_t = b4( MemMsgType.WRITE )
            req_a = s.sq.head_paddr
            req_l = b3( 0 ) if ssz == b4( 8 ) else trunc( ssz, 3 )
            req_d = s.sq.head_data
            rk    = b3( DM_COMMIT_ST )
          elif (
            ( s.head_state == b3( HEAD_IDLE ) ) &
            ( ~s.head_split_start ) & ( ~s.br_mispred ) &
            s.ld_can_issue_w
          ):
            lsz   = s.sel_mem_size
            req_v = b1( 1 )
            req_t = b4( MemMsgType.READ )
            req_a = s.dperm.paddr
            req_l = b3( 0 ) if lsz == b4( 8 ) else trunc( lsz, 3 )
            req_d = b64( 0 )
            rk    = b3( DM_SPEC_LD )

      s.dmem_req_val   @= req_v
      s.dmem_req_type  @= req_t
      s.dmem_req_addr  @= req_a
      s.dmem_req_len   @= req_l
      s.dmem_req_data  @= req_d
      s.dmem_req_pre_w @= rk

    #---------------------------------------------------------------------
    # 3B. Handshake Fire, PTW Routing, SQ Control & I-Cache Store Snoop
    #---------------------------------------------------------------------

    @update
    def up_dmem_fire():
      rk = s.dmem_req_pre_w if s.dmem_req_rdy == b1( 1 ) else b3( DM_NONE )
      s.dmem_req_kind_w @= rk

      own_next = s.dmem_owner
      if ( s.dmem_owner != b3( DM_NONE ) ) & s.dmem_resp_val:
        own_next = b3( DM_NONE )
      if rk != b3( DM_NONE ):
        own_next = rk
      s.dmem_owner_next_w @= own_next

      s.ptw.mem_req_rdy @= b1( 1 ) if rk == b3( DM_PTW ) else b1( 0 )

      # Route PTW leaf refill & faults
      s.dtlb.refill_en  @= s.ptw.refill_en & s.ptw_for_dmem
      s.itlb_refill_en  @= s.ptw.refill_en & ( ~s.ptw_for_dmem )

      ptw_flt_d = s.ptw.done_fault & s.ptw_for_dmem
      s.ptw_imem_fault  @= s.ptw.done_fault & ( ~s.ptw_for_dmem )
      s.ptw_iq_flt_v    @= ptw_flt_d & s.ptw_is_iq_mem
      s.ptw_iq_flt_rob  @= s.ptw_rob
      s.ptw_iq_flt_iq   @= s.ptw_iq_idx
      s.ptw_head_fault  @= ptw_flt_d & ( ~s.ptw_is_iq_mem )
      s.ptw_head_epc    @= s.head_pc
      s.ptw_fault_cause @= s.ptw.fault_cause
      s.ptw_fault_tval  @= s.ptw.fault_tval

      # Memory IQ slot deallocation
      s.mem_dealloc_en @= (
        s.lsu_fwd_cdb_v |
        ( rk == b3( DM_SPEC_LD ) ) |
        s.st_agu_fire |
        s.mem_iq_mis_fire |
        s.mem_iq_flt_fire
      )

      # Store Queue updates
      s.sq.pop_head       @= (
        s.st_head_done | ( s.head_pop_one & s.head_retire_is_st )
      )
      s.sq.agu_fill_en    @= s.st_agu_fire
      s.sq.agu_fill_idx   @= s.sel_mem_sq_idx
      s.sq.agu_fill_vaddr @= s.mem_iq_va_out
      s.sq.agu_fill_paddr @= s.dperm.paddr
      s.sq.agu_fill_data  @= s.sel_mem_s2_val
      s.sq.mis_fill_en    @= s.mem_iq_mis_fire & s.sel_mem_is_store
      s.sq.mis_fill_idx   @= s.sel_mem_sq_idx
      s.sq.flt_fill_en    @= s.mem_iq_flt_fire & s.sel_mem_is_store
      s.sq.flt_fill_idx   @= s.sel_mem_sq_idx
      s.sq.ptw_flt_en     @= ptw_flt_d & s.ptw_is_iq_mem & s.ptw_is_st_op
      s.sq.ptw_flt_idx    @= s.ptw_sq_idx

      # I-cache store-snoop coherence on every committed write to dmem
      sn_en = b1( 0 )
      sn_pa = b64( 0 )
      if rk == b3( DM_COMMIT_ST ):
        sn_en = b1( 1 )
        sn_pa = s.sq.head_paddr
      elif ( rk == b3( DM_SPLIT ) ) & s.head_is_store:
        sn_en = b1( 1 )
        sn_pa = s.dperm.paddr
      elif ( rk == b3( DM_AMO_RD ) ) & s.head_is_sc:
        sn_en = b1( 1 )
        sn_pa = s.dperm.paddr
      elif rk == b3( DM_AMO_WR ):
        sn_en = b1( 1 )
        sn_pa = s.head_paddr
      s.ic_snoop_en    @= sn_en
      s.ic_snoop_paddr @= sn_pa

    #---------------------------------------------------------------------
    # 4. Sequential LSU, Head Split/AMO Engine, PTW Metadata & LR/SC State
    #---------------------------------------------------------------------

    @update_ff
    def up_lsu_ff():
      if s.reset:
        s.dmem_owner     <<= b3( DM_NONE )
        s.dmem_ld_rob    <<= RobTagT( 0 )
        s.dmem_ld_vaddr  <<= b64( 0 )
        s.dmem_ld_size   <<= b4( 8 )
        s.dmem_ld_uns    <<= b1( 0 )
        s.dmem_ld_fp     <<= b1( 0 )
        s.dmem_ld_killed <<= b1( 0 )

        s.ptw_for_dmem   <<= b1( 0 )
        s.ptw_is_iq_mem  <<= b1( 0 )
        s.ptw_rob        <<= RobTagT( 0 )
        s.ptw_iq_idx     <<= IqIdxT( 0 )
        s.ptw_sq_idx     <<= SqIdxT( 0 )
        s.ptw_is_st_op   <<= b1( 0 )

        s.head_state     <<= b3( HEAD_IDLE )
        s.head_vaddr     <<= b64( 0 )
        s.head_wdata     <<= b64( 0 )
        s.head_rdata_acc <<= b64( 0 )
        s.head_paddr     <<= b64( 0 )
        s.head_size      <<= b4( 8 )
        s.head_byte_idx  <<= b4( 0 )
        s.head_is_store  <<= b1( 0 )
        s.head_is_fp     <<= b1( 0 )
        s.head_is_uns    <<= b1( 0 )
        s.head_is_lr     <<= b1( 0 )
        s.head_is_sc     <<= b1( 0 )
        s.head_is_amo    <<= b1( 0 )
        s.head_amo_op    <<= b5( 0 )
        s.head_is_w32    <<= b1( 0 )
        s.head_rd        <<= b5( 0 )
        s.head_pc        <<= b64( 0 )
        s.head_next_pc   <<= b64( 0 )
        s.head_raw       <<= b32( 0 )
        s.head_is_rvc    <<= b1( 0 )
        s.head_amo_old   <<= b64( 0 )

        s.lr_valid       <<= b1( 0 )
        s.lr_addr        <<= b64( 0 )
      else:
        s.dmem_owner <<= s.dmem_owner_next_w

        # LR/SC reservation clear on trap / MRET / SRET
        if s.lr_clear_ctrl == b1( 1 ):
          s.lr_valid <<= b1( 0 )

        # Committed aligned store clears matching LR reservation
        if s.dmem_req_kind_w == b3( DM_COMMIT_ST ):
          if (
            s.lr_valid &
            ( ( s.lr_addr & b64( 0xFFFFFFFFFFFFFFF8 ) ) ==
              ( s.sq.head_paddr & b64( 0xFFFFFFFFFFFFFFF8 ) ) )
          ):
            s.lr_valid <<= b1( 0 )

        if s.flush_all == b1( 1 ):
          s.head_state <<= b3( HEAD_IDLE )
          if s.dmem_owner_next_w == b3( DM_SPEC_LD ):
            s.dmem_ld_killed <<= b1( 1 )
        else:
          # Record PTW sidecar metadata when a new walk starts
          if s.ptw.state_out == b2( PTW_IDLE ):
            if s.ptw_start_dmem_w == b1( 1 ):
              s.ptw_for_dmem  <<= b1( 1 )
              s.ptw_is_iq_mem <<= (
                b1( 1 ) if s.head_state == b3( HEAD_IDLE ) else b1( 0 )
              )
              s.ptw_iq_idx    <<= s.sel_mem_iq
              s.ptw_rob       <<= (
                s.sel_mem_rob if s.head_state == b3( HEAD_IDLE )
                else s.rob_head
              )
              s.ptw_sq_idx    <<= s.sel_mem_sq_idx
              s.ptw_is_st_op  <<= s.sel_mem_is_store
            elif s.ptw_start_imem_w == b1( 1 ):
              s.ptw_for_dmem  <<= b1( 0 )
              s.ptw_is_iq_mem <<= b1( 0 )

          # Head split / AMO FSM transitions
          if s.head_state == b3( HEAD_SPLIT_XLATE ):
            if s.dmem_req_kind_w == b3( DM_SPLIT ):
              s.head_paddr <<= s.dperm.paddr
              s.head_state <<= b3( HEAD_SPLIT_WAIT )
          elif s.head_state == b3( HEAD_SPLIT_WAIT ):
            if (
              ( s.dmem_owner == b3( DM_SPLIT ) ) &
              s.dmem_resp_val & ( ~s.dmem_resp_err )
            ):
              if (
                s.head_is_store & s.lr_valid &
                ( ( s.lr_addr & b64( 0xFFFFFFFFFFFFFFF8 ) ) ==
                  ( s.head_paddr & b64( 0xFFFFFFFFFFFFFFF8 ) ) )
              ):
                s.lr_valid <<= b1( 0 )
              if ( s.head_byte_idx + b4( 1 ) ) < s.head_size:
                s.head_rdata_acc <<= s.spl_acc_w
                s.head_byte_idx  <<= s.head_byte_idx + b4( 1 )
                s.head_state     <<= b3( HEAD_SPLIT_XLATE )
              else:
                s.head_state <<= b3( HEAD_IDLE )
          elif s.head_state == b3( HEAD_AMO_XLATE ):
            if s.head_sc_fail_w == b1( 1 ):
              s.lr_valid   <<= b1( 0 )
              s.head_state <<= b3( HEAD_IDLE )
            elif s.dmem_req_kind_w == b3( DM_AMO_RD ):
              s.head_paddr <<= s.dperm.paddr
              s.head_state <<= b3( HEAD_AMO_RD_WAIT )
          elif s.head_state == b3( HEAD_AMO_RD_WAIT ):
            if (
              ( s.dmem_owner == b3( DM_AMO_RD ) ) &
              s.dmem_resp_val & ( ~s.dmem_resp_err )
            ):
              if s.head_is_amo == b1( 1 ):
                s.head_amo_old <<= s.dmem_resp_data
                s.head_state   <<= b3( HEAD_AMO_WR_REQ )
              else:
                if s.head_is_lr == b1( 1 ):
                  s.lr_valid <<= b1( 1 )
                  s.lr_addr  <<= s.head_paddr
                else:
                  s.lr_valid <<= b1( 0 )
                s.head_state <<= b3( HEAD_IDLE )
          elif s.head_state == b3( HEAD_AMO_WR_REQ ):
            if s.dmem_req_kind_w == b3( DM_AMO_WR ):
              s.head_state <<= b3( HEAD_AMO_WR_WAIT )
          elif s.head_state == b3( HEAD_AMO_WR_WAIT ):
            if (
              ( s.dmem_owner == b3( DM_AMO_WR ) ) &
              s.dmem_resp_val & ( ~s.dmem_resp_err )
            ):
              s.lr_valid   <<= b1( 0 )
              s.head_state <<= b3( HEAD_IDLE )
          elif s.head_split_start == b1( 1 ):
            s.head_vaddr     <<= s.rob_head_vaddr
            s.head_wdata     <<= s.rob_head_wdata
            s.head_rdata_acc <<= b64( 0 )
            s.head_size      <<= s.rob_head_size
            s.head_byte_idx  <<= b4( 0 )
            s.head_is_store  <<= s.rob_head_is_st
            s.head_is_fp     <<= s.rob_head_is_fp
            s.head_is_uns    <<= s.rob_head_is_uns
            s.head_is_lr     <<= b1( 0 )
            s.head_is_sc     <<= b1( 0 )
            s.head_is_amo    <<= b1( 0 )
            s.head_rd        <<= s.rob_head_rd
            s.head_pc        <<= s.rob_head_pc
            s.head_next_pc   <<= s.rob_head_next_pc
            s.head_raw       <<= s.rob_head_raw
            s.head_is_rvc    <<= s.rob_head_is_rvc
            s.head_state     <<= b3( HEAD_SPLIT_XLATE )
          elif s.launch_amo_ok == b1( 1 ):
            s.head_vaddr     <<= s.amo_vaddr
            s.head_wdata     <<= s.amo_wdata
            s.head_rdata_acc <<= b64( 0 )
            s.head_size      <<= s.amo_size
            s.head_byte_idx  <<= b4( 0 )
            s.head_is_store  <<= b1( 0 )
            s.head_is_fp     <<= b1( 0 )
            s.head_is_uns    <<= b1( 0 )
            s.head_is_lr     <<= s.amo_is_lr
            s.head_is_sc     <<= s.amo_is_sc
            s.head_is_amo    <<= s.amo_is_amo
            s.head_amo_op    <<= s.amo_op
            s.head_is_w32    <<= s.amo_is_w32
            s.head_rd        <<= s.amo_rd
            s.head_pc        <<= s.amo_pc
            s.head_next_pc   <<= s.amo_next_pc
            s.head_raw       <<= s.amo_raw
            s.head_is_rvc    <<= s.amo_is_rvc
            s.head_state     <<= b3( HEAD_AMO_XLATE )

          # Speculative aligned load metadata & branch-mispredict kill
          if s.dmem_req_kind_w == b3( DM_SPEC_LD ):
            s.dmem_ld_rob    <<= s.sel_mem_rob
            s.dmem_ld_vaddr  <<= s.mem_iq_va_out
            s.dmem_ld_size   <<= s.sel_mem_size
            s.dmem_ld_uns    <<= s.sel_mem_uns
            s.dmem_ld_fp     <<= s.sel_mem_is_fp
            s.dmem_ld_killed <<= b1( 0 )
          elif (
            s.br_mispred & ( s.dmem_owner_next_w == b3( DM_SPEC_LD ) ) &
            ( ( s.dmem_ld_rob - s.rob_head ) >
              ( s.br_mispred_rob - s.rob_head ) )
          ):
            s.dmem_ld_killed <<= b1( 1 )
