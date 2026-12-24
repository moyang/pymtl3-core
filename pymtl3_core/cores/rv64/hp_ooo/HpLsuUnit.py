"""
==========================================================================
HpLsuUnit.py
==========================================================================
Dual-Port Out-of-Order Load/Store Unit with 128 KiB 8-Way 2-Read-Port
Write-Through L1 Data Cache, 32-Entry 2-Port Store Queue, Split Dual-Port
DTLB, Shared Sv39 Hardware Page Table Walker, Head-Serialized Misaligned
Split & RV64A AMO Engine, and RVV 1.0 Vector Memory Master Bridge for
`HpOooProc`.

Structurally composes:
  - `2 × Sv39Tlb` + `2 × Sv39PermCheck`: Coherent dual-port Data TLB.
  - `HpL1DCache( nsets=256, nways=8, nread=2 )`: 128 KiB 8-way 2-read-port
    write-through L1D cache delivering **2 loads/cycle** in 1 cycle on cache
    hits, with coherent byte-masked write-through updates on every committed
    store.
  - `HpStoreQueue( width=W, sq_size=32, rob_size=512, nmem=2 )`: 32-entry
    circular SQ with dual Store-AGU fill and dual 1-cycle STLF ports.
  - `Sv39Ptw`: Shared 3-level Sv39 hardware Page Table Walker (serving
    head split/AMO, RVV vector memory, speculative MemIQ ops, and I-fetch).
  - `AmoAlu`: RV64A 32/64-bit atomic read-modify-write ALU.
  - `LoadAlign` (×4) + `AddrAlignCheck` (×2): Subword alignment & NaN-boxing.

Non-Speculative MMIO Guard:
  Physical addresses in `[MMIO_LO, MMIO_HI)` (`0x0001_1000 .. 0x8000_0000`)
  never cache in `HpL1DCache`, never forward from `HpStoreQueue`, and only
  issue loads non-speculatively when `rob == rob_head`.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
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
from ....units.AmoAlu import AmoAlu
from ....units.MemAlign import AddrAlignCheck, LoadAlign
from ....units.Sv39PermCheck import Sv39PermCheck
from ....units.Sv39Ptw import PTW_IDLE, Sv39Ptw
from ....units.Sv39Tlb import Sv39Tlb
from ....structures.HpL1DCache import HpL1DCache
from .HpStoreQueue import HpStoreQueue

#-------------------------------------------------------------------------
# Bus Owner, MMIO Range & Head Engine State Constants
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
DM_VEC       = 7

HEAD_IDLE        = 0
HEAD_SPLIT_XLATE = 1
HEAD_SPLIT_WAIT  = 2
HEAD_AMO_XLATE   = 3
HEAD_AMO_RD_WAIT = 4
HEAD_AMO_WR_REQ  = 5
HEAD_AMO_WR_WAIT = 6

#-------------------------------------------------------------------------
# HpLsuUnit
#-------------------------------------------------------------------------

class HpLsuUnit( Component ):

  def construct(
    s,
    width     : int = 10,
    rob_size  : int = 512,
    sq_size   : int = 32,
    l1d_nsets : int = 256,
    l1d_nways : int = 8,
  ):
    assert 4 <= width <= 12
    assert rob_size in ( 256, 512 )
    assert sq_size == 32

    rob_bits    = rob_size.bit_length() - 1
    sq_idx_bits = sq_size.bit_length() - 1
    sq_cnt_bits = sq_size.bit_length()

    RobTagT = mk_bits( rob_bits )
    SqIdxT  = mk_bits( sq_idx_bits )
    SqCntT  = mk_bits( sq_cnt_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.priv             = InPort ( Bits2  )
    s.dmem_eff_priv    = InPort ( Bits2  )
    s.satp             = InPort ( Bits64 )
    s.mstatus          = InPort ( Bits64 )

    s.rob_head         = InPort ( RobTagT )
    s.commit_trap      = InPort ( Bits1   )
    s.take_irq         = InPort ( Bits1   )
    s.exec_serial      = InPort ( Bits1   )
    s.launch_amo       = InPort ( Bits1   )
    s.launch_amo_ok    = InPort ( Bits1   )
    s.vec_busy         = InPort ( Bits1   )
    s.wfi_stall        = InPort ( Bits1   )
    s.flush_pre        = InPort ( Bits1   )
    s.flush_all        = InPort ( Bits1   )
    s.flush_tlb        = InPort ( Bits1   )
    s.lr_clear_ctrl    = InPort ( Bits1   )
    s.br_mispred       = InPort ( Bits1   )
    s.br_mispred_rob   = InPort ( RobTagT )

    # 2 parallel Memory IQ ports (from HpIssueCluster.mem_iq)
    s.sel_mem_v        = [ InPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_iq       = [ InPort( Bits5   ) for _ in range( 2 ) ]
    s.sel_mem_rob      = [ InPort( RobTagT ) for _ in range( 2 ) ]
    s.sel_mem_imm      = [ InPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_mem_is_store = [ InPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_is_fp    = [ InPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_size     = [ InPort( Bits4   ) for _ in range( 2 ) ]
    s.sel_mem_uns      = [ InPort( Bits1   ) for _ in range( 2 ) ]
    s.sel_mem_sq_idx   = [ InPort( SqIdxT  ) for _ in range( 2 ) ]
    s.sel_mem_s1_val   = [ InPort( Bits64  ) for _ in range( 2 ) ]
    s.sel_mem_s2_val   = [ InPort( Bits64  ) for _ in range( 2 ) ]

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

    # Serialized lane-0 AMO launch payload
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

    # RVV 1.0 Vector Engine memory master bridge (from/to HpCommitUnit.vec)
    s.vec_mem_req_val  = InPort ( Bits1   )
    s.vec_mem_req_rdy  = OutPort( Bits1   )
    s.vec_mem_req_st   = InPort ( Bits1   )
    s.vec_mem_req_va   = InPort ( Bits64  )
    s.vec_mem_req_size = InPort ( Bits4   )
    s.vec_mem_req_data = InPort ( Bits64  )
    s.vec_mem_resp_val = OutPort( Bits1   )
    s.vec_mem_resp_data= OutPort( Bits64  )
    s.vec_mem_resp_exc = OutPort( Bits1   )
    s.vec_mem_resp_ec  = OutPort( Bits6   )
    s.vec_mem_resp_etv = OutPort( Bits64  )

    # W-wide SQ dispatch allocation
    s.disp_en          = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.disp_is_store    = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.disp_rob         = [ InPort ( RobTagT ) for _ in range( width ) ]
    s.disp_size        = [ InPort ( Bits4   ) for _ in range( width ) ]

    # Front-end ITLB miss info (for shared PTW)
    s.f2d_cnt          = InPort ( Bits5   )
    s.if_exc_hold      = InPort ( Bits1   )
    s.if_wait_imem     = InPort ( Bits1   )
    s.if_fault         = InPort ( Bits1   )
    s.if_need_walk     = InPort ( Bits1   )
    s.if_va            = InPort ( Bits64  )

    # Data memory channel
    s.dmem_req_val       = OutPort( Bits1   )
    s.dmem_req_rdy       = InPort ( Bits1   )
    s.dmem_req_type      = OutPort( Bits4   )
    s.dmem_req_addr      = OutPort( Bits64  )
    s.dmem_req_len       = OutPort( Bits3   )
    s.dmem_req_data      = OutPort( Bits64  )
    s.dmem_req_cacheable = OutPort( Bits1   )
    s.dmem_resp_val      = InPort ( Bits1   )
    s.dmem_resp_data     = InPort ( Bits64  )
    s.dmem_resp_err      = InPort ( Bits1   )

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

    # 2 parallel Fast Load CDBs (1-cycle L1D Hit or STLF!)
    s.ld_fast_cdb_v    = [ OutPort( Bits1   ) for _ in range( 2 ) ]
    s.ld_fast_cdb_rob  = [ OutPort( RobTagT ) for _ in range( 2 ) ]
    s.ld_fast_cdb_val  = [ OutPort( Bits64  ) for _ in range( 2 ) ]

    # 1 Slow Load CDB (dmem miss / MMIO response)
    s.lsu_resp_cdb_v   = OutPort( Bits1   )
    s.lsu_resp_cdb_rob = OutPort( RobTagT )
    s.lsu_resp_cdb_val = OutPort( Bits64  )
    s.lsu_resp_exc     = OutPort( Bits1   )
    s.lsu_resp_exc_c   = OutPort( Bits6   )
    s.lsu_resp_exc_tv  = OutPort( Bits64  )

    # Dual-port MemIQ / ROB completion & deallocation outputs
    s.st_agu_fire      = [ OutPort( Bits1  ) for _ in range( 2 ) ]
    s.mem_iq_mis_fire  = [ OutPort( Bits1  ) for _ in range( 2 ) ]
    s.mem_iq_flt_fire  = [ OutPort( Bits1  ) for _ in range( 2 ) ]
    s.mem_iq_va_out    = [ OutPort( Bits64 ) for _ in range( 2 ) ]
    s.mem_iq_flt_cause = [ OutPort( Bits6  ) for _ in range( 2 ) ]
    s.mem_dealloc_en   = [ OutPort( Bits1  ) for _ in range( 2 ) ]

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
    s.ptw_iq_flt_iq    = OutPort( Bits5   )
    s.ptw_head_fault   = OutPort( Bits1   )
    s.ptw_head_epc     = OutPort( Bits64  )
    s.ptw_fault_cause  = OutPort( Bits6   )
    s.ptw_fault_tval   = OutPort( Bits64  )

    # Head-serialized split / AMO trap & retire outputs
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

    # I-cache store snoop output
    s.ic_snoop_en      = OutPort( Bits1   )
    s.ic_snoop_paddr   = OutPort( Bits64  )

    #---------------------------------------------------------------------
    # Submodules
    #---------------------------------------------------------------------

    s.dtlb         = [ Sv39Tlb()       for _ in range( 2 ) ]
    s.dperm        = [ Sv39PermCheck() for _ in range( 2 ) ]
    s.dcache       = HpL1DCache( nsets=l1d_nsets, nways=l1d_nways, nread=2 )
    s.ptw          = Sv39Ptw()
    s.sq           = HpStoreQueue(
      width=width, sq_size=sq_size, rob_size=rob_size, nmem=2,
    )
    s.amo_alu      = AmoAlu()
    s.ld_align_rsp = LoadAlign()
    s.ld_align_fast= [ LoadAlign()     for _ in range( 2 ) ]
    s.ld_align_spl = LoadAlign()
    s.addr_chk     = [ AddrAlignCheck() for _ in range( 2 ) ]

    # Direct structural wiring
    for p in range( 2 ):
      s.dtlb[ p ].flush_all    //= s.flush_tlb
      s.dperm[ p ].tlb_hit     //= s.dtlb[ p ].hit
      s.dperm[ p ].tlb_ppn     //= s.dtlb[ p ].hit_ppn
      s.dperm[ p ].tlb_flags   //= s.dtlb[ p ].hit_flags
      s.dperm[ p ].tlb_level   //= s.dtlb[ p ].hit_level
      s.dtlb[ p ].refill_vpn   //= s.ptw.refill_vpn
      s.dtlb[ p ].refill_asid  //= s.ptw.refill_asid
      s.dtlb[ p ].refill_ppn   //= s.ptw.refill_ppn
      s.dtlb[ p ].refill_flags //= s.ptw.refill_flags
      s.dtlb[ p ].refill_level //= s.ptw.refill_level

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

    #---------------------------------------------------------------------
    # Internal Registers & Wires
    #---------------------------------------------------------------------

    s.dmem_owner     = Wire( Bits3   )
    s.dmem_ld_rob    = Wire( RobTagT )
    s.dmem_ld_vaddr  = Wire( Bits64  )
    s.dmem_ld_paddr  = Wire( Bits64  )
    s.dmem_ld_size   = Wire( Bits4   )
    s.dmem_ld_uns    = Wire( Bits1   )
    s.dmem_ld_fp     = Wire( Bits1   )
    s.dmem_ld_cache  = Wire( Bits1   )
    s.dmem_ld_killed = Wire( Bits1   )

    # Vector memory bridge tracking registers
    s.vec_dmem_is_st = Wire( Bits1   )
    s.vec_dmem_va    = Wire( Bits64  )
    s.vec_dmem_pa    = Wire( Bits64  )
    s.vec_dmem_sz    = Wire( Bits4   )
    s.vec_dmem_cache = Wire( Bits1   )
    s.vec_pend_hit   = Wire( Bits1   )
    s.vec_pend_data  = Wire( Bits64  )
    s.vec_pend_exc   = Wire( Bits1   )
    s.vec_pend_ec    = Wire( Bits6   )
    s.vec_pend_etv   = Wire( Bits64  )

    # PTW metadata
    s.ptw_for_dmem   = Wire( Bits1   )
    s.ptw_for_vec    = Wire( Bits1   )
    s.ptw_is_iq_mem  = Wire( Bits1   )
    s.ptw_rob        = Wire( RobTagT )
    s.ptw_iq_idx     = Wire( Bits5   )
    s.ptw_sq_idx     = Wire( SqIdxT  )
    s.ptw_is_st_op   = Wire( Bits1   )

    # Head split / AMO FSM registers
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

    # Intermediate wires
    s.mem_cur_va0_w     = Wire( Bits64 )
    s.mem_is_st0_w      = Wire( Bits1  )
    s.iq_need_ptw_w     = [ Wire( Bits1 ) for _ in range( 2 ) ]
    s.ld_miss_req_w     = [ Wire( Bits1 ) for _ in range( 2 ) ]
    s.ld_is_mmio_w      = [ Wire( Bits1 ) for _ in range( 2 ) ]
    s.ld_dmem_port_w    = Wire( Bits1  )
    s.head_sc_fail_w    = Wire( Bits1  )
    s.dmem_req_pre_w    = Wire( Bits3  )
    s.dmem_req_kind_w   = Wire( Bits3  )
    s.dmem_owner_next_w = Wire( Bits3  )
    s.ptw_start_dmem_w  = Wire( Bits1  )
    s.ptw_start_imem_w  = Wire( Bits1  )
    s.ptw_start_vec_w   = Wire( Bits1  )
    s.ptw_iq_port_w     = Wire( Bits1  )
    s.vec_hit_fast_w    = Wire( Bits1  )
    s.vec_fault_fast_w  = Wire( Bits1  )
    s.vec_hit_data_w    = Wire( Bits64 )
    s.vec_fault_ec_w    = Wire( Bits6  )
    s.vec_fault_etv_w   = Wire( Bits64 )
    s.spl_acc_w         = Wire( Bits64 )

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered Status & AMO ALU Drive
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
    # 1A. Layer-1 Dual DTLB, Dual Alignment & Returning Load Response CDB
    #---------------------------------------------------------------------

    @update
    def up_dtlb_and_resp():
      iq_va0 = s.sel_mem_s1_val[ 0 ] + s.sel_mem_imm[ 0 ]
      iq_va1 = s.sel_mem_s1_val[ 1 ] + s.sel_mem_imm[ 1 ]
      s.mem_iq_va_out[ 0 ] @= iq_va0
      s.mem_iq_va_out[ 1 ] @= iq_va1

      s.addr_chk[ 0 ].addr @= iq_va0
      s.addr_chk[ 0 ].size @= s.sel_mem_size[ 0 ]
      s.addr_chk[ 1 ].addr @= iq_va1
      s.addr_chk[ 1 ].size @= s.sel_mem_size[ 1 ]

      # Port 0 DTLB arbitration: Head Split > Head AMO > VecUnit > MemIQ[0]
      if s.head_state == b3( HEAD_SPLIT_XLATE ):
        dva0   = s.head_vaddr + zext( s.head_byte_idx, 64 )
        d_stk0 = s.head_is_store
      elif s.head_state == b3( HEAD_AMO_XLATE ):
        dva0   = s.head_vaddr
        d_stk0 = s.head_is_sc | s.head_is_amo
      elif s.vec_busy & s.vec_mem_req_val:
        dva0   = s.vec_mem_req_va
        d_stk0 = s.vec_mem_req_st
      else:
        dva0   = iq_va0
        d_stk0 = s.sel_mem_is_store[ 0 ] if s.sel_mem_v[ 0 ] == b1( 1 ) else b1( 0 )

      s.mem_cur_va0_w          @= dva0
      s.mem_is_st0_w           @= d_stk0

      s.dtlb[ 0 ].lookup_vpn   @= dva0[ 12:39 ]
      s.dtlb[ 0 ].lookup_asid  @= s.satp[ 44:60 ]
      s.dperm[ 0 ].vaddr       @= dva0
      s.dperm[ 0 ].access_kind @= (
        b2( MMU_ACCESS_STORE ) if d_stk0 == b1( 1 ) else b2( MMU_ACCESS_LOAD )
      )
      s.dperm[ 0 ].eff_priv    @= s.dmem_eff_priv
      s.dperm[ 0 ].satp        @= s.satp
      s.dperm[ 0 ].mstatus     @= s.mstatus

      # Port 1 DTLB serves MemIQ[1]
      d_stk1 = s.sel_mem_is_store[ 1 ] if s.sel_mem_v[ 1 ] == b1( 1 ) else b1( 0 )
      s.dtlb[ 1 ].lookup_vpn   @= iq_va1[ 12:39 ]
      s.dtlb[ 1 ].lookup_asid  @= s.satp[ 44:60 ]
      s.dperm[ 1 ].vaddr       @= iq_va1
      s.dperm[ 1 ].access_kind @= (
        b2( MMU_ACCESS_STORE ) if d_stk1 == b1( 1 ) else b2( MMU_ACCESS_LOAD )
      )
      s.dperm[ 1 ].eff_priv    @= s.dmem_eff_priv
      s.dperm[ 1 ].satp        @= s.satp
      s.dperm[ 1 ].mstatus     @= s.mstatus

      # Returning slow load (dmem miss / MMIO) response formatting
      sh_rsp = zext( s.dmem_ld_paddr[ 0:3 ], 64 ) << b64( 3 )
      raw_rsp = (
        ( s.dmem_resp_data >> sh_rsp ) if s.dmem_ld_cache == b1( 1 )
        else s.dmem_resp_data
      )
      s.ld_align_rsp.raw_data @= raw_rsp
      s.ld_align_rsp.size     @= s.dmem_ld_size
      s.ld_align_rsp.is_uns   @= s.dmem_ld_uns
      s.ld_align_rsp.is_fp    @= s.dmem_ld_fp

      lr_ok = (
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
    # 1C. Drive 2-Read-Port L1D Cache Lookup Addresses
    #---------------------------------------------------------------------

    @update
    def up_dcache_lookup():
      s.dcache.rd_en[ 0 ]    @= b1( 1 )
      s.dcache.rd_paddr[ 0 ] @= s.dperm[ 0 ].paddr
      s.dcache.rd_en[ 1 ]    @= b1( 1 )
      s.dcache.rd_paddr[ 1 ] @= s.dperm[ 1 ].paddr
      s.dcache.flush_all     @= s.flush_all & s.flush_tlb

    #---------------------------------------------------------------------
    # 2A. Dual-Port Load Disambiguation, STLF, 1-Cycle L1D Hit & Store-AGU
    #---------------------------------------------------------------------

    @update
    def up_lsu_disambig():
      can_iq = (
        ( s.head_state == b3( HEAD_IDLE ) ) &
        ( ~s.ptw.busy ) & ( ~s.vec_busy )
      )

      for p in range( 2 ):
        iq_ok   = s.sel_mem_v[ p ] & can_iq
        m_mis   = s.addr_chk[ p ].misaligned
        m_is_st = s.sel_mem_is_store[ p ]
        m_pa    = s.dperm[ p ].paddr
        is_mmio = ( m_pa >= b64( MMIO_LO ) ) & ( m_pa < b64( MMIO_HI ) )
        s.ld_is_mmio_w[ p ] @= is_mmio

        ld_q_en = iq_ok & ( ~m_is_st ) & ( ~m_mis ) & s.dperm[ p ].tlb_ok
        s.sq.ld_query_en[ p ] @= ld_q_en
        s.sq.ld_rob[ p ]      @= s.sel_mem_rob[ p ]
        s.sq.ld_paddr[ p ]    @= m_pa
        s.sq.ld_size[ p ]     @= s.sel_mem_size[ p ]
        s.sq.ld_is_mmio[ p ]  @= is_mmio

        # Fast-path 1-cycle load completion: STLF hit OR DRAM L1D hit!
        stlf_hit = s.sq.ld_sq_fwd_hit[ p ]
        dc_hit   = (
          ld_q_en & ( ~s.sq.ld_sq_block[ p ] ) & ( ~stlf_hit ) &
          ( ~is_mmio ) & s.dcache.rd_hit[ p ]
        )
        sh_dc  = zext( m_pa[ 0:3 ], 64 ) << b64( 3 )
        dc_raw = s.dcache.rd_data[ p ] >> sh_dc

        s.ld_align_fast[ p ].raw_data @= (
          s.sq.ld_sq_fwd_raw[ p ] if stlf_hit == b1( 1 ) else dc_raw
        )
        s.ld_align_fast[ p ].size     @= s.sel_mem_size[ p ]
        s.ld_align_fast[ p ].is_uns   @= s.sel_mem_uns[ p ]
        s.ld_align_fast[ p ].is_fp    @= s.sel_mem_is_fp[ p ]

        s.ld_fast_cdb_v[ p ]   @= stlf_hit | dc_hit
        s.ld_fast_cdb_rob[ p ] @= s.sel_mem_rob[ p ]
        s.ld_fast_cdb_val[ p ] @= s.ld_align_fast[ p ].out

        s.mem_iq_mis_fire[ p ]  @= iq_ok & m_mis
        s.mem_iq_flt_fire[ p ]  @= iq_ok & ( ~m_mis ) & s.dperm[ p ].fault
        s.mem_iq_flt_cause[ p ] @= (
          b6( CAUSE_STORE_PAGE_FAULT ) if m_is_st
          else b6( CAUSE_LOAD_PAGE_FAULT )
        )
        s.iq_need_ptw_w[ p ] @= (
          iq_ok & ( ~m_mis ) & ( ~s.dperm[ p ].fault ) & s.dperm[ p ].need_walk
        )
        s.st_agu_fire[ p ] @= (
          iq_ok & m_is_st & ( ~m_mis ) & s.dperm[ p ].tlb_ok
        )
        s.ld_miss_req_w[ p ] @= (
          ld_q_en & ( ~s.sq.ld_sq_block[ p ] ) & ( ~stlf_hit ) & ( ~dc_hit ) &
          ( ( ~is_mmio ) | ( s.sel_mem_rob[ p ] == s.rob_head ) )
        )

      # Head SC reservation check (uses Port 0 DTLB)
      sc_fail = (
        ( s.head_state == b3( HEAD_AMO_XLATE ) ) &
        s.head_is_sc & s.dperm[ 0 ].tlb_ok &
        ( ~( s.lr_valid & ( s.lr_addr == s.dperm[ 0 ].paddr ) ) )
      )
      s.head_sc_fail_w @= sc_fail

      # Vector unit fast L1D hit & immediate fault evaluation (uses Port 0)
      vec_act    = s.vec_busy & s.vec_mem_req_val & ( ~s.ptw.busy )
      vec_pa     = s.dperm[ 0 ].paddr
      vec_mmio   = ( vec_pa >= b64( MMIO_LO ) ) & ( vec_pa < b64( MMIO_HI ) )
      vec_flt    = vec_act & s.dperm[ 0 ].fault
      vec_dc_hit = (
        vec_act & ( ~s.vec_mem_req_st ) & s.dperm[ 0 ].tlb_ok &
        ( ~vec_mmio ) & s.dcache.rd_hit[ 0 ] &
        ( s.dmem_owner == b3( DM_NONE ) )
      )
      sh_v = zext( vec_pa[ 0:3 ], 64 ) << b64( 3 )
      s.vec_hit_fast_w   @= vec_dc_hit
      s.vec_hit_data_w   @= s.dcache.rd_data[ 0 ] >> sh_v
      s.vec_fault_fast_w @= vec_flt
      s.vec_fault_ec_w   @= (
        b6( CAUSE_STORE_PAGE_FAULT ) if s.vec_mem_req_st
        else b6( CAUSE_LOAD_PAGE_FAULT )
      )
      s.vec_fault_etv_w  @= s.vec_mem_req_va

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
      raw_d  = b64( 0 )

      if s.head_state == b3( HEAD_SPLIT_XLATE ):
        if s.dperm[ 0 ].fault == b1( 1 ):
          h_trap = b1( 1 )
          h_tc   = (
            b6( CAUSE_STORE_PAGE_FAULT ) if s.head_is_store
            else b6( CAUSE_LOAD_PAGE_FAULT )
          )
          h_tv   = s.mem_cur_va0_w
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
        if s.dperm[ 0 ].fault == b1( 1 ):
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
        ) & ( ~s.dperm[ 0 ].fault ) & s.dperm[ 0 ].need_walk
      )
      vec_wants_ptw = (
        s.vec_busy & s.vec_mem_req_val &
        ( ~s.dperm[ 0 ].fault ) & s.dperm[ 0 ].need_walk
      )
      iq_p0_ptw = (
        ( s.head_state == b3( HEAD_IDLE ) ) & ( ~s.vec_busy ) &
        s.iq_need_ptw_w[ 0 ] &
        ( ~s.st_head_issue ) & ( ~s.head_split_start ) & ( ~s.br_mispred )
      )
      iq_p1_ptw = (
        ( s.head_state == b3( HEAD_IDLE ) ) & ( ~s.vec_busy ) &
        ( ~iq_p0_ptw ) & s.iq_need_ptw_w[ 1 ] &
        ( ~s.st_head_issue ) & ( ~s.head_split_start ) & ( ~s.br_mispred )
      )
      st_d_ptw = can_ptw & ( head_wants_ptw | vec_wants_ptw | iq_p0_ptw | iq_p1_ptw )
      st_i_ptw = (
        can_ptw & ( ~st_d_ptw ) & ( ~s.vec_busy ) &
        ( ~s.st_head_issue ) & ( ~s.head_split_start ) & ( ~s.br_mispred ) &
        ( s.f2d_cnt <= b5( 16 - width ) ) & ( ~s.wfi_stall ) & ( ~s.if_exc_hold ) &
        ( ~s.if_wait_imem ) & ( ~s.if_fault ) & s.if_need_walk
      )
      s.ptw_start_dmem_w @= st_d_ptw
      s.ptw_start_imem_w @= st_i_ptw
      s.ptw_start_vec_w  @= can_ptw & vec_wants_ptw
      s.ptw_iq_port_w    @= b1( 1 ) if ( ( ~head_wants_ptw ) & ( ~vec_wants_ptw ) & iq_p1_ptw ) else b1( 0 )

      ptw_va = s.mem_iq_va_out[ 1 ] if ( ( ~head_wants_ptw ) & ( ~vec_wants_ptw ) & iq_p1_ptw ) else s.mem_cur_va0_w
      ptw_st = s.sel_mem_is_store[ 1 ] if ( ( ~head_wants_ptw ) & ( ~vec_wants_ptw ) & iq_p1_ptw ) else s.mem_is_st0_w

      ptw_br_squash = (
        ( ( ~s.ptw_for_dmem ) & s.br_mispred ) |
        (
          s.ptw_for_dmem & s.ptw_is_iq_mem & s.br_mispred &
          ( ( s.ptw_rob - s.rob_head ) > ( s.br_mispred_rob - s.rob_head ) )
        )
      )
      s.ptw.start       @= st_d_ptw | st_i_ptw
      s.ptw.vaddr       @= ptw_va if st_d_ptw else s.if_va
      s.ptw.access_kind @= (
        ( b2( MMU_ACCESS_STORE ) if ptw_st else b2( MMU_ACCESS_LOAD ) )
        if st_d_ptw else b2( MMU_ACCESS_FETCH )
      )
      s.ptw.eff_priv    @= s.dmem_eff_priv if st_d_ptw else s.priv
      s.ptw.satp        @= s.satp
      s.ptw.mstatus     @= s.mstatus
      s.ptw.kill        @= s.flush_pre | ptw_br_squash

      # Priority: PTW > Head Split/AMO > VecMem > Commit Store > Spec Load Miss
      req_v = b1( 0 )
      req_t = b4( MemMsgType.READ )
      req_a = b64( 0 )
      req_l = b3( 0 )
      req_d = b64( 0 )
      rk    = b3( DM_NONE )
      ld_p  = b1( 0 )

      # Default locals
      sh_w = b64( 0 ); ssz = b4( 8 ); lsz = b4( 8 ); vsz = b4( 8 )
      vpa = b64( 0 ); lpa = b64( 0 )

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
            ( ~s.dperm[ 0 ].fault ) & s.dperm[ 0 ].tlb_ok
          ):
            sh_w  = zext( s.head_byte_idx, 64 ) << b64( 3 )
            req_v = b1( 1 )
            req_t = (
              b4( MemMsgType.WRITE ) if s.head_is_store
              else b4( MemMsgType.READ )
            )
            req_a = s.dperm[ 0 ].paddr
            req_l = b3( 1 )
            req_d = ( s.head_wdata >> sh_w ) & b64( 0xFF )
            rk    = b3( DM_SPLIT )
          elif (
            ( s.head_state == b3( HEAD_AMO_XLATE ) ) &
            ( ~s.dperm[ 0 ].fault ) & s.dperm[ 0 ].tlb_ok & ( ~s.head_sc_fail_w )
          ):
            req_v = b1( 1 )
            req_t = (
              b4( MemMsgType.WRITE ) if s.head_is_sc
              else b4( MemMsgType.READ )
            )
            req_a = s.dperm[ 0 ].paddr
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
          elif (
            s.vec_busy & s.vec_mem_req_val &
            ( ~s.dperm[ 0 ].fault ) & s.dperm[ 0 ].tlb_ok &
            ( ~s.vec_hit_fast_w )
          ):
            vsz    = s.vec_mem_req_size
            vpa    = s.dperm[ 0 ].paddr
            v_dram = vpa >= b64( MMIO_HI )
            req_v  = b1( 1 )
            if s.vec_mem_req_st == b1( 1 ):
              req_t = b4( MemMsgType.WRITE )
              req_a = vpa
              req_l = b3( 0 ) if vsz == b4( 8 ) else trunc( vsz, 3 )
              req_d = s.vec_mem_req_data
            else:
              req_t = b4( MemMsgType.READ )
              if v_dram == b1( 1 ):
                req_a = vpa & b64( 0xFFFFFFFFFFFFFFF8 )
                req_l = b3( 0 )
              else:
                req_a = vpa
                req_l = b3( 0 ) if vsz == b4( 8 ) else trunc( vsz, 3 )
              req_d = b64( 0 )
            rk = b3( DM_VEC )
          elif ( s.head_state == b3( HEAD_IDLE ) ) & ( ~s.vec_busy ) & s.st_head_issue:
            ssz   = s.sq.head_size
            req_v = b1( 1 )
            req_t = b4( MemMsgType.WRITE )
            req_a = s.sq.head_paddr
            req_l = b3( 0 ) if ssz == b4( 8 ) else trunc( ssz, 3 )
            req_d = s.sq.head_data
            rk    = b3( DM_COMMIT_ST )
          elif (
            ( s.head_state == b3( HEAD_IDLE ) ) & ( ~s.vec_busy ) &
            ( ~s.head_split_start ) & ( ~s.br_mispred ) &
            ( s.ld_miss_req_w[ 0 ] | s.ld_miss_req_w[ 1 ] )
          ):
            if s.ld_miss_req_w[ 0 ] == b1( 1 ):
              ld_p = b1( 0 )
              lsz  = s.sel_mem_size[ 0 ]
              lpa  = s.dperm[ 0 ].paddr
              req_t = b4( MemMsgType.READ )
              if lpa >= b64( MMIO_HI ):
                req_a = lpa & b64( 0xFFFFFFFFFFFFFFF8 )
                req_l = b3( 0 )
              else:
                req_a = lpa
                req_l = b3( 0 ) if lsz == b4( 8 ) else trunc( lsz, 3 )
            else:
              ld_p = b1( 1 )
              lsz  = s.sel_mem_size[ 1 ]
              lpa  = s.dperm[ 1 ].paddr
              req_t = b4( MemMsgType.READ )
              if lpa >= b64( MMIO_HI ):
                req_a = lpa & b64( 0xFFFFFFFFFFFFFFF8 )
                req_l = b3( 0 )
              else:
                req_a = lpa
                req_l = b3( 0 ) if lsz == b4( 8 ) else trunc( lsz, 3 )
            req_v = b1( 1 )
            req_d = b64( 0 )
            rk    = b3( DM_SPEC_LD )

      s.dmem_req_val       @= req_v
      s.dmem_req_type      @= req_t
      s.dmem_req_addr      @= req_a
      s.dmem_req_len       @= req_l
      s.dmem_req_data      @= req_d
      s.dmem_req_cacheable @= (
        ( ( rk == b3( DM_SPEC_LD ) ) |
          ( ( rk == b3( DM_VEC ) ) & ( ~s.vec_mem_req_st ) ) ) &
        ( req_l == b3( 0 ) ) & ( req_a[ 0:3 ] == b3( 0 ) ) &
        ( req_a >= b64( MMIO_HI ) )
      )
      s.dmem_req_pre_w     @= rk
      s.ld_dmem_port_w     @= ld_p

    #---------------------------------------------------------------------
    # 3B. Handshake Fire, PTW Routing, SQ/DCache/ICache Coherence & VecResp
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

      # Route PTW leaf refill (coherently to BOTH DTLBs or ITLB) & faults
      dtlb_ref = s.ptw.refill_en & s.ptw_for_dmem
      s.dtlb[ 0 ].refill_en @= dtlb_ref
      s.dtlb[ 1 ].refill_en @= dtlb_ref
      s.itlb_refill_en      @= s.ptw.refill_en & ( ~s.ptw_for_dmem )

      ptw_flt_d = s.ptw.done_fault & s.ptw_for_dmem
      ptw_flt_v = ptw_flt_d & s.ptw_for_vec
      s.ptw_imem_fault  @= s.ptw.done_fault & ( ~s.ptw_for_dmem )
      s.ptw_iq_flt_v    @= ptw_flt_d & s.ptw_is_iq_mem
      s.ptw_iq_flt_rob  @= s.ptw_rob
      s.ptw_iq_flt_iq   @= s.ptw_iq_idx
      s.ptw_head_fault  @= ptw_flt_d & ( ~s.ptw_is_iq_mem ) & ( ~s.ptw_for_vec )
      s.ptw_head_epc    @= s.head_pc
      s.ptw_fault_cause @= s.ptw.fault_cause
      s.ptw_fault_tval  @= s.ptw.fault_tval

      # Dual-port MemIQ slot deallocation
      s.mem_dealloc_en[ 0 ] @= (
        s.ld_fast_cdb_v[ 0 ] |
        ( ( rk == b3( DM_SPEC_LD ) ) & ( s.ld_dmem_port_w == b1( 0 ) ) ) |
        s.st_agu_fire[ 0 ] |
        s.mem_iq_mis_fire[ 0 ] |
        s.mem_iq_flt_fire[ 0 ]
      )
      s.mem_dealloc_en[ 1 ] @= (
        s.ld_fast_cdb_v[ 1 ] |
        ( ( rk == b3( DM_SPEC_LD ) ) & ( s.ld_dmem_port_w == b1( 1 ) ) ) |
        s.st_agu_fire[ 1 ] |
        s.mem_iq_mis_fire[ 1 ] |
        s.mem_iq_flt_fire[ 1 ]
      )

      # Store Queue dual-port updates
      s.sq.pop_head @= (
        s.st_head_done | ( s.head_pop_one & s.head_retire_is_st )
      )
      for p in range( 2 ):
        s.sq.agu_fill_en[ p ]    @= s.st_agu_fire[ p ]
        s.sq.agu_fill_idx[ p ]   @= s.sel_mem_sq_idx[ p ]
        s.sq.agu_fill_vaddr[ p ] @= s.mem_iq_va_out[ p ]
        s.sq.agu_fill_paddr[ p ] @= s.dperm[ p ].paddr
        s.sq.agu_fill_data[ p ]  @= s.sel_mem_s2_val[ p ]
        s.sq.mis_fill_en[ p ]    @= s.mem_iq_mis_fire[ p ] & s.sel_mem_is_store[ p ]
        s.sq.mis_fill_idx[ p ]   @= s.sel_mem_sq_idx[ p ]
        s.sq.flt_fill_en[ p ]    @= s.mem_iq_flt_fire[ p ] & s.sel_mem_is_store[ p ]
        s.sq.flt_fill_idx[ p ]   @= s.sel_mem_sq_idx[ p ]
      s.sq.ptw_flt_en  @= ptw_flt_d & s.ptw_is_iq_mem & s.ptw_is_st_op
      s.sq.ptw_flt_idx @= s.ptw_sq_idx

      # Vector unit handshake & response mux (fast L1D hit / fault / dmem)
      s.vec_mem_req_rdy @= (
        ( rk == b3( DM_VEC ) ) |
        s.vec_hit_fast_w |
        s.vec_fault_fast_w |
        ptw_flt_v
      )

      vec_dmem_ok = ( s.dmem_owner == b3( DM_VEC ) ) & s.dmem_resp_val
      sh_vd       = zext( s.vec_dmem_pa[ 0:3 ], 64 ) << b64( 3 )
      vd_raw      = (
        ( s.dmem_resp_data >> sh_vd ) if s.vec_dmem_cache == b1( 1 )
        else s.dmem_resp_data
      )
      s.vec_mem_resp_val  @= s.vec_pend_hit | s.vec_pend_exc | vec_dmem_ok
      s.vec_mem_resp_data @= s.vec_pend_data if s.vec_pend_hit == b1( 1 ) else vd_raw
      s.vec_mem_resp_exc  @= s.vec_pend_exc | ( vec_dmem_ok & s.dmem_resp_err )
      s.vec_mem_resp_ec   @= (
        s.vec_pend_ec if s.vec_pend_exc == b1( 1 ) else (
          b6( CAUSE_STORE_ACCESS_FAULT ) if s.vec_dmem_is_st
          else b6( CAUSE_LOAD_ACCESS_FAULT )
        )
      )
      s.vec_mem_resp_etv  @= s.vec_pend_etv if s.vec_pend_exc == b1( 1 ) else s.vec_dmem_va

      # Coherent write-through L1D cache update & L1I store-snoop on every committed write
      wr_en  = b1( 0 )
      wr_pa  = b64( 0 )
      wr_sz  = b4( 8 )
      wr_dat = b64( 0 )
      if rk == b3( DM_COMMIT_ST ):
        wr_en  = b1( 1 )
        wr_pa  = s.sq.head_paddr
        wr_sz  = s.sq.head_size
        wr_dat = s.sq.head_data
      elif ( rk == b3( DM_SPLIT ) ) & s.head_is_store:
        wr_en  = b1( 1 )
        wr_pa  = s.dperm[ 0 ].paddr
        wr_sz  = b4( 1 )
        wr_dat = ( s.head_wdata >> ( zext( s.head_byte_idx, 64 ) << b64( 3 ) ) ) & b64( 0xFF )
      elif ( rk == b3( DM_AMO_RD ) ) & s.head_is_sc:
        wr_en  = b1( 1 )
        wr_pa  = s.dperm[ 0 ].paddr
        wr_sz  = b4( 4 ) if s.head_is_w32 == b1( 1 ) else b4( 8 )
        wr_dat = s.head_wdata
      elif rk == b3( DM_AMO_WR ):
        wr_en  = b1( 1 )
        wr_pa  = s.head_paddr
        wr_sz  = b4( 4 ) if s.head_is_w32 == b1( 1 ) else b4( 8 )
        wr_dat = s.amo_alu.new_val
      elif ( rk == b3( DM_VEC ) ) & s.vec_mem_req_st:
        wr_en  = b1( 1 )
        wr_pa  = s.dperm[ 0 ].paddr
        wr_sz  = s.vec_mem_req_size
        wr_dat = s.vec_mem_req_data

      err_commit_st = s.dmem_owner == b3( DM_COMMIT_ST )
      err_head_wr   = (
        ( ( s.dmem_owner == b3( DM_SPLIT ) ) & s.head_is_store ) |
        ( ( s.dmem_owner == b3( DM_AMO_RD ) ) & s.head_is_sc ) |
        ( s.dmem_owner == b3( DM_AMO_WR ) )
      )
      err_vec_st = ( s.dmem_owner == b3( DM_VEC ) ) & s.vec_dmem_is_st
      st_err_inv = (
        s.dmem_resp_val & s.dmem_resp_err &
        ( err_commit_st | err_head_wr | err_vec_st )
      )
      inv_pa = b64( 0 )
      if st_err_inv == b1( 1 ):
        if   err_commit_st == b1( 1 ): inv_pa = s.sq.head_paddr
        elif err_vec_st    == b1( 1 ): inv_pa = s.vec_dmem_pa
        else:                          inv_pa = s.head_paddr

      s.dcache.st_en     @= wr_en
      s.dcache.st_paddr  @= wr_pa
      s.dcache.st_size   @= wr_sz
      s.dcache.st_data   @= wr_dat
      s.dcache.inv_en    @= st_err_inv
      s.dcache.inv_paddr @= inv_pa

      s.ic_snoop_en    @= wr_en
      s.ic_snoop_paddr @= wr_pa

      # Fill L1D cache on returning cacheable load miss (scalar or vector)
      sc_fill = s.lsu_resp_cdb_v & s.dmem_ld_cache & ( ~wr_en ) & ( ~s.flush_all )
      vc_fill = (
        vec_dmem_ok & ( ~s.dmem_resp_err ) & ( ~s.vec_dmem_is_st ) &
        s.vec_dmem_cache & ( ~wr_en ) & ( ~s.flush_all )
      )
      s.dcache.fill_en    @= sc_fill | vc_fill
      s.dcache.fill_paddr @= s.dmem_ld_paddr if sc_fill == b1( 1 ) else s.vec_dmem_pa
      s.dcache.fill_data  @= s.dmem_resp_data

    #---------------------------------------------------------------------
    # 4. Sequential LSU, Head Split/AMO, Vector Bridge, PTW & LR/SC State
    #---------------------------------------------------------------------

    @update_ff
    def up_lsu_ff():
      if s.reset:
        s.dmem_owner     <<= b3( DM_NONE )
        s.dmem_ld_rob    <<= RobTagT( 0 )
        s.dmem_ld_vaddr  <<= b64( 0 )
        s.dmem_ld_paddr  <<= b64( 0 )
        s.dmem_ld_size   <<= b4( 8 )
        s.dmem_ld_uns    <<= b1( 0 )
        s.dmem_ld_fp     <<= b1( 0 )
        s.dmem_ld_cache  <<= b1( 0 )
        s.dmem_ld_killed <<= b1( 0 )

        s.vec_dmem_is_st <<= b1( 0 )
        s.vec_dmem_va    <<= b64( 0 )
        s.vec_dmem_pa    <<= b64( 0 )
        s.vec_dmem_sz    <<= b4( 8 )
        s.vec_dmem_cache <<= b1( 0 )
        s.vec_pend_hit   <<= b1( 0 )
        s.vec_pend_data  <<= b64( 0 )
        s.vec_pend_exc   <<= b1( 0 )
        s.vec_pend_ec    <<= b6( 0 )
        s.vec_pend_etv   <<= b64( 0 )

        s.ptw_for_dmem   <<= b1( 0 )
        s.ptw_for_vec    <<= b1( 0 )
        s.ptw_is_iq_mem  <<= b1( 0 )
        s.ptw_rob        <<= RobTagT( 0 )
        s.ptw_iq_idx     <<= b5( 0 )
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
        s.dmem_owner   <<= s.dmem_owner_next_w
        s.vec_pend_hit <<= b1( 0 )
        s.vec_pend_exc <<= b1( 0 )

        # LR/SC reservation clear on trap / MRET / SRET / committed writes
        if s.lr_clear_ctrl == b1( 1 ):
          s.lr_valid <<= b1( 0 )

        if s.dmem_req_kind_w == b3( DM_COMMIT_ST ):
          if (
            s.lr_valid &
            ( ( s.lr_addr & b64( 0xFFFFFFFFFFFFFFF8 ) ) ==
              ( s.sq.head_paddr & b64( 0xFFFFFFFFFFFFFFF8 ) ) )
          ):
            s.lr_valid <<= b1( 0 )

        if ( s.dmem_req_kind_w == b3( DM_VEC ) ) & s.vec_mem_req_st:
          if (
            s.lr_valid &
            ( ( s.lr_addr & b64( 0xFFFFFFFFFFFFFFF8 ) ) ==
              ( s.dperm[ 0 ].paddr & b64( 0xFFFFFFFFFFFFFFF8 ) ) )
          ):
            s.lr_valid <<= b1( 0 )

        if s.flush_all == b1( 1 ):
          s.head_state <<= b3( HEAD_IDLE )
          if s.dmem_owner_next_w == b3( DM_SPEC_LD ):
            s.dmem_ld_killed <<= b1( 1 )
        else:
          # Latch vector fast L1D hit / immediate fault / PTW fault response
          if s.vec_hit_fast_w == b1( 1 ):
            s.vec_pend_hit  <<= b1( 1 )
            s.vec_pend_data <<= s.vec_hit_data_w
          elif s.vec_fault_fast_w == b1( 1 ):
            s.vec_pend_exc <<= b1( 1 )
            s.vec_pend_ec  <<= s.vec_fault_ec_w
            s.vec_pend_etv <<= s.vec_fault_etv_w
          elif s.ptw.done_fault & s.ptw_for_dmem & s.ptw_for_vec:
            s.vec_pend_exc <<= b1( 1 )
            s.vec_pend_ec  <<= s.ptw.fault_cause
            s.vec_pend_etv <<= s.ptw.fault_tval

          if s.dmem_req_kind_w == b3( DM_VEC ):
            vpa = s.dperm[ 0 ].paddr
            s.vec_dmem_is_st <<= s.vec_mem_req_st
            s.vec_dmem_va    <<= s.vec_mem_req_va
            s.vec_dmem_pa    <<= vpa
            s.vec_dmem_sz    <<= s.vec_mem_req_size
            s.vec_dmem_cache <<= b1( 1 ) if vpa >= b64( MMIO_HI ) else b1( 0 )

          # Record PTW sidecar metadata
          if s.ptw.state_out == b2( PTW_IDLE ):
            if s.ptw_start_dmem_w == b1( 1 ):
              s.ptw_for_dmem  <<= b1( 1 )
              s.ptw_for_vec   <<= s.ptw_start_vec_w
              is_iq = ( s.head_state == b3( HEAD_IDLE ) ) & ( ~s.ptw_start_vec_w )
              s.ptw_is_iq_mem <<= is_iq
              if s.ptw_iq_port_w == b1( 1 ):
                s.ptw_iq_idx   <<= s.sel_mem_iq[ 1 ]
                s.ptw_rob      <<= s.sel_mem_rob[ 1 ] if is_iq else s.rob_head
                s.ptw_sq_idx   <<= s.sel_mem_sq_idx[ 1 ]
                s.ptw_is_st_op <<= s.sel_mem_is_store[ 1 ]
              else:
                s.ptw_iq_idx   <<= s.sel_mem_iq[ 0 ]
                s.ptw_rob      <<= s.sel_mem_rob[ 0 ] if is_iq else s.rob_head
                s.ptw_sq_idx   <<= s.sel_mem_sq_idx[ 0 ]
                s.ptw_is_st_op <<= s.sel_mem_is_store[ 0 ]
            elif s.ptw_start_imem_w == b1( 1 ):
              s.ptw_for_dmem  <<= b1( 0 )
              s.ptw_for_vec   <<= b1( 0 )
              s.ptw_is_iq_mem <<= b1( 0 )

          # Head split / AMO FSM transitions
          if s.head_state == b3( HEAD_SPLIT_XLATE ):
            if s.dmem_req_kind_w == b3( DM_SPLIT ):
              s.head_paddr <<= s.dperm[ 0 ].paddr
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
              s.head_paddr <<= s.dperm[ 0 ].paddr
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

          # Speculative aligned load miss metadata & branch-mispredict kill
          if s.dmem_req_kind_w == b3( DM_SPEC_LD ):
            if s.ld_dmem_port_w == b1( 0 ):
              s.dmem_ld_rob    <<= s.sel_mem_rob[ 0 ]
              s.dmem_ld_vaddr  <<= s.mem_iq_va_out[ 0 ]
              s.dmem_ld_paddr  <<= s.dperm[ 0 ].paddr
              s.dmem_ld_size   <<= s.sel_mem_size[ 0 ]
              s.dmem_ld_uns    <<= s.sel_mem_uns[ 0 ]
              s.dmem_ld_fp     <<= s.sel_mem_is_fp[ 0 ]
              s.dmem_ld_cache  <<= (
                b1( 1 ) if s.dperm[ 0 ].paddr >= b64( MMIO_HI ) else b1( 0 )
              )
            else:
              s.dmem_ld_rob    <<= s.sel_mem_rob[ 1 ]
              s.dmem_ld_vaddr  <<= s.mem_iq_va_out[ 1 ]
              s.dmem_ld_paddr  <<= s.dperm[ 1 ].paddr
              s.dmem_ld_size   <<= s.sel_mem_size[ 1 ]
              s.dmem_ld_uns    <<= s.sel_mem_uns[ 1 ]
              s.dmem_ld_fp     <<= s.sel_mem_is_fp[ 1 ]
              s.dmem_ld_cache  <<= (
                b1( 1 ) if s.dperm[ 1 ].paddr >= b64( MMIO_HI ) else b1( 0 )
              )
            s.dmem_ld_killed <<= b1( 0 )
          elif (
            s.br_mispred & ( s.dmem_owner_next_w == b3( DM_SPEC_LD ) ) &
            ( ( s.dmem_ld_rob - s.rob_head ) >
              ( s.br_mispred_rob - s.rob_head ) )
          ):
            s.dmem_ld_killed <<= b1( 1 )
