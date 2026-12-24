"""
==========================================================================
HpCommitUnit.py
==========================================================================
10-Wide (configurable 4..12) In-Order Commit, Architectural Register Files,
RV64GCV Privileged CSR / Trap Controller, 512-Bit RVV 1.0 (`Zve64d`) Vector
Execution Engine, Serialized SYSTEM/CSR/FENCE Handler, and Manager Stream
Interface (`mngr2proc`/`proc2mngr`) for `HpOooProc`.

Structurally composes:
  - `CsrFile( has_vector=True, vlen_bytes=64 )`: Full RV64GCV Privileged
    v1.12 CSR file (`misa.V = 1`, `mstatus.VS`, `vstart`/`vxsat`/`vxrm`/
    `vcsr`/`vl`/`vtype`/`vlenb = 64`), interrupt arbiter, unified M/S trap
    controller, and Batten custom CSRs.
  - `VecUnit`: 512-bit (`VLEN=512`, `ELEN=64`) RVV 1.0 SIMD vector engine
    with `32 × 512`-bit VRF and `8` parallel IEEE-754 `Fpu` SIMD lanes
    (16 FP64 FLOPs/cycle), executing cleanly at architectural commit
    boundaries with precise `vstart` Sv39 trap semantics.
  - `IntRegFile( nread=2*W, nwrite=W, bypass=False )`: Architectural x0..x31.
  - `FpRegFile( nread=3*W, nwrite=W, bypass=False )`: Architectural f0..f31.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

from ....isa.defs import (
  CAUSE_BREAKPOINT,
  CAUSE_ECALL_M,
  CAUSE_ECALL_S,
  CAUSE_ECALL_U,
  CAUSE_ILLEGAL_INST,
  CAUSE_LOAD_MISALIGNED,
  CAUSE_STORE_MISALIGNED,
  CSR_MNGR2PROC,
  CSR_PROC2MNGR,
  CSR_SATP,
  OP_MISC_MEM,
  OP_SYSTEM,
  OP_VEC,
  PRIV_M,
  PRIV_S,
  PRIV_U,
)
from ....units.CsrFile import CsrFile
from ....units.RegFile import FpRegFile, IntRegFile
from .HpLsuUnit import DM_COMMIT_ST, DM_NONE
from ....units.VecUnit import VecUnit

#-------------------------------------------------------------------------
# HpCommitUnit
#-------------------------------------------------------------------------

class HpCommitUnit( Component ):

  def construct(
    s,
    width            : int = 10,
    rob_size         : int = 512,
    default_reset_pc : int = 0x80000000,
  ):
    assert 4 <= width <= 12
    assert rob_size in ( 256, 512 )
    s.default_reset_pc = default_reset_pc

    rob_bits  = rob_size.bit_length() - 1
    rob_cnt_b = rob_size.bit_length()
    RobTagT   = mk_bits( rob_bits )
    RobCntT   = mk_bits( rob_cnt_b )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.reset_pc        = InPort ( Bits64 )
    s.core_id         = InPort ( Bits64 )
    s.mtime           = InPort ( Bits64 )
    s.meip            = InPort ( Bits1  )
    s.seip            = InPort ( Bits1  )
    s.mtip            = InPort ( Bits1  )
    s.msip            = InPort ( Bits1  )

    # Manager stream ports (val/rdy)
    s.mngr2proc_val   = InPort ( Bits1  )
    s.mngr2proc_rdy   = OutPort( Bits1  )
    s.mngr2proc_msg   = InPort ( Bits64 )
    s.proc2mngr_val   = OutPort( Bits1  )
    s.proc2mngr_rdy   = InPort ( Bits1  )
    s.proc2mngr_msg   = OutPort( Bits64 )

    # ARF read ports (wired to HpDecodeRename)
    s.xrf_raddr       = [ InPort ( Bits5  ) for _ in range( 2 * width ) ]
    s.xrf_rdata       = [ OutPort( Bits64 ) for _ in range( 2 * width ) ]
    s.frf_raddr       = [ InPort ( Bits5  ) for _ in range( 3 * width ) ]
    s.frf_rdata       = [ OutPort( Bits64 ) for _ in range( 3 * width ) ]

    # Registered status from ROB, LSU, FPU, FetchQueue (Layer 0)
    s.rob_head        = InPort ( RobTagT )
    s.rob_cnt         = InPort ( RobCntT )
    s.head_state      = InPort ( Bits3   )
    s.head_idle       = InPort ( Bits1   )
    s.dmem_owner      = InPort ( Bits3   )
    s.dmem_resp_val   = InPort ( Bits1   )
    s.ptw_busy        = InPort ( Bits1   )
    s.fpu_busy        = InPort ( Bits1   )
    s.f2d_cnt         = InPort ( Bits5   )
    s.f2d_pc0         = InPort ( Bits64  )
    s.f2d_raw0        = InPort ( Bits32  )
    s.f2d_exc0        = InPort ( Bits1   )
    s.f2d_exc_cause0  = InPort ( Bits6   )
    s.f2d_exc_tval0   = InPort ( Bits64  )

    # Lane-0 decode inputs (Layer 1 from HpDecodeRename)
    s.lane0_inst        = InPort ( Bits32 )
    s.lane0_inst_len    = InPort ( Bits64 )
    s.lane0_is_rvc      = InPort ( Bits1  )
    s.lane0_illegal     = InPort ( Bits1  )
    s.lane0_rvc_illegal = InPort ( Bits1  )
    s.lane0_is_serial   = InPort ( Bits1  )
    s.lane0_is_lr       = InPort ( Bits1  )
    s.lane0_is_sc       = InPort ( Bits1  )
    s.lane0_is_amo      = InPort ( Bits1  )
    s.lane0_is_w32      = InPort ( Bits1  )
    s.lane0_is_vec      = InPort ( Bits1  )
    s.lane0_vec_is_cfg  = InPort ( Bits1  )

    # ROB commit evaluation & W-entry head window
    s.commit_cnt        = InPort ( Bits4  )
    s.commit_trap       = InPort ( Bits1  )
    s.commit_trap_cause = InPort ( Bits6  )
    s.commit_trap_tval  = InPort ( Bits64 )
    s.commit_trap_epc   = InPort ( Bits64 )
    s.st_head_done      = InPort ( Bits1  )
    s.head_split_start  = InPort ( Bits1  )

    s.rob_head_pc       = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.rob_head_next_pc  = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.rob_head_raw      = [ InPort ( Bits32 ) for _ in range( width ) ]
    s.rob_head_is_rvc   = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_rd       = [ InPort ( Bits5  ) for _ in range( width ) ]
    s.rob_head_we_x     = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_we_f     = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_val      = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.rob_head_fflags   = [ InPort ( Bits5  ) for _ in range( width ) ]
    s.rob_head_is_ctrl  = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_is_br    = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_is_jalr  = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_br_type  = [ InPort ( Bits2  ) for _ in range( width ) ]
    s.rob_head_br_taken = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_mispred  = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.rob_head_ghr      = [ InPort ( Bits24 ) for _ in range( width ) ]
    s.rob_head_bpu_meta = [ InPort ( Bits12 ) for _ in range( width ) ]

    # Head-serialized split/AMO & PTW fault inputs from HpLsuUnit
    s.head_trap_en        = InPort ( Bits1  )
    s.head_trap_epc       = InPort ( Bits64 )
    s.head_trap_cause     = InPort ( Bits6  )
    s.head_trap_tval      = InPort ( Bits64 )

    s.head_retire_en      = InPort ( Bits1  )
    s.head_retire_is_st   = InPort ( Bits1  )
    s.head_retire_is_fp   = InPort ( Bits1  )
    s.head_retire_rd      = InPort ( Bits5  )
    s.head_retire_val     = InPort ( Bits64 )
    s.head_retire_pc      = InPort ( Bits64 )
    s.head_retire_next_pc = InPort ( Bits64 )
    s.head_retire_raw     = InPort ( Bits32 )
    s.head_retire_is_rvc  = InPort ( Bits1  )

    s.ptw_head_fault      = InPort ( Bits1  )
    s.ptw_head_epc        = InPort ( Bits64 )
    s.ptw_fault_cause     = InPort ( Bits6  )
    s.ptw_fault_tval      = InPort ( Bits64 )

    # Vector unit <-> HpLsuUnit memory master bridge
    s.vec_mem_req_val  = OutPort( Bits1  )
    s.vec_mem_req_rdy  = InPort ( Bits1  )
    s.vec_mem_req_st   = OutPort( Bits1  )
    s.vec_mem_req_va   = OutPort( Bits64 )
    s.vec_mem_req_size = OutPort( Bits4  )
    s.vec_mem_req_data = OutPort( Bits64 )
    s.vec_mem_resp_val = InPort ( Bits1  )
    s.vec_mem_resp_data= InPort ( Bits64 )
    s.vec_mem_resp_exc = InPort ( Bits1  )
    s.vec_mem_resp_ec  = InPort ( Bits6  )
    s.vec_mem_resp_etv = InPort ( Bits64 )

    # Layer-0 architectural & observability outputs
    s.arch_pc_out      = OutPort( Bits64 )
    s.wfi_stall_out    = OutPort( Bits1  )
    s.vec_busy_out     = OutPort( Bits1  )
    s.priv_out         = OutPort( Bits2  )
    s.mstatus_out      = OutPort( Bits64 )
    s.satp_out         = OutPort( Bits64 )
    s.fs_on_out        = OutPort( Bits1  )
    s.vs_on_out        = OutPort( Bits1  )
    s.frm_out          = OutPort( Bits3  )
    s.dmem_eff_priv    = OutPort( Bits2  )
    s.commit_inst      = OutPort( Bits1  )
    s.commit_pc        = OutPort( Bits64 )
    s.commit_inst_bits = OutPort( Bits32 )
    s.mcycle_out       = OutPort( Bits64 )
    s.minstret_out     = OutPort( Bits64 )
    s.stats_en         = OutPort( Bits1  )

    # Layer-1 serialized & IRQ control outputs
    s.take_irq         = OutPort( Bits1  )
    s.exec_serial      = OutPort( Bits1  )
    s.launch_amo       = OutPort( Bits1  )
    s.launch_amo_ok    = OutPort( Bits1  )
    s.launch_vec       = OutPort( Bits1  )

    # Layer-2B / Layer-3 flush, trap, redirect & TAGE BPU train outputs
    s.flush_pre        = OutPort( Bits1  )
    s.flush_all        = OutPort( Bits1  )
    s.flush_icache     = OutPort( Bits1  )
    s.flush_tlb        = OutPort( Bits1  )
    s.lr_clear_ctrl    = OutPort( Bits1  )
    s.trap_en_out      = OutPort( Bits1  )
    s.trap_pc_out      = OutPort( Bits64 )
    s.redirect_en_out  = OutPort( Bits1  )
    s.redirect_pc_out  = OutPort( Bits64 )

    s.bpu_upd_en       = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.bpu_upd_pc       = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.bpu_upd_is_br    = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.bpu_upd_is_jalr  = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.bpu_upd_taken    = [ OutPort( Bits1  ) for _ in range( width ) ]
    s.bpu_upd_target   = [ OutPort( Bits64 ) for _ in range( width ) ]
    s.bpu_upd_br_type  = [ OutPort( Bits2  ) for _ in range( width ) ]
    s.bpu_upd_ghr      = [ OutPort( Bits24 ) for _ in range( width ) ]
    s.bpu_upd_meta     = [ OutPort( Bits12 ) for _ in range( width ) ]
    s.bpu_upd_mispred  = [ OutPort( Bits1  ) for _ in range( width ) ]

    #---------------------------------------------------------------------
    # Submodules
    #---------------------------------------------------------------------

    s.csr = CsrFile( has_vector=True, vlen_bytes=64 )
    s.vec = VecUnit()
    s.xrf = IntRegFile( nread=2 * width, nwrite=width, bypass=False )
    s.frf = FpRegFile ( nread=3 * width, nwrite=width, bypass=False )

    # Direct structural wiring
    s.csr.core_id       //= s.core_id
    s.csr.numcores      //= b64( 1 )
    s.csr.mtime         //= s.mtime
    s.csr.meip          //= s.meip
    s.csr.seip          //= s.seip
    s.csr.mtip          //= s.mtip
    s.csr.msip          //= s.msip
    s.csr.mngr2proc_msg //= s.mngr2proc_msg

    s.priv_out          //= s.csr.priv_out
    s.mstatus_out       //= s.csr.mstatus_out
    s.satp_out          //= s.csr.satp_out
    s.fs_on_out         //= s.csr.fs_on
    s.vs_on_out         //= s.csr.vs_on
    s.dmem_eff_priv     //= s.csr.dmem_eff_priv
    s.mcycle_out        //= s.csr.mcycle_out
    s.minstret_out      //= s.csr.minstret_out
    s.stats_en          //= s.csr.stats_en_out

    # Vector unit <-> LSU memory bridge structural wiring
    s.vec_mem_req_val   //= s.vec.mem_req_val
    s.vec.mem_req_rdy   //= s.vec_mem_req_rdy
    s.vec_mem_req_st    //= s.vec.mem_req_st
    s.vec_mem_req_va    //= s.vec.mem_req_va
    s.vec_mem_req_size  //= s.vec.mem_req_size
    s.vec_mem_req_data  //= s.vec.mem_req_data
    s.vec.mem_resp_val  //= s.vec_mem_resp_val
    s.vec.mem_resp_data //= s.vec_mem_resp_data
    s.vec.mem_resp_exc  //= s.vec_mem_resp_exc
    s.vec.mem_resp_ec   //= s.vec_mem_resp_ec
    s.vec.mem_resp_etv  //= s.vec_mem_resp_etv

    for i in range( 2 * width ):
      s.xrf.raddr[ i ] //= s.xrf_raddr[ i ]
      s.xrf_rdata[ i ] //= s.xrf.rdata[ i ]
    for i in range( 3 * width ):
      s.frf.raddr[ i ] //= s.frf_raddr[ i ]
      s.frf_rdata[ i ] //= s.frf.rdata[ i ]

    #---------------------------------------------------------------------
    # Internal Registers & Wires
    #---------------------------------------------------------------------

    s.arch_pc        = Wire( Bits64 )
    s.wfi_stall      = Wire( Bits1  )
    s.commit_r       = Wire( Bits1  )
    s.commit_pc_r    = Wire( Bits64 )
    s.commit_inst_r  = Wire( Bits32 )

    s.vec_active_r   = Wire( Bits1  )
    s.vec_pc_r       = Wire( Bits64 )
    s.vec_next_pc_r  = Wire( Bits64 )
    s.vec_raw_r      = Wire( Bits32 )

    s.launch_amo_mis_w = Wire( Bits1  )
    s.launch_vec_ok_w  = Wire( Bits1  )
    s.launch_vec_ill_w = Wire( Bits1  )
    s.do_trap_pre_w    = Wire( Bits1  )
    s.trap_irq_pre_w   = Wire( Bits1  )
    s.trap_epc_pre_w   = Wire( Bits64 )
    s.trap_c_pre_w     = Wire( Bits6  )
    s.trap_tv_pre_w    = Wire( Bits64 )
    s.retire_cnt_w     = Wire( Bits4  )
    s.next_arch_pc_w   = Wire( Bits64 )
    s.arch_pc_we_w     = Wire( Bits1  )
    s.c_pc_w           = Wire( Bits64 )
    s.c_inst_w         = Wire( Bits32 )
    s.wfi_set_w        = Wire( Bits1  )
    s.mret_or_sret_w   = Wire( Bits1  )

    #---------------------------------------------------------------------
    # 0. Layer-0 Architectural & Observability Outputs
    #---------------------------------------------------------------------

    @update
    def up_arch_status():
      s.arch_pc_out      @= s.arch_pc
      s.wfi_stall_out    @= s.wfi_stall
      s.vec_busy_out     @= s.vec_active_r
      s.frm_out          @= s.csr.fcsr_out[ 5:8 ]
      s.commit_inst      @= s.commit_r
      s.commit_pc        @= s.commit_pc_r
      s.commit_inst_bits @= s.commit_inst_r

    #---------------------------------------------------------------------
    # 1. Layer-1 Async IRQ & Serialized Lane-0 Gates + CSR / Vec Drive
    #---------------------------------------------------------------------

    @update
    def up_serial_and_irq():
      dmem_pending = (
        ( ( s.dmem_owner != b3( DM_NONE ) ) & ( ~s.dmem_resp_val ) ) |
        s.ptw_busy | ( ~s.head_idle ) | s.fpu_busy | s.vec_active_r
      )
      st_busy_irq = (
        ( s.dmem_owner == b3( DM_COMMIT_ST ) ) & ( ~s.st_head_done )
      )
      t_irq = (
        s.csr.irq_pending & ( ~s.commit_trap ) &
        ( ~dmem_pending ) & ( ~st_busy_irq )
      )
      s.take_irq @= t_irq

      rob_empty_now = (
        ( s.rob_cnt == RobCntT( 0 ) ) & s.head_idle & ( ~s.ptw_busy ) &
        ( s.dmem_owner == b3( DM_NONE ) ) & ( ~s.fpu_busy ) &
        ( ~s.vec_active_r ) & ( ~s.wfi_stall )
      )
      lane0_amo = s.lane0_is_lr | s.lane0_is_sc | s.lane0_is_amo
      exec_ser  = (
        ( s.f2d_cnt != b5( 0 ) ) & s.lane0_is_serial &
        ( ~lane0_amo ) & ( ~s.lane0_is_vec ) & rob_empty_now & ( ~t_irq )
      )
      l_amo     = (
        ( s.f2d_cnt != b5( 0 ) ) & lane0_amo & rob_empty_now & ( ~t_irq )
      )
      l_vec     = (
        ( s.f2d_cnt != b5( 0 ) ) & s.lane0_is_vec & rob_empty_now & ( ~t_irq )
      )
      va_a      = s.xrf.rdata[ 0 ]
      amo_mis   = (
        ( va_a[ 0:2 ] != b2( 0 ) ) if s.lane0_is_w32 == b1( 1 )
        else ( va_a[ 0:3 ] != b3( 0 ) )
      )
      vec_needs_fp = (
        ( s.lane0_inst[ 0:7 ] == b7( OP_VEC ) ) &
        ( ( s.lane0_inst[ 12:15 ] == b3( 1 ) ) |
          ( s.lane0_inst[ 12:15 ] == b3( 5 ) ) )
      )
      vec_en_ok = s.csr.vs_on & ( ( ~vec_needs_fp ) | s.csr.fs_on )
      s.exec_serial      @= exec_ser
      s.launch_amo       @= l_amo
      s.launch_amo_mis_w @= amo_mis
      s.launch_amo_ok    @= l_amo & ( ~amo_mis )
      s.launch_vec_ok_w  @= l_vec & vec_en_ok
      s.launch_vec_ill_w @= l_vec & ( ~vec_en_ok )
      s.launch_vec       @= l_vec & vec_en_ok

      s.csr.raddr        @= s.lane0_inst[ 20:32 ]

      # Drive VecUnit launch interface
      s.vec.launch     @= l_vec & vec_en_ok
      s.vec.inst       @= s.lane0_inst
      s.vec.pc         @= s.f2d_pc0
      s.vec.rs1_val    @= s.xrf.rdata[ 0 ]
      s.vec.rs2_val    @= s.xrf.rdata[ 1 ]
      s.vec.fs1_val    @= s.frf.rdata[ 0 ]
      s.vec.frm        @= s.csr.fcsr_out[ 5:8 ]
      s.vec.csr_vl     @= s.csr.vl_out
      s.vec.csr_vtype  @= s.csr.vtype_out
      s.vec.csr_vstart @= s.csr.vstart_out

    #---------------------------------------------------------------------
    # 2A. Manager Stream Interface (acyclic: no val/rdy input feedback)
    #---------------------------------------------------------------------

    @update
    def up_mngr_ifc():
      inst0   = s.lane0_inst
      csr_f3  = inst0[ 12:15 ]
      csr_rs1 = inst0[ 15:20 ]
      csr_ad  = inst0[ 20:32 ]
      csr_op  = (
        ( ~s.reset ) & s.exec_serial & ( ~s.f2d_exc0 ) &
        ( ~s.lane0_illegal ) & ( inst0[ 0:7 ] == b7( OP_SYSTEM ) ) &
        ( csr_f3 != b3( 0 ) ) & ( csr_f3 != b3( 4 ) ) & s.csr.rvalid
      )
      do_wr   = ( csr_f3[ 0:2 ] == b2( 1 ) ) | ( csr_rs1 != b5( 0 ) )
      src_v   = (
        zext( csr_rs1, 64 ) if csr_f3[ 2:3 ] == b1( 1 )
        else s.xrf.rdata[ 0 ]
      )
      wr_val  = b64( 0 ) if csr_f3[ 0:2 ] == b2( 3 ) else src_v

      s.mngr2proc_rdy @= (
        csr_op & ( ~do_wr ) & ( csr_ad == b12( CSR_MNGR2PROC ) )
      )
      s.proc2mngr_val @= csr_op & do_wr & ( csr_ad == b12( CSR_PROC2MNGR ) )
      s.proc2mngr_msg @= wr_val

    #---------------------------------------------------------------------
    # 2B. 10-Wide Commit, VecUnit Completion, Serialized SYSTEM/CSR/FENCE
    #---------------------------------------------------------------------

    @update
    def up_commit_ctrl():
      do_trap     = b1( 0 )
      trap_is_irq = b1( 0 )
      trap_epc    = s.arch_pc
      trap_cause  = b6( 0 )
      trap_tval   = b64( 0 )
      retire_cnt  = b4( 0 )
      c_pc        = b64( 0 )
      c_inst      = b32( 0 )
      flush_pre   = b1( 0 )
      flush_ic    = b1( 0 )
      flush_tlb   = b1( 0 )
      redir_en    = b1( 0 )
      redir_pc    = b64( 0 )
      next_apc    = s.arch_pc
      apc_we      = b1( 0 )
      fs_dirty    = b1( 0 )
      vs_dirty    = b1( 0 )
      fflags_acc  = b5( 0 )
      wfi_set     = b1( 0 )
      mret_en     = b1( 0 )
      sret_en     = b1( 0 )
      csr_wen     = b1( 0 )
      csr_waddr   = b12( 0 )
      csr_wop     = b2( 0 )
      csr_wsrc    = b64( 0 )
      csr_wdata   = b64( 0 )
      vcfg_we     = b1( 0 )
      vl_in       = b64( 0 )
      vtype_in    = b64( 0 )
      vstart_we   = b1( 0 )
      vstart_in   = b64( 0 )

      x_we0 = b1( 0 ); x_wa0 = b5( 0 ); x_wd0 = b64( 0 )
      f_we0 = b1( 0 ); f_wa0 = b5( 0 ); f_wd0 = b64( 0 )

      # Default locals for latch-free Verilog always_comb
      rd_c = b5( 0 ); inst = b32( 0 ); opcode = b7( 0 ); rd = b5( 0 )
      funct3 = b3( 0 ); rs1 = b5( 0 ); funct7 = b7( 0 ); csr_ad = b12( 0 )
      next_pc = b64( 0 ); bad_tv = b64( 0 ); rx1_0 = b64( 0 )
      is_imm = b1( 0 ); src_v = b64( 0 ); old_v = b64( 0 ); do_wr = b1( 0 )
      mngr_stall = b1( 0 ); new_v = b64( 0 )

      for c in range( width ):
        s.xrf.wen[ c ]         @= b1( 0 )
        s.xrf.waddr[ c ]       @= b5( 0 )
        s.xrf.wdata[ c ]       @= b64( 0 )
        s.frf.wen[ c ]         @= b1( 0 )
        s.frf.waddr[ c ]       @= b5( 0 )
        s.frf.wdata[ c ]       @= b64( 0 )
        s.bpu_upd_en[ c ]      @= b1( 0 )
        s.bpu_upd_pc[ c ]      @= b64( 0 )
        s.bpu_upd_is_br[ c ]   @= b1( 0 )
        s.bpu_upd_is_jalr[ c ] @= b1( 0 )
        s.bpu_upd_taken[ c ]   @= b1( 0 )
        s.bpu_upd_target[ c ]  @= b64( 0 )
        s.bpu_upd_br_type[ c ] @= b2( 0 )
        s.bpu_upd_ghr[ c ]     @= b24( 0 )
        s.bpu_upd_meta[ c ]    @= b12( 0 )
        s.bpu_upd_mispred[ c ] @= b1( 0 )

      # 0. RVV 1.0 Vector Engine completion / precise trap
      if s.vec_active_r == b1( 1 ):
        if s.vec.done == b1( 1 ):
          if s.vec.done_trap == b1( 1 ):
            do_trap    = b1( 1 )
            trap_epc   = s.vec_pc_r
            trap_cause = s.vec.done_trap_c
            trap_tval  = s.vec.done_trap_tv
            flush_pre  = b1( 1 )
            vstart_we  = s.vec.done_vstart_we
            vstart_in  = s.vec.done_vstart
            if s.vec.done_vs_dirty == b1( 1 ):
              vs_dirty = b1( 1 )
          else:
            if s.vec.done_we_x & ( s.vec.done_rd != b5( 0 ) ):
              x_we0 = b1( 1 )
              x_wa0 = s.vec.done_rd
              x_wd0 = s.vec.done_val
            if s.vec.done_we_f == b1( 1 ):
              f_we0    = b1( 1 )
              f_wa0    = s.vec.done_rd
              f_wd0    = s.vec.done_val
              fs_dirty = b1( 1 )
            if s.vec.done_vcfg == b1( 1 ):
              vcfg_we  = b1( 1 )
              vl_in    = s.vec.done_vl
              vtype_in = s.vec.done_vtype
            if s.vec.done_vs_dirty == b1( 1 ):
              vs_dirty = b1( 1 )
            if s.vec.done_fflags_we == b1( 1 ):
              fflags_acc = s.vec.done_fflags
            vstart_we  = b1( 1 )
            vstart_in  = b64( 0 )
            next_apc   = s.vec_next_pc_r
            apc_we     = b1( 1 )
            retire_cnt = b4( 1 )
            c_pc       = s.vec_pc_r
            c_inst     = s.vec_raw_r

      # 1. Head-serialized commit, misaligned split, AMO & precise traps
      elif s.commit_trap == b1( 1 ):
        do_trap    = b1( 1 )
        trap_epc   = s.commit_trap_epc
        trap_cause = s.commit_trap_cause
        trap_tval  = s.commit_trap_tval
        flush_pre  = b1( 1 )
      elif s.head_idle == b1( 0 ):
        if s.head_trap_en == b1( 1 ):
          do_trap    = b1( 1 )
          trap_epc   = s.head_trap_epc
          trap_cause = s.head_trap_cause
          trap_tval  = s.head_trap_tval
          flush_pre  = b1( 1 )
        elif s.head_retire_en == b1( 1 ):
          if s.head_retire_is_st == b1( 0 ):
            if s.head_retire_is_fp == b1( 1 ):
              f_we0    = b1( 1 )
              f_wa0    = s.head_retire_rd
              f_wd0    = s.head_retire_val
              fs_dirty = b1( 1 )
            elif s.head_retire_rd != b5( 0 ):
              x_we0 = b1( 1 )
              x_wa0 = s.head_retire_rd
              x_wd0 = s.head_retire_val
          next_apc   = s.head_retire_next_pc
          apc_we     = b1( 1 )
          retire_cnt = b4( 1 )
          c_pc       = s.head_retire_pc
          c_inst     = (
            zext( s.head_retire_raw[ 0:16 ], 32 ) if s.head_retire_is_rvc
            else s.head_retire_raw
          )
      elif ( s.head_split_start == b1( 0 ) ) & ( s.commit_cnt != b4( 0 ) ):
        # Normal 10-wide ROB commit
        for c in range( width ):
          if b4( c ) < s.commit_cnt:
            rd_c = s.rob_head_rd[ c ]
            if s.rob_head_we_x[ c ] & ( rd_c != b5( 0 ) ):
              s.xrf.wen[ c ]   @= b1( 1 )
              s.xrf.waddr[ c ] @= rd_c
              s.xrf.wdata[ c ] @= s.rob_head_val[ c ]
            if s.rob_head_we_f[ c ] == b1( 1 ):
              s.frf.wen[ c ]   @= b1( 1 )
              s.frf.waddr[ c ] @= rd_c
              s.frf.wdata[ c ] @= s.rob_head_val[ c ]
              fs_dirty          = b1( 1 )
            fflags_acc = fflags_acc | s.rob_head_fflags[ c ]
            if s.rob_head_is_ctrl[ c ] == b1( 1 ):
              s.bpu_upd_en[ c ]      @= b1( 1 )
              s.bpu_upd_pc[ c ]      @= s.rob_head_pc[ c ]
              s.bpu_upd_is_br[ c ]   @= s.rob_head_is_br[ c ]
              s.bpu_upd_is_jalr[ c ] @= s.rob_head_is_jalr[ c ]
              s.bpu_upd_taken[ c ]   @= s.rob_head_br_taken[ c ]
              s.bpu_upd_target[ c ]  @= s.rob_head_next_pc[ c ]
              s.bpu_upd_br_type[ c ] @= s.rob_head_br_type[ c ]
              s.bpu_upd_ghr[ c ]     @= s.rob_head_ghr[ c ]
              s.bpu_upd_meta[ c ]    @= s.rob_head_bpu_meta[ c ]
              s.bpu_upd_mispred[ c ] @= s.rob_head_mispred[ c ]
            next_apc = s.rob_head_next_pc[ c ]
            c_pc     = s.rob_head_pc[ c ]
            c_inst   = (
              zext( s.rob_head_raw[ c ][ 0:16 ], 32 ) if s.rob_head_is_rvc[ c ]
              else s.rob_head_raw[ c ]
            )
        apc_we     = b1( 1 )
        retire_cnt = s.commit_cnt

      # 2. Asynchronous interrupt at clean boundary
      if ( do_trap == b1( 0 ) ) & ( s.take_irq == b1( 1 ) ):
        do_trap     = b1( 1 )
        trap_is_irq = b1( 1 )
        trap_epc    = next_apc
        trap_cause  = s.csr.irq_cause
        trap_tval   = b64( 0 )
        flush_pre   = b1( 1 )

      # 3. Serialized lane-0 execution (when ROB, LSU & VecUnit are empty)
      if ( flush_pre == b1( 0 ) ) & ( s.launch_vec_ill_w == b1( 1 ) ):
        do_trap    = b1( 1 )
        trap_epc   = s.f2d_pc0
        trap_cause = b6( CAUSE_ILLEGAL_INST )
        trap_tval  = zext( s.lane0_inst, 64 )
        flush_pre  = b1( 1 )
      elif ( flush_pre == b1( 0 ) ) & ( s.launch_amo == b1( 1 ) ):
        if s.launch_amo_mis_w == b1( 1 ):
          do_trap    = b1( 1 )
          trap_epc   = s.f2d_pc0
          trap_cause = (
            b6( CAUSE_LOAD_MISALIGNED ) if s.lane0_is_lr
            else b6( CAUSE_STORE_MISALIGNED )
          )
          trap_tval  = s.xrf.rdata[ 0 ]
          flush_pre  = b1( 1 )
      elif ( flush_pre == b1( 0 ) ) & ( s.exec_serial == b1( 1 ) ):
        inst    = s.lane0_inst
        opcode  = inst[ 0:7 ]
        rd      = inst[ 7:12 ]
        funct3  = inst[ 12:15 ]
        rs1     = inst[ 15:20 ]
        funct7  = inst[ 25:32 ]
        csr_ad  = inst[ 20:32 ]
        next_pc = s.f2d_pc0 + s.lane0_inst_len
        bad_tv  = (
          zext( s.f2d_raw0[ 0:16 ], 64 ) if s.lane0_is_rvc
          else zext( inst, 64 )
        )
        rx1_0   = s.xrf.rdata[ 0 ]

        if s.f2d_exc0 == b1( 1 ):
          do_trap    = b1( 1 )
          trap_epc   = s.f2d_pc0
          trap_cause = s.f2d_exc_cause0
          trap_tval  = s.f2d_exc_tval0
          flush_pre  = b1( 1 )
        elif s.lane0_illegal == b1( 1 ):
          do_trap    = b1( 1 )
          trap_epc   = s.f2d_pc0
          trap_cause = b6( CAUSE_ILLEGAL_INST )
          trap_tval  = (
            zext( s.f2d_raw0[ 0:16 ], 64 ) if s.lane0_rvc_illegal
            else bad_tv
          )
          flush_pre  = b1( 1 )
        elif opcode == b7( OP_MISC_MEM ):
          next_apc   = next_pc
          apc_we     = b1( 1 )
          retire_cnt = b4( 1 )
          c_pc       = s.f2d_pc0
          c_inst     = (
            zext( s.f2d_raw0[ 0:16 ], 32 ) if s.lane0_is_rvc else s.f2d_raw0
          )
          flush_pre  = b1( 1 )
          flush_ic   = b1( 1 ) if funct3 == b3( 1 ) else b1( 0 )
          redir_en   = b1( 1 )
          redir_pc   = next_pc
        elif opcode == b7( OP_SYSTEM ):
          if funct3 == b3( 0 ):
            if inst == b32( 0x00000073 ):
              do_trap   = b1( 1 )
              trap_epc  = s.f2d_pc0
              trap_tval = b64( 0 )
              flush_pre = b1( 1 )
              if   s.csr.priv_out == b2( PRIV_U ): trap_cause = b6( CAUSE_ECALL_U )
              elif s.csr.priv_out == b2( PRIV_S ): trap_cause = b6( CAUSE_ECALL_S )
              else:                                trap_cause = b6( CAUSE_ECALL_M )
            elif inst == b32( 0x00100073 ):
              do_trap    = b1( 1 )
              trap_epc   = s.f2d_pc0
              trap_cause = b6( CAUSE_BREAKPOINT )
              trap_tval  = s.f2d_pc0
              flush_pre  = b1( 1 )
            elif inst == b32( 0x30200073 ):
              if s.csr.priv_out != b2( PRIV_M ):
                do_trap    = b1( 1 )
                trap_epc   = s.f2d_pc0
                trap_cause = b6( CAUSE_ILLEGAL_INST )
                trap_tval  = bad_tv
                flush_pre  = b1( 1 )
              else:
                mret_en    = b1( 1 )
                next_apc   = s.csr.mret_pc
                apc_we     = b1( 1 )
                retire_cnt = b4( 1 )
                c_pc       = s.f2d_pc0
                c_inst     = inst
                flush_pre  = b1( 1 )
                redir_en   = b1( 1 )
                redir_pc   = s.csr.mret_pc
            elif inst == b32( 0x10200073 ):
              if (
                ( s.csr.priv_out == b2( PRIV_U ) ) |
                ( ( s.csr.priv_out == b2( PRIV_S ) ) & s.csr.tsr )
              ):
                do_trap    = b1( 1 )
                trap_epc   = s.f2d_pc0
                trap_cause = b6( CAUSE_ILLEGAL_INST )
                trap_tval  = bad_tv
                flush_pre  = b1( 1 )
              else:
                sret_en    = b1( 1 )
                next_apc   = s.csr.sret_pc
                apc_we     = b1( 1 )
                retire_cnt = b4( 1 )
                c_pc       = s.f2d_pc0
                c_inst     = inst
                flush_pre  = b1( 1 )
                redir_en   = b1( 1 )
                redir_pc   = s.csr.sret_pc
            elif inst == b32( 0x10500073 ):
              if (
                ( s.csr.priv_out == b2( PRIV_U ) ) |
                ( ( s.csr.priv_out == b2( PRIV_S ) ) & s.csr.tw )
              ):
                do_trap    = b1( 1 )
                trap_epc   = s.f2d_pc0
                trap_cause = b6( CAUSE_ILLEGAL_INST )
                trap_tval  = bad_tv
                flush_pre  = b1( 1 )
              else:
                wfi_set    = b1( 1 )
                next_apc   = next_pc
                apc_we     = b1( 1 )
                retire_cnt = b4( 1 )
                c_pc       = s.f2d_pc0
                c_inst     = inst
                flush_pre  = b1( 1 )
                redir_en   = b1( 1 )
                redir_pc   = next_pc
            elif ( funct7 == b7( 0x09 ) ) & ( rd == b5( 0 ) ):
              if (
                ( s.csr.priv_out == b2( PRIV_U ) ) |
                ( ( s.csr.priv_out == b2( PRIV_S ) ) & s.csr.tvm )
              ):
                do_trap    = b1( 1 )
                trap_epc   = s.f2d_pc0
                trap_cause = b6( CAUSE_ILLEGAL_INST )
                trap_tval  = bad_tv
                flush_pre  = b1( 1 )
              else:
                next_apc   = next_pc
                apc_we     = b1( 1 )
                retire_cnt = b4( 1 )
                c_pc       = s.f2d_pc0
                c_inst     = inst
                flush_pre  = b1( 1 )
                flush_ic   = b1( 1 )
                flush_tlb  = b1( 1 )
                redir_en   = b1( 1 )
                redir_pc   = next_pc
            else:
              do_trap    = b1( 1 )
              trap_epc   = s.f2d_pc0
              trap_cause = b6( CAUSE_ILLEGAL_INST )
              trap_tval  = bad_tv
              flush_pre  = b1( 1 )
          elif funct3 == b3( 4 ):
            do_trap    = b1( 1 )
            trap_epc   = s.f2d_pc0
            trap_cause = b6( CAUSE_ILLEGAL_INST )
            trap_tval  = bad_tv
            flush_pre  = b1( 1 )
          else:
            is_imm = funct3[ 2:3 ]
            src_v  = zext( rs1, 64 ) if is_imm == b1( 1 ) else rx1_0
            old_v  = s.csr.rdata
            do_wr  = ( funct3[ 0:2 ] == b2( 1 ) ) | ( rs1 != b5( 0 ) )
            if ( s.csr.rvalid == b1( 0 ) ) | ( do_wr & s.csr.ro_csr ):
              do_trap    = b1( 1 )
              trap_epc   = s.f2d_pc0
              trap_cause = b6( CAUSE_ILLEGAL_INST )
              trap_tval  = bad_tv
              flush_pre  = b1( 1 )
            else:
              mngr_stall = (
                ( ( csr_ad == b12( CSR_MNGR2PROC ) ) & ( ~s.mngr2proc_val ) ) |
                ( do_wr & ( csr_ad == b12( CSR_PROC2MNGR ) ) &
                  ( ~s.proc2mngr_rdy ) )
              )
              if mngr_stall == b1( 0 ):
                if   funct3[ 0:2 ] == b2( 1 ): new_v = src_v
                elif funct3[ 0:2 ] == b2( 2 ): new_v = old_v | src_v
                else:                          new_v = old_v & ( ~src_v )
                if rd != b5( 0 ):
                  x_we0 = b1( 1 )
                  x_wa0 = rd
                  x_wd0 = old_v
                if do_wr == b1( 1 ):
                  csr_wen   = b1( 1 )
                  csr_waddr = csr_ad
                  csr_wop   = funct3[ 0:2 ]
                  csr_wsrc  = src_v
                  csr_wdata = new_v
                  if (
                    ( csr_ad == b12( CSR_SATP ) ) &
                    ( ( new_v[ 60:64 ] == b4( 0 ) ) |
                      ( new_v[ 60:64 ] == b4( 8 ) ) )
                  ):
                    flush_ic = b1( 1 )
                next_apc   = next_pc
                apc_we     = b1( 1 )
                retire_cnt = b4( 1 )
                c_pc       = s.f2d_pc0
                c_inst     = inst
                flush_pre  = b1( 1 )
                redir_en   = b1( 1 )
                redir_pc   = next_pc

      # Lane-0 ARF overrides
      if x_we0 == b1( 1 ):
        s.xrf.wen[ 0 ]   @= b1( 1 )
        s.xrf.waddr[ 0 ] @= x_wa0
        s.xrf.wdata[ 0 ] @= x_wd0
      if f_we0 == b1( 1 ):
        s.frf.wen[ 0 ]   @= b1( 1 )
        s.frf.waddr[ 0 ] @= f_wa0
        s.frf.wdata[ 0 ] @= f_wd0

      s.csr.wen           @= csr_wen
      s.csr.waddr         @= csr_waddr
      s.csr.wop           @= csr_wop
      s.csr.wsrc          @= csr_wsrc
      s.csr.wdata         @= csr_wdata
      s.csr.fs_set_dirty  @= fs_dirty
      s.csr.vs_set_dirty  @= vs_dirty
      s.csr.vcfg_we       @= vcfg_we
      s.csr.vcfg_vl       @= vl_in
      s.csr.vcfg_vtype    @= vtype_in
      s.csr.vstart_we     @= vstart_we
      s.csr.vstart_in     @= vstart_in
      s.csr.vxsat_set     @= b1( 0 )
      s.csr.fflags_we     @= b1( 1 ) if fflags_acc != b5( 0 ) else b1( 0 )
      s.csr.fflags_in     @= fflags_acc
      s.csr.mret_en       @= mret_en
      s.csr.sret_en       @= sret_en
      s.csr.retire_cnt    @= retire_cnt

      s.flush_pre         @= flush_pre
      s.flush_icache      @= flush_ic
      s.flush_tlb         @= flush_tlb
      s.redirect_en_out   @= redir_en
      s.redirect_pc_out   @= redir_pc

      s.do_trap_pre_w     @= do_trap
      s.trap_irq_pre_w    @= trap_is_irq
      s.trap_epc_pre_w    @= trap_epc
      s.trap_c_pre_w      @= trap_cause
      s.trap_tv_pre_w     @= trap_tval
      s.retire_cnt_w      @= retire_cnt
      s.next_arch_pc_w    @= next_apc
      s.arch_pc_we_w      @= apc_we
      s.c_pc_w            @= c_pc
      s.c_inst_w          @= c_inst
      s.wfi_set_w         @= wfi_set
      s.mret_or_sret_w    @= mret_en | sret_en

    #---------------------------------------------------------------------
    # 3. Layer-3 Merge PTW Head Fault into Final Flush & CSR Trap Inputs
    #---------------------------------------------------------------------

    @update
    def up_flush_merge():
      ptw_t = ( ~s.flush_pre ) & s.ptw_head_fault
      t_en  = s.do_trap_pre_w | ptw_t
      s.csr.trap_en     @= t_en
      s.csr.trap_is_irq @= b1( 0 ) if ptw_t else s.trap_irq_pre_w
      s.csr.trap_epc    @= s.ptw_head_epc if ptw_t else s.trap_epc_pre_w
      s.csr.trap_cause  @= s.ptw_fault_cause if ptw_t else s.trap_c_pre_w
      s.csr.trap_tval   @= s.ptw_fault_tval if ptw_t else s.trap_tv_pre_w

      s.flush_all       @= s.flush_pre | ptw_t
      s.vec.flush       @= s.flush_pre | ptw_t
      s.lr_clear_ctrl   @= t_en | s.mret_or_sret_w
      s.trap_en_out     @= t_en
      s.trap_pc_out     @= s.csr.trap_pc

    #---------------------------------------------------------------------
    # 4. Sequential arch_pc, WFI Stall, Vector Lifecycle & Commit Strobe
    #---------------------------------------------------------------------

    @update_ff
    def up_commit_ff():
      if s.reset:
        init_pc = (
          s.reset_pc if s.reset_pc != b64( 0 )
          else b64( s.default_reset_pc )
        )
        s.arch_pc       <<= init_pc
        s.wfi_stall     <<= b1( 0 )
        s.commit_r      <<= b1( 0 )
        s.commit_pc_r   <<= b64( 0 )
        s.commit_inst_r <<= b32( 0 )
        s.vec_active_r  <<= b1( 0 )
        s.vec_pc_r      <<= b64( 0 )
        s.vec_next_pc_r <<= b64( 0 )
        s.vec_raw_r     <<= b32( 0 )
      else:
        # Vector unit lifecycle
        if s.vec_active_r & s.vec.done:
          s.vec_active_r <<= b1( 0 )
        elif ( ~s.flush_all ) & s.launch_vec_ok_w:
          s.vec_active_r  <<= b1( 1 )
          s.vec_pc_r      <<= s.f2d_pc0
          s.vec_next_pc_r <<= s.f2d_pc0 + s.lane0_inst_len
          s.vec_raw_r     <<= s.lane0_inst

        # WFI wakeup / enter
        if s.wfi_stall & s.csr.wfi_wake:
          s.wfi_stall <<= b1( 0 )
        if ( ~s.do_trap_pre_w ) & s.take_irq:
          s.wfi_stall <<= b1( 0 )
        elif s.wfi_set_w == b1( 1 ):
          s.wfi_stall <<= b1( 1 )

        # Architectural PC update
        if s.trap_en_out == b1( 1 ):
          s.arch_pc <<= s.csr.trap_pc
        elif s.arch_pc_we_w == b1( 1 ):
          s.arch_pc <<= s.next_arch_pc_w

        # Commit observability strobe
        if s.retire_cnt_w != b4( 0 ):
          s.commit_r      <<= b1( 1 )
          s.commit_pc_r   <<= s.c_pc_w
          s.commit_inst_r <<= s.c_inst_w
        else:
          s.commit_r <<= b1( 0 )
