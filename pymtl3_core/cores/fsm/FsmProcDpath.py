"""
==========================================================================
FsmProcDpath.py
==========================================================================
Datapath for the multi-cycle RV64GC FSM processor (`FsmProc`).

Structurally composes all shared Phase 2 RV64GC hardware units:
  - `RvcDecomp`      : RV64C 16-bit compressed instruction expander
  - `InstDecode`     : RV64GC combinational decoder + `ImmGen`
  - `IntRegFile`     : 32 x 64-bit integer register file (`x0` = 0)
  - `FpRegFile`      : 32 x 64-bit floating-point register file
  - `IntAluMulDiv`   : RV64IM ALU, multiplier, and divider
  - `Fpu`            : Decomposed 6-subunit IEEE-754 RV64FD FPU
  - `AmoAlu`         : 32/64-bit RV64A AMO ALU
  - `LoadAlign`      : Subword load extension & `FLW` NaN-boxing
  - `AddrAlignCheck` : Natural alignment check for loads/stores/AMOs
  - `CsrFile`        : Privileged v1.12 CSR file, IRQ arbiter & traps
  - `Sv39Tlb`        : 64-entry 4 KiB + 4-entry superpage Sv39 TLB
  - `Sv39PermCheck`  : Sv39 canonicalization, permissions & PA assembly
  - `Sv39Ptw`        : 3-level hardware Sv39 Page Table Walker

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg

from ...isa.defs import (
  MMU_ACCESS_FETCH,
  MMU_ACCESS_LOAD,
  MMU_ACCESS_STORE,
)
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
from .FsmProcCtrl import (
  DMEM_SEL_AMO_WR,
  DMEM_SEL_LSU_FAST,
  DMEM_SEL_PTW,
  FRF_FPU,
  PC_BR_TARGET,
  PC_FPU_NEXT,
  PC_JALR_TARGET,
  PC_LSU_NEXT,
  PC_MRET,
  PC_SRET,
  PC_TRAP,
  RAW_FROM_IBUF,
  RAW_FROM_IMEM,
  RAW_HI_FROM_IBUF,
  RD_DEC,
  RD_LSU,
  ST_AMO_WR_WAIT,
  ST_FETCH_HI_XLATE,
  ST_LSU_XLATE,
  ST_PTW,
  TVAL_AMO_VA,
  TVAL_BAD_INST,
  TVAL_LSU_BASE,
  TVAL_LSU_CUR,
  TVAL_PC,
  TVAL_PC_PLUS2,
  TVAL_PTW,
  XRF_ALU,
  XRF_CSR,
  XRF_FPU,
  XRF_LOAD,
  XRF_NEXT_PC,
  XRF_SC_FAIL,
)

#-------------------------------------------------------------------------
# FsmProcDpath
#-------------------------------------------------------------------------

class FsmProcDpath( Component ):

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
    # Interface — Control Inputs from FsmProcCtrl
    #---------------------------------------------------------------------

    s.state           = InPort( Bits5 )
    s.imem_req_fast   = InPort( Bits1 )
    s.dmem_req_sel    = InPort( Bits2 )
    s.fpu_req_val     = InPort( Bits1 )
    s.tlb_flush_all   = InPort( Bits1 )

    s.pc_en           = InPort( Bits1 )
    s.pc_sel          = InPort( Bits3 )

    s.xrf_wen         = InPort( Bits1 )
    s.xrf_wsel        = InPort( Bits3 )
    s.frf_wen         = InPort( Bits1 )
    s.frf_wsel        = InPort( Bits1 )
    s.rd_sel          = InPort( Bits2 )

    s.csr_wen         = InPort( Bits1 )
    s.csr_mret_en     = InPort( Bits1 )
    s.csr_sret_en     = InPort( Bits1 )
    s.csr_fs_dirty    = InPort( Bits1 )
    s.csr_fflags_en   = InPort( Bits1 )
    s.csr_trap_en     = InPort( Bits1 )
    s.csr_trap_is_irq = InPort( Bits1 )
    s.csr_trap_cause  = InPort( Bits6 )
    s.trap_tval_sel   = InPort( Bits3 )

    s.ptw_start       = InPort( Bits1 )

    s.fetch_paddr_en  = InPort( Bits1 )
    s.ibuf_load_en    = InPort( Bits1 )
    s.ibuf_inval_en   = InPort( Bits1 )
    s.fetch_lo16_en   = InPort( Bits1 )
    s.fetch_lo16_imem = InPort( Bits1 )
    s.raw_inst_en     = InPort( Bits1 )
    s.raw_inst_sel    = InPort( Bits2 )

    s.lsu_init_en     = InPort( Bits1 )
    s.lsu_mem_latch   = InPort( Bits1 )
    s.lsu_split_step  = InPort( Bits1 )
    s.amo_latch_old   = InPort( Bits1 )
    s.lr_set_en       = InPort( Bits1 )
    s.lr_clr_en       = InPort( Bits1 )
    s.lr_clr_if_match = InPort( Bits1 )

    s.fpu_latch_en    = InPort( Bits1 )
    s.commit_en       = InPort( Bits1 )

    #---------------------------------------------------------------------
    # Interface — Status Outputs to FsmProcCtrl
    #---------------------------------------------------------------------

    s.dec_inst        = OutPort( Bits32 )
    s.rvc_illegal     = OutPort( Bits1  )
    s.dec_illegal     = OutPort( Bits1  )
    s.dec_we_x        = OutPort( Bits1  )
    s.dec_we_f        = OutPort( Bits1  )
    s.dec_is_br       = OutPort( Bits1  )
    s.dec_is_jal      = OutPort( Bits1  )
    s.dec_is_jalr     = OutPort( Bits1  )
    s.dec_is_load     = OutPort( Bits1  )
    s.dec_is_store    = OutPort( Bits1  )
    s.dec_is_lr       = OutPort( Bits1  )
    s.dec_is_sc       = OutPort( Bits1  )
    s.dec_is_amo      = OutPort( Bits1  )
    s.dec_is_fpu      = OutPort( Bits1  )
    s.dec_is_fence_i  = OutPort( Bits1  )
    s.dec_is_system   = OutPort( Bits1  )
    s.br_taken        = OutPort( Bits1  )
    s.align_mis       = OutPort( Bits1  )

    s.csr_priv        = OutPort( Bits2  )
    s.csr_rvalid      = OutPort( Bits1  )
    s.csr_ro_csr      = OutPort( Bits1  )
    s.csr_tvm         = OutPort( Bits1  )
    s.csr_tw          = OutPort( Bits1  )
    s.csr_tsr         = OutPort( Bits1  )
    s.csr_irq_pending = OutPort( Bits1  )
    s.csr_irq_cause   = OutPort( Bits6  )
    s.csr_wfi_wake    = OutPort( Bits1  )

    s.mmu_tlb_ok      = OutPort( Bits1  )
    s.mmu_need_walk   = OutPort( Bits1  )
    s.mmu_fault       = OutPort( Bits1  )
    s.ibuf_hit        = OutPort( Bits1  )
    s.ibuf_straddle   = OutPort( Bits1  )
    s.imem_straddle   = OutPort( Bits1  )
    s.sc_will_fail    = OutPort( Bits1  )

    s.ptw_state       = OutPort( Bits2  )
    s.ptw_done_ok     = OutPort( Bits1  )
    s.ptw_done_fault  = OutPort( Bits1  )
    s.ptw_fault_cause = OutPort( Bits6  )

    s.lsu_split_r_out    = OutPort( Bits1 )
    s.lsu_is_store_r_out = OutPort( Bits1 )
    s.lsu_is_fp_r_out    = OutPort( Bits1 )
    s.lsu_is_lr_r_out    = OutPort( Bits1 )
    s.lsu_is_sc_r_out    = OutPort( Bits1 )
    s.lsu_is_amo_r_out   = OutPort( Bits1 )
    s.lsu_last_byte      = OutPort( Bits1 )

    s.fpu_resp_val     = OutPort( Bits1 )
    s.fpu_to_int_r_out = OutPort( Bits1 )

    #---------------------------------------------------------------------
    # Shared Hardware Subunits
    #---------------------------------------------------------------------

    s.rvc       = RvcDecomp()
    s.dec       = InstDecode()
    s.xrf       = IntRegFile( nregs=32, nread=2, nwrite=1, bypass=False )
    s.frf       = FpRegFile ( nregs=32, nread=3, nwrite=1, bypass=False )
    s.alu       = IntAluMulDiv()
    s.fpu       = Fpu()
    s.amo       = AmoAlu()
    s.ld_align  = LoadAlign()
    s.align_chk = AddrAlignCheck()
    s.csr       = CsrFile()
    s.tlb       = Sv39Tlb()
    s.mmu       = Sv39PermCheck()
    s.ptw       = Sv39Ptw()

    #---------------------------------------------------------------------
    # Architectural & Microarchitectural Datapath Registers
    #---------------------------------------------------------------------

    s.pc            = Wire( Bits64 )

    # 1-entry 8-byte physical instruction fetch buffer
    s.ibuf_valid    = Wire( Bits1  )
    s.ibuf_addr     = Wire( Bits64 )
    s.ibuf_data     = Wire( Bits64 )
    s.fetch_paddr_r = Wire( Bits64 )
    s.fetch_lo16    = Wire( Bits16 )
    s.raw_inst_r    = Wire( Bits32 )

    # LR/SC physical reservation
    s.lr_valid      = Wire( Bits1  )
    s.lr_addr       = Wire( Bits64 )

    # Load / Store / AMO datapath registers
    s.lsu_vaddr_r    = Wire( Bits64 )
    s.lsu_wdata_r    = Wire( Bits64 )
    s.lsu_rdata_acc  = Wire( Bits64 )
    s.lsu_size_r     = Wire( Bits4  )
    s.lsu_byte_idx   = Wire( Bits4  )
    s.lsu_split_r    = Wire( Bits1  )
    s.lsu_rd_r       = Wire( Bits5  )
    s.lsu_is_store_r = Wire( Bits1  )
    s.lsu_is_fp_r    = Wire( Bits1  )
    s.lsu_is_uns_r   = Wire( Bits1  )
    s.lsu_is_lr_r    = Wire( Bits1  )
    s.lsu_is_sc_r    = Wire( Bits1  )
    s.lsu_is_amo_r   = Wire( Bits1  )
    s.lsu_amo_op_r   = Wire( Bits5  )
    s.lsu_is_w32_r   = Wire( Bits1  )
    s.lsu_nextpc_r   = Wire( Bits64 )

    s.mem_paddr_r    = Wire( Bits64 )
    s.mem_len_r      = Wire( Bits3  )
    s.mem_is_wr_r    = Wire( Bits1  )
    s.mem_wdata_r    = Wire( Bits64 )
    s.amo_old_r      = Wire( Bits64 )

    # Multi-cycle FPU tracking registers
    s.fpu_rd_r       = Wire( Bits5  )
    s.fpu_to_int_r   = Wire( Bits1  )
    s.fpu_nextpc_r   = Wire( Bits64 )

    # Commit observability registers
    s.commit_r       = Wire( Bits1  )
    s.commit_pc_r    = Wire( Bits64 )
    s.commit_inst_r  = Wire( Bits32 )

    # Internal combinational wires
    s.mmu_vaddr      = Wire( Bits64 )
    s.mmu_kind       = Wire( Bits2  )
    s.mmu_eff_priv   = Wire( Bits2  )
    s.lsu_cur_vaddr  = Wire( Bits64 )
    s.lsu_cur_len    = Wire( Bits3  )
    s.lsu_cur_wdata  = Wire( Bits64 )
    s.ibuf_shifted   = Wire( Bits64 )
    s.imem_shifted   = Wire( Bits64 )
    s.split_acc_next = Wire( Bits64 )
    s.next_pc_w      = Wire( Bits64 )
    s.csr_src_w      = Wire( Bits64 )

    #---------------------------------------------------------------------
    # Structural Subunit Connections
    #---------------------------------------------------------------------

    # RVC -> InstDecode -> RegFiles
    s.rvc.inst_in     //= s.raw_inst_r
    s.dec.inst        //= s.rvc.inst_out
    s.dec.rvc_illegal //= s.rvc.illegal
    s.dec.fs_on       //= s.csr.fs_on
    s.dec.frm         //= s.csr.fcsr_out[ 5:8 ]

    s.xrf.raddr[ 0 ]  //= s.dec.rs1
    s.xrf.raddr[ 1 ]  //= s.dec.rs2
    s.frf.raddr[ 0 ]  //= s.dec.rs1
    s.frf.raddr[ 1 ]  //= s.dec.rs2
    s.frf.raddr[ 2 ]  //= s.dec.rs3

    # ALU & FPU fixed control wires
    s.alu.op          //= s.dec.alu_op
    s.fpu.req_val     //= s.fpu_req_val
    s.fpu.op          //= s.dec.fpu_op
    s.fpu.is_double   //= s.dec.fpu_dbl
    s.fpu.rm          //= s.dec.fpu_rm
    s.fpu.b           //= s.frf.rdata[ 1 ]
    s.fpu.c           //= s.frf.rdata[ 2 ]

    # AMO ALU
    s.amo.amo_op      //= s.lsu_amo_op_r
    s.amo.is_w32      //= s.lsu_is_w32_r
    s.amo.old_val     //= s.amo_old_r
    s.amo.src_val     //= s.lsu_wdata_r

    # Sv39 TLB <-> Sv39PermCheck <-> Sv39Ptw
    s.tlb.lookup_vpn   //= s.mmu_vaddr[ 12:39 ]
    s.tlb.lookup_asid  //= s.csr.satp_out[ 44:60 ]
    s.tlb.flush_all    //= s.tlb_flush_all
    s.tlb.refill_en    //= s.ptw.refill_en
    s.tlb.refill_vpn   //= s.ptw.refill_vpn
    s.tlb.refill_asid  //= s.ptw.refill_asid
    s.tlb.refill_ppn   //= s.ptw.refill_ppn
    s.tlb.refill_flags //= s.ptw.refill_flags
    s.tlb.refill_level //= s.ptw.refill_level

    s.mmu.vaddr       //= s.mmu_vaddr
    s.mmu.access_kind //= s.mmu_kind
    s.mmu.eff_priv    //= s.mmu_eff_priv
    s.mmu.satp        //= s.csr.satp_out
    s.mmu.mstatus     //= s.csr.mstatus_out
    s.mmu.tlb_hit     //= s.tlb.hit
    s.mmu.tlb_ppn     //= s.tlb.hit_ppn
    s.mmu.tlb_flags   //= s.tlb.hit_flags
    s.mmu.tlb_level   //= s.tlb.hit_level

    s.ptw.start         //= s.ptw_start
    s.ptw.vaddr         //= s.mmu_vaddr
    s.ptw.access_kind   //= s.mmu_kind
    s.ptw.eff_priv      //= s.mmu_eff_priv
    s.ptw.satp          //= s.csr.satp_out
    s.ptw.mstatus       //= s.csr.mstatus_out
    s.ptw.kill          //= 0
    s.ptw.mem_resp_data //= s.dmem_resp_msg.data

    # CSR File fixed wiring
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
    s.csr.wsrc          //= s.csr_src_w
    s.csr.fs_set_dirty  //= s.csr_fs_dirty
    s.csr.fflags_in     //= s.fpu.fflags
    s.csr.mret_en       //= s.csr_mret_en
    s.csr.sret_en       //= s.csr_sret_en
    s.csr.trap_en       //= s.csr_trap_en
    s.csr.trap_is_irq   //= s.csr_trap_is_irq
    s.csr.trap_epc      //= s.pc
    s.csr.trap_cause    //= s.csr_trap_cause

    # Direct status pass-throughs to Ctrl & Top
    s.dec_inst        //= s.rvc.inst_out
    s.rvc_illegal     //= s.rvc.illegal
    s.dec_illegal     //= s.dec.illegal
    s.dec_we_x        //= s.dec.we_x
    s.dec_we_f        //= s.dec.we_f
    s.dec_is_br       //= s.dec.is_br
    s.dec_is_jal      //= s.dec.is_jal
    s.dec_is_jalr     //= s.dec.is_jalr
    s.dec_is_load     //= s.dec.is_load
    s.dec_is_store    //= s.dec.is_store
    s.dec_is_lr       //= s.dec.is_lr
    s.dec_is_sc       //= s.dec.is_sc
    s.dec_is_amo      //= s.dec.is_amo
    s.dec_is_fpu      //= s.dec.is_fpu
    s.dec_is_fence_i  //= s.dec.is_fence_i
    s.dec_is_system   //= s.dec.is_system
    s.align_mis       //= s.align_chk.misaligned

    s.csr_priv        //= s.csr.priv_out
    s.csr_rvalid      //= s.csr.rvalid
    s.csr_ro_csr      //= s.csr.ro_csr
    s.csr_tvm         //= s.csr.tvm
    s.csr_tw          //= s.csr.tw
    s.csr_tsr         //= s.csr.tsr
    s.csr_irq_pending //= s.csr.irq_pending
    s.csr_irq_cause   //= s.csr.irq_cause
    s.csr_wfi_wake    //= s.csr.wfi_wake

    s.mmu_tlb_ok      //= s.mmu.tlb_ok
    s.mmu_need_walk   //= s.mmu.need_walk
    s.mmu_fault       //= s.mmu.fault

    s.ptw_state       //= s.ptw.state_out
    s.ptw_done_ok     //= s.ptw.done_ok
    s.ptw_done_fault  //= s.ptw.done_fault
    s.ptw_fault_cause //= s.ptw.fault_cause

    s.lsu_split_r_out    //= s.lsu_split_r
    s.lsu_is_store_r_out //= s.lsu_is_store_r
    s.lsu_is_fp_r_out    //= s.lsu_is_fp_r
    s.lsu_is_lr_r_out    //= s.lsu_is_lr_r
    s.lsu_is_sc_r_out    //= s.lsu_is_sc_r
    s.lsu_is_amo_r_out   //= s.lsu_is_amo_r

    s.fpu_resp_val     //= s.fpu.resp_val
    s.fpu_to_int_r_out //= s.fpu_to_int_r

    s.commit_inst      //= s.commit_r
    s.commit_pc        //= s.commit_pc_r
    s.commit_inst_bits //= s.commit_inst_r
    s.pc_out           //= s.pc
    s.priv_out         //= s.csr.priv_out
    s.minstret_out     //= s.csr.minstret_out
    s.mcycle_out       //= s.csr.mcycle_out
    s.stats_en         //= s.csr.stats_en_out
    s.halted           //= 0

    #---------------------------------------------------------------------
    # 1. Layer 1: MMU Target Selection & LSU Current Beat
    #---------------------------------------------------------------------

    @update
    def up_mmu_req():
      # Current LSU virtual address & beat length/data
      if s.lsu_split_r == b1( 1 ):
        cur_va  = s.lsu_vaddr_r + zext( s.lsu_byte_idx, 64 )
        cur_len = b3( 1 )
        sh_w    = zext( s.lsu_byte_idx, 64 ) << b64( 3 )
        cur_wd  = ( s.lsu_wdata_r >> sh_w ) & b64( 0xFF )
      else:
        cur_va  = s.lsu_vaddr_r
        cur_len = (
          b3( 0 ) if s.lsu_size_r == b4( 8 ) else trunc( s.lsu_size_r, 3 )
        )
        cur_wd  = s.lsu_wdata_r

      s.lsu_cur_vaddr @= cur_va
      s.lsu_cur_len   @= cur_len
      s.lsu_cur_wdata @= cur_wd
      s.lsu_last_byte @= (
        b1( 1 ) if ( s.lsu_byte_idx + b4( 1 ) ) >= s.lsu_size_r else b1( 0 )
      )

      # Select MMU lookup target from registered FSM state
      vaddr = s.pc
      mkind = b2( MMU_ACCESS_FETCH )
      epriv = s.csr.priv_out
      if s.state == b5( ST_FETCH_HI_XLATE ):
        vaddr = s.pc + b64( 2 )
      elif s.state == b5( ST_LSU_XLATE ):
        vaddr = cur_va
        mkind = (
          b2( MMU_ACCESS_STORE )
          if ( s.lsu_is_store_r | s.lsu_is_sc_r | s.lsu_is_amo_r )
          else b2( MMU_ACCESS_LOAD )
        )
        epriv = s.csr.dmem_eff_priv

      s.mmu_vaddr    @= vaddr
      s.mmu_kind     @= mkind
      s.mmu_eff_priv @= epriv

    @update
    def up_ptw_mem_ifc():
      # PTW memory handshakes (isolated from up_mmu_req for acyclicity)
      in_ptw = s.state == b5( ST_PTW )
      s.ptw.mem_req_rdy  @= s.dmem_req_rdy & in_ptw
      s.ptw.mem_resp_val @= s.dmem_resp_val & in_ptw
      s.ptw.mem_resp_err @= (
        b1( 1 ) if s.dmem_resp_msg.test != b2( 0 ) else b1( 0 )
      )

    #---------------------------------------------------------------------
    # 2. Layer 2: MMU-Dependent Fetch / SC Status
    #---------------------------------------------------------------------

    @update
    def up_mmu_status():
      pa    = s.mmu.paddr
      pa_al = pa & b64( 0xFFFFFFFFFFFFFFF8 )
      off   = pa[ 0:3 ]
      sh_ib = zext( off, 64 ) << b64( 3 )
      ib_sh = s.ibuf_data >> sh_ib

      s.ibuf_shifted  @= ib_sh
      s.ibuf_hit      @= s.ibuf_valid & ( s.ibuf_addr == pa_al )
      s.ibuf_straddle @= ( off == b3( 6 ) ) & ( ib_sh[ 0:2 ] == b2( 3 ) )
      s.sc_will_fail  @= (
        s.lsu_is_sc_r & ( ~( s.lr_valid & ( s.lr_addr == pa ) ) )
      )

    @update
    def up_imem_resp_shift():
      # Incoming imem response shift & straddle check (isolated from req)
      im_off = s.fetch_paddr_r[ 0:3 ]
      sh_im  = zext( im_off, 64 ) << b64( 3 )
      im_sh  = s.imem_resp_msg.data >> sh_im
      s.imem_shifted  @= im_sh
      s.imem_straddle @= ( im_off == b3( 6 ) ) & ( im_sh[ 0:2 ] == b2( 3 ) )

    #---------------------------------------------------------------------
    # 3. Execute Operand Muxes, Branch Comparator & Alignment Check
    #---------------------------------------------------------------------

    @update
    def up_exec_operands():
      v_rs1 = s.xrf.rdata[ 0 ]
      v_rs2 = s.xrf.rdata[ 1 ]

      s.next_pc_w @= s.pc + ( b64( 2 ) if s.rvc.is_compressed else b64( 4 ) )

      # ALU operands
      s.alu.a @= s.pc if s.dec.alu_a_pc else v_rs1
      s.alu.b @= s.dec.imm if s.dec.alu_b_imm else v_rs2

      # FPU operand A mux (int rs1 for FMV/FCVT from x, else frs1)
      s.fpu.a @= v_rs1 if s.dec.fpu_from_x else s.frf.rdata[ 0 ]

      # Branch comparator
      a_neg = v_rs1[ 63:64 ]
      b_neg = v_rs2[ 63:64 ]
      if a_neg != b_neg:
        s_lt = b1( 1 ) if a_neg == b1( 1 ) else b1( 0 )
      else:
        s_lt = b1( 1 ) if v_rs1 < v_rs2 else b1( 0 )
      u_lt = b1( 1 ) if v_rs1 < v_rs2 else b1( 0 )

      f3 = s.dec.br_f3
      br = b1( 0 )
      if   f3 == b3( 0 ): br = b1( 1 ) if v_rs1 == v_rs2 else b1( 0 )
      elif f3 == b3( 1 ): br = b1( 1 ) if v_rs1 != v_rs2 else b1( 0 )
      elif f3 == b3( 4 ): br = s_lt
      elif f3 == b3( 5 ): br = ~s_lt
      elif f3 == b3( 6 ): br = u_lt
      elif f3 == b3( 7 ): br = ~u_lt
      s.br_taken @= br

      # CSR source operand & manager message (never reads csr.rdata)
      csr_f3 = s.rvc.inst_out[ 12:15 ]
      csr_r1 = s.rvc.inst_out[ 15:20 ]
      c_src  = zext( csr_r1, 64 ) if csr_f3[ 2:3 ] == b1( 1 ) else v_rs1
      s.csr_src_w     @= c_src
      s.proc2mngr_msg @= b64( 0 ) if csr_f3[ 0:2 ] == b2( 3 ) else c_src

    @update
    def up_align_check():
      is_atomic = s.dec.is_lr | s.dec.is_sc | s.dec.is_amo
      s.align_chk.addr @= s.xrf.rdata[ 0 ] if is_atomic else s.alu.out
      s.align_chk.size @= s.dec.mem_size

    #---------------------------------------------------------------------
    # 4. Outgoing Memory Request Payloads (Acyclic — from up_req_out)
    #---------------------------------------------------------------------

    @update
    def up_req_msgs():
      # Instruction memory request payload
      s.imem_req_msg.type_  @= b4( MemMsgType.READ )
      s.imem_req_msg.opaque @= b8( 0 )
      s.imem_req_msg.len    @= b3( 0 )
      s.imem_req_msg.data   @= b64( 0 )
      if s.imem_req_fast == b1( 1 ):
        s.imem_req_msg.addr @= s.mmu.paddr & b64( 0xFFFFFFFFFFFFFFF8 )
      else:
        s.imem_req_msg.addr @= s.fetch_paddr_r & b64( 0xFFFFFFFFFFFFFFF8 )

      # Data memory request payload
      s.dmem_req_msg.opaque @= b8( 1 )
      if s.dmem_req_sel == b2( DMEM_SEL_PTW ):
        s.dmem_req_msg.type_ @= b4( MemMsgType.READ )
        s.dmem_req_msg.addr  @= s.ptw.mem_req_addr
        s.dmem_req_msg.len   @= b3( 0 )
        s.dmem_req_msg.data  @= b64( 0 )
      elif s.dmem_req_sel == b2( DMEM_SEL_LSU_FAST ):
        s.dmem_req_msg.type_ @= (
          b4( MemMsgType.WRITE )
          if ( s.lsu_is_store_r | s.lsu_is_sc_r )
          else b4( MemMsgType.READ )
        )
        s.dmem_req_msg.addr  @= s.mmu.paddr
        s.dmem_req_msg.len   @= s.lsu_cur_len
        s.dmem_req_msg.data  @= s.lsu_cur_wdata
      elif s.dmem_req_sel == b2( DMEM_SEL_AMO_WR ):
        s.dmem_req_msg.type_ @= b4( MemMsgType.WRITE )
        s.dmem_req_msg.addr  @= s.mem_paddr_r
        s.dmem_req_msg.len   @= s.mem_len_r
        s.dmem_req_msg.data  @= s.amo.new_val
      else:
        s.dmem_req_msg.type_ @= (
          b4( MemMsgType.WRITE ) if s.mem_is_wr_r else b4( MemMsgType.READ )
        )
        s.dmem_req_msg.addr  @= s.mem_paddr_r
        s.dmem_req_msg.len   @= s.mem_len_r
        s.dmem_req_msg.data  @= s.mem_wdata_r

    #---------------------------------------------------------------------
    # 5. Load Formatter & Writeback / CSR / Trap Muxes
    #    (Outputs feed ONLY @update_ff logic or bypass=False RF writes.)
    #---------------------------------------------------------------------

    @update
    def up_load_and_wb():
      # Split misaligned byte accumulator
      raw_b = s.dmem_resp_msg.data & b64( 0xFF )
      sh_b  = zext( s.lsu_byte_idx, 64 ) << b64( 3 )
      acc   = s.lsu_rdata_acc | ( raw_b << sh_b )
      s.split_acc_next @= acc

      # Drive shared LoadAlign for aligned loads, split loads, LR, and AMO
      if s.state == b5( ST_AMO_WR_WAIT ):
        s.ld_align.raw_data @= s.amo_old_r
        s.ld_align.size     @= b4( 4 ) if s.lsu_is_w32_r else b4( 8 )
        s.ld_align.is_uns   @= b1( 0 )
        s.ld_align.is_fp    @= b1( 0 )
      elif s.lsu_split_r == b1( 1 ):
        s.ld_align.raw_data @= acc
        s.ld_align.size     @= s.lsu_size_r
        s.ld_align.is_uns   @= s.lsu_is_uns_r
        s.ld_align.is_fp    @= s.lsu_is_fp_r
      else:
        s.ld_align.raw_data @= s.dmem_resp_msg.data
        s.ld_align.size     @= b4( 4 ) if s.lsu_is_w32_r else s.lsu_size_r
        s.ld_align.is_uns   @= s.lsu_is_uns_r
        s.ld_align.is_fp    @= s.lsu_is_fp_r

    @update
    def up_rf_and_csr_wr():
      # Destination register index mux
      if s.rd_sel == b2( RD_DEC ):
        rd_idx = s.dec.rd
      elif s.rd_sel == b2( RD_LSU ):
        rd_idx = s.lsu_rd_r
      else:
        rd_idx = s.fpu_rd_r

      # Integer RF writeback mux
      if   s.xrf_wsel == b3( XRF_ALU     ): x_wd = s.alu.out
      elif s.xrf_wsel == b3( XRF_NEXT_PC ): x_wd = s.next_pc_w
      elif s.xrf_wsel == b3( XRF_CSR     ): x_wd = s.csr.rdata
      elif s.xrf_wsel == b3( XRF_FPU     ): x_wd = s.fpu.out
      elif s.xrf_wsel == b3( XRF_LOAD    ): x_wd = s.ld_align.out
      elif s.xrf_wsel == b3( XRF_SC_FAIL ): x_wd = b64( 1 )
      else:                                 x_wd = b64( 0 )

      s.xrf.wen[ 0 ]   @= s.xrf_wen
      s.xrf.waddr[ 0 ] @= rd_idx
      s.xrf.wdata[ 0 ] @= x_wd

      # FP RF writeback mux
      s.frf.wen[ 0 ]   @= s.frf_wen
      s.frf.waddr[ 0 ] @= rd_idx
      s.frf.wdata[ 0 ] @= (
        s.fpu.out if s.frf_wsel == b1( FRF_FPU ) else s.ld_align.out
      )

      # CSR RMW new value
      csr_op = s.rvc.inst_out[ 12:14 ]
      old_v  = s.csr.rdata
      if   csr_op == b2( 1 ): new_v = s.csr_src_w
      elif csr_op == b2( 2 ): new_v = old_v | s.csr_src_w
      else:                   new_v = old_v & ( ~s.csr_src_w )
      s.csr.wdata @= new_v

      # Trap tval mux
      bad_tv = (
        zext( s.raw_inst_r[ 0:16 ], 64 ) if s.rvc.is_compressed
        else zext( s.rvc.inst_out, 64 )
      )
      if   s.trap_tval_sel == b3( TVAL_PC       ): tv = s.pc
      elif s.trap_tval_sel == b3( TVAL_PC_PLUS2 ): tv = s.pc + b64( 2 )
      elif s.trap_tval_sel == b3( TVAL_BAD_INST ): tv = bad_tv
      elif s.trap_tval_sel == b3( TVAL_AMO_VA   ): tv = s.xrf.rdata[ 0 ]
      elif s.trap_tval_sel == b3( TVAL_LSU_CUR  ): tv = s.lsu_cur_vaddr
      elif s.trap_tval_sel == b3( TVAL_LSU_BASE ): tv = s.lsu_vaddr_r
      elif s.trap_tval_sel == b3( TVAL_PTW      ): tv = s.ptw.fault_tval
      else:                                        tv = b64( 0 )
      s.csr.trap_tval @= tv

      # Accrued FP exception flags & retired instruction count
      s.csr.fflags_we  @= s.csr_fflags_en & ( s.fpu.fflags != b5( 0 ) )
      s.csr.retire_cnt @= b4( 1 ) if s.commit_en else b4( 0 )

    #---------------------------------------------------------------------
    # 6. Sequential Datapath Registers
    #---------------------------------------------------------------------

    @update_ff
    def up_dpath_ff():
      if s.reset:
        s.pc             <<= (
          s.reset_pc if s.reset_pc != b64( 0 )
          else b64( s.default_reset_pc )
        )
        s.ibuf_valid     <<= b1( 0 )
        s.ibuf_addr      <<= b64( 0 )
        s.ibuf_data      <<= b64( 0 )
        s.fetch_paddr_r  <<= b64( 0 )
        s.fetch_lo16     <<= b16( 0 )
        s.raw_inst_r     <<= b32( 0 )
        s.lr_valid       <<= b1( 0 )
        s.lr_addr        <<= b64( 0 )
        s.lsu_vaddr_r    <<= b64( 0 )
        s.lsu_wdata_r    <<= b64( 0 )
        s.lsu_rdata_acc  <<= b64( 0 )
        s.lsu_size_r     <<= b4( 0 )
        s.lsu_byte_idx   <<= b4( 0 )
        s.lsu_split_r    <<= b1( 0 )
        s.lsu_rd_r       <<= b5( 0 )
        s.lsu_is_store_r <<= b1( 0 )
        s.lsu_is_fp_r    <<= b1( 0 )
        s.lsu_is_uns_r   <<= b1( 0 )
        s.lsu_is_lr_r    <<= b1( 0 )
        s.lsu_is_sc_r    <<= b1( 0 )
        s.lsu_is_amo_r   <<= b1( 0 )
        s.lsu_amo_op_r   <<= b5( 0 )
        s.lsu_is_w32_r   <<= b1( 0 )
        s.lsu_nextpc_r   <<= b64( 0 )
        s.mem_paddr_r    <<= b64( 0 )
        s.mem_len_r      <<= b3( 0 )
        s.mem_is_wr_r    <<= b1( 0 )
        s.mem_wdata_r    <<= b64( 0 )
        s.amo_old_r      <<= b64( 0 )
        s.fpu_rd_r       <<= b5( 0 )
        s.fpu_to_int_r   <<= b1( 0 )
        s.fpu_nextpc_r   <<= b64( 0 )
        s.commit_r       <<= b1( 0 )
        s.commit_pc_r    <<= b64( 0 )
        s.commit_inst_r  <<= b32( 0 )
      else:
        # Program Counter update
        if s.pc_en == b1( 1 ):
          if s.pc_sel == b3( PC_BR_TARGET ):
            s.pc <<= s.pc + s.dec.imm
          elif s.pc_sel == b3( PC_JALR_TARGET ):
            s.pc <<= (
              ( s.xrf.rdata[ 0 ] + s.dec.imm ) & b64( 0xFFFFFFFFFFFFFFFE )
            )
          elif s.pc_sel == b3( PC_MRET ):
            s.pc <<= s.csr.mret_pc
          elif s.pc_sel == b3( PC_SRET ):
            s.pc <<= s.csr.sret_pc
          elif s.pc_sel == b3( PC_TRAP ):
            s.pc <<= s.csr.trap_pc
          elif s.pc_sel == b3( PC_LSU_NEXT ):
            s.pc <<= s.lsu_nextpc_r
          elif s.pc_sel == b3( PC_FPU_NEXT ):
            s.pc <<= s.fpu_nextpc_r
          else:
            s.pc <<= s.next_pc_w

        # Fetch buffer & instruction parcel latches
        if s.fetch_paddr_en == b1( 1 ):
          s.fetch_paddr_r <<= s.mmu.paddr

        if s.ibuf_inval_en | s.csr.satp_wr_valid:
          s.ibuf_valid <<= b1( 0 )
        elif s.ibuf_load_en == b1( 1 ):
          s.ibuf_valid <<= b1( 1 )
          s.ibuf_addr  <<= s.fetch_paddr_r & b64( 0xFFFFFFFFFFFFFFF8 )
          s.ibuf_data  <<= s.imem_resp_msg.data

        if s.fetch_lo16_en == b1( 1 ):
          s.fetch_lo16 <<= (
            trunc( s.imem_shifted, 16 ) if s.fetch_lo16_imem
            else trunc( s.ibuf_shifted, 16 )
          )

        if s.raw_inst_en == b1( 1 ):
          if s.raw_inst_sel == b2( RAW_FROM_IBUF ):
            s.raw_inst_r <<= trunc( s.ibuf_shifted, 32 )
          elif s.raw_inst_sel == b2( RAW_FROM_IMEM ):
            s.raw_inst_r <<= trunc( s.imem_shifted, 32 )
          elif s.raw_inst_sel == b2( RAW_HI_FROM_IBUF ):
            s.raw_inst_r <<= concat( trunc( s.ibuf_data, 16 ), s.fetch_lo16 )
          else:
            s.raw_inst_r <<= concat(
              trunc( s.imem_resp_msg.data, 16 ), s.fetch_lo16
            )

        # LSU initialization & beat stepping
        if s.lsu_init_en == b1( 1 ):
          is_atomic = s.dec.is_lr | s.dec.is_sc | s.dec.is_amo
          s.lsu_vaddr_r    <<= s.xrf.rdata[ 0 ] if is_atomic else s.alu.out
          s.lsu_wdata_r    <<= (
            s.frf.rdata[ 1 ] if s.dec.is_fp_mem else s.xrf.rdata[ 1 ]
          )
          s.lsu_rdata_acc  <<= b64( 0 )
          s.lsu_size_r     <<= s.dec.mem_size
          s.lsu_byte_idx   <<= b4( 0 )
          s.lsu_split_r    <<= b1( 0 ) if is_atomic else s.align_chk.misaligned
          s.lsu_rd_r       <<= b5( 0 ) if s.dec.is_store else s.dec.rd
          s.lsu_is_store_r <<= s.dec.is_store
          s.lsu_is_fp_r    <<= s.dec.is_fp_mem & s.dec.is_load
          s.lsu_is_uns_r   <<= s.dec.mem_uns
          s.lsu_is_lr_r    <<= s.dec.is_lr
          s.lsu_is_sc_r    <<= s.dec.is_sc
          s.lsu_is_amo_r   <<= s.dec.is_amo
          s.lsu_amo_op_r   <<= s.dec.amo_op
          s.lsu_is_w32_r   <<= (
            s.dec.is_w32 if is_atomic
            else ( b1( 1 ) if s.dec.mem_size == b4( 4 ) else b1( 0 ) )
          )
          s.lsu_nextpc_r   <<= s.next_pc_w

        if s.lsu_mem_latch == b1( 1 ):
          s.mem_paddr_r <<= s.mmu.paddr
          s.mem_len_r   <<= s.lsu_cur_len
          s.mem_is_wr_r <<= (
            b1( 1 ) if ( s.lsu_is_store_r | s.lsu_is_sc_r ) else b1( 0 )
          )
          s.mem_wdata_r <<= s.lsu_cur_wdata

        if s.lsu_split_step == b1( 1 ):
          s.lsu_rdata_acc <<= s.split_acc_next
          s.lsu_byte_idx  <<= s.lsu_byte_idx + b4( 1 )

        if s.amo_latch_old == b1( 1 ):
          s.amo_old_r <<= s.dmem_resp_msg.data

        # LR/SC physical reservation updates
        if s.lr_clr_en == b1( 1 ):
          s.lr_valid <<= b1( 0 )
        elif s.lr_set_en == b1( 1 ):
          s.lr_valid <<= b1( 1 )
          s.lr_addr  <<= s.mem_paddr_r
        elif s.lr_clr_if_match == b1( 1 ):
          if s.lr_valid & (
            ( s.lr_addr & b64( 0xFFFFFFFFFFFFFFF8 ) ) ==
            ( s.mem_paddr_r & b64( 0xFFFFFFFFFFFFFFF8 ) )
          ):
            s.lr_valid <<= b1( 0 )

        # Multi-cycle FPU tracking latch
        if s.fpu_latch_en == b1( 1 ):
          s.fpu_rd_r     <<= s.dec.rd
          s.fpu_to_int_r <<= s.dec.we_x
          s.fpu_nextpc_r <<= s.next_pc_w

        # Commit strobe & trace metadata
        s.commit_r <<= s.commit_en
        if s.commit_en == b1( 1 ):
          s.commit_pc_r   <<= s.pc
          s.commit_inst_r <<= (
            zext( s.raw_inst_r[ 0:16 ], 32 ) if s.rvc.is_compressed
            else s.raw_inst_r
          )
