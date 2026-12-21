"""
==========================================================================
CsrFile.py
==========================================================================
RISC-V Privileged v1.12 (M/S/U) Control & Status Register (CSR) File,
Interrupt Arbiter, and Unified M/S Trap Controller.

Implements:
  - Full M/S/U CSR state (mstatus/sstatus with live SD bit and WARL
    MPP/UXL/SXL, medeleg, mideleg, mie/sie, mip/sip with software vs.
    live hardware separation, mtvec/stvec, mcounteren/scounteren,
    mcountinhibit, mscratch/sscratch, mepc/sepc, mcause/scause,
    mtval/stval, satp WARL Bare/Sv39, pmpcfg0/2, pmpaddr0..15,
    mcycle/cycle, minstret/instret, time, fcsr/frm/fflags).
  - Batten / ECE 4750 custom M-mode CSRs (proc2mngr, stats_en,
    mngr2proc, numcores).
  - RISC-V Priv Spec §3.1.9 interrupt arbitration (M-mode strictly over
    delegated S-mode; External > Software > Timer within each mode).
  - Unified M/S trap entry with vectored trap target calculation and
    MRET/SRET privilege returns.
  - Multi-retire minstret support for superscalar / OOO cores.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..isa.defs import (
  CAUSE_IRQ_MEI,
  CAUSE_IRQ_MSI,
  CAUSE_IRQ_MTI,
  CAUSE_IRQ_SEI,
  CAUSE_IRQ_SSI,
  CAUSE_IRQ_STI,
  CSR_CYCLE,
  CSR_FCSR,
  CSR_FFLAGS,
  CSR_FRM,
  CSR_INSTRET,
  CSR_MARCHID,
  CSR_MCAUSE,
  CSR_MCONFIGPTR,
  CSR_MCOUNTEREN,
  CSR_MCOUNTINHIBIT,
  CSR_MCYCLE,
  CSR_MEDELEG,
  CSR_MENVCFG,
  CSR_MEPC,
  CSR_MHARTID,
  CSR_MHPMCOUNTER3,
  CSR_MHPMCOUNTER31,
  CSR_MHPMEVENT3,
  CSR_MHPMEVENT31,
  CSR_MIDELEG,
  CSR_MIE,
  CSR_MIMPID,
  CSR_MINSTRET,
  CSR_MIP,
  CSR_MISA,
  CSR_MNGR2PROC,
  CSR_MSCRATCH,
  CSR_MSTATUS,
  CSR_MTVAL,
  CSR_MTVEC,
  CSR_MVENDORID,
  CSR_NUMCORES,
  CSR_PMPADDR0,
  CSR_PMPADDR15,
  CSR_PMPCFG0,
  CSR_PMPCFG2,
  CSR_PROC2MNGR,
  CSR_SATP,
  CSR_SCAUSE,
  CSR_SCOUNTEREN,
  CSR_SENVCFG,
  CSR_SEPC,
  CSR_SIE,
  CSR_SIP,
  CSR_SSCRATCH,
  CSR_SSTATUS,
  CSR_STATS_EN,
  CSR_STVAL,
  CSR_STVEC,
  CSR_TIME,
  CSR_VCSR,
  CSR_VL,
  CSR_VLENB,
  CSR_VSTART,
  CSR_VTYPE,
  CSR_VXRM,
  CSR_VXSAT,
  MEDELEG_WR_MASK,
  MIDELEG_WR_MASK,
  MIE_WR_MASK,
  MIP_SW_WR_MASK,
  MISA_RV64GC_SU,
  MISA_RV64GCV_SU,
  MSTATUS_FIXED_HI,
  MSTATUS_V_WR_MASK,
  MSTATUS_WR_MASK,
  PRIV_M,
  PRIV_S,
  PRIV_U,
  SATP_MODE_BARE,
  SATP_MODE_SV39,
  SSTATUS_RD_MASK,
  SSTATUS_V_RD_MASK,
  SSTATUS_V_WR_MASK,
  SSTATUS_WR_MASK,
)

#-------------------------------------------------------------------------
# CsrFile
#-------------------------------------------------------------------------

class CsrFile( Component ):

  def construct( s, has_vector: bool = False, vlen_bytes: int = 64 ):
    s.has_vector = has_vector
    s.vlen_bytes = vlen_bytes

    misa_val    = MISA_RV64GCV_SU if has_vector else MISA_RV64GC_SU
    ms_wr_mask  = MSTATUS_V_WR_MASK if has_vector else MSTATUS_WR_MASK
    ss_rd_mask  = SSTATUS_V_RD_MASK if has_vector else SSTATUS_RD_MASK
    ss_wr_mask  = SSTATUS_V_WR_MASK if has_vector else SSTATUS_WR_MASK

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # System & external lines
    s.core_id       = InPort( Bits64 )
    s.numcores      = InPort( Bits64 )
    s.mtime         = InPort( Bits64 )
    s.meip          = InPort( Bits1 )
    s.seip          = InPort( Bits1 )
    s.mtip          = InPort( Bits1 )
    s.msip          = InPort( Bits1 )
    s.mngr2proc_msg = InPort( Bits64 )

    # Combinational CSR read & permission check
    s.raddr         = InPort( Bits12 )
    s.rdata         = OutPort( Bits64 )
    s.rvalid        = OutPort( Bits1 )
    s.ro_csr        = OutPort( Bits1 )

    # Sequential Zicsr write port
    s.wen           = InPort( Bits1 )
    s.waddr         = InPort( Bits12 )
    s.wop           = InPort( Bits2 )
    s.wsrc          = InPort( Bits64 )
    s.wdata         = InPort( Bits64 )
    s.satp_wr_valid = OutPort( Bits1 )

    # FP state updates
    s.fs_set_dirty  = InPort( Bits1 )
    s.fflags_we     = InPort( Bits1 )
    s.fflags_in     = InPort( Bits5 )

    # MRET / SRET privilege returns
    s.mret_en       = InPort( Bits1 )
    s.sret_en       = InPort( Bits1 )
    s.mret_pc       = OutPort( Bits64 )
    s.sret_pc       = OutPort( Bits64 )

    # Unified M/S trap controller
    s.trap_en       = InPort( Bits1 )
    s.trap_is_irq   = InPort( Bits1 )
    s.trap_epc      = InPort( Bits64 )
    s.trap_cause    = InPort( Bits6 )
    s.trap_tval     = InPort( Bits64 )
    s.trap_pc       = OutPort( Bits64 )

    # Multi-retire instruction counter increment
    s.retire_cnt    = InPort( Bits4 )

    # Live architectural state & interrupt outputs
    s.priv_out      = OutPort( Bits2 )
    s.mstatus_out   = OutPort( Bits64 )
    s.satp_out      = OutPort( Bits64 )
    s.fcsr_out      = OutPort( Bits32 )
    s.fs_on         = OutPort( Bits1 )
    s.tvm           = OutPort( Bits1 )
    s.tw            = OutPort( Bits1 )
    s.tsr           = OutPort( Bits1 )
    s.dmem_eff_priv = OutPort( Bits2 )
    s.irq_pending   = OutPort( Bits1 )
    s.irq_cause     = OutPort( Bits6 )
    s.wfi_wake      = OutPort( Bits1 )
    s.mcycle_out    = OutPort( Bits64 )
    s.minstret_out  = OutPort( Bits64 )
    s.stats_en_out  = OutPort( Bits1 )

    # Internal vector CSR plumbing (connected to ports when has_vector=True)
    s.v_vs_set_dirty = Wire( Bits1  )
    s.v_vcfg_we      = Wire( Bits1  )
    s.v_vcfg_vl      = Wire( Bits64 )
    s.v_vcfg_vtype   = Wire( Bits64 )
    s.v_vstart_we    = Wire( Bits1  )
    s.v_vstart_in    = Wire( Bits64 )
    s.v_vxsat_set    = Wire( Bits1  )
    s.v_vs_on        = Wire( Bits1  )
    s.v_vl_out       = Wire( Bits64 )
    s.v_vtype_out    = Wire( Bits64 )
    s.v_vstart_out   = Wire( Bits64 )
    s.v_vxrm_out     = Wire( Bits2  )

    if has_vector:
      s.vs_set_dirty = InPort ( Bits1  )
      s.vcfg_we      = InPort ( Bits1  )
      s.vcfg_vl      = InPort ( Bits64 )
      s.vcfg_vtype   = InPort ( Bits64 )
      s.vstart_we    = InPort ( Bits1  )
      s.vstart_in    = InPort ( Bits64 )
      s.vxsat_set    = InPort ( Bits1  )
      s.vs_on        = OutPort( Bits1  )
      s.vl_out       = OutPort( Bits64 )
      s.vtype_out    = OutPort( Bits64 )
      s.vstart_out   = OutPort( Bits64 )
      s.vxrm_out     = OutPort( Bits2  )

      s.v_vs_set_dirty //= s.vs_set_dirty
      s.v_vcfg_we      //= s.vcfg_we
      s.v_vcfg_vl      //= s.vcfg_vl
      s.v_vcfg_vtype   //= s.vcfg_vtype
      s.v_vstart_we    //= s.vstart_we
      s.v_vstart_in    //= s.vstart_in
      s.v_vxsat_set    //= s.vxsat_set
      s.vs_on          //= s.v_vs_on
      s.vl_out         //= s.v_vl_out
      s.vtype_out      //= s.v_vtype_out
      s.vstart_out     //= s.v_vstart_out
      s.vxrm_out       //= s.v_vxrm_out
    else:
      s.v_vs_set_dirty //= b1( 0 )
      s.v_vcfg_we      //= b1( 0 )
      s.v_vcfg_vl      //= b64( 0 )
      s.v_vcfg_vtype   //= b64( 0 )
      s.v_vstart_we    //= b1( 0 )
      s.v_vstart_in    //= b64( 0 )
      s.v_vxsat_set    //= b1( 0 )

    hv_en = 1 if has_vector else 0

    #---------------------------------------------------------------------
    # Architectural CSR Registers
    #---------------------------------------------------------------------

    s.priv              = Wire( Bits2 )
    s.csr_fcsr          = Wire( Bits32 )
    s.csr_mstatus       = Wire( Bits64 )
    s.csr_medeleg       = Wire( Bits64 )
    s.csr_mideleg       = Wire( Bits64 )
    s.csr_mie           = Wire( Bits64 )
    s.csr_mtvec         = Wire( Bits64 )
    s.csr_mcounteren    = Wire( Bits64 )
    s.csr_mcountinhibit = Wire( Bits64 )
    s.csr_mscratch      = Wire( Bits64 )
    s.csr_mepc          = Wire( Bits64 )
    s.csr_mcause        = Wire( Bits64 )
    s.csr_mtval         = Wire( Bits64 )
    s.csr_mip_sw        = Wire( Bits64 )
    s.csr_mcycle        = Wire( Bits64 )
    s.csr_minstret      = Wire( Bits64 )
    s.csr_pmpcfg0       = Wire( Bits64 )
    s.csr_pmpcfg2       = Wire( Bits64 )
    s.csr_pmpaddr       = [ Wire( Bits64 ) for _ in range( 16 ) ]
    s.csr_stvec         = Wire( Bits64 )
    s.csr_scounteren    = Wire( Bits64 )
    s.csr_sscratch      = Wire( Bits64 )
    s.csr_sepc          = Wire( Bits64 )
    s.csr_scause        = Wire( Bits64 )
    s.csr_stval         = Wire( Bits64 )
    s.csr_satp          = Wire( Bits64 )
    s.csr_stats_en      = Wire( Bits64 )
    s.csr_vstart        = Wire( Bits64 )
    s.csr_vxsat         = Wire( Bits1  )
    s.csr_vxrm          = Wire( Bits2  )
    s.csr_vl            = Wire( Bits64 )
    s.csr_vtype         = Wire( Bits64 )

    # Internal live effective views
    s.eff_mstatus       = Wire( Bits64 )
    s.eff_mip           = Wire( Bits64 )

    #---------------------------------------------------------------------
    # Combinational Live State, Interrupt Arbiter & Return PCs
    #---------------------------------------------------------------------

    @update
    def up_state_out():
      # Live SD bit (bit 63 = (FS == 3) | (hv_en & (VS == 3))) + fixed RV64 UXL/SXL
      fs_dirty = s.csr_mstatus[13:15] == b2( 3 )
      vs_dirty = ( b1( hv_en ) == b1( 1 ) ) & ( s.csr_mstatus[9:11] == b2( 3 ) )
      sd = b64( 1 ) if ( fs_dirty | vs_dirty ) else b64( 0 )
      eff_ms = ( s.csr_mstatus & b64( 0x7FFFFFFFFFFFFFFF ) ) | \
               ( sd << b64( 63 ) ) | b64( MSTATUS_FIXED_HI )
      s.eff_mstatus @= eff_ms

      # Effective mip = software bits OR live hardware IRQ lines
      hw_mip = (
        ( zext( s.meip, 64 ) << b64( 11 ) ) |
        ( zext( s.seip, 64 ) << b64( 9 )  ) |
        ( zext( s.mtip, 64 ) << b64( 7 )  ) |
        ( zext( s.msip, 64 ) << b64( 3 )  )
      )
      mip = s.csr_mip_sw | hw_mip
      s.eff_mip @= mip

      # Interrupt arbitration (M-mode strictly over delegated S-mode)
      pend   = mip & s.csr_mie
      m_pend = pend & ( ~s.csr_mideleg )
      s_pend = pend & s.csr_mideleg

      m_en = ( s.priv != b2( PRIV_M ) ) | ( eff_ms[3:4] == b1( 1 ) )
      s_en = ( s.priv == b2( PRIV_U ) ) | \
             ( ( s.priv == b2( PRIV_S ) ) & ( eff_ms[1:2] == b1( 1 ) ) )

      take_m = m_pend if m_en else b64( 0 )
      take_s = s_pend if s_en else b64( 0 )

      irq_p = b1( 0 )
      irq_c = b6( 0 )
      if   take_m[11:12]: irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_MEI )
      elif take_m[3:4]:   irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_MSI )
      elif take_m[7:8]:   irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_MTI )
      elif take_m[9:10]:  irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_SEI )
      elif take_m[1:2]:   irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_SSI )
      elif take_m[5:6]:   irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_STI )
      elif take_s[9:10]:  irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_SEI )
      elif take_s[1:2]:   irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_SSI )
      elif take_s[5:6]:   irq_p = b1( 1 ); irq_c = b6( CAUSE_IRQ_STI )

      # Effective data privilege (MPRV uses MPP when in M-mode)
      if ( s.priv == b2( PRIV_M ) ) & ( eff_ms[17:18] == b1( 1 ) ):
        d_epriv = eff_ms[11:13]
      else:
        d_epriv = s.priv

      s.priv_out      @= s.priv
      s.mstatus_out   @= eff_ms
      s.satp_out      @= s.csr_satp
      s.fcsr_out      @= s.csr_fcsr
      s.fs_on         @= (
        b1( 1 ) if s.csr_mstatus[13:15] != b2( 0 ) else b1( 0 )
      )
      s.tvm           @= s.csr_mstatus[20:21]
      s.tw            @= s.csr_mstatus[21:22]
      s.tsr           @= s.csr_mstatus[22:23]
      s.dmem_eff_priv @= d_epriv
      s.irq_pending   @= irq_p
      s.irq_cause     @= irq_c
      s.wfi_wake      @= b1( 1 ) if pend != b64( 0 ) else b1( 0 )
      s.mcycle_out    @= s.csr_mcycle
      s.minstret_out  @= s.csr_minstret
      s.stats_en_out  @= s.csr_stats_en[0:1]
      s.mret_pc       @= s.csr_mepc & b64( 0xFFFFFFFFFFFFFFFE )
      s.sret_pc       @= s.csr_sepc & b64( 0xFFFFFFFFFFFFFFFE )
      s.v_vs_on       @= b1( 1 ) if ( ( b1( hv_en ) == b1( 1 ) ) & ( s.csr_mstatus[9:11] != b2( 0 ) ) ) else b1( 0 )
      s.v_vl_out      @= s.csr_vl
      s.v_vtype_out   @= s.csr_vtype
      s.v_vstart_out  @= s.csr_vstart
      s.v_vxrm_out    @= s.csr_vxrm

    #---------------------------------------------------------------------
    # Combinational CSR Read & Permission Check
    #---------------------------------------------------------------------

    @update
    def up_read():
      csr_ad  = s.raddr
      csr_val = b64( 0 )
      csr_ok  = b1( 1 )
      fs_on   = s.csr_mstatus[13:15] != b2( 0 )

      # User Floating-Point CSRs
      if csr_ad == b12( CSR_FFLAGS ):
        csr_val = concat( b59( 0 ), s.csr_fcsr[0:5] )
        csr_ok  = fs_on
      elif csr_ad == b12( CSR_FRM ):
        csr_val = concat( b61( 0 ), s.csr_fcsr[5:8] )
        csr_ok  = fs_on
      elif csr_ad == b12( CSR_FCSR ):
        csr_val = concat( b56( 0 ), s.csr_fcsr[0:8] )
        csr_ok  = fs_on

      # Supervisor CSRs
      elif csr_ad == b12( CSR_SSTATUS ):
        csr_val = s.eff_mstatus & b64( ss_rd_mask )
      elif csr_ad == b12( CSR_SIE ):
        csr_val = s.csr_mie & s.csr_mideleg
      elif csr_ad == b12( CSR_STVEC ):
        csr_val = s.csr_stvec
      elif csr_ad == b12( CSR_SCOUNTEREN ):
        csr_val = s.csr_scounteren
      elif csr_ad == b12( CSR_SENVCFG ):
        csr_val = b64( 0 )
      elif csr_ad == b12( CSR_SSCRATCH ):
        csr_val = s.csr_sscratch
      elif csr_ad == b12( CSR_SEPC ):
        csr_val = s.csr_sepc
      elif csr_ad == b12( CSR_SCAUSE ):
        csr_val = s.csr_scause
      elif csr_ad == b12( CSR_STVAL ):
        csr_val = s.csr_stval
      elif csr_ad == b12( CSR_SIP ):
        csr_val = s.eff_mip & s.csr_mideleg
      elif csr_ad == b12( CSR_SATP ):
        csr_val = s.csr_satp
        if ( s.priv == b2( PRIV_S ) ) & ( s.csr_mstatus[20:21] == b1( 1 ) ):
          csr_ok = b1( 0 )

      # Machine Information & Trap Setup / Handling CSRs
      elif csr_ad == b12( CSR_MVENDORID ):
        csr_val = b64( 0 )
      elif csr_ad == b12( CSR_MARCHID ):
        csr_val = b64( 0 )
      elif csr_ad == b12( CSR_MIMPID ):
        csr_val = b64( 0 )
      elif csr_ad == b12( CSR_MHARTID ):
        csr_val = s.core_id
      elif csr_ad == b12( CSR_MCONFIGPTR ):
        csr_val = b64( 0 )
      elif csr_ad == b12( CSR_MSTATUS ):
        csr_val = s.eff_mstatus
      elif csr_ad == b12( CSR_MISA ):
        csr_val = b64( misa_val )
      elif csr_ad == b12( CSR_MEDELEG ):
        csr_val = s.csr_medeleg
      elif csr_ad == b12( CSR_MIDELEG ):
        csr_val = s.csr_mideleg
      elif csr_ad == b12( CSR_MIE ):
        csr_val = s.csr_mie
      elif csr_ad == b12( CSR_MTVEC ):
        csr_val = s.csr_mtvec
      elif csr_ad == b12( CSR_MCOUNTEREN ):
        csr_val = s.csr_mcounteren
      elif csr_ad == b12( CSR_MENVCFG ):
        csr_val = b64( 0 )
      elif csr_ad == b12( CSR_MCOUNTINHIBIT ):
        csr_val = s.csr_mcountinhibit
      elif csr_ad == b12( CSR_MSCRATCH ):
        csr_val = s.csr_mscratch
      elif csr_ad == b12( CSR_MEPC ):
        csr_val = s.csr_mepc
      elif csr_ad == b12( CSR_MCAUSE ):
        csr_val = s.csr_mcause
      elif csr_ad == b12( CSR_MTVAL ):
        csr_val = s.csr_mtval
      elif csr_ad == b12( CSR_MIP ):
        csr_val = s.eff_mip
      elif csr_ad == b12( CSR_PMPCFG0 ):
        csr_val = s.csr_pmpcfg0
      elif csr_ad == b12( CSR_PMPCFG2 ):
        csr_val = s.csr_pmpcfg2
      elif ( csr_ad >= b12( CSR_PMPADDR0 ) ) & \
           ( csr_ad <= b12( CSR_PMPADDR15 ) ):
        pidx    = csr_ad[0:4]
        csr_val = s.csr_pmpaddr[ pidx ]
      elif csr_ad == b12( CSR_MCYCLE ):
        csr_val = s.csr_mcycle
      elif csr_ad == b12( CSR_MINSTRET ):
        csr_val = s.csr_minstret
      elif ( ( csr_ad >= b12( CSR_MHPMCOUNTER3 ) ) &
             ( csr_ad <= b12( CSR_MHPMCOUNTER31 ) ) ) | \
           ( ( csr_ad >= b12( CSR_MHPMEVENT3 ) ) &
             ( csr_ad <= b12( CSR_MHPMEVENT31 ) ) ):
        csr_val = b64( 0 )

      # User Read-Only Counters gated by mcounteren & scounteren
      elif csr_ad == b12( CSR_CYCLE ):
        csr_val = s.csr_mcycle
        if ( s.priv != b2( PRIV_M ) ) & ( s.csr_mcounteren[0:1] == b1( 0 ) ):
          csr_ok = b1( 0 )
        if ( s.priv == b2( PRIV_U ) ) & ( s.csr_scounteren[0:1] == b1( 0 ) ):
          csr_ok = b1( 0 )
      elif csr_ad == b12( CSR_TIME ):
        csr_val = s.mtime
        if ( s.priv != b2( PRIV_M ) ) & ( s.csr_mcounteren[1:2] == b1( 0 ) ):
          csr_ok = b1( 0 )
        if ( s.priv == b2( PRIV_U ) ) & ( s.csr_scounteren[1:2] == b1( 0 ) ):
          csr_ok = b1( 0 )
      elif csr_ad == b12( CSR_INSTRET ):
        csr_val = s.csr_minstret
        if ( s.priv != b2( PRIV_M ) ) & ( s.csr_mcounteren[2:3] == b1( 0 ) ):
          csr_ok = b1( 0 )
        if ( s.priv == b2( PRIV_U ) ) & ( s.csr_scounteren[2:3] == b1( 0 ) ):
          csr_ok = b1( 0 )

      # Batten / ECE 4750 Custom M-Mode CSRs
      elif csr_ad == b12( CSR_PROC2MNGR ):
        csr_val = b64( 0 )
      elif csr_ad == b12( CSR_STATS_EN ):
        csr_val = s.csr_stats_en
      elif csr_ad == b12( CSR_MNGR2PROC ):
        csr_val = s.mngr2proc_msg
      elif csr_ad == b12( CSR_NUMCORES ):
        csr_val = s.numcores if s.numcores != b64( 0 ) else b64( 1 )
      else:
        csr_ok = b1( 0 )

      # Optional RVV 1.0 Vector CSRs (active when has_vector=True)
      if b1( hv_en ) == b1( 1 ):
        vs_on_r = s.csr_mstatus[9:11] != b2( 0 )
        if csr_ad == b12( CSR_VSTART ):
          csr_val = s.csr_vstart; csr_ok = vs_on_r
        elif csr_ad == b12( CSR_VXSAT ):
          csr_val = concat( b63( 0 ), s.csr_vxsat ); csr_ok = vs_on_r
        elif csr_ad == b12( CSR_VXRM ):
          csr_val = concat( b62( 0 ), s.csr_vxrm ); csr_ok = vs_on_r
        elif csr_ad == b12( CSR_VCSR ):
          csr_val = concat( b61( 0 ), s.csr_vxrm, s.csr_vxsat ); csr_ok = vs_on_r
        elif csr_ad == b12( CSR_VL ):
          csr_val = s.csr_vl; csr_ok = vs_on_r
        elif csr_ad == b12( CSR_VTYPE ):
          csr_val = s.csr_vtype; csr_ok = vs_on_r
        elif csr_ad == b12( CSR_VLENB ):
          csr_val = b64( vlen_bytes ); csr_ok = vs_on_r

      # Privilege level check: priv >= csr_ad[9:8]
      if s.priv < csr_ad[8:10]:
        csr_ok = b1( 0 )

      s.rdata  @= csr_val
      s.rvalid @= csr_ok
      s.ro_csr @= b1( 1 ) if csr_ad[10:12] == b2( 3 ) else b1( 0 )

    #---------------------------------------------------------------------
    # Combinational Trap Target PC & SATP Write Detect
    #---------------------------------------------------------------------

    @update
    def up_trap_pc():
      deleg_mask = s.csr_mideleg if s.trap_is_irq == b1( 1 ) else s.csr_medeleg
      deleg_bit  = trunc( deleg_mask >> zext( s.trap_cause, 64 ), 1 )
      to_s       = ( s.priv != b2( PRIV_M ) ) & ( deleg_bit == b1( 1 ) )

      if to_s == b1( 1 ):
        base_tvec = s.csr_stvec & b64( 0xFFFFFFFFFFFFFFFC )
        if ( s.csr_stvec[0:1] == b1( 1 ) ) & ( s.trap_is_irq == b1( 1 ) ):
          s.trap_pc @= base_tvec + ( zext( s.trap_cause, 64 ) << b64( 2 ) )
        else:
          s.trap_pc @= base_tvec
      else:
        base_tvec = s.csr_mtvec & b64( 0xFFFFFFFFFFFFFFFC )
        if ( s.csr_mtvec[0:1] == b1( 1 ) ) & ( s.trap_is_irq == b1( 1 ) ):
          s.trap_pc @= base_tvec + ( zext( s.trap_cause, 64 ) << b64( 2 ) )
        else:
          s.trap_pc @= base_tvec

    @update
    def up_satp_wr():
      nmode = s.wdata[60:64]
      ok_mode = ( nmode == b4( SATP_MODE_BARE ) ) | \
                ( nmode == b4( SATP_MODE_SV39 ) )
      s.satp_wr_valid @= s.wen & ( s.waddr == b12( CSR_SATP ) ) & ok_mode

    #---------------------------------------------------------------------
    # Sequential CSR State Updates
    #---------------------------------------------------------------------

    @update_ff
    def up_csr_ff():
      if s.reset:
        s.priv              <<= b2( PRIV_M )
        s.csr_fcsr          <<= b32( 0 )
        s.csr_mstatus       <<= b64( MSTATUS_FIXED_HI )
        s.csr_medeleg       <<= b64( 0 )
        s.csr_mideleg       <<= b64( 0 )
        s.csr_mie           <<= b64( 0 )
        s.csr_mtvec         <<= b64( 0 )
        s.csr_mcounteren    <<= b64( 0 )
        s.csr_mcountinhibit <<= b64( 0 )
        s.csr_mscratch      <<= b64( 0 )
        s.csr_mepc          <<= b64( 0 )
        s.csr_mcause        <<= b64( 0 )
        s.csr_mtval         <<= b64( 0 )
        s.csr_mip_sw        <<= b64( 0 )
        s.csr_mcycle        <<= b64( 0 )
        s.csr_minstret      <<= b64( 0 )
        s.csr_pmpcfg0       <<= b64( 0 )
        s.csr_pmpcfg2       <<= b64( 0 )
        for i in range( 16 ):
          s.csr_pmpaddr[i]  <<= b64( 0 )
        s.csr_stvec         <<= b64( 0 )
        s.csr_scounteren    <<= b64( 0 )
        s.csr_sscratch      <<= b64( 0 )
        s.csr_sepc          <<= b64( 0 )
        s.csr_scause        <<= b64( 0 )
        s.csr_stval         <<= b64( 0 )
        s.csr_satp          <<= b64( 0 )
        s.csr_stats_en      <<= b64( 0 )
        s.csr_vstart        <<= b64( 0 )
        s.csr_vxsat         <<= b1( 0 )
        s.csr_vxrm          <<= b2( 0 )
        s.csr_vl            <<= b64( 0 )
        s.csr_vtype         <<= b64( 0x8000000000000000 )  # vill=1 at reset
      else:
        # Cycle and instruction retired counters
        wrote_cycle   = s.wen & ( s.waddr == b12( CSR_MCYCLE ) )
        wrote_instret = s.wen & ( s.waddr == b12( CSR_MINSTRET ) )

        if ( s.csr_mcountinhibit[0:1] == b1( 0 ) ) & \
           ( wrote_cycle == b1( 0 ) ):
          s.csr_mcycle <<= s.csr_mcycle + b64( 1 )

        if ( s.retire_cnt != b4( 0 ) ) & \
           ( s.csr_mcountinhibit[2:3] == b1( 0 ) ) & \
           ( wrote_instret == b1( 0 ) ):
          s.csr_minstret <<= s.csr_minstret + zext( s.retire_cnt, 64 )

        # Base mstatus with optional FP/VS dirty bit (may coincide with trap)
        ms_fp = ( s.csr_mstatus | b64( 0x6000 ) ) \
                if ( s.fs_set_dirty | s.fflags_we ) else s.csr_mstatus
        vs_dirty_now = ( b1( hv_en ) == b1( 1 ) ) & ( s.v_vs_set_dirty | s.v_vcfg_we | s.v_vxsat_set )
        ms_base = ( ms_fp | b64( 0x0600 ) ) if vs_dirty_now else ms_fp
        if b1( hv_en ) == b1( 1 ):
          if s.v_vcfg_we == b1( 1 ):
            s.csr_vl     <<= s.v_vcfg_vl
            s.csr_vtype  <<= s.v_vcfg_vtype
            s.csr_vstart <<= b64( 0 )
          elif s.v_vstart_we == b1( 1 ):
            s.csr_vstart <<= s.v_vstart_in
          if s.v_vxsat_set == b1( 1 ):
            s.csr_vxsat  <<= b1( 1 )

        if s.fflags_we == b1( 1 ):
          s.csr_fcsr <<= s.csr_fcsr | concat( b27( 0 ), s.fflags_in )

        if s.trap_en == b1( 1 ):
          deleg_mask = (
            s.csr_mideleg if s.trap_is_irq == b1( 1 ) else s.csr_medeleg
          )
          deleg_bit  = trunc( deleg_mask >> zext( s.trap_cause, 64 ), 1 )
          to_s       = ( s.priv != b2( PRIV_M ) ) & ( deleg_bit == b1( 1 ) )
          c_zext     = zext( s.trap_cause, 64 )
          cause_val  = ( b64( 0x8000000000000000 ) | c_zext ) \
                       if s.trap_is_irq == b1( 1 ) else c_zext

          if to_s == b1( 1 ):
            s.csr_sepc    <<= s.trap_epc
            s.csr_scause  <<= cause_val
            s.csr_stval   <<= s.trap_tval
            old_sie         = ms_base[1:2]
            ms              = ms_base & b64( 0xFFFFFFFFFFFFFEDD )
            ms              = ms | ( zext( old_sie, 64 ) << b64( 5 ) ) | \
                              ( zext( s.priv[0:1], 64 ) << b64( 8 ) )
            s.csr_mstatus <<= ms
            s.priv        <<= b2( PRIV_S )
          else:
            s.csr_mepc    <<= s.trap_epc
            s.csr_mcause  <<= cause_val
            s.csr_mtval   <<= s.trap_tval
            old_mie         = ms_base[3:4]
            ms              = ms_base & b64( 0xFFFFFFFFFFFFE777 )
            ms              = ms | ( zext( old_mie, 64 ) << b64( 7 ) ) | \
                              ( zext( s.priv, 64 ) << b64( 11 ) )
            s.csr_mstatus <<= ms
            s.priv        <<= b2( PRIV_M )

        elif s.mret_en == b1( 1 ):
          mpp  = ms_base[11:13]
          mpie = ms_base[7:8]
          ms   = ms_base & b64( 0xFFFFFFFFFFFFE777 )
          ms   = ms | ( zext( mpie, 64 ) << b64( 3 ) ) | b64( 1 << 7 )
          if mpp != b2( PRIV_M ):
            ms = ms & b64( 0xFFFFFFFFFFFDFFFF )
          s.csr_mstatus <<= ms
          s.priv        <<= mpp

        elif s.sret_en == b1( 1 ):
          spp  = ms_base[8:9]
          spie = ms_base[5:6]
          ms   = ms_base & b64( 0xFFFFFFFFFFFDFEDD )
          ms   = ms | ( zext( spie, 64 ) << b64( 1 ) ) | b64( 1 << 5 )
          s.csr_mstatus <<= ms
          s.priv        <<= zext( spp, 2 )

        elif s.wen == b1( 1 ):
          w_ad  = s.waddr
          new_v = s.wdata
          if s.fs_set_dirty | s.fflags_we | vs_dirty_now:
            s.csr_mstatus <<= ms_base

          if w_ad == b12( CSR_FFLAGS ):
            s.csr_fcsr    <<= ( s.csr_fcsr & b32( 0xFFFFFFE0 ) ) | \
                              concat( b27( 0 ), new_v[0:5] )
            s.csr_mstatus <<= ms_base | b64( 0x6000 )
          elif w_ad == b12( CSR_FRM ):
            s.csr_fcsr    <<= ( s.csr_fcsr & b32( 0xFFFFFF1F ) ) | \
                              ( concat( b29( 0 ), new_v[0:3] ) << b32( 5 ) )
            s.csr_mstatus <<= ms_base | b64( 0x6000 )
          elif w_ad == b12( CSR_FCSR ):
            s.csr_fcsr    <<= concat( b24( 0 ), new_v[0:8] )
            s.csr_mstatus <<= ms_base | b64( 0x6000 )

          # Supervisor CSR writes
          elif w_ad == b12( CSR_SSTATUS ):
            s.csr_mstatus <<= ( ms_base & ( ~b64( ss_wr_mask ) ) ) | \
                              ( new_v & b64( ss_wr_mask ) )
          elif w_ad == b12( CSR_SIE ):
            smask      = s.csr_mideleg & b64( MIE_WR_MASK )
            s.csr_mie <<= ( s.csr_mie & ( ~smask ) ) | ( new_v & smask )
          elif w_ad == b12( CSR_STVEC ):
            s.csr_stvec <<= new_v & b64( 0xFFFFFFFFFFFFFFFD )
          elif w_ad == b12( CSR_SCOUNTEREN ):
            s.csr_scounteren <<= new_v & b64( 0xFFFFFFFF )
          elif w_ad == b12( CSR_SSCRATCH ):
            s.csr_sscratch <<= new_v
          elif w_ad == b12( CSR_SEPC ):
            s.csr_sepc <<= new_v & b64( 0xFFFFFFFFFFFFFFFE )
          elif w_ad == b12( CSR_SCAUSE ):
            s.csr_scause <<= new_v
          elif w_ad == b12( CSR_STVAL ):
            s.csr_stval <<= new_v
          elif w_ad == b12( CSR_SIP ):
            if s.csr_mideleg[1:2] == b1( 1 ):
              s.csr_mip_sw <<= ( s.csr_mip_sw & ( ~b64( 2 ) ) ) | \
                               ( new_v & b64( 2 ) )
          elif w_ad == b12( CSR_SATP ):
            nmode = new_v[60:64]
            if ( nmode == b4( SATP_MODE_BARE ) ) | \
               ( nmode == b4( SATP_MODE_SV39 ) ):
              s.csr_satp <<= new_v

          # Machine CSR writes
          elif w_ad == b12( CSR_MSTATUS ):
            w_ms = ( new_v & b64( ms_wr_mask ) ) | b64( MSTATUS_FIXED_HI )
            if w_ms[11:13] == b2( 2 ):
              w_ms = w_ms & b64( 0xFFFFFFFFFFFFE7FF )
            s.csr_mstatus <<= w_ms
          elif w_ad == b12( CSR_MEDELEG ):
            s.csr_medeleg <<= new_v & b64( MEDELEG_WR_MASK )
          elif w_ad == b12( CSR_MIDELEG ):
            s.csr_mideleg <<= new_v & b64( MIDELEG_WR_MASK )
          elif w_ad == b12( CSR_MIE ):
            s.csr_mie <<= new_v & b64( MIE_WR_MASK )
          elif w_ad == b12( CSR_MTVEC ):
            s.csr_mtvec <<= new_v & b64( 0xFFFFFFFFFFFFFFFD )
          elif w_ad == b12( CSR_MCOUNTEREN ):
            s.csr_mcounteren <<= new_v & b64( 0xFFFFFFFF )
          elif w_ad == b12( CSR_MCOUNTINHIBIT ):
            s.csr_mcountinhibit <<= new_v & b64( 0x5 )
          elif w_ad == b12( CSR_MSCRATCH ):
            s.csr_mscratch <<= new_v
          elif w_ad == b12( CSR_MEPC ):
            s.csr_mepc <<= new_v & b64( 0xFFFFFFFFFFFFFFFE )
          elif w_ad == b12( CSR_MCAUSE ):
            s.csr_mcause <<= new_v
          elif w_ad == b12( CSR_MTVAL ):
            s.csr_mtval <<= new_v
          elif w_ad == b12( CSR_MIP ):
            # Priv Spec §3.1.9: RMW updates only software bits (mip_sw)
            if   s.wop == b2( 1 ): mip_new = s.wsrc
            elif s.wop == b2( 2 ): mip_new = s.csr_mip_sw | s.wsrc
            elif s.wop == b2( 3 ): mip_new = s.csr_mip_sw & ( ~s.wsrc )
            else:                  mip_new = new_v
            s.csr_mip_sw <<= mip_new & b64( MIP_SW_WR_MASK )
          elif w_ad == b12( CSR_PMPCFG0 ):
            s.csr_pmpcfg0 <<= new_v
          elif w_ad == b12( CSR_PMPCFG2 ):
            s.csr_pmpcfg2 <<= new_v
          elif ( w_ad >= b12( CSR_PMPADDR0 ) ) & \
               ( w_ad <= b12( CSR_PMPADDR15 ) ):
            pidx = w_ad[0:4]
            s.csr_pmpaddr[ pidx ] <<= new_v
          elif w_ad == b12( CSR_MCYCLE ):
            s.csr_mcycle <<= new_v
          elif w_ad == b12( CSR_MINSTRET ):
            s.csr_minstret <<= new_v
          elif w_ad == b12( CSR_STATS_EN ):
            s.csr_stats_en <<= new_v
          if b1( hv_en ) == b1( 1 ):
            if w_ad == b12( CSR_VSTART ):
              s.csr_vstart  <<= new_v & b64( 0x3FF )
              s.csr_mstatus <<= ms_base | b64( 0x0600 )
            elif w_ad == b12( CSR_VXSAT ):
              s.csr_vxsat   <<= new_v[0:1]
              s.csr_mstatus <<= ms_base | b64( 0x0600 )
            elif w_ad == b12( CSR_VXRM ):
              s.csr_vxrm    <<= new_v[0:2]
              s.csr_mstatus <<= ms_base | b64( 0x0600 )
            elif w_ad == b12( CSR_VCSR ):
              s.csr_vxsat   <<= new_v[0:1]
              s.csr_vxrm    <<= new_v[1:3]
              s.csr_mstatus <<= ms_base | b64( 0x0600 )

        elif s.fs_set_dirty | s.fflags_we | vs_dirty_now:
          s.csr_mstatus <<= ms_base

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    pm = { PRIV_U: "U", PRIV_S: "S", PRIV_M: "M" }.get( int( s.priv ), "?" )
    if int( s.trap_en ):
      return f"{pm}:TRP"
    if int( s.mret_en ):
      return f"{pm}:MRT"
    if int( s.sret_en ):
      return f"{pm}:SRT"
    if int( s.wen ):
      return f"{pm}:WR "
    return f"{pm}:   "
