"""
========================================================================
rv64gc_linux/cores/fsm/core.py
========================================================================
Reference non-pipelined, single-issue, in-order multi-cycle FSM
Linux-capable PyMTL3 RTL RISC-V RV64GC processor core
(RV64IMAFDC + Zicsr + Zifencei + RISC-V Privileged v1.12 M/S/U + Sv39).

Microarchitecture (non-pipelined multi-cycle FSM reference core):
  - Single-issue in-order 16-state FSM with 8-byte physical instruction
    fetch buffer (`ibuf`) supporting compressed 16-bit RVC instructions
    and page-boundary-straddling 32-bit instructions.
  - Reuses shared subunits from `rv64gc_linux.rtl`: `AluMulDivRTL`
    (RV64IM), `RvcDecompressorRTL` (RV64C), `FpuRTL` (IEEE-754 RV64FD
    with lazy `mstatus.FS` trapping & Dirty tracking), and `Sv39TlbRTL`
    (64-entry 4 KiB + 4-entry 2 MiB / 1 GiB superpage TLB).
  - Full RISC-V Privileged Architecture v1.12: Machine (M), Supervisor
    (S), and User (U) privilege modes, `medeleg`/`mideleg` trap
    delegation, Direct & Vectored `mtvec`/`stvec`, `MRET`/`SRET`/`WFI`/
    `SFENCE.VMA`, PMP CSRs, hardware counters (`mcycle`/`minstret`/
    `time` gated by `mcounteren`/`scounteren`), and strict CSR
    privilege/read-only/WARL enforcement.
  - Hardware 3-level Sv39 Memory Management Unit (MMU) Page Table Walker
    (PTW) and hardware misaligned load/store byte decomposition across
    page boundaries.

Implements the standard RV64GC core port interface contract defined in
`rv64gc_linux.cores.interface`, compiles with zero Python fallback
blocks (`python_blocks == 0`) under both `CppCompiledPassGroup` and
`RustCompiledPassGroup`, and runs natively under `DefaultPassGroup`.

Author : Moyang Wang (moyangwang@gmail.com)
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

from ...rtl.alu_mul_div import AluMulDivRTL
from ...isa.disasm import disassemble_inst
from ...rtl.defs import (
    ALU_ADD,
    ALU_ADDW,
    ALU_AND,
    ALU_DIV,
    ALU_DIVU,
    ALU_DIVUW,
    ALU_DIVW,
    ALU_MUL,
    ALU_MULH,
    ALU_MULHSU,
    ALU_MULHU,
    ALU_MULW,
    ALU_OR,
    ALU_PASS_B,
    ALU_REM,
    ALU_REMU,
    ALU_REMUW,
    ALU_REMW,
    ALU_SLL,
    ALU_SLLW,
    ALU_SLT,
    ALU_SLTU,
    ALU_SRA,
    ALU_SRAW,
    ALU_SRL,
    ALU_SRLW,
    ALU_SUB,
    ALU_SUBW,
    ALU_XOR,
    AMO_ADD,
    AMO_AND,
    AMO_LR,
    AMO_MAX,
    AMO_MAXU,
    AMO_MIN,
    AMO_MINU,
    AMO_OR,
    AMO_SC,
    AMO_SWAP,
    AMO_XOR,
    CAUSE_BREAKPOINT,
    CAUSE_ECALL_M,
    CAUSE_ECALL_S,
    CAUSE_ECALL_U,
    CAUSE_ILLEGAL_INST,
    CAUSE_INST_ACCESS_FAULT,
    CAUSE_INST_PAGE_FAULT,
    CAUSE_IRQ_MEI,
    CAUSE_IRQ_MSI,
    CAUSE_IRQ_MTI,
    CAUSE_IRQ_SEI,
    CAUSE_IRQ_SSI,
    CAUSE_IRQ_STI,
    CAUSE_LOAD_ACCESS_FAULT,
    CAUSE_LOAD_MISALIGNED,
    CAUSE_LOAD_PAGE_FAULT,
    CAUSE_STORE_ACCESS_FAULT,
    CAUSE_STORE_MISALIGNED,
    CAUSE_STORE_PAGE_FAULT,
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
    FPU_ADD,
    FPU_CVT_D_S,
    FPU_CVT_F_L,
    FPU_CVT_F_LU,
    FPU_CVT_F_W,
    FPU_CVT_F_WU,
    FPU_CVT_L_F,
    FPU_CVT_LU_F,
    FPU_CVT_S_D,
    FPU_CVT_W_F,
    FPU_CVT_WU_F,
    FPU_DIV,
    FPU_FCLASS,
    FPU_FEQ,
    FPU_FLE,
    FPU_FLT,
    FPU_FMADD,
    FPU_FMSUB,
    FPU_FNMADD,
    FPU_FNMSUB,
    FPU_MAX,
    FPU_MIN,
    FPU_MUL,
    FPU_MV_F_X,
    FPU_MV_X_F,
    FPU_SGNJ,
    FPU_SGNJN,
    FPU_SGNJX,
    FPU_SQRT,
    FPU_SUB,
    MEDELEG_WR_MASK,
    MIDELEG_WR_MASK,
    MIE_WR_MASK,
    MIP_SW_WR_MASK,
    MISA_RV64GC_SU,
    MMU_ACCESS_FETCH,
    MMU_ACCESS_LOAD,
    MMU_ACCESS_STORE,
    MSTATUS_FIXED_HI,
    MSTATUS_WR_MASK,
    NAN_BOX_PREFIX,
    OP_AMO,
    OP_AUIPC,
    OP_BRANCH,
    OP_FMADD,
    OP_FMSUB,
    OP_FNMADD,
    OP_FNMSUB,
    OP_JAL,
    OP_JALR,
    OP_LOAD,
    OP_LOAD_FP,
    OP_LUI,
    OP_MISC_MEM,
    OP_OP,
    OP_OP_32,
    OP_OP_FP,
    OP_OP_IMM,
    OP_OP_IMM_32,
    OP_STORE,
    OP_STORE_FP,
    OP_SYSTEM,
    PRIV_M,
    PRIV_S,
    PRIV_U,
    SATP_MODE_BARE,
    SATP_MODE_SV39,
    SSTATUS_RD_MASK,
    SSTATUS_WR_MASK,
)
from ...rtl.fpu import FpuRTL
from ...rtl.rvc_decompressor import RvcDecompressorRTL
from ...rtl.tlb import Sv39TlbRTL

# ------------------------------------------------------------------------
# Core FSM States (5-bit)
# ------------------------------------------------------------------------
ST_FETCH_CHECK    = 0
ST_FETCH_REQ      = 1
ST_FETCH_WAIT     = 2
ST_FETCH_HI_XLATE = 3
ST_FETCH_HI_REQ   = 4
ST_FETCH_HI_WAIT  = 5
ST_PTW_REQ        = 6
ST_PTW_WAIT       = 7
ST_EXEC           = 8
ST_LSU_XLATE      = 9
ST_MEM_REQ        = 10
ST_MEM_WAIT       = 11
ST_AMO_WR_REQ     = 12
ST_AMO_WR_WAIT    = 13
ST_FPU_WAIT       = 14
ST_WFI            = 15


class FsmRV64GCCoreRTL(Component):
  """Reference non-pipelined multi-cycle FSM RV64GC (M/S/U + Sv39) core."""

  def construct(s, default_reset_pc=0x00001000):
    s.default_reset_pc = default_reset_pc

    req_cls, resp_cls = mk_mem_msg(8, 64, 64)

    # ------------------------------------------------------------------
    # Top-level Ports (Standard RV64GC Core Interface Contract)
    # ------------------------------------------------------------------
    s.imem             = MasterIfcRTL(req_cls, resp_cls)
    s.dmem             = MasterIfcRTL(req_cls, resp_cls)
    s.mngr2proc        = RecvIfcRTL(Bits64)
    s.proc2mngr        = SendIfcRTL(Bits64)
    s.core_id          = InPort(Bits64)
    s.reset_pc         = InPort(Bits64)
    s.mtime            = InPort(Bits64)
    s.meip             = InPort(Bits1)
    s.seip             = InPort(Bits1)
    s.mtip             = InPort(Bits1)
    s.msip             = InPort(Bits1)

    s.commit_inst      = OutPort(Bits1)
    s.commit_pc        = OutPort(Bits64)
    s.commit_inst_bits = OutPort(Bits32)
    s.pc_out           = OutPort(Bits64)
    s.priv_out         = OutPort(Bits2)
    s.minstret_out     = OutPort(Bits64)
    s.mcycle_out       = OutPort(Bits64)
    s.stats_en         = OutPort(Bits1)
    s.halted           = OutPort(Bits1)

    # ------------------------------------------------------------------
    # Submodules: RVC Decompressor, RV64IM ALU, IEEE-754 FPU, Sv39 TLB
    # ------------------------------------------------------------------
    s.rvc = RvcDecompressorRTL()
    s.alu = AluMulDivRTL()
    s.fpu = FpuRTL()
    s.tlb = Sv39TlbRTL()

    # ------------------------------------------------------------------
    # Architectural Registers & Privilege State
    # ------------------------------------------------------------------
    s.state = Wire(Bits5)
    s.priv  = Wire(Bits2)
    s.pc    = Wire(Bits64)
    s.xreg  = [Wire(Bits64) for _ in range(32)]
    s.freg  = [Wire(Bits64) for _ in range(32)]

    # Floating-point CSR
    s.csr_fcsr = Wire(Bits32)

    # Machine CSRs
    s.csr_mstatus       = Wire(Bits64)
    s.csr_medeleg       = Wire(Bits64)
    s.csr_mideleg       = Wire(Bits64)
    s.csr_mie           = Wire(Bits64)
    s.csr_mtvec         = Wire(Bits64)
    s.csr_mcounteren    = Wire(Bits64)
    s.csr_mcountinhibit = Wire(Bits64)
    s.csr_mscratch      = Wire(Bits64)
    s.csr_mepc          = Wire(Bits64)
    s.csr_mcause        = Wire(Bits64)
    s.csr_mtval         = Wire(Bits64)
    s.csr_mip_sw        = Wire(Bits64)  # software-writable bits (SSIP, STIP, SEIP)
    s.csr_mcycle        = Wire(Bits64)
    s.csr_minstret      = Wire(Bits64)

    # Machine PMP CSRs (16 regions, stored WARL for OpenSBI compatibility)
    s.csr_pmpcfg0 = Wire(Bits64)
    s.csr_pmpcfg2 = Wire(Bits64)
    s.csr_pmpaddr = [Wire(Bits64) for _ in range(16)]

    # Supervisor CSRs
    s.csr_stvec      = Wire(Bits64)
    s.csr_scounteren = Wire(Bits64)
    s.csr_sscratch   = Wire(Bits64)
    s.csr_sepc       = Wire(Bits64)
    s.csr_scause     = Wire(Bits64)
    s.csr_stval      = Wire(Bits64)
    s.csr_satp       = Wire(Bits64)
    s.csr_stats_en   = Wire(Bits64)

    # LR/SC Reservation state (physical address)
    s.lr_valid = Wire(Bits1)
    s.lr_addr  = Wire(Bits64)

    # 1-entry 8-byte physical instruction fetch buffer
    s.ibuf_valid    = Wire(Bits1)
    s.ibuf_addr     = Wire(Bits64)
    s.ibuf_data     = Wire(Bits64)
    s.fetch_paddr_r = Wire(Bits64)
    s.fetch_lo16    = Wire(Bits16)
    s.raw_inst_r    = Wire(Bits32)

    # Hardware Sv39 Page Table Walker (PTW) state
    s.ptw_vaddr     = Wire(Bits64)
    s.ptw_base      = Wire(Bits64)
    s.ptw_level     = Wire(Bits2)
    s.ptw_kind      = Wire(Bits2)   # 0=fetch, 1=load, 2=store
    s.ptw_eff_priv  = Wire(Bits2)
    s.ptw_ret_state = Wire(Bits5)

    # Load / Store / AMO unit state
    s.lsu_vaddr_r    = Wire(Bits64)
    s.lsu_wdata_r    = Wire(Bits64)
    s.lsu_rdata_acc  = Wire(Bits64)
    s.lsu_size_r     = Wire(Bits4)   # 1, 2, 4, or 8 bytes
    s.lsu_byte_idx   = Wire(Bits4)
    s.lsu_split_r    = Wire(Bits1)   # 1 => misaligned byte-by-byte decomposition
    s.lsu_rd_r       = Wire(Bits5)
    s.lsu_is_store_r = Wire(Bits1)
    s.lsu_is_fp_r    = Wire(Bits1)
    s.lsu_is_uns_r   = Wire(Bits1)
    s.lsu_is_lr_r    = Wire(Bits1)
    s.lsu_is_sc_r    = Wire(Bits1)
    s.lsu_is_amo_r   = Wire(Bits1)
    s.lsu_amo_op_r   = Wire(Bits5)
    s.lsu_is_w32_r   = Wire(Bits1)
    s.lsu_nextpc_r   = Wire(Bits64)

    s.mem_paddr_r    = Wire(Bits64)
    s.mem_len_r      = Wire(Bits3)
    s.mem_is_wr_r    = Wire(Bits1)
    s.mem_wdata_r    = Wire(Bits64)
    s.amo_old_r      = Wire(Bits64)

    # Multi-cycle FPU tracking
    s.fpu_rd_r     = Wire(Bits5)
    s.fpu_to_int_r = Wire(Bits1)
    s.fpu_nextpc_r = Wire(Bits64)

    # Commit / trace registers
    s.commit_r      = Wire(Bits1)
    s.commit_pc_r   = Wire(Bits64)
    s.commit_inst_r = Wire(Bits32)

    # TLB control wires (driven combinationally from FSM)
    s.tlb_refill_en    = Wire(Bits1)
    s.tlb_refill_vpn   = Wire(Bits27)
    s.tlb_refill_asid  = Wire(Bits16)
    s.tlb_refill_ppn   = Wire(Bits44)
    s.tlb_refill_flags = Wire(Bits8)
    s.tlb_refill_level = Wire(Bits2)
    s.tlb_flush_all    = Wire(Bits1)

    s.tlb.refill_en    //= s.tlb_refill_en
    s.tlb.refill_vpn   //= s.tlb_refill_vpn
    s.tlb.refill_asid  //= s.tlb_refill_asid
    s.tlb.refill_ppn   //= s.tlb_refill_ppn
    s.tlb.refill_flags //= s.tlb_refill_flags
    s.tlb.refill_level //= s.tlb_refill_level
    s.tlb.flush_all    //= s.tlb_flush_all

    # Connect RVC decompressor input
    s.rvc.inst_in //= s.raw_inst_r

    # ------------------------------------------------------------------
    # Combinational Internal Wires
    # ------------------------------------------------------------------
    s.eff_mip       = Wire(Bits64)
    s.eff_mstatus   = Wire(Bits64)
    s.irq_pending   = Wire(Bits1)
    s.irq_cause     = Wire(Bits6)

    s.mmu_vaddr     = Wire(Bits64)
    s.mmu_kind      = Wire(Bits2)
    s.mmu_eff_priv  = Wire(Bits2)
    s.mmu_en        = Wire(Bits1)
    s.mmu_canon_ok  = Wire(Bits1)
    s.mmu_paddr     = Wire(Bits64)
    s.mmu_tlb_ok    = Wire(Bits1)
    s.mmu_perm_ok   = Wire(Bits1)
    s.mmu_need_walk = Wire(Bits1)
    s.mmu_fault     = Wire(Bits1)

    s.dec_inst      = Wire(Bits32)
    s.dec_inst_len  = Wire(Bits64)
    s.dec_rs1_val   = Wire(Bits64)
    s.dec_rs2_val   = Wire(Bits64)
    s.dec_frs1_val  = Wire(Bits64)
    s.dec_frs2_val  = Wire(Bits64)
    s.dec_frs3_val  = Wire(Bits64)
    s.dec_br_taken  = Wire(Bits1)
    s.dec_csr_rval  = Wire(Bits64)
    s.dec_csr_valid = Wire(Bits1)
    s.dec_fpu_to_x  = Wire(Bits1)
    s.dec_is_fp_op  = Wire(Bits1)
    s.dec_fp_ok     = Wire(Bits1)

    s.ptw_pte_addr  = Wire(Bits64)
    s.lsu_cur_vaddr = Wire(Bits64)
    s.lsu_cur_len   = Wire(Bits3)
    s.lsu_cur_wdata = Wire(Bits64)
    s.amo_calc_val  = Wire(Bits64)

    # ------------------------------------------------------------------
    # 1a. Combinational Interrupts, Effective mstatus, and MMU/TLB Drive
    #     (Split into up_mmu_req -> tlb.up_lookup -> up_mmu_resp for a
    #      purely acyclic combinational DAG with zero SCC overhead.)
    # ------------------------------------------------------------------
    @update
    def up_mmu_req():
      # Effective mstatus with live SD bit (bit 63 = (FS == 3))
      sd = b64(1) if s.csr_mstatus[13:15] == b2(3) else b64(0)
      eff_ms = (s.csr_mstatus & b64(0x7FFFFFFFFFFFFFFF)) | (sd << b64(63)) | b64(MSTATUS_FIXED_HI)
      s.eff_mstatus @= eff_ms

      # Effective mip = software bits OR live external/timer/software lines
      hw_mip = (
          (zext(s.meip, 64) << b64(11))
          | (zext(s.seip, 64) << b64(9))
          | (zext(s.mtip, 64) << b64(7))
          | (zext(s.msip, 64) << b64(3))
      )
      mip = s.csr_mip_sw | hw_mip
      s.eff_mip @= mip

      # Pending enabled interrupts (priority: MEI > MSI > MTI > SEI > SSI > STI)
      pend = mip & s.csr_mie
      m_pend = pend & (~s.csr_mideleg)
      s_pend = pend & s.csr_mideleg

      m_en = (s.priv != b2(PRIV_M)) | (eff_ms[3:4] == b1(1))
      s_en = (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (eff_ms[1:2] == b1(1)))

      take_m = m_pend if m_en else b64(0)
      take_s = s_pend if s_en else b64(0)

      # RISC-V Priv Spec §3.1.9: interrupts targeting M-mode take strict
      # precedence over interrupts delegated to S-mode; within each mode,
      # priority order is External > Software > Timer.
      irq_p = b1(0)
      irq_c = b6(0)
      if   take_m[11:12] == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_MEI)
      elif take_m[3:4]   == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_MSI)
      elif take_m[7:8]   == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_MTI)
      elif take_m[9:10]  == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_SEI)
      elif take_m[1:2]   == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_SSI)
      elif take_m[5:6]   == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_STI)
      elif take_s[9:10]  == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_SEI)
      elif take_s[1:2]   == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_SSI)
      elif take_s[5:6]   == b1(1): irq_p = b1(1); irq_c = b6(CAUSE_IRQ_STI)
      s.irq_pending @= irq_p
      s.irq_cause   @= irq_c

      # Current LSU virtual address & beat length/data (handles misaligned split)
      if s.lsu_split_r == b1(1):
        cur_va = s.lsu_vaddr_r + zext(s.lsu_byte_idx, 64)
        cur_len = b3(1)
        sh_w = zext(s.lsu_byte_idx, 64) << b64(3)
        cur_wd = (s.lsu_wdata_r >> sh_w) & b64(0xFF)
      else:
        cur_va = s.lsu_vaddr_r
        cur_len = b3(0) if s.lsu_size_r == b4(8) else trunc(s.lsu_size_r, 3)
        cur_wd = s.lsu_wdata_r
      s.lsu_cur_vaddr @= cur_va
      s.lsu_cur_len   @= cur_len
      s.lsu_cur_wdata @= cur_wd

      # Select MMU lookup target depending on FSM state
      vaddr = s.pc
      mkind = b2(MMU_ACCESS_FETCH)
      epriv = s.priv
      if s.state == b5(ST_FETCH_HI_XLATE):
        vaddr = s.pc + b64(2)
        mkind = b2(MMU_ACCESS_FETCH)
        epriv = s.priv
      elif s.state == b5(ST_LSU_XLATE):
        vaddr = cur_va
        mkind = b2(MMU_ACCESS_STORE) if (s.lsu_is_store_r | s.lsu_is_sc_r | s.lsu_is_amo_r) else b2(MMU_ACCESS_LOAD)
        if (s.priv == b2(PRIV_M)) & (eff_ms[17:18] == b1(1)):
          epriv = eff_ms[11:13]  # MPRV uses MPP for data accesses
        else:
          epriv = s.priv

      s.mmu_vaddr    @= vaddr
      s.mmu_kind     @= mkind
      s.mmu_eff_priv @= epriv

      # Drive Sv39 TLB lookup ports
      s.tlb.lookup_vpn  @= vaddr[12:39]
      s.tlb.lookup_asid @= s.csr_satp[44:60]

      satp_mode = s.csr_satp[60:64]
      s.mmu_en @= (satp_mode == b4(SATP_MODE_SV39)) & (epriv != b2(PRIV_M))

      # Canonical Sv39 address check: bits[63:39] must all equal bit[38]
      sign_ext_hi = vaddr[38:64]
      s.mmu_canon_ok @= (sign_ext_hi == b26(0)) | (sign_ext_hi == b26(0x3FFFFFF))

      # PTW PTE physical address for current level
      if s.ptw_level == b2(2):
        vpn_sel = s.ptw_vaddr[30:39]
      elif s.ptw_level == b2(1):
        vpn_sel = s.ptw_vaddr[21:30]
      else:
        vpn_sel = s.ptw_vaddr[12:21]
      s.ptw_pte_addr @= s.ptw_base + (zext(vpn_sel, 64) << b64(3))

    # ------------------------------------------------------------------
    # 1b. Combinational MMU / TLB Response & Permission Check
    # ------------------------------------------------------------------
    @update
    def up_mmu_resp():
      vaddr    = s.mmu_vaddr
      mkind    = s.mmu_kind
      epriv    = s.mmu_eff_priv
      mmu_en   = s.mmu_en
      canon_ok = s.mmu_canon_ok
      eff_ms   = s.eff_mstatus

      fl   = s.tlb.hit_flags
      f_r  = fl[1:2]
      f_w  = fl[2:3]
      f_x  = fl[3:4]
      f_u  = fl[4:5]
      f_a  = fl[6:7]
      f_d  = fl[7:8]
      sum_bit = eff_ms[18:19]
      mxr_bit = eff_ms[19:20]

      if epriv == b2(PRIV_U):
        priv_ok = f_u == b1(1)
      else:
        if mkind == b2(MMU_ACCESS_FETCH):
          priv_ok = f_u == b1(0)
        else:
          priv_ok = (f_u == b1(0)) | (sum_bit == b1(1))

      if mkind == b2(MMU_ACCESS_FETCH):
        rwx_ok = f_x == b1(1)
        ad_ok  = f_a == b1(1)
      elif mkind == b2(MMU_ACCESS_LOAD):
        rwx_ok = (f_r == b1(1)) | ((mxr_bit == b1(1)) & (f_x == b1(1)))
        ad_ok  = f_a == b1(1)
      else:
        rwx_ok = f_w == b1(1)
        ad_ok  = (f_a == b1(1)) & (f_d == b1(1))

      perm_ok = priv_ok & rwx_ok & ad_ok
      s.mmu_perm_ok @= perm_ok

      if mmu_en == b1(0):
        s.mmu_paddr     @= vaddr
        s.mmu_tlb_ok    @= b1(1)
        s.mmu_need_walk @= b1(0)
        s.mmu_fault     @= b1(0)
      elif canon_ok == b1(0):
        s.mmu_paddr     @= b64(0)
        s.mmu_tlb_ok    @= b1(0)
        s.mmu_need_walk @= b1(0)
        s.mmu_fault     @= b1(1)
      elif s.tlb.hit == b1(1):
        if s.tlb.hit_level == b2(0):
          pa = concat(b8(0), s.tlb.hit_ppn, vaddr[0:12])
        elif s.tlb.hit_level == b2(1):
          pa = concat(b8(0), s.tlb.hit_ppn[9:44], vaddr[0:21])
        else:
          pa = concat(b8(0), s.tlb.hit_ppn[18:44], vaddr[0:30])
        s.mmu_paddr @= pa
        if perm_ok == b1(1):
          s.mmu_tlb_ok    @= b1(1)
          s.mmu_need_walk @= b1(0)
          s.mmu_fault     @= b1(0)
        else:
          # Re-walk live page tables on any TLB permission mismatch so OS
          # PTE upgrades (e.g. R->RW, A/D bit updates) without sfence.vma
          # always observe live memory PTEs before faulting.
          s.mmu_tlb_ok    @= b1(0)
          s.mmu_need_walk @= b1(1)
          s.mmu_fault     @= b1(0)
      else:
        s.mmu_paddr     @= b64(0)
        s.mmu_tlb_ok    @= b1(0)
        s.mmu_need_walk @= b1(1)
        s.mmu_fault     @= b1(0)

    # ------------------------------------------------------------------
    # 2. Combinational AMO ALU (32-bit .W and 64-bit .D)
    # ------------------------------------------------------------------
    @update
    def up_amo_alu():
      old_v = s.amo_old_r
      src_v = s.lsu_wdata_r
      op    = s.lsu_amo_op_r
      is_w  = s.lsu_is_w32_r
      res   = b64(0)

      if is_w == b1(1):
        a32 = trunc(old_v, 32)
        b32_v = trunc(src_v, 32)
        a_neg = a32[31:32]
        b_neg = b32_v[31:32]
        if a_neg != b_neg:
          slt_w = b1(1) if a_neg == b1(1) else b1(0)
        else:
          slt_w = b1(1) if a32 < b32_v else b1(0)
        ult_w = b1(1) if a32 < b32_v else b1(0)

        wres = b32(0)
        if   op == b5(AMO_SWAP): wres = b32_v
        elif op == b5(AMO_ADD):  wres = a32 + b32_v
        elif op == b5(AMO_XOR):  wres = a32 ^ b32_v
        elif op == b5(AMO_AND):  wres = a32 & b32_v
        elif op == b5(AMO_OR):   wres = a32 | b32_v
        elif op == b5(AMO_MIN):  wres = a32 if slt_w == b1(1) else b32_v
        elif op == b5(AMO_MAX):  wres = b32_v if slt_w == b1(1) else a32
        elif op == b5(AMO_MINU): wres = a32 if ult_w == b1(1) else b32_v
        else:                    wres = b32_v if ult_w == b1(1) else a32
        res = zext(wres, 64)
      else:
        a_neg = old_v[63:64]
        b_neg = src_v[63:64]
        if a_neg != b_neg:
          slt_d = b1(1) if a_neg == b1(1) else b1(0)
        else:
          slt_d = b1(1) if old_v < src_v else b1(0)
        ult_d = b1(1) if old_v < src_v else b1(0)

        if   op == b5(AMO_SWAP): res = src_v
        elif op == b5(AMO_ADD):  res = old_v + src_v
        elif op == b5(AMO_XOR):  res = old_v ^ src_v
        elif op == b5(AMO_AND):  res = old_v & src_v
        elif op == b5(AMO_OR):   res = old_v | src_v
        elif op == b5(AMO_MIN):  res = old_v if slt_d == b1(1) else src_v
        elif op == b5(AMO_MAX):  res = src_v if slt_d == b1(1) else old_v
        elif op == b5(AMO_MINU): res = old_v if ult_d == b1(1) else src_v
        else:                    res = src_v if ult_d == b1(1) else old_v

      s.amo_calc_val @= res

    # ------------------------------------------------------------------
    # 3. Combinational Decode, CSR Read, ALU & FPU Drive
    # ------------------------------------------------------------------
    @update
    def up_decode_and_drive():
      inst = s.rvc.inst_out
      s.dec_inst     @= inst
      s.dec_inst_len @= b64(2) if s.rvc.is_compressed else b64(4)

      opcode = inst[0:7]
      funct3 = inst[12:15]
      rs1    = inst[15:20]
      rs2    = inst[20:25]
      funct7 = inst[25:32]
      rs3    = inst[27:32]
      csr_ad = inst[20:32]

      # Register file reads (x0 hardwired to 0)
      v_rs1 = b64(0) if rs1 == b5(0) else s.xreg[rs1]
      v_rs2 = b64(0) if rs2 == b5(0) else s.xreg[rs2]
      v_f1  = s.freg[rs1]
      v_f2  = s.freg[rs2]
      v_f3  = s.freg[rs3]
      s.dec_rs1_val  @= v_rs1
      s.dec_rs2_val  @= v_rs2
      s.dec_frs1_val @= v_f1
      s.dec_frs2_val @= v_f2
      s.dec_frs3_val @= v_f3

      # Immediate generation
      imm_i = sext(inst[20:32], 64)
      imm_s = sext(concat(inst[25:32], inst[7:12]), 64)
      imm_u = sext(concat(inst[12:32], b12(0)), 64)

      # Branch comparator
      a_neg = v_rs1[63:64]
      b_neg = v_rs2[63:64]
      if a_neg != b_neg:
        s_lt = b1(1) if a_neg == b1(1) else b1(0)
      else:
        s_lt = b1(1) if v_rs1 < v_rs2 else b1(0)
      u_lt = b1(1) if v_rs1 < v_rs2 else b1(0)

      br = b1(0)
      if   funct3 == b3(0): br = b1(1) if v_rs1 == v_rs2 else b1(0)
      elif funct3 == b3(1): br = b1(1) if v_rs1 != v_rs2 else b1(0)
      elif funct3 == b3(4): br = s_lt
      elif funct3 == b3(5): br = ~s_lt
      elif funct3 == b3(6): br = u_lt
      elif funct3 == b3(7): br = ~u_lt
      s.dec_br_taken @= br

      # CSR read value + existence / privilege / counteren check
      csr_val = b64(0)
      csr_ok  = b1(1)
      fs_on   = s.csr_mstatus[13:15] != b2(0)

      if   csr_ad == b12(CSR_FFLAGS):
        csr_val = concat(b59(0), s.csr_fcsr[0:5])
        csr_ok  = fs_on
      elif csr_ad == b12(CSR_FRM):
        csr_val = concat(b61(0), s.csr_fcsr[5:8])
        csr_ok  = fs_on
      elif csr_ad == b12(CSR_FCSR):
        csr_val = concat(b56(0), s.csr_fcsr[0:8])
        csr_ok  = fs_on
      # Supervisor CSRs
      elif csr_ad == b12(CSR_SSTATUS):
        csr_val = s.eff_mstatus & b64(SSTATUS_RD_MASK)
      elif csr_ad == b12(CSR_SIE):
        csr_val = s.csr_mie & s.csr_mideleg
      elif csr_ad == b12(CSR_STVEC):
        csr_val = s.csr_stvec
      elif csr_ad == b12(CSR_SCOUNTEREN):
        csr_val = s.csr_scounteren
      elif csr_ad == b12(CSR_SENVCFG):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_SSCRATCH):
        csr_val = s.csr_sscratch
      elif csr_ad == b12(CSR_SEPC):
        csr_val = s.csr_sepc
      elif csr_ad == b12(CSR_SCAUSE):
        csr_val = s.csr_scause
      elif csr_ad == b12(CSR_STVAL):
        csr_val = s.csr_stval
      elif csr_ad == b12(CSR_SIP):
        csr_val = s.eff_mip & s.csr_mideleg
      elif csr_ad == b12(CSR_SATP):
        csr_val = s.csr_satp
        if (s.priv == b2(PRIV_S)) & (s.csr_mstatus[20:21] == b1(1)):
          csr_ok = b1(0)  # TVM traps S-mode satp access
      # Machine CSRs
      elif csr_ad == b12(CSR_MVENDORID):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_MARCHID):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_MIMPID):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_MHARTID):
        csr_val = s.core_id
      elif csr_ad == b12(CSR_MCONFIGPTR):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_MSTATUS):
        csr_val = s.eff_mstatus
      elif csr_ad == b12(CSR_MISA):
        csr_val = b64(MISA_RV64GC_SU)
      elif csr_ad == b12(CSR_MEDELEG):
        csr_val = s.csr_medeleg
      elif csr_ad == b12(CSR_MIDELEG):
        csr_val = s.csr_mideleg
      elif csr_ad == b12(CSR_MIE):
        csr_val = s.csr_mie
      elif csr_ad == b12(CSR_MTVEC):
        csr_val = s.csr_mtvec
      elif csr_ad == b12(CSR_MCOUNTEREN):
        csr_val = s.csr_mcounteren
      elif csr_ad == b12(CSR_MENVCFG):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_MCOUNTINHIBIT):
        csr_val = s.csr_mcountinhibit
      elif csr_ad == b12(CSR_MSCRATCH):
        csr_val = s.csr_mscratch
      elif csr_ad == b12(CSR_MEPC):
        csr_val = s.csr_mepc
      elif csr_ad == b12(CSR_MCAUSE):
        csr_val = s.csr_mcause
      elif csr_ad == b12(CSR_MTVAL):
        csr_val = s.csr_mtval
      elif csr_ad == b12(CSR_MIP):
        csr_val = s.eff_mip
      elif csr_ad == b12(CSR_PMPCFG0):
        csr_val = s.csr_pmpcfg0
      elif csr_ad == b12(CSR_PMPCFG2):
        csr_val = s.csr_pmpcfg2
      elif (csr_ad >= b12(CSR_PMPADDR0)) & (csr_ad <= b12(CSR_PMPADDR15)):
        pidx = csr_ad[0:4]
        csr_val = s.csr_pmpaddr[pidx]
      elif csr_ad == b12(CSR_MCYCLE):
        csr_val = s.csr_mcycle
      elif csr_ad == b12(CSR_MINSTRET):
        csr_val = s.csr_minstret
      elif ((csr_ad >= b12(CSR_MHPMCOUNTER3)) & (csr_ad <= b12(CSR_MHPMCOUNTER31))) | \
           ((csr_ad >= b12(CSR_MHPMEVENT3))   & (csr_ad <= b12(CSR_MHPMEVENT31))):
        csr_val = b64(0)
      # User read-only counters gated by mcounteren & scounteren
      elif csr_ad == b12(CSR_CYCLE):
        csr_val = s.csr_mcycle
        if (s.priv != b2(PRIV_M)) & (s.csr_mcounteren[0:1] == b1(0)):
          csr_ok = b1(0)
        if (s.priv == b2(PRIV_U)) & (s.csr_scounteren[0:1] == b1(0)):
          csr_ok = b1(0)
      elif csr_ad == b12(CSR_TIME):
        csr_val = s.mtime
        if (s.priv != b2(PRIV_M)) & (s.csr_mcounteren[1:2] == b1(0)):
          csr_ok = b1(0)
        if (s.priv == b2(PRIV_U)) & (s.csr_scounteren[1:2] == b1(0)):
          csr_ok = b1(0)
      elif csr_ad == b12(CSR_INSTRET):
        csr_val = s.csr_minstret
        if (s.priv != b2(PRIV_M)) & (s.csr_mcounteren[2:3] == b1(0)):
          csr_ok = b1(0)
        if (s.priv == b2(PRIV_U)) & (s.csr_scounteren[2:3] == b1(0)):
          csr_ok = b1(0)
      # Batten / ECE 4750 custom M-mode CSRs
      elif csr_ad == b12(CSR_PROC2MNGR):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_STATS_EN):
        csr_val = s.csr_stats_en
      elif csr_ad == b12(CSR_MNGR2PROC):
        csr_val = s.mngr2proc.msg
      elif csr_ad == b12(CSR_NUMCORES):
        csr_val = b64(1)
      else:
        csr_ok = b1(0)

      # Privilege level check: priv >= csr_ad[9:8]
      if s.priv < csr_ad[8:10]:
        csr_ok = b1(0)

      s.dec_csr_rval  @= csr_val
      s.dec_csr_valid @= csr_ok

      # ALU operation and operand mux
      alu_op = b5(ALU_ADD)
      alu_a  = v_rs1
      alu_b  = v_rs2

      if opcode == b7(OP_LUI):
        alu_op = b5(ALU_PASS_B)
        alu_b  = imm_u
      elif opcode == b7(OP_AUIPC):
        alu_op = b5(ALU_ADD)
        alu_a  = s.pc
        alu_b  = imm_u
      elif opcode == b7(OP_OP_IMM):
        alu_b = imm_i
        if   funct3 == b3(0): alu_op = b5(ALU_ADD)
        elif funct3 == b3(1): alu_op = b5(ALU_SLL)
        elif funct3 == b3(2): alu_op = b5(ALU_SLT)
        elif funct3 == b3(3): alu_op = b5(ALU_SLTU)
        elif funct3 == b3(4): alu_op = b5(ALU_XOR)
        elif funct3 == b3(5): alu_op = b5(ALU_SRA) if inst[30:31] == b1(1) else b5(ALU_SRL)
        elif funct3 == b3(6): alu_op = b5(ALU_OR)
        else:                 alu_op = b5(ALU_AND)
      elif opcode == b7(OP_OP_IMM_32):
        alu_b = imm_i
        if   funct3 == b3(0): alu_op = b5(ALU_ADDW)
        elif funct3 == b3(1): alu_op = b5(ALU_SLLW)
        else:                 alu_op = b5(ALU_SRAW) if inst[30:31] == b1(1) else b5(ALU_SRLW)
      elif opcode == b7(OP_OP):
        if funct7 == b7(0x01):
          if   funct3 == b3(0): alu_op = b5(ALU_MUL)
          elif funct3 == b3(1): alu_op = b5(ALU_MULH)
          elif funct3 == b3(2): alu_op = b5(ALU_MULHSU)
          elif funct3 == b3(3): alu_op = b5(ALU_MULHU)
          elif funct3 == b3(4): alu_op = b5(ALU_DIV)
          elif funct3 == b3(5): alu_op = b5(ALU_DIVU)
          elif funct3 == b3(6): alu_op = b5(ALU_REM)
          else:                 alu_op = b5(ALU_REMU)
        else:
          if   funct3 == b3(0): alu_op = b5(ALU_SUB) if inst[30:31] == b1(1) else b5(ALU_ADD)
          elif funct3 == b3(1): alu_op = b5(ALU_SLL)
          elif funct3 == b3(2): alu_op = b5(ALU_SLT)
          elif funct3 == b3(3): alu_op = b5(ALU_SLTU)
          elif funct3 == b3(4): alu_op = b5(ALU_XOR)
          elif funct3 == b3(5): alu_op = b5(ALU_SRA) if inst[30:31] == b1(1) else b5(ALU_SRL)
          elif funct3 == b3(6): alu_op = b5(ALU_OR)
          else:                 alu_op = b5(ALU_AND)
      elif opcode == b7(OP_OP_32):
        if funct7 == b7(0x01):
          if   funct3 == b3(0): alu_op = b5(ALU_MULW)
          elif funct3 == b3(4): alu_op = b5(ALU_DIVW)
          elif funct3 == b3(5): alu_op = b5(ALU_DIVUW)
          elif funct3 == b3(6): alu_op = b5(ALU_REMW)
          else:                 alu_op = b5(ALU_REMUW)
        else:
          if   funct3 == b3(0): alu_op = b5(ALU_SUBW) if inst[30:31] == b1(1) else b5(ALU_ADDW)
          elif funct3 == b3(1): alu_op = b5(ALU_SLLW)
          else:                 alu_op = b5(ALU_SRAW) if inst[30:31] == b1(1) else b5(ALU_SRLW)
      elif (opcode == b7(OP_LOAD)) | (opcode == b7(OP_LOAD_FP)):
        alu_op = b5(ALU_ADD)
        alu_b  = imm_i
      elif (opcode == b7(OP_STORE)) | (opcode == b7(OP_STORE_FP)):
        alu_op = b5(ALU_ADD)
        alu_b  = imm_s

      s.alu.op @= alu_op
      s.alu.a  @= alu_a
      s.alu.b  @= alu_b

      # FPU decode and drive (respects mstatus.FS != 0 and valid fmt/rm)
      fpu_op    = b5(FPU_ADD)
      fmt2      = inst[25:27]
      fpu_dbl   = b1(1) if fmt2 == b2(1) else b1(0)
      fpu_a     = v_f1
      fpu_b     = v_f2
      fpu_c     = v_f3
      fpu_to_x  = b1(0)
      is_fp_op  = b1(0)
      fp_ok     = fs_on & ((fmt2 == b2(0)) | (fmt2 == b2(1)))
      eff_rm    = s.csr_fcsr[5:8] if funct3 == b3(7) else funct3

      if opcode == b7(OP_FMADD):
        is_fp_op = b1(1); fpu_op = b5(FPU_FMADD)
        if eff_rm > b3(4): fp_ok = b1(0)
      elif opcode == b7(OP_FMSUB):
        is_fp_op = b1(1); fpu_op = b5(FPU_FMSUB)
        if eff_rm > b3(4): fp_ok = b1(0)
      elif opcode == b7(OP_FNMSUB):
        is_fp_op = b1(1); fpu_op = b5(FPU_FNMSUB)
        if eff_rm > b3(4): fp_ok = b1(0)
      elif opcode == b7(OP_FNMADD):
        is_fp_op = b1(1); fpu_op = b5(FPU_FNMADD)
        if eff_rm > b3(4): fp_ok = b1(0)
      elif opcode == b7(OP_OP_FP):
        is_fp_op = b1(1)
        f5 = inst[27:32]
        if   f5 == b5(0x00):
          fpu_op = b5(FPU_ADD)
          if eff_rm > b3(4): fp_ok = b1(0)
        elif f5 == b5(0x01):
          fpu_op = b5(FPU_SUB)
          if eff_rm > b3(4): fp_ok = b1(0)
        elif f5 == b5(0x02):
          fpu_op = b5(FPU_MUL)
          if eff_rm > b3(4): fp_ok = b1(0)
        elif f5 == b5(0x03):
          fpu_op = b5(FPU_DIV)
          if eff_rm > b3(4): fp_ok = b1(0)
        elif f5 == b5(0x0B):
          fpu_op = b5(FPU_SQRT)
          if (rs2 != b5(0)) | (eff_rm > b3(4)): fp_ok = b1(0)
        elif f5 == b5(0x04):
          if   funct3 == b3(0): fpu_op = b5(FPU_SGNJ)
          elif funct3 == b3(1): fpu_op = b5(FPU_SGNJN)
          elif funct3 == b3(2): fpu_op = b5(FPU_SGNJX)
          else:                 fp_ok  = b1(0)
        elif f5 == b5(0x05):
          if   funct3 == b3(0): fpu_op = b5(FPU_MIN)
          elif funct3 == b3(1): fpu_op = b5(FPU_MAX)
          else:                 fp_ok  = b1(0)
        elif f5 == b5(0x08):
          # FCVT.D.S requires fmt=01, rs2=0; FCVT.S.D requires fmt=00, rs2=1
          if (fpu_dbl == b1(1)) & (rs2 == b5(0)):
            fpu_op = b5(FPU_CVT_D_S)
          elif (fpu_dbl == b1(0)) & (rs2 == b5(1)):
            fpu_op = b5(FPU_CVT_S_D)
          else:
            fp_ok = b1(0)
          if eff_rm > b3(4): fp_ok = b1(0)
        elif f5 == b5(0x14):
          fpu_to_x = b1(1)
          if   funct3 == b3(2): fpu_op = b5(FPU_FEQ)
          elif funct3 == b3(1): fpu_op = b5(FPU_FLT)
          elif funct3 == b3(0): fpu_op = b5(FPU_FLE)
          else:                 fp_ok  = b1(0)
        elif f5 == b5(0x18):
          fpu_to_x = b1(1)
          if eff_rm > b3(4): fp_ok = b1(0)
          if   rs2 == b5(0): fpu_op = b5(FPU_CVT_W_F)
          elif rs2 == b5(1): fpu_op = b5(FPU_CVT_WU_F)
          elif rs2 == b5(2): fpu_op = b5(FPU_CVT_L_F)
          elif rs2 == b5(3): fpu_op = b5(FPU_CVT_LU_F)
          else:              fp_ok  = b1(0)
        elif f5 == b5(0x1A):
          fpu_a = v_rs1
          if eff_rm > b3(4): fp_ok = b1(0)
          if   rs2 == b5(0): fpu_op = b5(FPU_CVT_F_W)
          elif rs2 == b5(1): fpu_op = b5(FPU_CVT_F_WU)
          elif rs2 == b5(2): fpu_op = b5(FPU_CVT_F_L)
          elif rs2 == b5(3): fpu_op = b5(FPU_CVT_F_LU)
          else:              fp_ok  = b1(0)
        elif f5 == b5(0x1C):
          fpu_to_x = b1(1)
          if   (rs2 == b5(0)) & (funct3 == b3(0)): fpu_op = b5(FPU_MV_X_F)
          elif (rs2 == b5(0)) & (funct3 == b3(1)): fpu_op = b5(FPU_FCLASS)
          else:                                    fp_ok  = b1(0)
        elif f5 == b5(0x1E):
          fpu_a = v_rs1
          if (rs2 == b5(0)) & (funct3 == b3(0)): fpu_op = b5(FPU_MV_F_X)
          else:                                  fp_ok  = b1(0)
        else:
          fp_ok = b1(0)

      s.dec_fpu_to_x @= fpu_to_x
      s.dec_is_fp_op @= is_fp_op
      s.dec_fp_ok    @= fp_ok

      s.fpu.req_val   @= b1(1) if (s.state == b5(ST_EXEC)) & (~s.rvc.illegal) & (is_fp_op == b1(1)) & (fp_ok == b1(1)) else b1(0)
      s.fpu.op        @= fpu_op
      s.fpu.is_double @= fpu_dbl
      s.fpu.rm        @= eff_rm
      s.fpu.a         @= fpu_a
      s.fpu.b         @= fpu_b
      s.fpu.c         @= fpu_c

    # ------------------------------------------------------------------
    # 4. Combinational Memory Interfaces & TLB Refill/Flush Drive
    # ------------------------------------------------------------------
    @update
    def up_ifcs():
      # Instruction memory interface (val/rdy)
      s.imem.req.val        @= b1(0)
      s.imem.req.msg.type_  @= b4(MemMsgType.READ)
      s.imem.req.msg.opaque @= b8(0)
      s.imem.req.msg.addr   @= s.fetch_paddr_r & b64(0xFFFFFFFFFFFFFFF8)
      s.imem.req.msg.len    @= b3(0)  # 0 => 8-byte aligned fetch
      s.imem.req.msg.data   @= b64(0)
      s.imem.resp.rdy       @= b1(1) if (s.state == b5(ST_FETCH_WAIT)) | (s.state == b5(ST_FETCH_HI_WAIT)) else b1(0)

      # Zero-bubble combinational imem issue on ibuf miss in ST_FETCH_CHECK / ST_FETCH_HI_XLATE
      fetch_paddr_al = s.mmu_paddr & b64(0xFFFFFFFFFFFFFFF8)
      ibuf_hit = s.ibuf_valid & (s.ibuf_addr == fetch_paddr_al)

      if (~s.reset) & (s.state == b5(ST_FETCH_CHECK)) & (~s.irq_pending) & s.mmu_tlb_ok & (~ibuf_hit):
        s.imem.req.val      @= b1(1)
        s.imem.req.msg.addr @= fetch_paddr_al
      elif (~s.reset) & (s.state == b5(ST_FETCH_REQ)):
        s.imem.req.val      @= b1(1)
        s.imem.req.msg.addr @= s.fetch_paddr_r & b64(0xFFFFFFFFFFFFFFF8)
      elif (~s.reset) & (s.state == b5(ST_FETCH_HI_XLATE)) & s.mmu_tlb_ok & (~ibuf_hit):
        s.imem.req.val      @= b1(1)
        s.imem.req.msg.addr @= fetch_paddr_al
      elif (~s.reset) & (s.state == b5(ST_FETCH_HI_REQ)):
        s.imem.req.val      @= b1(1)
        s.imem.req.msg.addr @= s.fetch_paddr_r & b64(0xFFFFFFFFFFFFFFF8)

      # Data memory interface (shared by LSU, AMO RMW, and Sv39 PTW; val/rdy)
      s.dmem.req.val        @= b1(0)
      s.dmem.req.msg.type_  @= b4(MemMsgType.READ)
      s.dmem.req.msg.opaque @= b8(1)
      s.dmem.req.msg.addr   @= s.mem_paddr_r
      s.dmem.req.msg.len    @= s.mem_len_r
      s.dmem.req.msg.data   @= s.mem_wdata_r
      s.dmem.resp.rdy       @= b1(1) if (s.state == b5(ST_PTW_WAIT)) | (s.state == b5(ST_MEM_WAIT)) | (s.state == b5(ST_AMO_WR_WAIT)) else b1(0)

      sc_will_fail = s.lsu_is_sc_r & (~(s.lr_valid & (s.lr_addr == s.mmu_paddr)))

      if (~s.reset) & (s.state == b5(ST_PTW_REQ)):
        s.dmem.req.val        @= b1(1)
        s.dmem.req.msg.type_  @= b4(MemMsgType.READ)
        s.dmem.req.msg.addr   @= s.ptw_pte_addr
        s.dmem.req.msg.len    @= b3(0)  # 8-byte PTE
        s.dmem.req.msg.data   @= b64(0)
      elif (~s.reset) & (s.state == b5(ST_LSU_XLATE)) & s.mmu_tlb_ok & (~sc_will_fail):
        s.dmem.req.val        @= b1(1)
        s.dmem.req.msg.type_  @= b4(MemMsgType.WRITE) if (s.lsu_is_store_r | s.lsu_is_sc_r) else b4(MemMsgType.READ)
        s.dmem.req.msg.addr   @= s.mmu_paddr
        s.dmem.req.msg.len    @= s.lsu_cur_len
        s.dmem.req.msg.data   @= s.lsu_cur_wdata
      elif (~s.reset) & (s.state == b5(ST_MEM_REQ)):
        s.dmem.req.val        @= b1(1)
        s.dmem.req.msg.type_  @= b4(MemMsgType.WRITE) if s.mem_is_wr_r else b4(MemMsgType.READ)
        s.dmem.req.msg.addr   @= s.mem_paddr_r
        s.dmem.req.msg.len    @= s.mem_len_r
        s.dmem.req.msg.data   @= s.mem_wdata_r
      elif (~s.reset) & (s.state == b5(ST_AMO_WR_REQ)):
        s.dmem.req.val        @= b1(1)
        s.dmem.req.msg.type_  @= b4(MemMsgType.WRITE)
        s.dmem.req.msg.addr   @= s.mem_paddr_r
        s.dmem.req.msg.len    @= s.mem_len_r
        s.dmem.req.msg.data   @= s.amo_calc_val

      # TLB flush (SFENCE.VMA in ST_EXEC)
      inst = s.dec_inst
      is_sfence = (
          (s.state == b5(ST_EXEC))
          & (~s.rvc.illegal)
          & (inst[0:7] == b7(OP_SYSTEM))
          & (inst[12:15] == b3(0))
          & (inst[7:12] == b5(0))
          & (inst[25:32] == b7(0x09))
          & ((s.priv == b2(PRIV_M)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[20:21] == b1(0))))
      )
      s.tlb_flush_all @= b1(1) if is_sfence else b1(0)

      # TLB refill driven directly from PTW leaf completion in ST_PTW_WAIT
      s.tlb_refill_en    @= b1(0)
      s.tlb_refill_vpn   @= s.ptw_vaddr[12:39]
      s.tlb_refill_asid  @= s.csr_satp[44:60]
      s.tlb_refill_ppn   @= b44(0)
      s.tlb_refill_flags @= b8(0)
      s.tlb_refill_level @= s.ptw_level

      if (s.state == b5(ST_PTW_WAIT)) & s.dmem.resp.val & (s.dmem.resp.msg.test == b2(0)):
        pte     = s.dmem.resp.msg.data
        p_v     = pte[0:1]
        p_r     = pte[1:2]
        p_w     = pte[2:3]
        p_x     = pte[3:4]
        p_u     = pte[4:5]
        p_a     = pte[6:7]
        p_d     = pte[7:8]
        p_ppn   = pte[10:54]
        p_hi    = pte[54:64]
        valid_p = (p_v == b1(1)) & (~((p_r == b1(0)) & (p_w == b1(1)))) & (p_hi == b10(0))
        is_leaf = valid_p & ((p_r == b1(1)) | (p_x == b1(1)))
        sp_ok   = b1(1)
        if (s.ptw_level == b2(2)) & (p_ppn[0:18] != b18(0)):
          sp_ok = b1(0)
        elif (s.ptw_level == b2(1)) & (p_ppn[0:9] != b9(0)):
          sp_ok = b1(0)

        sum_b = s.eff_mstatus[18:19]
        mxr_b = s.eff_mstatus[19:20]
        if s.ptw_eff_priv == b2(PRIV_U):
          up_ok = p_u == b1(1)
        else:
          if s.ptw_kind == b2(MMU_ACCESS_FETCH):
            up_ok = p_u == b1(0)
          else:
            up_ok = (p_u == b1(0)) | (sum_b == b1(1))

        if s.ptw_kind == b2(MMU_ACCESS_FETCH):
          ac_ok = (p_x == b1(1)) & (p_a == b1(1))
        elif s.ptw_kind == b2(MMU_ACCESS_LOAD):
          ac_ok = ((p_r == b1(1)) | ((mxr_b == b1(1)) & (p_x == b1(1)))) & (p_a == b1(1))
        else:
          ac_ok = (p_w == b1(1)) & (p_a == b1(1)) & (p_d == b1(1))

        if is_leaf & sp_ok & up_ok & ac_ok:
          s.tlb_refill_en    @= b1(1)
          s.tlb_refill_ppn   @= p_ppn
          s.tlb_refill_flags @= pte[0:8]

      # Manager stream interfaces (mngr2proc / proc2mngr; val/rdy)
      csr_f3     = inst[12:15]
      csr_rs1    = inst[15:20]
      csr_ad_if  = inst[20:32]
      csr_is_op  = (
          (~s.reset)
          & (s.state == b5(ST_EXEC))
          & (~s.rvc.illegal)
          & (inst[0:7] == b7(OP_SYSTEM))
          & (csr_f3 != b3(0))
          & (csr_f3 != b3(4))
          & s.dec_csr_valid
      )
      csr_do_wr  = (csr_f3[0:2] == b2(1)) | (csr_rs1 != b5(0))
      csr_src_if = zext(csr_rs1, 64) if csr_f3[2:3] == b1(1) else s.dec_rs1_val
      csr_wr_val = b64(0) if csr_f3[0:2] == b2(3) else csr_src_if
      s.mngr2proc.rdy @= csr_is_op & (~csr_do_wr) & (csr_ad_if == b12(CSR_MNGR2PROC))
      s.proc2mngr.val @= csr_is_op & csr_do_wr & (csr_ad_if == b12(CSR_PROC2MNGR))
      s.proc2mngr.msg @= csr_wr_val

      # Status & trace outputs (standard core observability contract)
      s.commit_inst      @= s.commit_r
      s.commit_pc        @= s.commit_pc_r
      s.commit_inst_bits @= s.commit_inst_r
      s.pc_out           @= s.pc
      s.priv_out         @= s.priv
      s.minstret_out     @= s.csr_minstret
      s.mcycle_out       @= s.csr_mcycle
      s.stats_en         @= s.csr_stats_en[0:1]
      s.halted           @= b1(0)

    # ------------------------------------------------------------------
    # 5. Main Sequential FSM, Architectural State & Unified Trap Handler
    # ------------------------------------------------------------------
    @update_ff
    def up_core_ff():
      if s.reset:
        s.state             <<= b5(ST_FETCH_CHECK)
        s.priv              <<= b2(PRIV_M)
        s.pc                <<= s.reset_pc if s.reset_pc != b64(0) else b64(s.default_reset_pc)
        for i in range(32):
          s.xreg[i] <<= b64(0)
          s.freg[i] <<= b64(0)
        s.csr_fcsr          <<= b32(0)
        s.csr_mstatus       <<= b64(MSTATUS_FIXED_HI)
        s.csr_medeleg       <<= b64(0)
        s.csr_mideleg       <<= b64(0)
        s.csr_mie           <<= b64(0)
        s.csr_mtvec         <<= b64(0)
        s.csr_mcounteren    <<= b64(0)
        s.csr_mcountinhibit <<= b64(0)
        s.csr_mscratch      <<= b64(0)
        s.csr_mepc          <<= b64(0)
        s.csr_mcause        <<= b64(0)
        s.csr_mtval         <<= b64(0)
        s.csr_mip_sw        <<= b64(0)
        s.csr_mcycle        <<= b64(0)
        s.csr_minstret      <<= b64(0)
        s.csr_pmpcfg0       <<= b64(0)
        s.csr_pmpcfg2       <<= b64(0)
        for i in range(16):
          s.csr_pmpaddr[i] <<= b64(0)
        s.csr_stvec         <<= b64(0)
        s.csr_scounteren    <<= b64(0)
        s.csr_sscratch      <<= b64(0)
        s.csr_sepc          <<= b64(0)
        s.csr_scause        <<= b64(0)
        s.csr_stval         <<= b64(0)
        s.csr_satp          <<= b64(0)
        s.csr_stats_en      <<= b64(0)
        s.lr_valid          <<= b1(0)
        s.lr_addr           <<= b64(0)
        s.ibuf_valid        <<= b1(0)
        s.ibuf_addr         <<= b64(0)
        s.ibuf_data         <<= b64(0)
        s.fetch_paddr_r     <<= b64(0)
        s.fetch_lo16        <<= b16(0)
        s.raw_inst_r        <<= b32(0)
        s.ptw_vaddr         <<= b64(0)
        s.ptw_base          <<= b64(0)
        s.ptw_level         <<= b2(0)
        s.ptw_kind          <<= b2(0)
        s.ptw_eff_priv      <<= b2(0)
        s.ptw_ret_state     <<= b5(0)
        s.lsu_vaddr_r       <<= b64(0)
        s.lsu_wdata_r       <<= b64(0)
        s.lsu_rdata_acc     <<= b64(0)
        s.lsu_size_r        <<= b4(0)
        s.lsu_byte_idx      <<= b4(0)
        s.lsu_split_r       <<= b1(0)
        s.lsu_rd_r          <<= b5(0)
        s.lsu_is_store_r    <<= b1(0)
        s.lsu_is_fp_r       <<= b1(0)
        s.lsu_is_uns_r      <<= b1(0)
        s.lsu_is_lr_r       <<= b1(0)
        s.lsu_is_sc_r       <<= b1(0)
        s.lsu_is_amo_r      <<= b1(0)
        s.lsu_amo_op_r      <<= b5(0)
        s.lsu_is_w32_r      <<= b1(0)
        s.lsu_nextpc_r      <<= b64(0)
        s.mem_paddr_r       <<= b64(0)
        s.mem_len_r         <<= b3(0)
        s.mem_is_wr_r       <<= b1(0)
        s.mem_wdata_r       <<= b64(0)
        s.amo_old_r         <<= b64(0)
        s.fpu_rd_r          <<= b5(0)
        s.fpu_to_int_r      <<= b1(0)
        s.fpu_nextpc_r      <<= b64(0)
        s.commit_r          <<= b1(0)
        s.commit_pc_r       <<= b64(0)
        s.commit_inst_r     <<= b32(0)
      else:
        if s.csr_mcountinhibit[0:1] == b1(0):
          s.csr_mcycle <<= s.csr_mcycle + b64(1)
        s.commit_r <<= b1(0)

        # Local trap request flags (resolved by unified trap controller below)
        do_trap     = b1(0)
        trap_is_irq = b1(0)
        trap_cause  = b6(0)
        trap_tval   = b64(0)
        wrote_instret = b1(0)
        did_commit    = b1(0)

        # ==============================================================
        # ST_FETCH_CHECK: Interrupt check -> Sv39 ITLB -> ibuf / imem
        # ==============================================================
        if s.state == b5(ST_FETCH_CHECK):
          if s.irq_pending == b1(1):
            do_trap     = b1(1)
            trap_is_irq = b1(1)
            trap_cause  = s.irq_cause
            trap_tval   = b64(0)
          elif s.mmu_fault == b1(1):
            do_trap     = b1(1)
            trap_cause  = b6(CAUSE_INST_PAGE_FAULT)
            trap_tval   = s.pc
          elif s.mmu_need_walk == b1(1):
            s.ptw_vaddr     <<= s.pc
            s.ptw_base      <<= concat(b8(0), s.csr_satp[0:44], b12(0))
            s.ptw_level     <<= b2(2)
            s.ptw_kind      <<= b2(MMU_ACCESS_FETCH)
            s.ptw_eff_priv  <<= s.priv
            s.ptw_ret_state <<= b5(ST_FETCH_CHECK)
            s.state         <<= b5(ST_PTW_REQ)
          else:
            paddr = s.mmu_paddr
            pa_al = paddr & b64(0xFFFFFFFFFFFFFFF8)
            off   = paddr[0:3]
            if s.ibuf_valid & (s.ibuf_addr == pa_al):
              sh_bits = zext(off, 64) << b64(3)
              shifted = s.ibuf_data >> sh_bits
              lo16    = trunc(shifted, 16)
              if (off == b3(6)) & (lo16[0:2] == b2(3)):
                s.fetch_lo16 <<= lo16
                s.state      <<= b5(ST_FETCH_HI_XLATE)
              else:
                s.raw_inst_r <<= trunc(shifted, 32)
                s.state      <<= b5(ST_EXEC)
            else:
              s.fetch_paddr_r <<= paddr
              if s.imem.req.rdy:
                s.state <<= b5(ST_FETCH_WAIT)
              else:
                s.state <<= b5(ST_FETCH_REQ)

        # ==============================================================
        # ST_FETCH_REQ / ST_FETCH_WAIT
        # ==============================================================
        elif s.state == b5(ST_FETCH_REQ):
          if s.imem.req.rdy:
            s.state <<= b5(ST_FETCH_WAIT)

        elif s.state == b5(ST_FETCH_WAIT):
          if s.imem.resp.val:
            if s.imem.resp.msg.test != b2(0):
              do_trap    = b1(1)
              trap_cause = b6(CAUSE_INST_ACCESS_FAULT)
              trap_tval  = s.pc
            else:
              pa_al = s.fetch_paddr_r & b64(0xFFFFFFFFFFFFFFF8)
              off   = s.fetch_paddr_r[0:3]
              word  = s.imem.resp.msg.data
              s.ibuf_valid <<= b1(1)
              s.ibuf_addr  <<= pa_al
              s.ibuf_data  <<= word
              sh_bits = zext(off, 64) << b64(3)
              shifted = word >> sh_bits
              lo16    = trunc(shifted, 16)
              if (off == b3(6)) & (lo16[0:2] == b2(3)):
                s.fetch_lo16 <<= lo16
                s.state      <<= b5(ST_FETCH_HI_XLATE)
              else:
                s.raw_inst_r <<= trunc(shifted, 32)
                s.state      <<= b5(ST_EXEC)

        # ==============================================================
        # ST_FETCH_HI_XLATE / REQ / WAIT (straddling 32-bit inst at pc+2)
        # ==============================================================
        elif s.state == b5(ST_FETCH_HI_XLATE):
          pc_hi = s.pc + b64(2)
          if s.mmu_fault == b1(1):
            do_trap    = b1(1)
            trap_cause = b6(CAUSE_INST_PAGE_FAULT)
            trap_tval  = pc_hi
          elif s.mmu_need_walk == b1(1):
            s.ptw_vaddr     <<= pc_hi
            s.ptw_base      <<= concat(b8(0), s.csr_satp[0:44], b12(0))
            s.ptw_level     <<= b2(2)
            s.ptw_kind      <<= b2(MMU_ACCESS_FETCH)
            s.ptw_eff_priv  <<= s.priv
            s.ptw_ret_state <<= b5(ST_FETCH_HI_XLATE)
            s.state         <<= b5(ST_PTW_REQ)
          else:
            paddr = s.mmu_paddr
            pa_al = paddr & b64(0xFFFFFFFFFFFFFFF8)
            if s.ibuf_valid & (s.ibuf_addr == pa_al):
              s.raw_inst_r <<= concat(trunc(s.ibuf_data, 16), s.fetch_lo16)
              s.state      <<= b5(ST_EXEC)
            else:
              s.fetch_paddr_r <<= paddr
              if s.imem.req.rdy:
                s.state <<= b5(ST_FETCH_HI_WAIT)
              else:
                s.state <<= b5(ST_FETCH_HI_REQ)

        elif s.state == b5(ST_FETCH_HI_REQ):
          if s.imem.req.rdy:
            s.state <<= b5(ST_FETCH_HI_WAIT)

        elif s.state == b5(ST_FETCH_HI_WAIT):
          if s.imem.resp.val:
            if s.imem.resp.msg.test != b2(0):
              do_trap    = b1(1)
              trap_cause = b6(CAUSE_INST_ACCESS_FAULT)
              trap_tval  = s.pc + b64(2)
            else:
              pa_al = s.fetch_paddr_r & b64(0xFFFFFFFFFFFFFFF8)
              word  = s.imem.resp.msg.data
              s.ibuf_valid <<= b1(1)
              s.ibuf_addr  <<= pa_al
              s.ibuf_data  <<= word
              s.raw_inst_r <<= concat(trunc(word, 16), s.fetch_lo16)
              s.state      <<= b5(ST_EXEC)

        # ==============================================================
        # ST_PTW_REQ / ST_PTW_WAIT: Hardware 3-level Sv39 PTW
        # ==============================================================
        elif s.state == b5(ST_PTW_REQ):
          if s.dmem.req.rdy:
            s.state <<= b5(ST_PTW_WAIT)

        elif s.state == b5(ST_PTW_WAIT):
          if s.dmem.resp.val:
            if s.dmem.resp.msg.test != b2(0):
              do_trap   = b1(1)
              trap_tval = s.ptw_vaddr
              if   s.ptw_kind == b2(MMU_ACCESS_FETCH): trap_cause = b6(CAUSE_INST_ACCESS_FAULT)
              elif s.ptw_kind == b2(MMU_ACCESS_LOAD):  trap_cause = b6(CAUSE_LOAD_ACCESS_FAULT)
              else:                                    trap_cause = b6(CAUSE_STORE_ACCESS_FAULT)
            else:
              pte   = s.dmem.resp.msg.data
              p_v   = pte[0:1]
              p_r   = pte[1:2]
              p_w   = pte[2:3]
              p_x   = pte[3:4]
              p_u   = pte[4:5]
              p_a   = pte[6:7]
              p_d   = pte[7:8]
              p_ppn = pte[10:54]
              p_hi  = pte[54:64]

              pf_cause = b6(CAUSE_STORE_PAGE_FAULT)
              if   s.ptw_kind == b2(MMU_ACCESS_FETCH): pf_cause = b6(CAUSE_INST_PAGE_FAULT)
              elif s.ptw_kind == b2(MMU_ACCESS_LOAD):  pf_cause = b6(CAUSE_LOAD_PAGE_FAULT)

              if (p_v == b1(0)) | ((p_r == b1(0)) & (p_w == b1(1))) | (p_hi != b10(0)):
                do_trap    = b1(1)
                trap_cause = pf_cause
                trap_tval  = s.ptw_vaddr
              elif (p_r == b1(1)) | (p_x == b1(1)):
                # Leaf PTE: check superpage alignment + permissions + A/D
                if s.tlb_refill_en == b1(1):
                  # TLB refilled on this posedge -> return to retry lookup
                  s.state <<= s.ptw_ret_state
                else:
                  do_trap    = b1(1)
                  trap_cause = pf_cause
                  trap_tval  = s.ptw_vaddr
              else:
                # Non-leaf pointer to next page table level
                if (s.ptw_level == b2(0)) | (p_d == b1(1)) | (p_a == b1(1)) | (p_u == b1(1)):
                  do_trap    = b1(1)
                  trap_cause = pf_cause
                  trap_tval  = s.ptw_vaddr
                else:
                  s.ptw_base  <<= concat(b8(0), p_ppn, b12(0))
                  s.ptw_level <<= s.ptw_level - b2(1)
                  s.state     <<= b5(ST_PTW_REQ)

        # ==============================================================
        # ST_EXEC: Execute Decoded Instruction
        # ==============================================================
        elif s.state == b5(ST_EXEC):
          if s.rvc.illegal == b1(1):
            do_trap    = b1(1)
            trap_cause = b6(CAUSE_ILLEGAL_INST)
            trap_tval  = zext(s.raw_inst_r[0:16], 64)
          else:
            inst    = s.dec_inst
            opcode  = inst[0:7]
            rd      = inst[7:12]
            funct3  = inst[12:15]
            rs1     = inst[15:20]
            rs2     = inst[20:25]
            funct7  = inst[25:32]
            csr_ad  = inst[20:32]
            next_pc = s.pc + s.dec_inst_len
            bad_tval = zext(s.raw_inst_r[0:16], 64) if s.rvc.is_compressed else zext(inst, 64)

            imm_i = sext(inst[20:32], 64)
            imm_b = sext(concat(inst[31:32], inst[7:8], inst[25:31], inst[8:12], b1(0)), 64)
            imm_j = sext(concat(inst[31:32], inst[12:20], inst[20:21], inst[21:31], b1(0)), 64)

            # --- LUI / AUIPC ---
            if (opcode == b7(OP_LUI)) | (opcode == b7(OP_AUIPC)):
              if rd != b5(0):
                s.xreg[rd] <<= s.alu.out
              s.pc      <<= next_pc
              did_commit = b1(1)
              s.state   <<= b5(ST_FETCH_CHECK)

            # --- OP_IMM ---
            elif opcode == b7(OP_OP_IMM):
              op_ok = b1(1)
              if (funct3 == b3(1)) & (inst[26:32] != b6(0)):
                op_ok = b1(0)
              elif (funct3 == b3(5)) & (inst[26:32] != b6(0)) & (inst[26:32] != b6(0x10)):
                op_ok = b1(0)
              if op_ok == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                if rd != b5(0):
                  s.xreg[rd] <<= s.alu.out
                s.pc      <<= next_pc
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)

            # --- OP_IMM_32 ---
            elif opcode == b7(OP_OP_IMM_32):
              op_ok = (funct3 == b3(0)) | \
                      ((funct3 == b3(1)) & (funct7 == b7(0))) | \
                      ((funct3 == b3(5)) & ((funct7 == b7(0)) | (funct7 == b7(0x20))))
              if op_ok == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                if rd != b5(0):
                  s.xreg[rd] <<= s.alu.out
                s.pc      <<= next_pc
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)

            # --- OP (RV64I + RV64M) ---
            elif opcode == b7(OP_OP):
              op_ok = (funct7 == b7(0x00)) | (funct7 == b7(0x01)) | \
                      ((funct7 == b7(0x20)) & ((funct3 == b3(0)) | (funct3 == b3(5))))
              if op_ok == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                if rd != b5(0):
                  s.xreg[rd] <<= s.alu.out
                s.pc      <<= next_pc
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)

            # --- OP_32 (RV64I*W + RV64M*W) ---
            elif opcode == b7(OP_OP_32):
              op_ok = ((funct7 == b7(0x00)) & ((funct3 == b3(0)) | (funct3 == b3(1)) | (funct3 == b3(5)))) | \
                      ((funct7 == b7(0x20)) & ((funct3 == b3(0)) | (funct3 == b3(5)))) | \
                      ((funct7 == b7(0x01)) & ((funct3 == b3(0)) | (funct3 == b3(4)) | (funct3 == b3(5)) | (funct3 == b3(6)) | (funct3 == b3(7))))
              if op_ok == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                if rd != b5(0):
                  s.xreg[rd] <<= s.alu.out
                s.pc      <<= next_pc
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)

            # --- BRANCH ---
            elif opcode == b7(OP_BRANCH):
              if (funct3 == b3(2)) | (funct3 == b3(3)):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                s.pc      <<= (s.pc + imm_b) if s.dec_br_taken else next_pc
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)

            # --- JAL ---
            elif opcode == b7(OP_JAL):
              if rd != b5(0):
                s.xreg[rd] <<= next_pc
              s.pc      <<= s.pc + imm_j
              did_commit = b1(1)
              s.state   <<= b5(ST_FETCH_CHECK)

            # --- JALR ---
            elif opcode == b7(OP_JALR):
              if funct3 != b3(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                if rd != b5(0):
                  s.xreg[rd] <<= next_pc
                s.pc      <<= (s.dec_rs1_val + imm_i) & b64(0xFFFFFFFFFFFFFFFE)
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)

            # --- Integer & FP Loads ---
            elif (opcode == b7(OP_LOAD)) | (opcode == b7(OP_LOAD_FP)):
              is_fp = opcode == b7(OP_LOAD_FP)
              if is_fp:
                ld_ok = (s.csr_mstatus[13:15] != b2(0)) & ((funct3 == b3(2)) | (funct3 == b3(3)))
              else:
                ld_ok = funct3 != b3(7)
              if ld_ok == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                va = s.alu.out
                if   funct3[0:2] == b2(0): sz = b4(1); mis = b1(0)
                elif funct3[0:2] == b2(1): sz = b4(2); mis = va[0:1] != b1(0)
                elif funct3[0:2] == b2(2): sz = b4(4); mis = va[0:2] != b2(0)
                else:                      sz = b4(8); mis = va[0:3] != b3(0)
                s.lsu_vaddr_r    <<= va
                s.lsu_wdata_r    <<= b64(0)
                s.lsu_rdata_acc  <<= b64(0)
                s.lsu_size_r     <<= sz
                s.lsu_byte_idx   <<= b4(0)
                s.lsu_split_r    <<= mis
                s.lsu_rd_r       <<= rd
                s.lsu_is_store_r <<= b1(0)
                s.lsu_is_fp_r    <<= b1(1) if is_fp else b1(0)
                s.lsu_is_uns_r   <<= funct3[2:3]
                s.lsu_is_lr_r    <<= b1(0)
                s.lsu_is_sc_r    <<= b1(0)
                s.lsu_is_amo_r   <<= b1(0)
                s.lsu_is_w32_r   <<= b1(1) if funct3[0:2] == b2(2) else b1(0)
                s.lsu_nextpc_r   <<= next_pc
                s.state          <<= b5(ST_LSU_XLATE)

            # --- Integer & FP Stores ---
            elif (opcode == b7(OP_STORE)) | (opcode == b7(OP_STORE_FP)):
              is_fp = opcode == b7(OP_STORE_FP)
              if is_fp:
                st_ok = (s.csr_mstatus[13:15] != b2(0)) & ((funct3 == b3(2)) | (funct3 == b3(3)))
              else:
                st_ok = funct3 <= b3(3)
              if st_ok == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                va = s.alu.out
                if   funct3[0:2] == b2(0): sz = b4(1); mis = b1(0)
                elif funct3[0:2] == b2(1): sz = b4(2); mis = va[0:1] != b1(0)
                elif funct3[0:2] == b2(2): sz = b4(4); mis = va[0:2] != b2(0)
                else:                      sz = b4(8); mis = va[0:3] != b3(0)
                s.lsu_vaddr_r    <<= va
                s.lsu_wdata_r    <<= s.dec_frs2_val if is_fp else s.dec_rs2_val
                s.lsu_rdata_acc  <<= b64(0)
                s.lsu_size_r     <<= sz
                s.lsu_byte_idx   <<= b4(0)
                s.lsu_split_r    <<= mis
                s.lsu_rd_r       <<= b5(0)
                s.lsu_is_store_r <<= b1(1)
                s.lsu_is_fp_r    <<= b1(0)
                s.lsu_is_uns_r   <<= b1(0)
                s.lsu_is_lr_r    <<= b1(0)
                s.lsu_is_sc_r    <<= b1(0)
                s.lsu_is_amo_r   <<= b1(0)
                s.lsu_is_w32_r   <<= b1(0)
                s.lsu_nextpc_r   <<= next_pc
                s.state          <<= b5(ST_LSU_XLATE)

            # --- RV64A Atomics (LR, SC, AMO*) ---
            elif opcode == b7(OP_AMO):
              amo5 = inst[27:32]
              amo_valid = ((funct3 == b3(2)) | (funct3 == b3(3))) & (
                  (amo5 == b5(AMO_ADD))  | (amo5 == b5(AMO_SWAP)) |
                  ((amo5 == b5(AMO_LR))  & (rs2 == b5(0))) |
                  (amo5 == b5(AMO_SC))   | (amo5 == b5(AMO_XOR))  |
                  (amo5 == b5(AMO_OR))   | (amo5 == b5(AMO_AND))  |
                  (amo5 == b5(AMO_MIN))  | (amo5 == b5(AMO_MAX))  |
                  (amo5 == b5(AMO_MINU)) | (amo5 == b5(AMO_MAXU))
              )
              if amo_valid == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                va = s.dec_rs1_val
                is_w32 = b1(1) if funct3 == b3(2) else b1(0)
                mis_a  = (va[0:2] != b2(0)) if is_w32 == b1(1) else (va[0:3] != b3(0))
                if mis_a == b1(1):
                  do_trap    = b1(1)
                  trap_cause = b6(CAUSE_LOAD_MISALIGNED) if amo5 == b5(AMO_LR) else b6(CAUSE_STORE_MISALIGNED)
                  trap_tval  = va
                else:
                  s.lsu_vaddr_r    <<= va
                  s.lsu_wdata_r    <<= s.dec_rs2_val
                  s.lsu_rdata_acc  <<= b64(0)
                  s.lsu_size_r     <<= b4(4) if is_w32 == b1(1) else b4(8)
                  s.lsu_byte_idx   <<= b4(0)
                  s.lsu_split_r    <<= b1(0)
                  s.lsu_rd_r       <<= rd
                  s.lsu_is_store_r <<= b1(0)
                  s.lsu_is_fp_r    <<= b1(0)
                  s.lsu_is_uns_r   <<= b1(0)
                  s.lsu_is_lr_r    <<= b1(1) if amo5 == b5(AMO_LR) else b1(0)
                  s.lsu_is_sc_r    <<= b1(1) if amo5 == b5(AMO_SC) else b1(0)
                  s.lsu_is_amo_r   <<= b1(1) if (amo5 != b5(AMO_LR)) & (amo5 != b5(AMO_SC)) else b1(0)
                  s.lsu_amo_op_r   <<= amo5
                  s.lsu_is_w32_r   <<= is_w32
                  s.lsu_nextpc_r   <<= next_pc
                  s.state          <<= b5(ST_LSU_XLATE)

            # --- RV64FD Floating-Point Ops ---
            elif s.dec_is_fp_op == b1(1):
              if s.dec_fp_ok == b1(0):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              elif s.fpu.resp_val:
                if s.dec_fpu_to_x == b1(1):
                  if rd != b5(0):
                    s.xreg[rd] <<= s.fpu.out
                else:
                  s.freg[rd]    <<= s.fpu.out
                  s.csr_mstatus <<= s.csr_mstatus | b64(0x6000)  # FS = Dirty
                s.pc      <<= next_pc
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)
              else:
                s.fpu_rd_r     <<= rd
                s.fpu_to_int_r <<= s.dec_fpu_to_x
                s.fpu_nextpc_r <<= next_pc
                s.state        <<= b5(ST_FPU_WAIT)

            # --- FENCE / FENCE.I ---
            elif opcode == b7(OP_MISC_MEM):
              if funct3 == b3(0):
                s.pc      <<= next_pc
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)
              elif funct3 == b3(1):
                s.ibuf_valid <<= b1(0)
                s.pc         <<= next_pc
                did_commit    = b1(1)
                s.state      <<= b5(ST_FETCH_CHECK)
              else:
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval

            # --- SYSTEM: ECALL / EBREAK / MRET / SRET / WFI / SFENCE.VMA / Zicsr ---
            elif opcode == b7(OP_SYSTEM):
              if funct3 == b3(0):
                if inst == b32(0x00000073):
                  # ECALL
                  do_trap   = b1(1)
                  trap_tval = b64(0)
                  if   s.priv == b2(PRIV_U): trap_cause = b6(CAUSE_ECALL_U)
                  elif s.priv == b2(PRIV_S): trap_cause = b6(CAUSE_ECALL_S)
                  else:                      trap_cause = b6(CAUSE_ECALL_M)
                elif inst == b32(0x00100073):
                  # EBREAK
                  do_trap    = b1(1)
                  trap_cause = b6(CAUSE_BREAKPOINT)
                  trap_tval  = s.pc
                elif inst == b32(0x30200073):
                  # MRET
                  if s.priv != b2(PRIV_M):
                    do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
                  else:
                    mpp  = s.csr_mstatus[11:13]
                    mpie = s.csr_mstatus[7:8]
                    # MIE <= MPIE, MPIE <= 1, MPP <= U(0), MPRV <= 0 if mpp != M
                    ms = s.csr_mstatus & b64(0xFFFFFFFFFFFFE777)  # clear MIE(3), MPIE(7), MPP(12:11)
                    ms = ms | (zext(mpie, 64) << b64(3)) | b64(1 << 7)
                    if mpp != b2(PRIV_M):
                      ms = ms & b64(0xFFFFFFFFFFFDFFFF)  # clear MPRV(17)
                    s.csr_mstatus <<= ms
                    s.priv        <<= mpp
                    s.pc          <<= s.csr_mepc & b64(0xFFFFFFFFFFFFFFFE)
                    s.lr_valid    <<= b1(0)
                    did_commit     = b1(1)
                    s.state       <<= b5(ST_FETCH_CHECK)
                elif inst == b32(0x10200073):
                  # SRET
                  if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[22:23] == b1(1))):
                    do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
                  else:
                    spp  = s.csr_mstatus[8:9]
                    spie = s.csr_mstatus[5:6]
                    # SIE <= SPIE, SPIE <= 1, SPP <= U(0), MPRV <= 0
                    ms = s.csr_mstatus & b64(0xFFFFFFFFFFFDFEDD)  # clear SIE(1), SPIE(5), SPP(8), MPRV(17)
                    ms = ms | (zext(spie, 64) << b64(1)) | b64(1 << 5)
                    s.csr_mstatus <<= ms
                    s.priv        <<= zext(spp, 2)
                    s.pc          <<= s.csr_sepc & b64(0xFFFFFFFFFFFFFFFE)
                    s.lr_valid    <<= b1(0)
                    did_commit     = b1(1)
                    s.state       <<= b5(ST_FETCH_CHECK)
                elif inst == b32(0x10500073):
                  # WFI
                  if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[21:22] == b1(1))):
                    do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
                  else:
                    s.pc      <<= next_pc
                    did_commit = b1(1)
                    s.state   <<= b5(ST_WFI)
                elif (funct7 == b7(0x09)) & (rd == b5(0)):
                  # SFENCE.VMA
                  if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[20:21] == b1(1))):
                    do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
                  else:
                    s.ibuf_valid <<= b1(0)
                    s.pc         <<= next_pc
                    did_commit    = b1(1)
                    s.state      <<= b5(ST_FETCH_CHECK)
                else:
                  do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              elif funct3 == b3(4):
                do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
              else:
                # Zicsr instructions
                is_imm = funct3[2:3]
                src_v  = zext(rs1, 64) if is_imm == b1(1) else s.dec_rs1_val
                old_v  = s.dec_csr_rval
                do_wr  = (funct3[0:2] == b2(1)) | (rs1 != b5(0))
                ro_csr = csr_ad[10:12] == b2(3)

                if (s.dec_csr_valid == b1(0)) | (do_wr & ro_csr):
                  do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval
                else:
                  mngr_stall = (
                      ((csr_ad == b12(CSR_MNGR2PROC)) & (~s.mngr2proc.val))
                      | (do_wr & (csr_ad == b12(CSR_PROC2MNGR)) & (~s.proc2mngr.rdy))
                  )
                  if mngr_stall == b1(0):
                    if   funct3[0:2] == b2(1): new_v = src_v
                    elif funct3[0:2] == b2(2): new_v = old_v | src_v
                    else:                      new_v = old_v & (~src_v)

                    if rd != b5(0):
                      s.xreg[rd] <<= old_v

                    if do_wr == b1(1):
                      if   csr_ad == b12(CSR_FFLAGS):
                        s.csr_fcsr    <<= (s.csr_fcsr & b32(0xFFFFFFE0)) | concat(b27(0), new_v[0:5])
                        s.csr_mstatus <<= s.csr_mstatus | b64(0x6000)
                      elif csr_ad == b12(CSR_FRM):
                        s.csr_fcsr    <<= (s.csr_fcsr & b32(0xFFFFFF1F)) | (concat(b29(0), new_v[0:3]) << b32(5))
                        s.csr_mstatus <<= s.csr_mstatus | b64(0x6000)
                      elif csr_ad == b12(CSR_FCSR):
                        s.csr_fcsr    <<= concat(b24(0), new_v[0:8])
                        s.csr_mstatus <<= s.csr_mstatus | b64(0x6000)
                      # Supervisor CSR writes
                      elif csr_ad == b12(CSR_SSTATUS):
                        s.csr_mstatus <<= (s.csr_mstatus & (~b64(SSTATUS_WR_MASK))) | (new_v & b64(SSTATUS_WR_MASK))
                      elif csr_ad == b12(CSR_SIE):
                        smask = s.csr_mideleg & b64(MIE_WR_MASK)
                        s.csr_mie <<= (s.csr_mie & (~smask)) | (new_v & smask)
                      elif csr_ad == b12(CSR_STVEC):
                        s.csr_stvec <<= new_v & b64(0xFFFFFFFFFFFFFFFD)
                      elif csr_ad == b12(CSR_SCOUNTEREN):
                        s.csr_scounteren <<= new_v & b64(0xFFFFFFFF)
                      elif csr_ad == b12(CSR_SSCRATCH):
                        s.csr_sscratch <<= new_v
                      elif csr_ad == b12(CSR_SEPC):
                        s.csr_sepc <<= new_v & b64(0xFFFFFFFFFFFFFFFE)
                      elif csr_ad == b12(CSR_SCAUSE):
                        s.csr_scause <<= new_v
                      elif csr_ad == b12(CSR_STVAL):
                        s.csr_stval <<= new_v
                      elif csr_ad == b12(CSR_SIP):
                        # Only SSIP (bit 1) is software-writable through sip
                        if s.csr_mideleg[1:2] == b1(1):
                          s.csr_mip_sw <<= (s.csr_mip_sw & (~b64(2))) | (new_v & b64(2))
                      elif csr_ad == b12(CSR_SATP):
                        # WARL: accept ONLY Bare (0) or Sv39 (8); ignore unsupported modes (Sv48/Sv57)
                        nmode = new_v[60:64]
                        if (nmode == b4(SATP_MODE_BARE)) | (nmode == b4(SATP_MODE_SV39)):
                          s.csr_satp   <<= new_v
                          s.ibuf_valid <<= b1(0)
                      # Machine CSR writes
                      elif csr_ad == b12(CSR_MSTATUS):
                        # WARL: coerce reserved MPP=2 -> U(0)
                        w_ms = (new_v & b64(MSTATUS_WR_MASK)) | b64(MSTATUS_FIXED_HI)
                        if w_ms[11:13] == b2(2):
                          w_ms = w_ms & b64(0xFFFFFFFFFFFFE7FF)
                        s.csr_mstatus <<= w_ms
                      elif csr_ad == b12(CSR_MEDELEG):
                        s.csr_medeleg <<= new_v & b64(MEDELEG_WR_MASK)
                      elif csr_ad == b12(CSR_MIDELEG):
                        s.csr_mideleg <<= new_v & b64(MIDELEG_WR_MASK)
                      elif csr_ad == b12(CSR_MIE):
                        s.csr_mie <<= new_v & b64(MIE_WR_MASK)
                      elif csr_ad == b12(CSR_MTVEC):
                        s.csr_mtvec <<= new_v & b64(0xFFFFFFFFFFFFFFFD)
                      elif csr_ad == b12(CSR_MCOUNTEREN):
                        s.csr_mcounteren <<= new_v & b64(0xFFFFFFFF)
                      elif csr_ad == b12(CSR_MCOUNTINHIBIT):
                        s.csr_mcountinhibit <<= new_v & b64(0x5)
                      elif csr_ad == b12(CSR_MSCRATCH):
                        s.csr_mscratch <<= new_v
                      elif csr_ad == b12(CSR_MEPC):
                        s.csr_mepc <<= new_v & b64(0xFFFFFFFFFFFFFFFE)
                      elif csr_ad == b12(CSR_MCAUSE):
                        s.csr_mcause <<= new_v
                      elif csr_ad == b12(CSR_MTVAL):
                        s.csr_mtval <<= new_v
                      elif csr_ad == b12(CSR_MIP):
                        # RISC-V Priv Spec §3.1.9: RMW on mip modifies ONLY the
                        # software-writable bits (csr_mip_sw), never latching live
                        # external hardware SEIP into csr_mip_sw[9]!
                        if   funct3[0:2] == b2(1): mip_new = src_v
                        elif funct3[0:2] == b2(2): mip_new = s.csr_mip_sw | src_v
                        else:                      mip_new = s.csr_mip_sw & (~src_v)
                        s.csr_mip_sw <<= mip_new & b64(MIP_SW_WR_MASK)
                      elif csr_ad == b12(CSR_PMPCFG0):
                        s.csr_pmpcfg0 <<= new_v
                      elif csr_ad == b12(CSR_PMPCFG2):
                        s.csr_pmpcfg2 <<= new_v
                      elif (csr_ad >= b12(CSR_PMPADDR0)) & (csr_ad <= b12(CSR_PMPADDR15)):
                        pidx = csr_ad[0:4]
                        s.csr_pmpaddr[pidx] <<= new_v
                      elif csr_ad == b12(CSR_MCYCLE):
                        s.csr_mcycle <<= new_v
                      elif csr_ad == b12(CSR_MINSTRET):
                        s.csr_minstret <<= new_v
                        wrote_instret = b1(1)
                      elif csr_ad == b12(CSR_STATS_EN):
                        s.csr_stats_en <<= new_v

                    s.pc      <<= next_pc
                    did_commit = b1(1)
                    s.state   <<= b5(ST_FETCH_CHECK)

            else:
              do_trap = b1(1); trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tval

        # ==============================================================
        # ST_LSU_XLATE: Translate data address -> issue dmem or PTW
        # ==============================================================
        elif s.state == b5(ST_LSU_XLATE):
          is_st_kind = s.lsu_is_store_r | s.lsu_is_sc_r | s.lsu_is_amo_r
          if s.mmu_fault == b1(1):
            do_trap    = b1(1)
            trap_cause = b6(CAUSE_STORE_PAGE_FAULT) if is_st_kind else b6(CAUSE_LOAD_PAGE_FAULT)
            trap_tval  = s.lsu_cur_vaddr
          elif s.mmu_need_walk == b1(1):
            s.ptw_vaddr     <<= s.lsu_cur_vaddr
            s.ptw_base      <<= concat(b8(0), s.csr_satp[0:44], b12(0))
            s.ptw_level     <<= b2(2)
            s.ptw_kind      <<= b2(MMU_ACCESS_STORE) if is_st_kind else b2(MMU_ACCESS_LOAD)
            s.ptw_eff_priv  <<= s.mmu_eff_priv
            s.ptw_ret_state <<= b5(ST_LSU_XLATE)
            s.state         <<= b5(ST_PTW_REQ)
          else:
            paddr = s.mmu_paddr
            if s.lsu_is_sc_r & (~(s.lr_valid & (s.lr_addr == paddr))):
              # SC reservation failed -> write 1 to rd, do not touch memory
              s.lr_valid <<= b1(0)
              if s.lsu_rd_r != b5(0):
                s.xreg[s.lsu_rd_r] <<= b64(1)
              s.pc      <<= s.lsu_nextpc_r
              did_commit = b1(1)
              s.state   <<= b5(ST_FETCH_CHECK)
            else:
              s.mem_paddr_r <<= paddr
              s.mem_len_r   <<= s.lsu_cur_len
              s.mem_is_wr_r <<= b1(1) if (s.lsu_is_store_r | s.lsu_is_sc_r) else b1(0)
              s.mem_wdata_r <<= s.lsu_cur_wdata
              if s.dmem.req.rdy:
                s.state <<= b5(ST_MEM_WAIT)
              else:
                s.state <<= b5(ST_MEM_REQ)

        # ==============================================================
        # ST_MEM_REQ / ST_MEM_WAIT
        # ==============================================================
        elif s.state == b5(ST_MEM_REQ):
          if s.dmem.req.rdy:
            s.state <<= b5(ST_MEM_WAIT)

        elif s.state == b5(ST_MEM_WAIT):
          if s.dmem.resp.val:
            is_st_kind = s.lsu_is_store_r | s.lsu_is_sc_r | s.lsu_is_amo_r
            if s.dmem.resp.msg.test != b2(0):
              do_trap    = b1(1)
              trap_cause = b6(CAUSE_STORE_ACCESS_FAULT) if is_st_kind else b6(CAUSE_LOAD_ACCESS_FAULT)
              trap_tval  = s.lsu_cur_vaddr
            elif s.lsu_split_r == b1(1):
              # Misaligned byte-by-byte completion
              raw_b = s.dmem.resp.msg.data & b64(0xFF)
              sh_b  = zext(s.lsu_byte_idx, 64) << b64(3)
              acc   = s.lsu_rdata_acc | (raw_b << sh_b)
              if (s.lsu_is_store_r == b1(1)) & s.lr_valid & ((s.lr_addr & b64(0xFFFFFFFFFFFFFFF8)) == (s.mem_paddr_r & b64(0xFFFFFFFFFFFFFFF8))):
                s.lr_valid <<= b1(0)
              if (s.lsu_byte_idx + b4(1)) < s.lsu_size_r:
                s.lsu_rdata_acc <<= acc
                s.lsu_byte_idx  <<= s.lsu_byte_idx + b4(1)
                s.state         <<= b5(ST_LSU_XLATE)
              else:
                if s.lsu_is_store_r == b1(0):
                  if s.lsu_is_fp_r == b1(1):
                    if s.lsu_size_r == b4(4):
                      s.freg[s.lsu_rd_r] <<= b64(NAN_BOX_PREFIX) | (acc & b64(0xFFFFFFFF))
                    else:
                      s.freg[s.lsu_rd_r] <<= acc
                    s.csr_mstatus <<= s.csr_mstatus | b64(0x6000)
                  elif s.lsu_rd_r != b5(0):
                    if s.lsu_size_r == b4(2):
                      s.xreg[s.lsu_rd_r] <<= concat(b48(0), acc[0:16]) if s.lsu_is_uns_r else sext(acc[0:16], 64)
                    elif s.lsu_size_r == b4(4):
                      s.xreg[s.lsu_rd_r] <<= concat(b32(0), acc[0:32]) if s.lsu_is_uns_r else sext(acc[0:32], 64)
                    else:
                      s.xreg[s.lsu_rd_r] <<= acc
                s.pc      <<= s.lsu_nextpc_r
                did_commit = b1(1)
                s.state   <<= b5(ST_FETCH_CHECK)
            elif s.lsu_is_amo_r == b1(1):
              # AMO read phase complete -> compute new value and enter write phase
              s.amo_old_r <<= s.dmem.resp.msg.data
              s.state     <<= b5(ST_AMO_WR_REQ)
            else:
              raw_d = s.dmem.resp.msg.data
              if s.lsu_is_sc_r == b1(1):
                s.lr_valid <<= b1(0)
                if s.lsu_rd_r != b5(0):
                  s.xreg[s.lsu_rd_r] <<= b64(0)
              elif s.lsu_is_store_r == b1(1):
                if s.lr_valid & ((s.lr_addr & b64(0xFFFFFFFFFFFFFFF8)) == (s.mem_paddr_r & b64(0xFFFFFFFFFFFFFFF8))):
                  s.lr_valid <<= b1(0)
              else:
                if s.lsu_is_lr_r == b1(1):
                  s.lr_valid <<= b1(1)
                  s.lr_addr  <<= s.mem_paddr_r
                if s.lsu_is_fp_r == b1(1):
                  if s.lsu_size_r == b4(4):
                    s.freg[s.lsu_rd_r] <<= b64(NAN_BOX_PREFIX) | zext(trunc(raw_d, 32), 64)
                  else:
                    s.freg[s.lsu_rd_r] <<= raw_d
                  s.csr_mstatus <<= s.csr_mstatus | b64(0x6000)
                elif s.lsu_rd_r != b5(0):
                  if s.lsu_size_r == b4(1):
                    s.xreg[s.lsu_rd_r] <<= concat(b56(0), raw_d[0:8]) if s.lsu_is_uns_r else sext(raw_d[0:8], 64)
                  elif s.lsu_size_r == b4(2):
                    s.xreg[s.lsu_rd_r] <<= concat(b48(0), raw_d[0:16]) if s.lsu_is_uns_r else sext(raw_d[0:16], 64)
                  elif (s.lsu_size_r == b4(4)) | (s.lsu_is_w32_r == b1(1)):
                    s.xreg[s.lsu_rd_r] <<= concat(b32(0), raw_d[0:32]) if s.lsu_is_uns_r else sext(raw_d[0:32], 64)
                  else:
                    s.xreg[s.lsu_rd_r] <<= raw_d
              s.pc      <<= s.lsu_nextpc_r
              did_commit = b1(1)
              s.state   <<= b5(ST_FETCH_CHECK)

        # ==============================================================
        # ST_AMO_WR_REQ / ST_AMO_WR_WAIT: AMO Writeback Phase
        # ==============================================================
        elif s.state == b5(ST_AMO_WR_REQ):
          if s.dmem.req.rdy:
            s.state <<= b5(ST_AMO_WR_WAIT)

        elif s.state == b5(ST_AMO_WR_WAIT):
          if s.dmem.resp.val:
            if s.dmem.resp.msg.test != b2(0):
              do_trap    = b1(1)
              trap_cause = b6(CAUSE_STORE_ACCESS_FAULT)
              trap_tval  = s.lsu_vaddr_r
            else:
              s.lr_valid <<= b1(0)
              if s.lsu_rd_r != b5(0):
                if s.lsu_is_w32_r == b1(1):
                  s.xreg[s.lsu_rd_r] <<= sext(s.amo_old_r[0:32], 64)
                else:
                  s.xreg[s.lsu_rd_r] <<= s.amo_old_r
              s.pc      <<= s.lsu_nextpc_r
              did_commit = b1(1)
              s.state   <<= b5(ST_FETCH_CHECK)

        # ==============================================================
        # ST_FPU_WAIT: Multi-cycle FDIV / FSQRT completion
        # ==============================================================
        elif s.state == b5(ST_FPU_WAIT):
          if s.fpu.resp_val:
            if s.fpu_to_int_r == b1(1):
              if s.fpu_rd_r != b5(0):
                s.xreg[s.fpu_rd_r] <<= s.fpu.out
            else:
              s.freg[s.fpu_rd_r] <<= s.fpu.out
              s.csr_mstatus      <<= s.csr_mstatus | b64(0x6000)
            s.pc      <<= s.fpu_nextpc_r
            did_commit = b1(1)
            s.state   <<= b5(ST_FETCH_CHECK)

        # ==============================================================
        # ST_WFI: Wait For Interrupt (wakes when (mip & mie) != 0)
        # ==============================================================
        elif s.state == b5(ST_WFI):
          if (s.eff_mip & s.csr_mie) != b64(0):
            s.state <<= b5(ST_FETCH_CHECK)

        else:
          s.state <<= b5(ST_FETCH_CHECK)

        # ==============================================================
        # Commit Strobe & Retired Instruction Counter
        # ==============================================================
        if did_commit == b1(1):
          s.commit_r      <<= b1(1)
          s.commit_pc_r   <<= s.pc
          s.commit_inst_r <<= zext(s.raw_inst_r[0:16], 32) if s.rvc.is_compressed else s.raw_inst_r
          if (s.csr_mcountinhibit[2:3] == b1(0)) & (wrote_instret == b1(0)):
            s.csr_minstret <<= s.csr_minstret + b64(1)

        # ==============================================================
        # Unified RISC-V Trap Controller (M-mode & Delegated S-mode)
        # ==============================================================
        if do_trap == b1(1):
          s.lr_valid <<= b1(0)
          deleg_mask = s.csr_mideleg if trap_is_irq == b1(1) else s.csr_medeleg
          deleg_bit  = trunc(deleg_mask >> zext(trap_cause, 64), 1)
          to_s       = (s.priv != b2(PRIV_M)) & (deleg_bit == b1(1))
          cause_val  = (b64(1) << b64(63)) | zext(trap_cause, 64) if trap_is_irq == b1(1) else zext(trap_cause, 64)

          if to_s == b1(1):
            s.csr_sepc   <<= s.pc
            s.csr_scause <<= cause_val
            s.csr_stval  <<= trap_tval
            old_sie = s.csr_mstatus[1:2]
            # SPP <= priv[0], SPIE <= SIE, SIE <= 0
            ms = s.csr_mstatus & b64(0xFFFFFFFFFFFFFEDD)
            ms = ms | (zext(old_sie, 64) << b64(5)) | (zext(s.priv[0:1], 64) << b64(8))
            s.csr_mstatus <<= ms
            s.priv        <<= b2(PRIV_S)
            base_tvec = s.csr_stvec & b64(0xFFFFFFFFFFFFFFFC)
            if (s.csr_stvec[0:1] == b1(1)) & (trap_is_irq == b1(1)):
              s.pc <<= base_tvec + (zext(trap_cause, 64) << b64(2))
            else:
              s.pc <<= base_tvec
          else:
            s.csr_mepc   <<= s.pc
            s.csr_mcause <<= cause_val
            s.csr_mtval  <<= trap_tval
            old_mie = s.csr_mstatus[3:4]
            # MPP <= priv, MPIE <= MIE, MIE <= 0
            ms = s.csr_mstatus & b64(0xFFFFFFFFFFFFE777)
            ms = ms | (zext(old_mie, 64) << b64(7)) | (zext(s.priv, 64) << b64(11))
            s.csr_mstatus <<= ms
            s.priv        <<= b2(PRIV_M)
            base_tvec = s.csr_mtvec & b64(0xFFFFFFFFFFFFFFFC)
            if (s.csr_mtvec[0:1] == b1(1)) & (trap_is_irq == b1(1)):
              s.pc <<= base_tvec + (zext(trap_cause, 64) << b64(2))
            else:
              s.pc <<= base_tvec

          s.state <<= b5(ST_FETCH_CHECK)

  def line_trace( s ):
    st = int( s.state )
    tags = {
      ST_FETCH_CHECK    : "FC", ST_FETCH_REQ      : "FR",
      ST_FETCH_WAIT     : "FW", ST_FETCH_HI_XLATE : "HX",
      ST_FETCH_HI_REQ   : "HR", ST_FETCH_HI_WAIT  : "HW",
      ST_PTW_REQ        : "PR", ST_PTW_WAIT       : "PW",
      ST_EXEC           : "EX", ST_LSU_XLATE      : "LX",
      ST_MEM_REQ        : "MR", ST_MEM_WAIT       : "MW",
      ST_AMO_WR_REQ     : "AR", ST_AMO_WR_WAIT    : "AW",
      ST_FPU_WAIT       : "FP", ST_WFI            : "WF",
    }
    tag = tags.get( st, "??" )
    pc_s = f"{int( s.pc ):08x}"
    wait_sts = (
      ST_FETCH_WAIT, ST_FETCH_HI_WAIT, ST_PTW_WAIT,
      ST_MEM_WAIT, ST_AMO_WR_WAIT, ST_FPU_WAIT, ST_WFI,
    )
    fetch_sts = (
      ST_FETCH_CHECK, ST_FETCH_REQ, ST_FETCH_HI_XLATE,
      ST_FETCH_HI_REQ, ST_PTW_REQ,
    )
    mngr_blk = (
      ( int( s.mngr2proc.rdy ) and not int( s.mngr2proc.val ) ) or
      ( int( s.proc2mngr.val ) and not int( s.proc2mngr.rdy ) )
    )
    if st in wait_sts or ( st == ST_EXEC and mngr_blk ):
      inst_s = "#".ljust( 22 )
    elif st in fetch_sts:
      inst_s = " ".ljust( 22 )
    else:
      inst_s = disassemble_inst( int( s.dec_inst ) )[ :22 ].ljust( 22 )
    return f"[({tag}){pc_s}|{inst_s}]"


# Backward-compatible alias for the default reference core
RV64GCLinuxCoreRTL = FsmRV64GCCoreRTL
