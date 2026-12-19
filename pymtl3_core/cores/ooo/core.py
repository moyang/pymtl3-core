"""
========================================================================
rv64gc_linux/cores/ooo/core.py
========================================================================
Configurable superscalar out-of-order (OOO) Linux-capable PyMTL3 RTL
RISC-V RV64GC processor core (`ooo`, default `width = 5`; RV64IMAFDC +
Zicsr + Zifencei + RISC-V Privileged v1.12 M/S/U + Sv39).

Microarchitecture (inspired by UC Berkeley's BOOM / SonicBOOM):
  - Configurable superscalar width `W` (default `W = 5`, supports
    `1 <= W <= 8`): fetches, decodes, renames, dispatches, issues ALU
    operations, and retires up to `W` instructions per clock cycle.
  - Multi-line 128-entry x 8-byte (1 KiB) direct-mapped L1 Instruction
    Cache delivering up to 32 bytes (4 consecutive 8-byte lines within a
    4 KiB page) per cycle across `W` parallel `RvcDecompressorRTL` lanes,
    with store-address coherence snooping, single-cycle `FENCE.I`/
    `SFENCE.VMA` flush, and page-straddling 32-bit RVC fetch support.
  - Dynamic Front-End Branch Prediction Unit (BPU): 64-entry Branch
    Target Buffer (BTB), 64-entry 2-bit GShare Branch History Table
    (BHT) with 6-bit Global History Register (GHR), and 8-entry Return
    Address Stack (RAS), supporting per-lane prediction with speculative
    GHR/RAS snapshotting.
  - Genuine Register Renaming & Reorder Buffer (ROB): 32-entry circular
    ROB, 32-entry Integer Register Alias Table (RAT), and 32-entry
    Floating-Point RAT with full intra-bundle `W`-wide RAW/WAW
    resolution, eliminating WAR and WAW hazards.
  - Out-of-Order Execution Engine: 16-entry age-prioritized Issue Queue
    (IQ) feeding `W` parallel `AluMulDivRTL` ALU/Branch/MulDiv pipes,
    1 out-of-order Load/Store Unit (LSU) with an 8-entry Store Queue
    (SQ), speculative DRAM loads, 1-cycle Store-to-Load Forwarding, and
    non-speculative MMIO protection, plus 1 out-of-order `FpuRTL` pipe.
  - Multi-CDB Wakeup & Eager Branch Misprediction Recovery: up to
    `W + 3` simultaneous Common Data Buses (`W` ALUs + `dmem` load resp
    + store-to-load forward + FPU) wake up waiting IQ entries with zero
    extra cycles. Mispredicted branches squash only strictly younger
    ROB/IQ/SQ entries in EX and reconstruct exact RAT/FRAT state in 1
    cycle.
  - Split Sv39 ITLB (`itlb`) and DTLB (`dtlb`) with shared 3-level
    hardware Page Table Walker (PTW), precise exceptions and interrupts
    at ROB head, hardware misaligned load/store decomposition, and
    serialized RV64A atomics & Privileged v1.12 CSR/system execution.

Conforms to `rv64gc_linux.cores.interface`, compiles with zero Python
fallback blocks (`python_blocks == 0`) under both `CppCompiledPassGroup`
and `RustCompiledPassGroup`, and runs natively under `DefaultPassGroup`.

Author : Moyang Wang (moyangwang@gmail.com)
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

from ...isa.disasm import disassemble_inst_tiny
from ...rtl.alu_mul_div import AluMulDivRTL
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

# QEMU virt physical MMIO region (above BootROM [0x1000..0x10FFF], below DRAM 0x8000_0000)
MMIO_LO = 0x00011000
MMIO_HI = 0x80000000

# ------------------------------------------------------------------------
# Internal Encodings
# ------------------------------------------------------------------------
ROB_SIZE = 32
IQ_SIZE  = 16
SQ_SIZE  = 8

FU_ALU = 0
FU_MEM = 1
FU_FPU = 2

BTB_COND = 0
BTB_JMP  = 1
BTB_CALL = 2
BTB_RET  = 3

PTW_IDLE = 0
PTW_REQ  = 1
PTW_WAIT = 2

DM_NONE      = 0
DM_SPEC_LD   = 1
DM_COMMIT_ST = 2
DM_SPLIT     = 3
DM_AMO_RD    = 4
DM_AMO_WR    = 5
DM_PTW       = 6

HEAD_IDLE        = 0
HEAD_SPLIT_XLATE = 1
HEAD_SPLIT_WAIT  = 2
HEAD_AMO_XLATE   = 3
HEAD_AMO_RD_WAIT = 4
HEAD_AMO_WR_REQ  = 5
HEAD_AMO_WR_WAIT = 6


class OooRV64GCCoreRTL(Component):
  """Configurable W-wide (default W=5) superscalar out-of-order RV64GC core."""

  def construct(s, default_reset_pc=0x00001000, width=5):
    if not isinstance(width, int) or width < 1 or width > 8:
      raise ValueError(f"OOO superscalar width must be an int in [1, 8], got {width!r}")

    s.default_reset_pc = default_reset_pc
    s.width = width
    W = width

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
    # Shared RTL Submodules (W x RVC, W x ALU/MulDiv, FPU, ITLB, DTLB)
    # ------------------------------------------------------------------
    s.rvc  = [RvcDecompressorRTL() for _ in range(W)]
    s.alu  = [AluMulDivRTL() for _ in range(W)]
    s.fpu  = FpuRTL()
    s.itlb = Sv39TlbRTL()
    s.dtlb = Sv39TlbRTL()

    # ------------------------------------------------------------------
    # Architectural Registers & Privilege State
    # ------------------------------------------------------------------
    s.priv    = Wire(Bits2)
    s.arch_pc = Wire(Bits64)
    s.xreg    = [Wire(Bits64) for _ in range(32)]
    s.freg    = [Wire(Bits64) for _ in range(32)]

    s.csr_fcsr          = Wire(Bits32)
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
    s.csr_mip_sw        = Wire(Bits64)
    s.csr_mcycle        = Wire(Bits64)
    s.csr_minstret      = Wire(Bits64)
    s.csr_pmpcfg0       = Wire(Bits64)
    s.csr_pmpcfg2       = Wire(Bits64)
    s.csr_pmpaddr       = [Wire(Bits64) for _ in range(16)]
    s.csr_stvec         = Wire(Bits64)
    s.csr_scounteren    = Wire(Bits64)
    s.csr_sscratch      = Wire(Bits64)
    s.csr_sepc          = Wire(Bits64)
    s.csr_scause        = Wire(Bits64)
    s.csr_stval         = Wire(Bits64)
    s.csr_satp          = Wire(Bits64)
    s.csr_stats_en      = Wire(Bits64)

    s.lr_valid  = Wire(Bits1)
    s.lr_addr   = Wire(Bits64)
    s.wfi_stall = Wire(Bits1)

    # ------------------------------------------------------------------
    # Front-End: Fetch PC, 1 KiB L1 I-Cache (128 x 8 B), BTB, BHT, RAS
    # ------------------------------------------------------------------
    s.fetch_pc      = Wire(Bits64)
    s.if_epoch      = Wire(Bits2)
    s.if_wait_imem  = Wire(Bits1)
    s.if_fill_paddr = Wire(Bits64)
    s.if_hi_pending = Wire(Bits1)
    s.if_lo16       = Wire(Bits16)
    s.if_exc_hold   = Wire(Bits1)

    s.ic_val_lo = Wire(Bits64)
    s.ic_val_hi = Wire(Bits64)
    s.ic_tag    = [Wire(Bits46) for _ in range(128)]  # paddr[10:56]
    s.ic_data   = [Wire(Bits64) for _ in range(128)]

    s.btb_valid  = Wire(Bits64)
    s.btb_tag    = [Wire(Bits57) for _ in range(64)]  # pc[7:64]
    s.btb_target = [Wire(Bits64) for _ in range(64)]
    s.btb_type   = [Wire(Bits2)  for _ in range(64)]
    s.bht        = [Wire(Bits2)  for _ in range(64)]
    s.ghr        = Wire(Bits6)
    s.ras        = [Wire(Bits64) for _ in range(8)]
    s.ras_sp     = Wire(Bits3)

    # Fetch-to-Decode Buffer (holds up to W instructions, compacted at index 0)
    s.f2d_cnt         = Wire(Bits4)
    s.f2d_pc          = [Wire(Bits64) for _ in range(W)]
    s.f2d_raw         = [Wire(Bits32) for _ in range(W)]
    s.f2d_pred_taken  = [Wire(Bits1)  for _ in range(W)]
    s.f2d_pred_target = [Wire(Bits64) for _ in range(W)]
    s.f2d_ghr         = [Wire(Bits6)  for _ in range(W)]
    s.f2d_ras_sp      = [Wire(Bits3)  for _ in range(W)]
    s.f2d_exc         = [Wire(Bits1)  for _ in range(W)]
    s.f2d_exc_cause   = [Wire(Bits6)  for _ in range(W)]
    s.f2d_exc_tval    = [Wire(Bits64) for _ in range(W)]

    for k in range(W):
      s.rvc[k].inst_in //= s.f2d_raw[k]

    # ------------------------------------------------------------------
    # Register Alias Tables (Integer RAT & Floating-Point FRAT)
    # ------------------------------------------------------------------
    s.rat_valid  = [Wire(Bits1) for _ in range(32)]
    s.rat_tag    = [Wire(Bits5) for _ in range(32)]
    s.frat_valid = [Wire(Bits1) for _ in range(32)]
    s.frat_tag   = [Wire(Bits5) for _ in range(32)]

    # ------------------------------------------------------------------
    # 32-Entry Reorder Buffer (ROB)
    # ------------------------------------------------------------------
    s.rob_head      = Wire(Bits5)
    s.rob_tail      = Wire(Bits5)
    s.rob_cnt       = Wire(Bits6)
    s.rob_valid     = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_done      = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_pc        = [Wire(Bits64) for _ in range(ROB_SIZE)]
    s.rob_next_pc   = [Wire(Bits64) for _ in range(ROB_SIZE)]
    s.rob_raw       = [Wire(Bits32) for _ in range(ROB_SIZE)]
    s.rob_is_rvc    = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_rd        = [Wire(Bits5)  for _ in range(ROB_SIZE)]
    s.rob_we_x      = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_we_f      = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_val       = [Wire(Bits64) for _ in range(ROB_SIZE)]
    s.rob_is_store  = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_is_ctrl   = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_is_br     = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_br_type   = [Wire(Bits2)  for _ in range(ROB_SIZE)]
    s.rob_br_taken  = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_ghr       = [Wire(Bits6)  for _ in range(ROB_SIZE)]
    s.rob_ras_sp    = [Wire(Bits3)  for _ in range(ROB_SIZE)]
    s.rob_mis_mem   = [Wire(Bits1)  for _ in range(ROB_SIZE)]  # misaligned load/store handled at head
    s.rob_mem_is_fp = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_mem_size  = [Wire(Bits4)  for _ in range(ROB_SIZE)]
    s.rob_mem_uns   = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_mem_vaddr = [Wire(Bits64) for _ in range(ROB_SIZE)]
    s.rob_mem_wdata = [Wire(Bits64) for _ in range(ROB_SIZE)]
    s.rob_exc       = [Wire(Bits1)  for _ in range(ROB_SIZE)]
    s.rob_exc_cause = [Wire(Bits6)  for _ in range(ROB_SIZE)]
    s.rob_exc_tval  = [Wire(Bits64) for _ in range(ROB_SIZE)]

    # ------------------------------------------------------------------
    # 16-Entry Out-of-Order Unified Issue Queue (IQ)
    # ------------------------------------------------------------------
    s.iq_valid     = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_rob       = [Wire(Bits5)  for _ in range(IQ_SIZE)]
    s.iq_fu        = [Wire(Bits2)  for _ in range(IQ_SIZE)]
    s.iq_pc        = [Wire(Bits64) for _ in range(IQ_SIZE)]
    s.iq_inst_len  = [Wire(Bits64) for _ in range(IQ_SIZE)]
    s.iq_imm       = [Wire(Bits64) for _ in range(IQ_SIZE)]
    s.iq_alu_op    = [Wire(Bits5)  for _ in range(IQ_SIZE)]
    s.iq_alu_a_pc  = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_alu_b_imm = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_is_br     = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_br_f3     = [Wire(Bits3)  for _ in range(IQ_SIZE)]
    s.iq_is_jal    = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_is_jalr   = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_br_type   = [Wire(Bits2)  for _ in range(IQ_SIZE)]
    s.iq_pred_tkn  = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_pred_tgt  = [Wire(Bits64) for _ in range(IQ_SIZE)]
    s.iq_ghr       = [Wire(Bits6)  for _ in range(IQ_SIZE)]
    s.iq_ras_sp    = [Wire(Bits3)  for _ in range(IQ_SIZE)]
    s.iq_is_store  = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_is_fp_mem = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_mem_size  = [Wire(Bits4)  for _ in range(IQ_SIZE)]
    s.iq_mem_uns   = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_sq_idx    = [Wire(Bits3)  for _ in range(IQ_SIZE)]
    s.iq_fpu_op    = [Wire(Bits5)  for _ in range(IQ_SIZE)]
    s.iq_fpu_dbl   = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_fpu_rm    = [Wire(Bits3)  for _ in range(IQ_SIZE)]
    s.iq_s1_rdy    = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_s1_tag    = [Wire(Bits5)  for _ in range(IQ_SIZE)]
    s.iq_s1_val    = [Wire(Bits64) for _ in range(IQ_SIZE)]
    s.iq_s2_rdy    = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_s2_tag    = [Wire(Bits5)  for _ in range(IQ_SIZE)]
    s.iq_s2_val    = [Wire(Bits64) for _ in range(IQ_SIZE)]
    s.iq_s3_rdy    = [Wire(Bits1)  for _ in range(IQ_SIZE)]
    s.iq_s3_tag    = [Wire(Bits5)  for _ in range(IQ_SIZE)]
    s.iq_s3_val    = [Wire(Bits64) for _ in range(IQ_SIZE)]

    # ------------------------------------------------------------------
    # 8-Entry Store Queue (SQ)
    # ------------------------------------------------------------------
    s.sq_head     = Wire(Bits3)
    s.sq_tail     = Wire(Bits3)
    s.sq_cnt      = Wire(Bits4)
    s.sq_valid    = [Wire(Bits1)  for _ in range(SQ_SIZE)]
    s.sq_rob      = [Wire(Bits5)  for _ in range(SQ_SIZE)]
    s.sq_addr_rdy = [Wire(Bits1)  for _ in range(SQ_SIZE)]
    s.sq_vaddr    = [Wire(Bits64) for _ in range(SQ_SIZE)]
    s.sq_paddr    = [Wire(Bits64) for _ in range(SQ_SIZE)]
    s.sq_data     = [Wire(Bits64) for _ in range(SQ_SIZE)]
    s.sq_size     = [Wire(Bits4)  for _ in range(SQ_SIZE)]
    s.sq_mis      = [Wire(Bits1)  for _ in range(SQ_SIZE)]
    s.sq_exc      = [Wire(Bits1)  for _ in range(SQ_SIZE)]

    # ------------------------------------------------------------------
    # In-Flight Execution Tracking (dmem, FPU, PTW, Head Split/AMO)
    # ------------------------------------------------------------------
    s.dmem_owner     = Wire(Bits3)
    s.dmem_ld_rob    = Wire(Bits5)
    s.dmem_ld_vaddr  = Wire(Bits64)
    s.dmem_ld_size   = Wire(Bits4)
    s.dmem_ld_uns    = Wire(Bits1)
    s.dmem_ld_fp     = Wire(Bits1)
    s.dmem_ld_killed = Wire(Bits1)

    s.fpu_busy_ooo = Wire(Bits1)
    s.fpu_rob_r    = Wire(Bits5)
    s.fpu_killed   = Wire(Bits1)

    s.ptw_state    = Wire(Bits2)
    s.ptw_for_dmem = Wire(Bits1)
    s.ptw_killed   = Wire(Bits1)
    s.ptw_rob      = Wire(Bits5)
    s.ptw_is_iq_mem = Wire(Bits1)  # 1 => IQ mem entry, 0 => head split/AMO
    s.ptw_iq_idx   = Wire(Bits4)
    s.ptw_sq_idx   = Wire(Bits3)
    s.ptw_is_st_op = Wire(Bits1)
    s.ptw_vaddr    = Wire(Bits64)
    s.ptw_base     = Wire(Bits64)
    s.ptw_level    = Wire(Bits2)
    s.ptw_kind     = Wire(Bits2)
    s.ptw_eff_priv = Wire(Bits2)

    # Head-serialized engine for misaligned load/store split & RV64A AMO/LR/SC
    s.head_state     = Wire(Bits3)
    s.head_vaddr     = Wire(Bits64)
    s.head_wdata     = Wire(Bits64)
    s.head_rdata_acc = Wire(Bits64)
    s.head_paddr     = Wire(Bits64)
    s.head_size      = Wire(Bits4)
    s.head_byte_idx  = Wire(Bits4)
    s.head_is_store  = Wire(Bits1)
    s.head_is_fp     = Wire(Bits1)
    s.head_is_uns    = Wire(Bits1)
    s.head_is_lr     = Wire(Bits1)
    s.head_is_sc     = Wire(Bits1)
    s.head_is_amo    = Wire(Bits1)
    s.head_amo_op    = Wire(Bits5)
    s.head_is_w32    = Wire(Bits1)
    s.head_rd        = Wire(Bits5)
    s.head_pc        = Wire(Bits64)
    s.head_next_pc   = Wire(Bits64)
    s.head_raw       = Wire(Bits32)
    s.head_is_rvc    = Wire(Bits1)
    s.head_amo_old   = Wire(Bits64)

    # Commit trace registers
    s.commit_r      = Wire(Bits1)
    s.commit_pc_r   = Wire(Bits64)
    s.commit_inst_r = Wire(Bits32)

    # ------------------------------------------------------------------
    # Combinational Internal Wires (Strictly Acyclic DAG)
    # ------------------------------------------------------------------
    s.eff_mstatus = Wire(Bits64)
    s.eff_mip     = Wire(Bits64)
    s.irq_pending = Wire(Bits1)
    s.irq_cause   = Wire(Bits6)

    s.if_va       = Wire(Bits64)
    s.if_mmu_en   = Wire(Bits1)
    s.if_canon_ok = Wire(Bits1)
    s.if_paddr    = Wire(Bits64)
    s.if_tlb_ok   = Wire(Bits1)
    s.if_need_walk = Wire(Bits1)
    s.if_fault    = Wire(Bits1)

    # IQ Selection Outputs
    s.sel_alu_v  = [Wire(Bits1) for _ in range(W)]
    s.sel_alu_iq = [Wire(Bits4) for _ in range(W)]
    s.sel_mem_v  = Wire(Bits1)
    s.sel_mem_iq = Wire(Bits4)
    s.sel_fpu_v  = Wire(Bits1)
    s.sel_fpu_iq = Wire(Bits4)

    # DTLB Lookup Control & Response
    s.mem_cur_va    = Wire(Bits64)
    s.mem_eff_priv  = Wire(Bits2)
    s.mem_is_st_k   = Wire(Bits1)
    s.mem_mmu_en    = Wire(Bits1)
    s.mem_canon_ok  = Wire(Bits1)
    s.mem_paddr     = Wire(Bits64)
    s.mem_tlb_ok    = Wire(Bits1)
    s.mem_need_walk = Wire(Bits1)
    s.mem_fault     = Wire(Bits1)
    s.ptw_pte_addr  = Wire(Bits64)
    s.amo_calc_val  = Wire(Bits64)

    # CDB Broadcasts & Branch Resolution
    s.alu_cdb_v   = [Wire(Bits1)  for _ in range(W)]
    s.alu_cdb_rob = [Wire(Bits5)  for _ in range(W)]
    s.alu_cdb_val = [Wire(Bits64) for _ in range(W)]
    s.alu_br_tkn  = [Wire(Bits1)  for _ in range(W)]
    s.alu_br_tgt  = [Wire(Bits64) for _ in range(W)]
    s.alu_br_misp = [Wire(Bits1)  for _ in range(W)]

    s.br_mispred      = Wire(Bits1)
    s.br_mispred_rob  = Wire(Bits5)
    s.br_mispred_tgt  = Wire(Bits64)
    s.br_mispred_tkn  = Wire(Bits1)
    s.br_mispred_isbr = Wire(Bits1)
    s.br_mispred_type = Wire(Bits2)
    s.br_mispred_ghr  = Wire(Bits6)
    s.br_mispred_rsp  = Wire(Bits3)
    s.br_mispred_link = Wire(Bits64)

    s.lsu_resp_cdb_v   = Wire(Bits1)
    s.lsu_resp_cdb_rob = Wire(Bits5)
    s.lsu_resp_cdb_val = Wire(Bits64)
    s.lsu_resp_exc     = Wire(Bits1)
    s.lsu_resp_exc_c   = Wire(Bits6)
    s.lsu_resp_exc_tv  = Wire(Bits64)

    s.lsu_fwd_cdb_v   = Wire(Bits1)
    s.lsu_fwd_cdb_rob = Wire(Bits5)
    s.lsu_fwd_cdb_val = Wire(Bits64)

    s.fpu_cdb_v   = Wire(Bits1)
    s.fpu_cdb_rob = Wire(Bits5)
    s.fpu_cdb_val = Wire(Bits64)

    # LSU Disambiguation & Issue Decisions
    s.mem_iq_va      = Wire(Bits64)
    s.mem_iq_mis     = Wire(Bits1)
    s.ld_sq_block    = Wire(Bits1)
    s.ld_sq_fwd_hit  = Wire(Bits1)
    s.ld_sq_fwd_val  = Wire(Bits64)
    s.ld_is_mmio     = Wire(Bits1)
    s.ld_can_issue   = Wire(Bits1)
    s.st_agu_fire    = Wire(Bits1)
    s.mem_iq_mis_fire = Wire(Bits1)
    s.mem_iq_flt_fire = Wire(Bits1)
    s.mem_iq_need_ptw = Wire(Bits1)

    # W-Wide Decoded F2D Signals
    s.dec_inst       = [Wire(Bits32) for _ in range(W)]
    s.dec_inst_len   = [Wire(Bits64) for _ in range(W)]
    s.dec_is_rvc     = [Wire(Bits1)  for _ in range(W)]
    s.dec_illegal    = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_serial  = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_nop     = [Wire(Bits1)  for _ in range(W)]
    s.dec_fu         = [Wire(Bits2)  for _ in range(W)]
    s.dec_rs1        = [Wire(Bits5)  for _ in range(W)]
    s.dec_rs2        = [Wire(Bits5)  for _ in range(W)]
    s.dec_rs3        = [Wire(Bits5)  for _ in range(W)]
    s.dec_rd         = [Wire(Bits5)  for _ in range(W)]
    s.dec_use_rs1_x  = [Wire(Bits1)  for _ in range(W)]
    s.dec_use_rs2_x  = [Wire(Bits1)  for _ in range(W)]
    s.dec_use_rs1_f  = [Wire(Bits1)  for _ in range(W)]
    s.dec_use_rs2_f  = [Wire(Bits1)  for _ in range(W)]
    s.dec_use_rs3_f  = [Wire(Bits1)  for _ in range(W)]
    s.dec_imm        = [Wire(Bits64) for _ in range(W)]
    s.dec_alu_op     = [Wire(Bits5)  for _ in range(W)]
    s.dec_alu_a_pc   = [Wire(Bits1)  for _ in range(W)]
    s.dec_alu_b_imm  = [Wire(Bits1)  for _ in range(W)]
    s.dec_we_x       = [Wire(Bits1)  for _ in range(W)]
    s.dec_we_f       = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_br      = [Wire(Bits1)  for _ in range(W)]
    s.dec_br_f3      = [Wire(Bits3)  for _ in range(W)]
    s.dec_is_jal     = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_jalr    = [Wire(Bits1)  for _ in range(W)]
    s.dec_br_type    = [Wire(Bits2)  for _ in range(W)]
    s.dec_is_load    = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_store   = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_fp_mem  = [Wire(Bits1)  for _ in range(W)]
    s.dec_mem_size   = [Wire(Bits4)  for _ in range(W)]
    s.dec_mem_uns    = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_lr      = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_sc      = [Wire(Bits1)  for _ in range(W)]
    s.dec_is_amo     = [Wire(Bits1)  for _ in range(W)]
    s.dec_amo_op     = [Wire(Bits5)  for _ in range(W)]
    s.dec_is_w32     = [Wire(Bits1)  for _ in range(W)]
    s.dec_fpu_op     = [Wire(Bits5)  for _ in range(W)]
    s.dec_fpu_dbl    = [Wire(Bits1)  for _ in range(W)]
    s.dec_fpu_rm     = [Wire(Bits3)  for _ in range(W)]

    s.lane0_csr_rval  = Wire(Bits64)
    s.lane0_csr_valid = Wire(Bits1)

    # Commit & Arbitration Wires
    s.commit_cnt      = Wire(Bits4)
    s.commit_trap     = Wire(Bits1)
    s.commit_trap_c   = Wire(Bits6)
    s.commit_trap_tv  = Wire(Bits64)
    s.commit_trap_epc = Wire(Bits64)
    s.st_head_issue   = Wire(Bits1)
    s.st_head_done    = Wire(Bits1)
    s.head_split_start = Wire(Bits1)
    s.head_sc_fail    = Wire(Bits1)
    s.take_irq        = Wire(Bits1)
    s.exec_serial     = Wire(Bits1)
    s.launch_amo      = Wire(Bits1)
    s.ptw_leaf_ok     = Wire(Bits1)
    s.ptw_leaf_ppn    = Wire(Bits44)
    s.ptw_leaf_flags  = Wire(Bits8)
    s.ptw_start_dmem  = Wire(Bits1)
    s.ptw_start_imem  = Wire(Bits1)
    s.imem_req_fire   = Wire(Bits1)
    s.dmem_req_kind   = Wire(Bits3)

    # ------------------------------------------------------------------
    # Stage 1: Control, IRQ, Age-Ordered OOO Issue Select, & Submodule Drive
    # ------------------------------------------------------------------
    @update
    def up_ctrl_and_issue():
      # Effective mstatus & mip
      sd = b64(1) if s.csr_mstatus[13:15] == b2(3) else b64(0)
      eff_ms = (s.csr_mstatus & b64(0x7FFFFFFFFFFFFFFF)) | (sd << b64(63)) | b64(MSTATUS_FIXED_HI)
      s.eff_mstatus @= eff_ms

      hw_mip = (
          (zext(s.meip, 64) << b64(11))
          | (zext(s.seip, 64) << b64(9))
          | (zext(s.mtip, 64) << b64(7))
          | (zext(s.msip, 64) << b64(3))
      )
      mip = s.csr_mip_sw | hw_mip
      s.eff_mip @= mip

      pend   = mip & s.csr_mie
      m_pend = pend & (~s.csr_mideleg)
      s_pend = pend & s.csr_mideleg

      m_en = (s.priv != b2(PRIV_M)) | (eff_ms[3:4] == b1(1))
      s_en = (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (eff_ms[1:2] == b1(1)))

      take_m = m_pend if m_en else b64(0)
      take_s = s_pend if s_en else b64(0)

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

      # ITLB lookup drive
      if_va = (s.fetch_pc + b64(2)) if s.if_hi_pending == b1(1) else s.fetch_pc
      s.if_va @= if_va
      s.itlb.lookup_vpn  @= if_va[12:39]
      s.itlb.lookup_asid @= s.csr_satp[44:60]
      satp_sv39 = s.csr_satp[60:64] == b4(SATP_MODE_SV39)
      s.if_mmu_en   @= satp_sv39 & (s.priv != b2(PRIV_M))
      if_hi = if_va[38:64]
      s.if_canon_ok @= (if_hi == b26(0)) | (if_hi == b26(0x3FFFFFF))

      # PTW PTE physical address
      if s.ptw_level == b2(2):
        vpn_sel = s.ptw_vaddr[30:39]
      elif s.ptw_level == b2(1):
        vpn_sel = s.ptw_vaddr[21:30]
      else:
        vpn_sel = s.ptw_vaddr[12:21]
      s.ptw_pte_addr @= s.ptw_base + (zext(vpn_sel, 64) << b64(3))

      # ----------------------------------------------------------------
      # Age-Ordered Out-of-Order IQ Selection
      # ----------------------------------------------------------------
      claimed_alu = b16(0)
      for p in range(W):
        best_v   = b1(0)
        best_idx = b4(0)
        best_age = b5(31)
        for i in range(IQ_SIZE):
          c_bit = trunc(claimed_alu >> b16(i), 1)
          rdy_i = s.iq_valid[i] & (s.iq_fu[i] == b2(FU_ALU)) & s.iq_s1_rdy[i] & s.iq_s2_rdy[i] & (~c_bit)
          if rdy_i == b1(1):
            age_i = s.iq_rob[i] - s.rob_head
            if (best_v == b1(0)) | (age_i < best_age):
              best_v   = b1(1)
              best_idx = b4(i)
              best_age = age_i
        s.sel_alu_v[p]  @= best_v
        s.sel_alu_iq[p] @= best_idx
        if best_v == b1(1):
          claimed_alu = claimed_alu | (b16(1) << zext(best_idx, 16))
          s.alu[p].op @= s.iq_alu_op[best_idx]
          s.alu[p].a  @= s.iq_pc[best_idx] if s.iq_alu_a_pc[best_idx] == b1(1) else s.iq_s1_val[best_idx]
          s.alu[p].b  @= s.iq_imm[best_idx] if s.iq_alu_b_imm[best_idx] == b1(1) else s.iq_s2_val[best_idx]
        else:
          s.alu[p].op @= b5(ALU_ADD)
          s.alu[p].a  @= b64(0)
          s.alu[p].b  @= b64(0)

      # Select oldest ready Memory IQ entry (Load or Store-AGU)
      # Prioritize Store-AGUs if a Load is blocked by an unresolved older store!
      mem_v   = b1(0)
      mem_idx = b4(0)
      mem_age = b5(31)
      # Check whether the oldest unresolved store in SQ blocks younger loads
      has_unr_st = b1(0)
      oldest_unr_st_age = b5(31)
      for j in range(SQ_SIZE):
        if s.sq_valid[j] & (~s.sq_addr_rdy[j]):
          sage = s.sq_rob[j] - s.rob_head
          if (has_unr_st == b1(0)) | (sage < oldest_unr_st_age):
            has_unr_st        = b1(1)
            oldest_unr_st_age = sage

      for i in range(IQ_SIZE):
        rdy_m = s.iq_valid[i] & (s.iq_fu[i] == b2(FU_MEM)) & s.iq_s1_rdy[i] & s.iq_s2_rdy[i]
        if rdy_m == b1(1):
          age_i = s.iq_rob[i] - s.rob_head
          # Skip loads strictly younger than an unresolved older store so Store-AGUs run first!
          blocked_by_unr = (~s.iq_is_store[i]) & has_unr_st & (age_i > oldest_unr_st_age)
          if blocked_by_unr == b1(0):
            if (mem_v == b1(0)) | (age_i < mem_age):
              mem_v   = b1(1)
              mem_idx = b4(i)
              mem_age = age_i
      s.sel_mem_v  @= mem_v
      s.sel_mem_iq @= mem_idx

      # Select oldest ready FPU IQ entry (when FPU not busy)
      fpu_v   = b1(0)
      fpu_idx = b4(0)
      fpu_age = b5(31)
      if s.fpu_busy_ooo == b1(0):
        for i in range(IQ_SIZE):
          rdy_f = s.iq_valid[i] & (s.iq_fu[i] == b2(FU_FPU)) & s.iq_s1_rdy[i] & s.iq_s2_rdy[i] & s.iq_s3_rdy[i]
          if rdy_f == b1(1):
            age_i = s.iq_rob[i] - s.rob_head
            if (fpu_v == b1(0)) | (age_i < fpu_age):
              fpu_v   = b1(1)
              fpu_idx = b4(i)
              fpu_age = age_i
      s.sel_fpu_v  @= fpu_v
      s.sel_fpu_iq @= fpu_idx

      if fpu_v == b1(1):
        s.fpu.req_val   @= b1(1)
        s.fpu.op        @= s.iq_fpu_op[fpu_idx]
        s.fpu.is_double @= s.iq_fpu_dbl[fpu_idx]
        s.fpu.rm        @= s.iq_fpu_rm[fpu_idx]
        s.fpu.a         @= s.iq_s1_val[fpu_idx]
        s.fpu.b         @= s.iq_s2_val[fpu_idx]
        s.fpu.c         @= s.iq_s3_val[fpu_idx]
      else:
        s.fpu.req_val   @= b1(0)
        s.fpu.op        @= b5(FPU_ADD)
        s.fpu.is_double @= b1(1)
        s.fpu.rm        @= b3(0)
        s.fpu.a         @= b64(0)
        s.fpu.b         @= b64(0)
        s.fpu.c         @= b64(0)

      # Drive DTLB lookup (head split/AMO has priority over IQ memory entry)
      iq_va = s.iq_s1_val[mem_idx] + s.iq_imm[mem_idx]
      s.mem_iq_va @= iq_va
      if s.head_state == b3(HEAD_SPLIT_XLATE):
        dva   = s.head_vaddr + zext(s.head_byte_idx, 64)
        d_stk = s.head_is_store
      elif s.head_state == b3(HEAD_AMO_XLATE):
        dva   = s.head_vaddr
        d_stk = s.head_is_sc | s.head_is_amo
      else:
        dva   = iq_va
        d_stk = s.iq_is_store[mem_idx] if mem_v == b1(1) else b1(0)

      if (s.priv == b2(PRIV_M)) & (eff_ms[17:18] == b1(1)):
        m_epriv = eff_ms[11:13]
      else:
        m_epriv = s.priv

      s.mem_cur_va   @= dva
      s.mem_eff_priv @= m_epriv
      s.mem_is_st_k  @= d_stk
      s.dtlb.lookup_vpn  @= dva[12:39]
      s.dtlb.lookup_asid @= s.csr_satp[44:60]
      s.mem_mmu_en   @= satp_sv39 & (m_epriv != b2(PRIV_M))
      dhi = dva[38:64]
      s.mem_canon_ok @= (dhi == b26(0)) | (dhi == b26(0x3FFFFFF))

    # ------------------------------------------------------------------
    # Stage 2: MMU Resp, Branch Resolution, CDBs, SQ Disambig, W-Wide Decode & Commit
    # ------------------------------------------------------------------
    @update
    def up_exec_mmu_and_decode():
      eff_ms  = s.eff_mstatus
      sum_bit = eff_ms[18:19]
      mxr_bit = eff_ms[19:20]

      # --- ITLB response ---
      ifl = s.itlb.hit_flags
      i_priv_ok = (ifl[4:5] == b1(1)) if s.priv == b2(PRIV_U) else (ifl[4:5] == b1(0))
      i_perm_ok = i_priv_ok & (ifl[3:4] == b1(1)) & (ifl[6:7] == b1(1))
      if s.if_mmu_en == b1(0):
        s.if_paddr     @= s.if_va
        s.if_tlb_ok    @= b1(1)
        s.if_need_walk @= b1(0)
        s.if_fault     @= b1(0)
      elif s.if_canon_ok == b1(0):
        s.if_paddr     @= b64(0)
        s.if_tlb_ok    @= b1(0)
        s.if_need_walk @= b1(0)
        s.if_fault     @= b1(1)
      elif s.itlb.hit == b1(1):
        if s.itlb.hit_level == b2(0):
          ipa = concat(b8(0), s.itlb.hit_ppn, s.if_va[0:12])
        elif s.itlb.hit_level == b2(1):
          ipa = concat(b8(0), s.itlb.hit_ppn[9:44], s.if_va[0:21])
        else:
          ipa = concat(b8(0), s.itlb.hit_ppn[18:44], s.if_va[0:30])
        s.if_paddr @= ipa
        if i_perm_ok == b1(1):
          s.if_tlb_ok    @= b1(1)
          s.if_need_walk @= b1(0)
          s.if_fault     @= b1(0)
        else:
          s.if_tlb_ok    @= b1(0)
          s.if_need_walk @= b1(1)
          s.if_fault     @= b1(0)
      else:
        s.if_paddr     @= b64(0)
        s.if_tlb_ok    @= b1(0)
        s.if_need_walk @= b1(1)
        s.if_fault     @= b1(0)

      # --- DTLB response ---
      dfl = s.dtlb.hit_flags
      if s.mem_eff_priv == b2(PRIV_U):
        d_priv_ok = dfl[4:5] == b1(1)
      else:
        d_priv_ok = (dfl[4:5] == b1(0)) | (sum_bit == b1(1))
      if s.mem_is_st_k == b1(1):
        d_rwx_ok = dfl[2:3] == b1(1)
        d_ad_ok  = (dfl[6:7] == b1(1)) & (dfl[7:8] == b1(1))
      else:
        d_rwx_ok = (dfl[1:2] == b1(1)) | ((mxr_bit == b1(1)) & (dfl[3:4] == b1(1)))
        d_ad_ok  = dfl[6:7] == b1(1)
      d_perm_ok = d_priv_ok & d_rwx_ok & d_ad_ok

      if s.mem_mmu_en == b1(0):
        s.mem_paddr     @= s.mem_cur_va
        s.mem_tlb_ok    @= b1(1)
        s.mem_need_walk @= b1(0)
        s.mem_fault     @= b1(0)
      elif s.mem_canon_ok == b1(0):
        s.mem_paddr     @= b64(0)
        s.mem_tlb_ok    @= b1(0)
        s.mem_need_walk @= b1(0)
        s.mem_fault     @= b1(1)
      elif s.dtlb.hit == b1(1):
        if s.dtlb.hit_level == b2(0):
          dpa = concat(b8(0), s.dtlb.hit_ppn, s.mem_cur_va[0:12])
        elif s.dtlb.hit_level == b2(1):
          dpa = concat(b8(0), s.dtlb.hit_ppn[9:44], s.mem_cur_va[0:21])
        else:
          dpa = concat(b8(0), s.dtlb.hit_ppn[18:44], s.mem_cur_va[0:30])
        s.mem_paddr @= dpa
        if d_perm_ok == b1(1):
          s.mem_tlb_ok    @= b1(1)
          s.mem_need_walk @= b1(0)
          s.mem_fault     @= b1(0)
        else:
          s.mem_tlb_ok    @= b1(0)
          s.mem_need_walk @= b1(1)
          s.mem_fault     @= b1(0)
      else:
        s.mem_paddr     @= b64(0)
        s.mem_tlb_ok    @= b1(0)
        s.mem_need_walk @= b1(1)
        s.mem_fault     @= b1(0)

      # --- AMO ALU ---
      old_v = s.head_amo_old
      src_v = s.head_wdata
      aop   = s.head_amo_op
      is_w  = s.head_is_w32
      ares  = b64(0)
      if is_w == b1(1):
        a32   = trunc(old_v, 32)
        b32_v = trunc(src_v, 32)
        a_neg = a32[31:32]
        b_neg = b32_v[31:32]
        if a_neg != b_neg:
          slt_w = b1(1) if a_neg == b1(1) else b1(0)
        else:
          slt_w = b1(1) if a32 < b32_v else b1(0)
        ult_w = b1(1) if a32 < b32_v else b1(0)
        wres = b32(0)
        if   aop == b5(AMO_SWAP): wres = b32_v
        elif aop == b5(AMO_ADD):  wres = a32 + b32_v
        elif aop == b5(AMO_XOR):  wres = a32 ^ b32_v
        elif aop == b5(AMO_AND):  wres = a32 & b32_v
        elif aop == b5(AMO_OR):   wres = a32 | b32_v
        elif aop == b5(AMO_MIN):  wres = a32 if slt_w == b1(1) else b32_v
        elif aop == b5(AMO_MAX):  wres = b32_v if slt_w == b1(1) else a32
        elif aop == b5(AMO_MINU): wres = a32 if ult_w == b1(1) else b32_v
        else:                     wres = b32_v if ult_w == b1(1) else a32
        ares = zext(wres, 64)
      else:
        a_neg = old_v[63:64]
        b_neg = src_v[63:64]
        if a_neg != b_neg:
          slt_d = b1(1) if a_neg == b1(1) else b1(0)
        else:
          slt_d = b1(1) if old_v < src_v else b1(0)
        ult_d = b1(1) if old_v < src_v else b1(0)
        if   aop == b5(AMO_SWAP): ares = src_v
        elif aop == b5(AMO_ADD):  ares = old_v + src_v
        elif aop == b5(AMO_XOR):  ares = old_v ^ src_v
        elif aop == b5(AMO_AND):  ares = old_v & src_v
        elif aop == b5(AMO_OR):   ares = old_v | src_v
        elif aop == b5(AMO_MIN):  ares = old_v if slt_d == b1(1) else src_v
        elif aop == b5(AMO_MAX):  ares = src_v if slt_d == b1(1) else old_v
        elif aop == b5(AMO_MINU): ares = old_v if ult_d == b1(1) else src_v
        else:                     ares = src_v if ult_d == b1(1) else old_v
      s.amo_calc_val @= ares

      # ----------------------------------------------------------------
      # W Parallel ALU CDBs & Out-of-Order Branch Resolution
      # ----------------------------------------------------------------
      misp_any  = b1(0)
      misp_age  = b5(31)
      misp_rob  = b5(0)
      misp_tgt  = b64(0)
      misp_tkn  = b1(0)
      misp_isbr = b1(0)
      misp_type = b2(0)
      misp_ghr  = b6(0)
      misp_rsp  = b3(0)
      misp_link = b64(0)

      for p in range(W):
        if s.sel_alu_v[p] == b1(1):
          qi   = s.sel_alu_iq[p]
          r1   = s.iq_s1_val[qi]
          r2   = s.iq_s2_val[qi]
          pc_i = s.iq_pc[qi]
          ln_i = s.iq_inst_len[qi]
          im_i = s.iq_imm[qi]
          seq  = pc_i + ln_i

          an = r1[63:64]
          bn = r2[63:64]
          if an != bn:
            slt = b1(1) if an == b1(1) else b1(0)
          else:
            slt = b1(1) if r1 < r2 else b1(0)
          ult = b1(1) if r1 < r2 else b1(0)

          f3 = s.iq_br_f3[qi]
          bc = b1(0)
          if   f3 == b3(0): bc = b1(1) if r1 == r2 else b1(0)
          elif f3 == b3(1): bc = b1(1) if r1 != r2 else b1(0)
          elif f3 == b3(4): bc = slt
          elif f3 == b3(5): bc = ~slt
          elif f3 == b3(6): bc = ult
          elif f3 == b3(7): bc = ~ult

          if s.iq_is_jal[qi] == b1(1):
            atkn = b1(1)
            atgt = pc_i + im_i
            res  = seq
          elif s.iq_is_jalr[qi] == b1(1):
            atkn = b1(1)
            atgt = (r1 + im_i) & b64(0xFFFFFFFFFFFFFFFE)
            res  = seq
          elif s.iq_is_br[qi] == b1(1):
            atkn = bc
            atgt = (pc_i + im_i) if bc == b1(1) else seq
            res  = b64(0)
          else:
            atkn = b1(0)
            atgt = seq
            res  = s.alu[p].out

          mp = (atkn != s.iq_pred_tkn[qi]) | ((atkn == b1(1)) & (atgt != s.iq_pred_tgt[qi]))
          s.alu_cdb_v[p]   @= b1(1)
          s.alu_cdb_rob[p] @= s.iq_rob[qi]
          s.alu_cdb_val[p] @= res
          s.alu_br_tkn[p]  @= atkn
          s.alu_br_tgt[p]  @= atgt
          s.alu_br_misp[p] @= mp

          if mp == b1(1):
            age_p = s.iq_rob[qi] - s.rob_head
            if (misp_any == b1(0)) | (age_p < misp_age):
              misp_any  = b1(1)
              misp_age  = age_p
              misp_rob  = s.iq_rob[qi]
              misp_tgt  = atgt
              misp_tkn  = atkn
              misp_isbr = s.iq_is_br[qi]
              misp_type = s.iq_br_type[qi]
              misp_ghr  = s.iq_ghr[qi]
              misp_rsp  = s.iq_ras_sp[qi]
              misp_link = seq
        else:
          s.alu_cdb_v[p]   @= b1(0)
          s.alu_cdb_rob[p] @= b5(0)
          s.alu_cdb_val[p] @= b64(0)
          s.alu_br_tkn[p]  @= b1(0)
          s.alu_br_tgt[p]  @= b64(0)
          s.alu_br_misp[p] @= b1(0)

      s.br_mispred      @= misp_any
      s.br_mispred_rob  @= misp_rob
      s.br_mispred_tgt  @= misp_tgt
      s.br_mispred_tkn  @= misp_tkn
      s.br_mispred_isbr @= misp_isbr
      s.br_mispred_type @= misp_type
      s.br_mispred_ghr  @= misp_ghr
      s.br_mispred_rsp  @= misp_rsp
      s.br_mispred_link @= misp_link

      # ----------------------------------------------------------------
      # Returning Speculative Load CDB (`lsu_resp_cdb`) & FPU CDB (`fpu_cdb`)
      # ----------------------------------------------------------------
      lr_v   = b1(0)
      lr_rob = s.dmem_ld_rob
      lr_val = b64(0)
      lr_exc = b1(0)
      lr_ec  = b6(0)
      lr_etv = s.dmem_ld_vaddr

      if (s.dmem_owner == b3(DM_SPEC_LD)) & s.dmem.resp.val & (~s.dmem_ld_killed):
        if s.dmem.resp.msg.test != b2(0):
          lr_exc = b1(1)
          lr_ec  = b6(CAUSE_LOAD_ACCESS_FAULT)
        else:
          lr_v  = b1(1)
          raw_d = s.dmem.resp.msg.data
          if s.dmem_ld_fp == b1(1):
            if s.dmem_ld_size == b4(4):
              lr_val = b64(NAN_BOX_PREFIX) | zext(trunc(raw_d, 32), 64)
            else:
              lr_val = raw_d
          else:
            if s.dmem_ld_size == b4(1):
              lr_val = concat(b56(0), raw_d[0:8]) if s.dmem_ld_uns else sext(raw_d[0:8], 64)
            elif s.dmem_ld_size == b4(2):
              lr_val = concat(b48(0), raw_d[0:16]) if s.dmem_ld_uns else sext(raw_d[0:16], 64)
            elif s.dmem_ld_size == b4(4):
              lr_val = concat(b32(0), raw_d[0:32]) if s.dmem_ld_uns else sext(raw_d[0:32], 64)
            else:
              lr_val = raw_d

      s.lsu_resp_cdb_v   @= lr_v
      s.lsu_resp_cdb_rob @= lr_rob
      s.lsu_resp_cdb_val @= lr_val
      s.lsu_resp_exc     @= lr_exc
      s.lsu_resp_exc_c   @= lr_ec
      s.lsu_resp_exc_tv  @= lr_etv

      fc_v   = b1(0)
      fc_rob = b5(0)
      fc_val = s.fpu.out
      if s.fpu_busy_ooo == b1(1):
        if s.fpu.resp_val & (~s.fpu_killed):
          fc_v   = b1(1)
          fc_rob = s.fpu_rob_r
      elif (s.sel_fpu_v == b1(1)) & s.fpu.resp_val:
        fc_v   = b1(1)
        fc_rob = s.iq_rob[s.sel_fpu_iq]

      s.fpu_cdb_v   @= fc_v
      s.fpu_cdb_rob @= fc_rob
      s.fpu_cdb_val @= fc_val

      # ----------------------------------------------------------------
      # Out-of-Order LSU Disambiguation & Store-to-Load Forwarding
      # ----------------------------------------------------------------
      miq     = s.sel_mem_iq
      iq_m_ok = s.sel_mem_v & (s.head_state == b3(HEAD_IDLE)) & (s.ptw_state == b2(PTW_IDLE))
      m_sz    = s.iq_mem_size[miq]
      m_va    = s.mem_iq_va
      m_mis   = b1(0)
      if   m_sz == b4(2): m_mis = m_va[0:1] != b1(0)
      elif m_sz == b4(4): m_mis = m_va[0:2] != b2(0)
      elif m_sz == b4(8): m_mis = m_va[0:3] != b3(0)
      s.mem_iq_mis @= m_mis

      m_is_st = s.iq_is_store[miq]
      m_rob   = s.iq_rob[miq]
      m_age   = m_rob - s.rob_head
      m_pa    = s.mem_paddr
      is_mmio = (m_pa >= b64(MMIO_LO)) & (m_pa < b64(MMIO_HI))
      s.ld_is_mmio @= is_mmio

      # Check older entries in the 8-entry Store Queue (in program order from sq_head)
      sq_blk     = b1(0)
      sq_fwd     = b1(0)
      sq_fwd_raw = b64(0)
      if iq_m_ok & (~m_is_st) & (~m_mis) & s.mem_tlb_ok:
        for k in range(SQ_SIZE):
          if b4(k) < s.sq_cnt:
            si = s.sq_head + b3(k)
            if s.sq_valid[si] == b1(1):
              sage = s.sq_rob[si] - s.rob_head
              if sage < m_age:
                if s.sq_addr_rdy[si] == b1(0):
                  sq_blk = b1(1)
                elif s.sq_mis[si] | s.sq_exc[si]:
                  sq_blk = b1(1)
                elif (s.sq_paddr[si] & b64(0xFFFFFFFFFFFFFFF8)) == (m_pa & b64(0xFFFFFFFFFFFFFFF8)):
                  if (s.sq_paddr[si] == m_pa) & (s.sq_size[si] >= m_sz) & (~is_mmio):
                    sq_fwd     = b1(1)
                    sq_fwd_raw = s.sq_data[si]
                    sq_blk     = b1(0)  # younger matching store overrides older overlap
                  else:
                    sq_blk = b1(1)
                    sq_fwd = b1(0)

      # Format store-to-load forwarded data
      fwd_fmt = sq_fwd_raw
      if s.iq_is_fp_mem[miq] == b1(1):
        if m_sz == b4(4):
          fwd_fmt = b64(NAN_BOX_PREFIX) | zext(trunc(sq_fwd_raw, 32), 64)
      else:
        if m_sz == b4(1):
          fwd_fmt = concat(b56(0), sq_fwd_raw[0:8]) if s.iq_mem_uns[miq] else sext(sq_fwd_raw[0:8], 64)
        elif m_sz == b4(2):
          fwd_fmt = concat(b48(0), sq_fwd_raw[0:16]) if s.iq_mem_uns[miq] else sext(sq_fwd_raw[0:16], 64)
        elif m_sz == b4(4):
          fwd_fmt = concat(b32(0), sq_fwd_raw[0:32]) if s.iq_mem_uns[miq] else sext(sq_fwd_raw[0:32], 64)

      s.ld_sq_block    @= sq_blk
      s.ld_sq_fwd_hit  @= iq_m_ok & (~m_is_st) & (~m_mis) & s.mem_tlb_ok & (~sq_blk) & sq_fwd
      s.ld_sq_fwd_val  @= fwd_fmt
      s.lsu_fwd_cdb_v   @= s.ld_sq_fwd_hit
      s.lsu_fwd_cdb_rob @= m_rob
      s.lsu_fwd_cdb_val @= fwd_fmt

      s.mem_iq_mis_fire @= iq_m_ok & m_mis
      s.mem_iq_flt_fire @= iq_m_ok & (~m_mis) & s.mem_fault
      s.mem_iq_need_ptw @= iq_m_ok & (~m_mis) & (~s.mem_fault) & s.mem_need_walk
      s.st_agu_fire     @= iq_m_ok & m_is_st & (~m_mis) & s.mem_tlb_ok
      s.ld_can_issue    @= iq_m_ok & (~m_is_st) & (~m_mis) & s.mem_tlb_ok & (~sq_blk) & (~sq_fwd) & ((~is_mmio) | (m_rob == s.rob_head))

      # ----------------------------------------------------------------
      # W-Wide Decode of F2D Lanes (and Lane 0 CSR Read)
      # ----------------------------------------------------------------
      fs_on = s.csr_mstatus[13:15] != b2(0)

      for k in range(W):
        inst   = s.rvc[k].inst_out
        is_rvc = s.rvc[k].is_compressed
        ilen   = b64(2) if is_rvc else b64(4)
        opcode = inst[0:7]
        rd     = inst[7:12]
        funct3 = inst[12:15]
        rs1    = inst[15:20]
        rs2    = inst[20:25]
        funct7 = inst[25:32]
        rs3    = inst[27:32]

        imm_i = sext(inst[20:32], 64)
        imm_s = sext(concat(inst[25:32], inst[7:12]), 64)
        imm_b = sext(concat(inst[31:32], inst[7:8], inst[25:31], inst[8:12], b1(0)), 64)
        imm_u = sext(concat(inst[12:32], b12(0)), 64)
        imm_j = sext(concat(inst[31:32], inst[12:20], inst[20:21], inst[21:31], b1(0)), 64)

        ill       = s.rvc[k].illegal
        serial    = s.f2d_exc[k] | s.rvc[k].illegal
        is_nop    = b1(0)
        fu        = b2(FU_ALU)
        u_rs1_x   = b1(0)
        u_rs2_x   = b1(0)
        u_rs1_f   = b1(0)
        u_rs2_f   = b1(0)
        u_rs3_f   = b1(0)
        imm       = b64(0)
        alu_op    = b5(ALU_ADD)
        alu_a_pc  = b1(0)
        alu_b_imm = b1(0)
        we_x      = b1(0)
        we_f      = b1(0)
        is_br     = b1(0)
        is_jal    = b1(0)
        is_jalr   = b1(0)
        br_type   = b2(BTB_COND)
        is_ld     = b1(0)
        is_st     = b1(0)
        is_fp_mem = b1(0)
        mem_sz    = b4(8)
        mem_uns   = b1(0)
        is_lr     = b1(0)
        is_sc     = b1(0)
        is_amo    = b1(0)
        amo_op    = b5(0)
        is_w32    = b1(0)
        fpu_op    = b5(FPU_ADD)
        fmt2      = inst[25:27]
        fpu_dbl   = b1(1) if fmt2 == b2(1) else b1(0)
        eff_rm    = s.csr_fcsr[5:8] if funct3 == b3(7) else funct3

        if (s.f2d_exc[k] == b1(0)) & (s.rvc[k].illegal == b1(0)):
          if opcode == b7(OP_LUI):
            alu_op = b5(ALU_PASS_B); alu_b_imm = b1(1); imm = imm_u; we_x = b1(1)
          elif opcode == b7(OP_AUIPC):
            alu_op = b5(ALU_ADD); alu_a_pc = b1(1); alu_b_imm = b1(1); imm = imm_u; we_x = b1(1)
          elif opcode == b7(OP_OP_IMM):
            u_rs1_x = b1(1); alu_b_imm = b1(1); imm = imm_i; we_x = b1(1)
            if   funct3 == b3(0): alu_op = b5(ALU_ADD)
            elif funct3 == b3(1):
              alu_op = b5(ALU_SLL)
              if inst[26:32] != b6(0): ill = b1(1)
            elif funct3 == b3(2): alu_op = b5(ALU_SLT)
            elif funct3 == b3(3): alu_op = b5(ALU_SLTU)
            elif funct3 == b3(4): alu_op = b5(ALU_XOR)
            elif funct3 == b3(5):
              alu_op = b5(ALU_SRA) if inst[30:31] == b1(1) else b5(ALU_SRL)
              if (inst[26:32] != b6(0)) & (inst[26:32] != b6(0x10)): ill = b1(1)
            elif funct3 == b3(6): alu_op = b5(ALU_OR)
            else:                 alu_op = b5(ALU_AND)
          elif opcode == b7(OP_OP_IMM_32):
            u_rs1_x = b1(1); alu_b_imm = b1(1); imm = imm_i; we_x = b1(1)
            if   funct3 == b3(0): alu_op = b5(ALU_ADDW)
            elif funct3 == b3(1):
              alu_op = b5(ALU_SLLW)
              if funct7 != b7(0): ill = b1(1)
            elif funct3 == b3(5):
              alu_op = b5(ALU_SRAW) if inst[30:31] == b1(1) else b5(ALU_SRLW)
              if (funct7 != b7(0)) & (funct7 != b7(0x20)): ill = b1(1)
            else:
              ill = b1(1)
          elif opcode == b7(OP_OP):
            u_rs1_x = b1(1); u_rs2_x = b1(1); we_x = b1(1)
            if funct7 == b7(0x01):
              if   funct3 == b3(0): alu_op = b5(ALU_MUL)
              elif funct3 == b3(1): alu_op = b5(ALU_MULH)
              elif funct3 == b3(2): alu_op = b5(ALU_MULHSU)
              elif funct3 == b3(3): alu_op = b5(ALU_MULHU)
              elif funct3 == b3(4): alu_op = b5(ALU_DIV)
              elif funct3 == b3(5): alu_op = b5(ALU_DIVU)
              elif funct3 == b3(6): alu_op = b5(ALU_REM)
              else:                 alu_op = b5(ALU_REMU)
            elif funct7 == b7(0x00):
              if   funct3 == b3(0): alu_op = b5(ALU_ADD)
              elif funct3 == b3(1): alu_op = b5(ALU_SLL)
              elif funct3 == b3(2): alu_op = b5(ALU_SLT)
              elif funct3 == b3(3): alu_op = b5(ALU_SLTU)
              elif funct3 == b3(4): alu_op = b5(ALU_XOR)
              elif funct3 == b3(5): alu_op = b5(ALU_SRL)
              elif funct3 == b3(6): alu_op = b5(ALU_OR)
              else:                 alu_op = b5(ALU_AND)
            elif (funct7 == b7(0x20)) & ((funct3 == b3(0)) | (funct3 == b3(5))):
              alu_op = b5(ALU_SUB) if funct3 == b3(0) else b5(ALU_SRA)
            else:
              ill = b1(1)
          elif opcode == b7(OP_OP_32):
            u_rs1_x = b1(1); u_rs2_x = b1(1); we_x = b1(1)
            if funct7 == b7(0x01):
              if   funct3 == b3(0): alu_op = b5(ALU_MULW)
              elif funct3 == b3(4): alu_op = b5(ALU_DIVW)
              elif funct3 == b3(5): alu_op = b5(ALU_DIVUW)
              elif funct3 == b3(6): alu_op = b5(ALU_REMW)
              elif funct3 == b3(7): alu_op = b5(ALU_REMUW)
              else:                 ill = b1(1)
            elif funct7 == b7(0x00):
              if   funct3 == b3(0): alu_op = b5(ALU_ADDW)
              elif funct3 == b3(1): alu_op = b5(ALU_SLLW)
              elif funct3 == b3(5): alu_op = b5(ALU_SRLW)
              else:                 ill = b1(1)
            elif (funct7 == b7(0x20)) & ((funct3 == b3(0)) | (funct3 == b3(5))):
              alu_op = b5(ALU_SUBW) if funct3 == b3(0) else b5(ALU_SRAW)
            else:
              ill = b1(1)
          elif opcode == b7(OP_BRANCH):
            if (funct3 == b3(2)) | (funct3 == b3(3)):
              ill = b1(1)
            else:
              u_rs1_x = b1(1); u_rs2_x = b1(1); is_br = b1(1); imm = imm_b; br_type = b2(BTB_COND)
          elif opcode == b7(OP_JAL):
            is_jal = b1(1); imm = imm_j; we_x = b1(1)
            br_type = b2(BTB_CALL) if ((rd == b5(1)) | (rd == b5(5))) else b2(BTB_JMP)
          elif opcode == b7(OP_JALR):
            if funct3 != b3(0):
              ill = b1(1)
            else:
              u_rs1_x = b1(1); is_jalr = b1(1); imm = imm_i; we_x = b1(1)
              is_rd_link  = (rd == b5(1)) | (rd == b5(5))
              is_rs1_link = (rs1 == b5(1)) | (rs1 == b5(5))
              if is_rd_link:    br_type = b2(BTB_CALL)
              elif is_rs1_link: br_type = b2(BTB_RET)
              else:             br_type = b2(BTB_JMP)
          elif (opcode == b7(OP_LOAD)) | (opcode == b7(OP_LOAD_FP)):
            is_fp = opcode == b7(OP_LOAD_FP)
            if is_fp: ld_ok = fs_on & ((funct3 == b3(2)) | (funct3 == b3(3)))
            else:     ld_ok = funct3 != b3(7)
            if ld_ok == b1(0):
              ill = b1(1)
            else:
              fu = b2(FU_MEM); u_rs1_x = b1(1); imm = imm_i
              is_ld = b1(1); is_fp_mem = b1(1) if is_fp else b1(0)
              we_f = b1(1) if is_fp else b1(0)
              we_x = b1(0) if is_fp else b1(1)
              mem_uns = funct3[2:3]
              if   funct3[0:2] == b2(0): mem_sz = b4(1)
              elif funct3[0:2] == b2(1): mem_sz = b4(2)
              elif funct3[0:2] == b2(2): mem_sz = b4(4)
              else:                      mem_sz = b4(8)
          elif (opcode == b7(OP_STORE)) | (opcode == b7(OP_STORE_FP)):
            is_fp = opcode == b7(OP_STORE_FP)
            if is_fp: st_ok = fs_on & ((funct3 == b3(2)) | (funct3 == b3(3)))
            else:     st_ok = funct3 <= b3(3)
            if st_ok == b1(0):
              ill = b1(1)
            else:
              fu = b2(FU_MEM); u_rs1_x = b1(1); imm = imm_s
              u_rs2_f = b1(1) if is_fp else b1(0)
              u_rs2_x = b1(0) if is_fp else b1(1)
              is_st = b1(1); is_fp_mem = b1(1) if is_fp else b1(0)
              if   funct3[0:2] == b2(0): mem_sz = b4(1)
              elif funct3[0:2] == b2(1): mem_sz = b4(2)
              elif funct3[0:2] == b2(2): mem_sz = b4(4)
              else:                      mem_sz = b4(8)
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
              ill = b1(1)
            else:
              is_w32 = b1(1) if funct3 == b3(2) else b1(0)
              mem_sz = b4(4) if is_w32 == b1(1) else b4(8)
              is_lr  = b1(1) if amo5 == b5(AMO_LR) else b1(0)
              is_sc  = b1(1) if amo5 == b5(AMO_SC) else b1(0)
              is_amo = b1(1) if (amo5 != b5(AMO_LR)) & (amo5 != b5(AMO_SC)) else b1(0)
              amo_op = amo5
              serial = b1(1)
          elif (opcode == b7(OP_FMADD)) | (opcode == b7(OP_FMSUB)) | \
               (opcode == b7(OP_FNMSUB)) | (opcode == b7(OP_FNMADD)):
            fp_ok = fs_on & ((fmt2 == b2(0)) | (fmt2 == b2(1))) & (eff_rm <= b3(4))
            if fp_ok == b1(0):
              ill = b1(1)
            else:
              fu = b2(FU_FPU); we_f = b1(1)
              u_rs1_f = b1(1); u_rs2_f = b1(1); u_rs3_f = b1(1)
              if   opcode == b7(OP_FMADD):  fpu_op = b5(FPU_FMADD)
              elif opcode == b7(OP_FMSUB):  fpu_op = b5(FPU_FMSUB)
              elif opcode == b7(OP_FNMSUB): fpu_op = b5(FPU_FNMSUB)
              else:                         fpu_op = b5(FPU_FNMADD)
          elif opcode == b7(OP_OP_FP):
            fp_ok = fs_on & ((fmt2 == b2(0)) | (fmt2 == b2(1)))
            f5 = inst[27:32]
            to_x = b1(0)
            if   f5 == b5(0x00):
              fpu_op = b5(FPU_ADD); u_rs1_f = b1(1); u_rs2_f = b1(1)
              if eff_rm > b3(4): fp_ok = b1(0)
            elif f5 == b5(0x01):
              fpu_op = b5(FPU_SUB); u_rs1_f = b1(1); u_rs2_f = b1(1)
              if eff_rm > b3(4): fp_ok = b1(0)
            elif f5 == b5(0x02):
              fpu_op = b5(FPU_MUL); u_rs1_f = b1(1); u_rs2_f = b1(1)
              if eff_rm > b3(4): fp_ok = b1(0)
            elif f5 == b5(0x03):
              fpu_op = b5(FPU_DIV); u_rs1_f = b1(1); u_rs2_f = b1(1)
              if eff_rm > b3(4): fp_ok = b1(0)
            elif f5 == b5(0x0B):
              fpu_op = b5(FPU_SQRT); u_rs1_f = b1(1)
              if (rs2 != b5(0)) | (eff_rm > b3(4)): fp_ok = b1(0)
            elif f5 == b5(0x04):
              u_rs1_f = b1(1); u_rs2_f = b1(1)
              if   funct3 == b3(0): fpu_op = b5(FPU_SGNJ)
              elif funct3 == b3(1): fpu_op = b5(FPU_SGNJN)
              elif funct3 == b3(2): fpu_op = b5(FPU_SGNJX)
              else:                 fp_ok  = b1(0)
            elif f5 == b5(0x05):
              u_rs1_f = b1(1); u_rs2_f = b1(1)
              if   funct3 == b3(0): fpu_op = b5(FPU_MIN)
              elif funct3 == b3(1): fpu_op = b5(FPU_MAX)
              else:                 fp_ok  = b1(0)
            elif f5 == b5(0x08):
              u_rs1_f = b1(1)
              if (fpu_dbl == b1(1)) & (rs2 == b5(0)):   fpu_op = b5(FPU_CVT_D_S)
              elif (fpu_dbl == b1(0)) & (rs2 == b5(1)): fpu_op = b5(FPU_CVT_S_D)
              else:                                     fp_ok = b1(0)
              if eff_rm > b3(4): fp_ok = b1(0)
            elif f5 == b5(0x14):
              to_x = b1(1); u_rs1_f = b1(1); u_rs2_f = b1(1)
              if   funct3 == b3(2): fpu_op = b5(FPU_FEQ)
              elif funct3 == b3(1): fpu_op = b5(FPU_FLT)
              elif funct3 == b3(0): fpu_op = b5(FPU_FLE)
              else:                 fp_ok  = b1(0)
            elif f5 == b5(0x18):
              to_x = b1(1); u_rs1_f = b1(1)
              if eff_rm > b3(4): fp_ok = b1(0)
              if   rs2 == b5(0): fpu_op = b5(FPU_CVT_W_F)
              elif rs2 == b5(1): fpu_op = b5(FPU_CVT_WU_F)
              elif rs2 == b5(2): fpu_op = b5(FPU_CVT_L_F)
              elif rs2 == b5(3): fpu_op = b5(FPU_CVT_LU_F)
              else:              fp_ok  = b1(0)
            elif f5 == b5(0x1A):
              u_rs1_x = b1(1)
              if eff_rm > b3(4): fp_ok = b1(0)
              if   rs2 == b5(0): fpu_op = b5(FPU_CVT_F_W)
              elif rs2 == b5(1): fpu_op = b5(FPU_CVT_F_WU)
              elif rs2 == b5(2): fpu_op = b5(FPU_CVT_F_L)
              elif rs2 == b5(3): fpu_op = b5(FPU_CVT_F_LU)
              else:              fp_ok  = b1(0)
            elif f5 == b5(0x1C):
              to_x = b1(1); u_rs1_f = b1(1)
              if   (rs2 == b5(0)) & (funct3 == b3(0)): fpu_op = b5(FPU_MV_X_F)
              elif (rs2 == b5(0)) & (funct3 == b3(1)): fpu_op = b5(FPU_FCLASS)
              else:                                    fp_ok  = b1(0)
            elif f5 == b5(0x1E):
              u_rs1_x = b1(1)
              if (rs2 == b5(0)) & (funct3 == b3(0)): fpu_op = b5(FPU_MV_F_X)
              else:                                  fp_ok  = b1(0)
            else:
              fp_ok = b1(0)
            if fp_ok == b1(0):
              ill = b1(1)
            else:
              fu   = b2(FU_FPU)
              we_x = to_x
              we_f = ~to_x
          elif opcode == b7(OP_MISC_MEM):
            if funct3 == b3(0):
              # FENCE: serialize cleanly on OOO so memory ordering is strict
              serial = b1(1)
            elif funct3 == b3(1):
              serial = b1(1)  # FENCE.I
            else:
              ill = b1(1)
          elif opcode == b7(OP_SYSTEM):
            serial = b1(1)
          else:
            ill = b1(1)

        if ill == b1(1):
          serial = b1(1)

        s.dec_inst[k]      @= inst
        s.dec_inst_len[k]  @= ilen
        s.dec_is_rvc[k]    @= is_rvc
        s.dec_illegal[k]   @= ill
        s.dec_is_serial[k] @= serial
        s.dec_is_nop[k]    @= is_nop
        s.dec_fu[k]        @= fu
        s.dec_rs1[k]       @= rs1
        s.dec_rs2[k]       @= rs2
        s.dec_rs3[k]       @= rs3
        s.dec_rd[k]        @= rd
        s.dec_use_rs1_x[k] @= u_rs1_x
        s.dec_use_rs2_x[k] @= u_rs2_x
        s.dec_use_rs1_f[k] @= u_rs1_f
        s.dec_use_rs2_f[k] @= u_rs2_f
        s.dec_use_rs3_f[k] @= u_rs3_f
        s.dec_imm[k]       @= imm
        s.dec_alu_op[k]    @= alu_op
        s.dec_alu_a_pc[k]  @= alu_a_pc
        s.dec_alu_b_imm[k] @= alu_b_imm
        s.dec_we_x[k]      @= we_x
        s.dec_we_f[k]      @= we_f
        s.dec_is_br[k]     @= is_br
        s.dec_br_f3[k]     @= funct3
        s.dec_is_jal[k]    @= is_jal
        s.dec_is_jalr[k]   @= is_jalr
        s.dec_br_type[k]   @= br_type
        s.dec_is_load[k]   @= is_ld
        s.dec_is_store[k]  @= is_st
        s.dec_is_fp_mem[k] @= is_fp_mem
        s.dec_mem_size[k]  @= mem_sz
        s.dec_mem_uns[k]   @= mem_uns
        s.dec_is_lr[k]     @= is_lr
        s.dec_is_sc[k]     @= is_sc
        s.dec_is_amo[k]    @= is_amo
        s.dec_amo_op[k]    @= amo_op
        s.dec_is_w32[k]    @= is_w32
        s.dec_fpu_op[k]    @= fpu_op
        s.dec_fpu_dbl[k]   @= fpu_dbl
        s.dec_fpu_rm[k]    @= eff_rm

      # Lane 0 CSR read (used when serialized SYSTEM CSR runs with ROB empty)
      csr_ad  = s.rvc[0].inst_out[20:32]
      csr_val = b64(0)
      csr_ok  = b1(1)
      if   csr_ad == b12(CSR_FFLAGS):
        csr_val = concat(b59(0), s.csr_fcsr[0:5]); csr_ok = fs_on
      elif csr_ad == b12(CSR_FRM):
        csr_val = concat(b61(0), s.csr_fcsr[5:8]); csr_ok = fs_on
      elif csr_ad == b12(CSR_FCSR):
        csr_val = concat(b56(0), s.csr_fcsr[0:8]); csr_ok = fs_on
      elif csr_ad == b12(CSR_SSTATUS):    csr_val = s.eff_mstatus & b64(SSTATUS_RD_MASK)
      elif csr_ad == b12(CSR_SIE):        csr_val = s.csr_mie & s.csr_mideleg
      elif csr_ad == b12(CSR_STVEC):      csr_val = s.csr_stvec
      elif csr_ad == b12(CSR_SCOUNTEREN): csr_val = s.csr_scounteren
      elif csr_ad == b12(CSR_SENVCFG):    csr_val = b64(0)
      elif csr_ad == b12(CSR_SSCRATCH):   csr_val = s.csr_sscratch
      elif csr_ad == b12(CSR_SEPC):       csr_val = s.csr_sepc
      elif csr_ad == b12(CSR_SCAUSE):     csr_val = s.csr_scause
      elif csr_ad == b12(CSR_STVAL):      csr_val = s.csr_stval
      elif csr_ad == b12(CSR_SIP):        csr_val = s.eff_mip & s.csr_mideleg
      elif csr_ad == b12(CSR_SATP):
        csr_val = s.csr_satp
        if (s.priv == b2(PRIV_S)) & (s.csr_mstatus[20:21] == b1(1)):
          csr_ok = b1(0)
      elif csr_ad == b12(CSR_MVENDORID):  csr_val = b64(0)
      elif csr_ad == b12(CSR_MARCHID):    csr_val = b64(0)
      elif csr_ad == b12(CSR_MIMPID):     csr_val = b64(0)
      elif csr_ad == b12(CSR_MHARTID):    csr_val = s.core_id
      elif csr_ad == b12(CSR_MCONFIGPTR): csr_val = b64(0)
      elif csr_ad == b12(CSR_MSTATUS):    csr_val = s.eff_mstatus
      elif csr_ad == b12(CSR_MISA):       csr_val = b64(MISA_RV64GC_SU)
      elif csr_ad == b12(CSR_MEDELEG):    csr_val = s.csr_medeleg
      elif csr_ad == b12(CSR_MIDELEG):    csr_val = s.csr_mideleg
      elif csr_ad == b12(CSR_MIE):        csr_val = s.csr_mie
      elif csr_ad == b12(CSR_MTVEC):      csr_val = s.csr_mtvec
      elif csr_ad == b12(CSR_MCOUNTEREN): csr_val = s.csr_mcounteren
      elif csr_ad == b12(CSR_MENVCFG):    csr_val = b64(0)
      elif csr_ad == b12(CSR_MCOUNTINHIBIT): csr_val = s.csr_mcountinhibit
      elif csr_ad == b12(CSR_MSCRATCH):   csr_val = s.csr_mscratch
      elif csr_ad == b12(CSR_MEPC):       csr_val = s.csr_mepc
      elif csr_ad == b12(CSR_MCAUSE):     csr_val = s.csr_mcause
      elif csr_ad == b12(CSR_MTVAL):      csr_val = s.csr_mtval
      elif csr_ad == b12(CSR_MIP):        csr_val = s.eff_mip
      elif csr_ad == b12(CSR_PMPCFG0):    csr_val = s.csr_pmpcfg0
      elif csr_ad == b12(CSR_PMPCFG2):    csr_val = s.csr_pmpcfg2
      elif (csr_ad >= b12(CSR_PMPADDR0)) & (csr_ad <= b12(CSR_PMPADDR15)):
        csr_val = s.csr_pmpaddr[csr_ad[0:4]]
      elif csr_ad == b12(CSR_MCYCLE):     csr_val = s.csr_mcycle
      elif csr_ad == b12(CSR_MINSTRET):   csr_val = s.csr_minstret
      elif ((csr_ad >= b12(CSR_MHPMCOUNTER3)) & (csr_ad <= b12(CSR_MHPMCOUNTER31))) | \
           ((csr_ad >= b12(CSR_MHPMEVENT3))   & (csr_ad <= b12(CSR_MHPMEVENT31))):
        csr_val = b64(0)
      elif csr_ad == b12(CSR_CYCLE):
        csr_val = s.csr_mcycle
        if (s.priv != b2(PRIV_M)) & (s.csr_mcounteren[0:1] == b1(0)): csr_ok = b1(0)
        if (s.priv == b2(PRIV_U)) & (s.csr_scounteren[0:1] == b1(0)): csr_ok = b1(0)
      elif csr_ad == b12(CSR_TIME):
        csr_val = s.mtime
        if (s.priv != b2(PRIV_M)) & (s.csr_mcounteren[1:2] == b1(0)): csr_ok = b1(0)
        if (s.priv == b2(PRIV_U)) & (s.csr_scounteren[1:2] == b1(0)): csr_ok = b1(0)
      elif csr_ad == b12(CSR_INSTRET):
        csr_val = s.csr_minstret
        if (s.priv != b2(PRIV_M)) & (s.csr_mcounteren[2:3] == b1(0)): csr_ok = b1(0)
        if (s.priv == b2(PRIV_U)) & (s.csr_scounteren[2:3] == b1(0)): csr_ok = b1(0)
      elif csr_ad == b12(CSR_PROC2MNGR):  csr_val = b64(0)
      elif csr_ad == b12(CSR_STATS_EN):   csr_val = s.csr_stats_en
      elif csr_ad == b12(CSR_MNGR2PROC):  csr_val = s.mngr2proc.msg
      elif csr_ad == b12(CSR_NUMCORES):   csr_val = b64(1)
      else:
        csr_ok = b1(0)
      if s.priv < csr_ad[8:10]:
        csr_ok = b1(0)
      s.lane0_csr_rval  @= csr_val
      s.lane0_csr_valid @= csr_ok

      # ----------------------------------------------------------------
      # W-Wide In-Order Commit Evaluation at ROB Head
      # ----------------------------------------------------------------
      c_cnt   = b4(0)
      c_trap  = b1(0)
      c_tc    = b6(0)
      c_tv    = b64(0)
      c_epc   = s.arch_pc
      st_iss  = b1(0)
      st_done = b1(0)
      spl_st  = b1(0)

      if s.head_state == b3(HEAD_IDLE):
        if s.dmem_owner == b3(DM_COMMIT_ST):
          # Previous cycle's committed store response arriving now!
          if s.dmem.resp.val == b1(1):
            if s.dmem.resp.msg.test != b2(0):
              c_trap = b1(1)
              c_tc   = b6(CAUSE_STORE_ACCESS_FAULT)
              c_tv   = s.sq_vaddr[s.sq_head]
              c_epc  = s.rob_pc[s.rob_head]
            else:
              st_done = b1(1)
              c_cnt   = b4(1)
              # Also allow non-store, non-excepting ready slots c=1..W-1 to commit!
              stop_c = b1(0)
              for c in range(1, W):
                if stop_c == b1(0):
                  if b6(c) < s.rob_cnt:
                    ci = s.rob_head + b5(c)
                    if s.rob_valid[ci] & s.rob_done[ci] & (~s.rob_exc[ci]) & (~s.rob_is_store[ci]) & (~s.rob_mis_mem[ci]):
                      c_cnt = c_cnt + b4(1)
                    else:
                      stop_c = b1(1)
                  else:
                    stop_c = b1(1)
        elif s.rob_cnt != b6(0):
          hi = s.rob_head
          if s.rob_valid[hi] == b1(1):
            if s.rob_mis_mem[hi] == b1(1):
              # Launch head-serialized misaligned load/store byte decomposition
              spl_st = b1(1)
            elif s.rob_done[hi] == b1(1):
              if s.rob_exc[hi] == b1(1):
                c_trap = b1(1)
                c_tc   = s.rob_exc_cause[hi]
                c_tv   = s.rob_exc_tval[hi]
                c_epc  = s.rob_pc[hi]
              elif s.rob_is_store[hi] == b1(1):
                # Committed aligned store at ROB head -> issue to dmem
                st_iss = b1(1)
              else:
                # Commit up to W consecutive ready non-store, non-excepting entries!
                stop_c = b1(0)
                for c in range(W):
                  if stop_c == b1(0):
                    if b6(c) < s.rob_cnt:
                      ci = s.rob_head + b5(c)
                      if s.rob_valid[ci] & s.rob_done[ci] & (~s.rob_exc[ci]) & (~s.rob_is_store[ci]) & (~s.rob_mis_mem[ci]):
                        c_cnt = c_cnt + b4(1)
                      else:
                        stop_c = b1(1)
                    else:
                      stop_c = b1(1)

      s.commit_cnt       @= c_cnt
      s.commit_trap      @= c_trap
      s.commit_trap_c    @= c_tc
      s.commit_trap_tv   @= c_tv
      s.commit_trap_epc  @= c_epc
      s.st_head_issue    @= st_iss
      s.st_head_done     @= st_done
      s.head_split_start @= spl_st

    # ------------------------------------------------------------------
    # Stage 3: Bus Arbitration, PTW Refill/Flush, Serialized Gates & Ports
    # ------------------------------------------------------------------
    @update
    def up_ifcs_and_arb():
      # PTW leaf permission validation
      ptw_leaf = b1(0)
      ptw_ppn  = b44(0)
      ptw_fl   = b8(0)
      if (s.ptw_state == b2(PTW_WAIT)) & (~s.ptw_killed) & (s.dmem_owner == b3(DM_PTW)) & s.dmem.resp.val & (s.dmem.resp.msg.test == b2(0)):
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
        val_p = (p_v == b1(1)) & (~((p_r == b1(0)) & (p_w == b1(1)))) & (p_hi == b10(0))
        is_lf = val_p & ((p_r == b1(1)) | (p_x == b1(1)))
        sp_ok = b1(1)
        if (s.ptw_level == b2(2)) & (p_ppn[0:18] != b18(0)): sp_ok = b1(0)
        elif (s.ptw_level == b2(1)) & (p_ppn[0:9] != b9(0)): sp_ok = b1(0)
        sum_b = s.eff_mstatus[18:19]
        mxr_b = s.eff_mstatus[19:20]
        if s.ptw_eff_priv == b2(PRIV_U):
          up_ok = p_u == b1(1)
        else:
          if s.ptw_kind == b2(MMU_ACCESS_FETCH): up_ok = p_u == b1(0)
          else:                                  up_ok = (p_u == b1(0)) | (sum_b == b1(1))
        if s.ptw_kind == b2(MMU_ACCESS_FETCH):
          ac_ok = (p_x == b1(1)) & (p_a == b1(1))
        elif s.ptw_kind == b2(MMU_ACCESS_LOAD):
          ac_ok = ((p_r == b1(1)) | ((mxr_b == b1(1)) & (p_x == b1(1)))) & (p_a == b1(1))
        else:
          ac_ok = (p_w == b1(1)) & (p_a == b1(1)) & (p_d == b1(1))
        if is_lf & sp_ok & up_ok & ac_ok:
          ptw_leaf = b1(1)
          ptw_ppn  = p_ppn
          ptw_fl   = pte[0:8]
      s.ptw_leaf_ok    @= ptw_leaf
      s.ptw_leaf_ppn   @= ptw_ppn
      s.ptw_leaf_flags @= ptw_fl

      # Clean boundary for async IRQ & serialized lane 0 execution
      dmem_pending = (
          (s.dmem_owner != b3(DM_NONE)) & (~s.dmem.resp.val)
      ) | (s.ptw_state != b2(PTW_IDLE)) | (s.head_state != b3(HEAD_IDLE)) | (s.fpu_busy_ooo == b1(1))
      st_busy_irq = (s.dmem_owner == b3(DM_COMMIT_ST)) & (~s.st_head_done)
      s.take_irq @= s.irq_pending & (~s.commit_trap) & (~dmem_pending) & (~st_busy_irq)

      rob_empty_now = (s.rob_cnt == b6(0)) & (s.head_state == b3(HEAD_IDLE)) & (s.ptw_state == b2(PTW_IDLE)) & (s.dmem_owner == b3(DM_NONE)) & (~s.fpu_busy_ooo) & (~s.wfi_stall)
      lane0_is_amo = s.dec_is_lr[0] | s.dec_is_sc[0] | s.dec_is_amo[0]
      s.exec_serial @= (s.f2d_cnt != b4(0)) & s.dec_is_serial[0] & (~lane0_is_amo) & rob_empty_now & (~s.take_irq)
      s.launch_amo  @= (s.f2d_cnt != b4(0)) & lane0_is_amo & rob_empty_now & (~s.take_irq)

      # Head SC reservation check
      sc_fail = (s.head_state == b3(HEAD_AMO_XLATE)) & s.head_is_sc & (~(s.lr_valid & (s.lr_addr == s.mem_paddr)))
      s.head_sc_fail @= sc_fail

      # PTW launch arbitration (Head Split/AMO > IQ Memory > IF)
      dmem_free_next = (s.dmem_owner == b3(DM_NONE)) | s.dmem.resp.val
      can_ptw = (~s.reset) & (s.ptw_state == b2(PTW_IDLE)) & dmem_free_next & (~s.commit_trap) & (~s.take_irq) & (~s.exec_serial) & (~s.launch_amo)

      head_wants_ptw = ((s.head_state == b3(HEAD_SPLIT_XLATE)) | (s.head_state == b3(HEAD_AMO_XLATE))) & (~s.mem_fault) & s.mem_need_walk
      iq_wants_ptw   = (s.head_state == b3(HEAD_IDLE)) & s.mem_iq_need_ptw & (~s.st_head_issue) & (~s.head_split_start) & (~s.br_mispred)
      st_d_ptw = can_ptw & (head_wants_ptw | iq_wants_ptw)
      st_i_ptw = can_ptw & (~st_d_ptw) & (~s.st_head_issue) & (~s.head_split_start) & (~s.br_mispred) & (s.f2d_cnt == b4(0)) & (~s.wfi_stall) & (~s.if_exc_hold) & (~s.if_wait_imem) & (~s.if_fault) & s.if_need_walk
      s.ptw_start_dmem @= st_d_ptw
      s.ptw_start_imem @= st_i_ptw

      # ----------------------------------------------------------------
      # Drive imem (1-cycle 8-byte fetch on I-cache miss; val/rdy)
      # ----------------------------------------------------------------
      s.imem.req.val        @= b1(0)
      s.imem.req.msg.type_  @= b4(MemMsgType.READ)
      s.imem.req.msg.opaque @= zext(s.if_epoch, 8)
      s.imem.req.msg.addr   @= s.if_paddr & b64(0xFFFFFFFFFFFFFFF8)
      s.imem.req.msg.len    @= b3(0)
      s.imem.req.msg.data   @= b64(0)
      s.imem.resp.rdy       @= b1(1)

      if_pa_al = s.if_paddr & b64(0xFFFFFFFFFFFFFFF8)
      ic_idx0  = s.if_paddr[3:10]
      ic_tag0  = s.if_paddr[10:56]
      if ic_idx0[6:7] == b1(0):
        ic_v0 = trunc(s.ic_val_lo >> zext(ic_idx0[0:6], 64), 1)
      else:
        ic_v0 = trunc(s.ic_val_hi >> zext(ic_idx0[0:6], 64), 1)
      ic_hit0 = (ic_v0 == b1(1)) & (s.ic_tag[ic_idx0] == ic_tag0)

      if (~s.reset) & (s.f2d_cnt == b4(0)) & (~s.wfi_stall) & (~s.if_exc_hold) & (~s.commit_trap) & (~s.take_irq) & (~s.br_mispred) & (~s.exec_serial) & (~s.launch_amo) & (~s.if_wait_imem) & s.if_tlb_ok & (~ic_hit0):
        s.imem.req.val      @= b1(1)
        s.imem.req.msg.addr @= if_pa_al
        s.imem_req_fire     @= s.imem.req.rdy
      else:
        s.imem_req_fire     @= b1(0)

      # ----------------------------------------------------------------
      # Drive dmem (Strict Priority: PTW > Head Split/AMO > Commit Store > Spec Load; val/rdy)
      # ----------------------------------------------------------------
      s.dmem.req.val        @= b1(0)
      s.dmem.req.msg.type_  @= b4(MemMsgType.READ)
      s.dmem.req.msg.opaque @= b8(1)
      s.dmem.req.msg.addr   @= b64(0)
      s.dmem.req.msg.len    @= b3(0)
      s.dmem.req.msg.data   @= b64(0)
      s.dmem.resp.rdy       @= b1(1)

      rk = b3(DM_NONE)
      ptw_squash_now = (
          ((s.ptw_for_dmem == b1(0)) & s.br_mispred)
          | (
              s.ptw_for_dmem
              & s.ptw_is_iq_mem
              & s.br_mispred
              & ((s.ptw_rob - s.rob_head) > (s.br_mispred_rob - s.rob_head))
          )
      )
      if (~s.reset) & dmem_free_next & (~s.commit_trap) & (~s.take_irq) & (~s.exec_serial):
        if (s.ptw_state == b2(PTW_REQ)) & (~s.ptw_killed):
          if ptw_squash_now == b1(0):
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.READ)
            s.dmem.req.msg.addr  @= s.ptw_pte_addr
            s.dmem.req.msg.len   @= b3(0)
            s.dmem.req.msg.data  @= b64(0)
            rk = b3(DM_PTW)
        elif s.ptw_state == b2(PTW_IDLE):
          if (s.head_state == b3(HEAD_SPLIT_XLATE)) & (~s.mem_fault) & s.mem_tlb_ok:
            sh_w = zext(s.head_byte_idx, 64) << b64(3)
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.WRITE) if s.head_is_store else b4(MemMsgType.READ)
            s.dmem.req.msg.addr  @= s.mem_paddr
            s.dmem.req.msg.len   @= b3(1)
            s.dmem.req.msg.data  @= (s.head_wdata >> sh_w) & b64(0xFF)
            rk = b3(DM_SPLIT)
          elif (s.head_state == b3(HEAD_AMO_XLATE)) & (~s.mem_fault) & s.mem_tlb_ok & (~sc_fail):
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.WRITE) if s.head_is_sc else b4(MemMsgType.READ)
            s.dmem.req.msg.addr  @= s.mem_paddr
            s.dmem.req.msg.len   @= b3(4) if s.head_is_w32 == b1(1) else b3(0)
            s.dmem.req.msg.data  @= s.head_wdata
            rk = b3(DM_AMO_RD)
          elif s.head_state == b3(HEAD_AMO_WR_REQ):
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.WRITE)
            s.dmem.req.msg.addr  @= s.head_paddr
            s.dmem.req.msg.len   @= b3(4) if s.head_is_w32 == b1(1) else b3(0)
            s.dmem.req.msg.data  @= s.amo_calc_val
            rk = b3(DM_AMO_WR)
          elif (s.head_state == b3(HEAD_IDLE)) & s.st_head_issue:
            sqi  = s.sq_head
            ssz  = s.sq_size[sqi]
            slen = b3(0) if ssz == b4(8) else trunc(ssz, 3)
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.WRITE)
            s.dmem.req.msg.addr  @= s.sq_paddr[sqi]
            s.dmem.req.msg.len   @= slen
            s.dmem.req.msg.data  @= s.sq_data[sqi]
            rk = b3(DM_COMMIT_ST)
          elif (s.head_state == b3(HEAD_IDLE)) & (~s.head_split_start) & (~s.br_mispred) & s.ld_can_issue:
            miq  = s.sel_mem_iq
            lsz  = s.iq_mem_size[miq]
            llen = b3(0) if lsz == b4(8) else trunc(lsz, 3)
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.READ)
            s.dmem.req.msg.addr  @= s.mem_paddr
            s.dmem.req.msg.len   @= llen
            s.dmem.req.msg.data  @= b64(0)
            rk = b3(DM_SPEC_LD)
      s.dmem_req_kind @= rk if s.dmem.req.rdy == b1(1) else b3(DM_NONE)

      # ----------------------------------------------------------------
      # Drive ITLB & DTLB Flush / Refill
      # ----------------------------------------------------------------
      inst0 = s.dec_inst[0]
      is_sfence = (
          s.exec_serial
          & (~s.f2d_exc[0])
          & (~s.dec_illegal[0])
          & (inst0[0:7] == b7(OP_SYSTEM))
          & (inst0[12:15] == b3(0))
          & (inst0[7:12] == b5(0))
          & (inst0[25:32] == b7(0x09))
          & ((s.priv == b2(PRIV_M)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[20:21] == b1(0))))
      )
      s.itlb.flush_all    @= b1(1) if is_sfence else b1(0)
      s.dtlb.flush_all    @= b1(1) if is_sfence else b1(0)

      s.itlb.refill_en    @= ptw_leaf & (~s.ptw_for_dmem)
      s.itlb.refill_vpn   @= s.ptw_vaddr[12:39]
      s.itlb.refill_asid  @= s.csr_satp[44:60]
      s.itlb.refill_ppn   @= ptw_ppn
      s.itlb.refill_flags @= ptw_fl
      s.itlb.refill_level @= s.ptw_level

      s.dtlb.refill_en    @= ptw_leaf & s.ptw_for_dmem
      s.dtlb.refill_vpn   @= s.ptw_vaddr[12:39]
      s.dtlb.refill_asid  @= s.csr_satp[44:60]
      s.dtlb.refill_ppn   @= ptw_ppn
      s.dtlb.refill_flags @= ptw_fl
      s.dtlb.refill_level @= s.ptw_level

      # ----------------------------------------------------------------
      # Drive Manager Stream Interfaces (mngr2proc / proc2mngr; val/rdy)
      # ----------------------------------------------------------------
      csr_f3     = inst0[12:15]
      csr_rs1    = inst0[15:20]
      csr_ad_if  = inst0[20:32]
      csr_is_op  = (
          (~s.reset)
          & s.exec_serial
          & (~s.f2d_exc[0])
          & (~s.dec_illegal[0])
          & (inst0[0:7] == b7(OP_SYSTEM))
          & (csr_f3 != b3(0))
          & (csr_f3 != b3(4))
          & s.lane0_csr_valid
      )
      csr_do_wr  = (csr_f3[0:2] == b2(1)) | (csr_rs1 != b5(0))
      csr_rx1    = b64(0) if csr_rs1 == b5(0) else s.xreg[csr_rs1]
      csr_src_if = zext(csr_rs1, 64) if csr_f3[2:3] == b1(1) else csr_rx1
      csr_wr_val = b64(0) if csr_f3[0:2] == b2(3) else csr_src_if
      s.mngr2proc.rdy @= csr_is_op & (~csr_do_wr) & (csr_ad_if == b12(CSR_MNGR2PROC))
      s.proc2mngr.val @= csr_is_op & csr_do_wr & (csr_ad_if == b12(CSR_PROC2MNGR))
      s.proc2mngr.msg @= csr_wr_val

      # ----------------------------------------------------------------
      # Top-level Observability Outputs
      # ----------------------------------------------------------------
      s.commit_inst      @= s.commit_r
      s.commit_pc        @= s.commit_pc_r
      s.commit_inst_bits @= s.commit_inst_r
      s.pc_out           @= s.arch_pc
      s.priv_out         @= s.priv
      s.minstret_out     @= s.csr_minstret
      s.mcycle_out       @= s.csr_mcycle
      s.stats_en         @= s.csr_stats_en[0:1]
      s.halted           @= b1(0)

    # ------------------------------------------------------------------
    # Stage 4: Sequential OOO Core Update
    # ------------------------------------------------------------------
    @update_ff
    def up_ooo_ff():
      if s.reset:
        init_pc = s.reset_pc if s.reset_pc != b64(0) else b64(s.default_reset_pc)
        s.priv              <<= b2(PRIV_M)
        s.arch_pc           <<= init_pc
        s.fetch_pc          <<= init_pc
        for i in range(32):
          s.xreg[i]       <<= b64(0)
          s.freg[i]       <<= b64(0)
          s.rat_valid[i]  <<= b1(0)
          s.rat_tag[i]    <<= b5(0)
          s.frat_valid[i] <<= b1(0)
          s.frat_tag[i]   <<= b5(0)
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
        s.wfi_stall         <<= b1(0)

        s.if_epoch          <<= b2(0)
        s.if_wait_imem      <<= b1(0)
        s.if_fill_paddr     <<= b64(0)
        s.if_hi_pending     <<= b1(0)
        s.if_lo16           <<= b16(0)
        s.if_exc_hold       <<= b1(0)
        s.ic_val_lo         <<= b64(0)
        s.ic_val_hi         <<= b64(0)
        for i in range(128):
          s.ic_tag[i]  <<= b46(0)
          s.ic_data[i] <<= b64(0)
        s.btb_valid         <<= b64(0)
        for i in range(64):
          s.btb_tag[i]    <<= b57(0)
          s.btb_target[i] <<= b64(0)
          s.btb_type[i]   <<= b2(0)
          s.bht[i]        <<= b2(1)
        s.ghr               <<= b6(0)
        for i in range(8):
          s.ras[i] <<= b64(0)
        s.ras_sp            <<= b3(0)

        s.f2d_cnt           <<= b4(0)
        for k in range(W):
          s.f2d_pc[k]          <<= b64(0)
          s.f2d_raw[k]         <<= b32(0)
          s.f2d_pred_taken[k]  <<= b1(0)
          s.f2d_pred_target[k] <<= b64(0)
          s.f2d_ghr[k]         <<= b6(0)
          s.f2d_ras_sp[k]      <<= b3(0)
          s.f2d_exc[k]         <<= b1(0)
          s.f2d_exc_cause[k]   <<= b6(0)
          s.f2d_exc_tval[k]    <<= b64(0)

        s.rob_head          <<= b5(0)
        s.rob_tail          <<= b5(0)
        s.rob_cnt           <<= b6(0)
        for i in range(ROB_SIZE):
          s.rob_valid[i]     <<= b1(0)
          s.rob_done[i]      <<= b1(0)
          s.rob_pc[i]        <<= b64(0)
          s.rob_next_pc[i]   <<= b64(0)
          s.rob_raw[i]       <<= b32(0)
          s.rob_is_rvc[i]    <<= b1(0)
          s.rob_rd[i]        <<= b5(0)
          s.rob_we_x[i]      <<= b1(0)
          s.rob_we_f[i]      <<= b1(0)
          s.rob_val[i]       <<= b64(0)
          s.rob_is_store[i]  <<= b1(0)
          s.rob_is_ctrl[i]   <<= b1(0)
          s.rob_is_br[i]     <<= b1(0)
          s.rob_br_type[i]   <<= b2(0)
          s.rob_br_taken[i]  <<= b1(0)
          s.rob_ghr[i]       <<= b6(0)
          s.rob_ras_sp[i]    <<= b3(0)
          s.rob_mis_mem[i]   <<= b1(0)
          s.rob_mem_is_fp[i] <<= b1(0)
          s.rob_mem_size[i]  <<= b4(8)
          s.rob_mem_uns[i]   <<= b1(0)
          s.rob_mem_vaddr[i] <<= b64(0)
          s.rob_mem_wdata[i] <<= b64(0)
          s.rob_exc[i]       <<= b1(0)
          s.rob_exc_cause[i] <<= b6(0)
          s.rob_exc_tval[i]  <<= b64(0)

        for i in range(IQ_SIZE):
          s.iq_valid[i]     <<= b1(0)
          s.iq_rob[i]       <<= b5(0)
          s.iq_fu[i]        <<= b2(0)
          s.iq_pc[i]        <<= b64(0)
          s.iq_inst_len[i]  <<= b64(4)
          s.iq_imm[i]       <<= b64(0)
          s.iq_alu_op[i]    <<= b5(0)
          s.iq_alu_a_pc[i]  <<= b1(0)
          s.iq_alu_b_imm[i] <<= b1(0)
          s.iq_is_br[i]     <<= b1(0)
          s.iq_br_f3[i]     <<= b3(0)
          s.iq_is_jal[i]    <<= b1(0)
          s.iq_is_jalr[i]   <<= b1(0)
          s.iq_br_type[i]   <<= b2(0)
          s.iq_pred_tkn[i]  <<= b1(0)
          s.iq_pred_tgt[i]  <<= b64(0)
          s.iq_ghr[i]       <<= b6(0)
          s.iq_ras_sp[i]    <<= b3(0)
          s.iq_is_store[i]  <<= b1(0)
          s.iq_is_fp_mem[i] <<= b1(0)
          s.iq_mem_size[i]  <<= b4(8)
          s.iq_mem_uns[i]   <<= b1(0)
          s.iq_sq_idx[i]    <<= b3(0)
          s.iq_fpu_op[i]    <<= b5(0)
          s.iq_fpu_dbl[i]   <<= b1(0)
          s.iq_fpu_rm[i]    <<= b3(0)
          s.iq_s1_rdy[i]    <<= b1(0)
          s.iq_s1_tag[i]    <<= b5(0)
          s.iq_s1_val[i]    <<= b64(0)
          s.iq_s2_rdy[i]    <<= b1(0)
          s.iq_s2_tag[i]    <<= b5(0)
          s.iq_s2_val[i]    <<= b64(0)
          s.iq_s3_rdy[i]    <<= b1(0)
          s.iq_s3_tag[i]    <<= b5(0)
          s.iq_s3_val[i]    <<= b64(0)

        s.sq_head           <<= b3(0)
        s.sq_tail           <<= b3(0)
        s.sq_cnt            <<= b4(0)
        for i in range(SQ_SIZE):
          s.sq_valid[i]    <<= b1(0)
          s.sq_rob[i]      <<= b5(0)
          s.sq_addr_rdy[i] <<= b1(0)
          s.sq_vaddr[i]    <<= b64(0)
          s.sq_paddr[i]    <<= b64(0)
          s.sq_data[i]     <<= b64(0)
          s.sq_size[i]     <<= b4(8)
          s.sq_mis[i]      <<= b1(0)
          s.sq_exc[i]      <<= b1(0)

        s.dmem_owner        <<= b3(DM_NONE)
        s.dmem_ld_rob       <<= b5(0)
        s.dmem_ld_vaddr     <<= b64(0)
        s.dmem_ld_size      <<= b4(8)
        s.dmem_ld_uns       <<= b1(0)
        s.dmem_ld_fp        <<= b1(0)
        s.dmem_ld_killed    <<= b1(0)

        s.fpu_busy_ooo      <<= b1(0)
        s.fpu_rob_r         <<= b5(0)
        s.fpu_killed        <<= b1(0)

        s.ptw_state         <<= b2(PTW_IDLE)
        s.ptw_for_dmem      <<= b1(0)
        s.ptw_killed        <<= b1(0)
        s.ptw_rob           <<= b5(0)
        s.ptw_is_iq_mem     <<= b1(0)
        s.ptw_iq_idx        <<= b4(0)
        s.ptw_sq_idx        <<= b3(0)
        s.ptw_is_st_op      <<= b1(0)
        s.ptw_vaddr         <<= b64(0)
        s.ptw_base          <<= b64(0)
        s.ptw_level         <<= b2(0)
        s.ptw_kind          <<= b2(0)
        s.ptw_eff_priv      <<= b2(0)

        s.head_state        <<= b3(HEAD_IDLE)
        s.head_vaddr        <<= b64(0)
        s.head_wdata        <<= b64(0)
        s.head_rdata_acc    <<= b64(0)
        s.head_paddr        <<= b64(0)
        s.head_size         <<= b4(8)
        s.head_byte_idx     <<= b4(0)
        s.head_is_store     <<= b1(0)
        s.head_is_fp        <<= b1(0)
        s.head_is_uns       <<= b1(0)
        s.head_is_lr        <<= b1(0)
        s.head_is_sc        <<= b1(0)
        s.head_is_amo       <<= b1(0)
        s.head_amo_op       <<= b5(0)
        s.head_is_w32       <<= b1(0)
        s.head_rd           <<= b5(0)
        s.head_pc           <<= b64(0)
        s.head_next_pc      <<= b64(0)
        s.head_raw          <<= b32(0)
        s.head_is_rvc       <<= b1(0)
        s.head_amo_old      <<= b64(0)

        s.commit_r          <<= b1(0)
        s.commit_pc_r       <<= b64(0)
        s.commit_inst_r     <<= b32(0)
      else:
        if s.csr_mcountinhibit[0:1] == b1(0):
          s.csr_mcycle <<= s.csr_mcycle + b64(1)
        s.commit_r <<= b1(0)

        do_trap       = b1(0)
        trap_is_irq   = b1(0)
        trap_epc      = s.arch_pc
        trap_cause    = b6(0)
        trap_tval     = b64(0)
        retire_cnt    = b4(0)
        c_pc          = b64(0)
        c_inst        = b32(0)
        wrote_instret = b1(0)
        flush_all     = b1(0)
        redirect_en   = b1(0)
        redirect_pc   = b64(0)
        flush_icache  = b1(0)

        ic_lo_next = s.ic_val_lo
        ic_hi_next = s.ic_val_hi
        ic_dirty   = b1(0)

        # Track live dmem_owner for next cycle
        dmem_owner_next = s.dmem_owner
        if (s.dmem_owner != b3(DM_NONE)) & s.dmem.resp.val:
          dmem_owner_next = b3(DM_NONE)
        if s.dmem_req_kind != b3(DM_NONE):
          dmem_owner_next = s.dmem_req_kind
        s.dmem_owner <<= dmem_owner_next

        # WFI wakeup
        if s.wfi_stall == b1(1):
          if (s.eff_mip & s.csr_mie) != b64(0):
            s.wfi_stall <<= b1(0)

        # Track live FPU busy completion
        if s.fpu_busy_ooo == b1(1):
          if s.fpu.resp_val == b1(1):
            s.fpu_busy_ooo <<= b1(0)
            s.fpu_killed   <<= b1(0)

        # ==============================================================
        # 1. Head-Serialized Commit, Misaligned Split, AMO & Traps
        # ==============================================================
        next_arch_pc = s.arch_pc
        next_rob_head = s.rob_head
        next_rob_cnt  = s.rob_cnt
        next_sq_head  = s.sq_head
        next_sq_cnt   = s.sq_cnt
        fs_set_dirty  = b1(0)

        # Track live RAT updates when committing
        if s.commit_trap == b1(1):
          do_trap    = b1(1)
          trap_epc   = s.commit_trap_epc
          trap_cause = s.commit_trap_c
          trap_tval  = s.commit_trap_tv
          flush_all  = b1(1)
        elif s.head_state != b3(HEAD_IDLE):
          # Head-serialized misaligned split OR RV64A AMO/LR/SC sub-FSM
          if s.head_state == b3(HEAD_SPLIT_XLATE):
            if s.mem_fault == b1(1):
              do_trap    = b1(1)
              trap_epc   = s.head_pc
              trap_cause = b6(CAUSE_STORE_PAGE_FAULT) if s.head_is_store else b6(CAUSE_LOAD_PAGE_FAULT)
              trap_tval  = s.mem_cur_va
              flush_all  = b1(1)
            elif s.dmem_req_kind == b3(DM_SPLIT):
              s.head_paddr <<= s.mem_paddr
              if s.head_is_store == b1(1):
                sidx = s.mem_paddr[3:10]
                stag = s.mem_paddr[10:56]
                if sidx[6:7] == b1(0):
                  if (trunc(ic_lo_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                    ic_lo_next = ic_lo_next & (~(b64(1) << zext(sidx[0:6], 64)))
                    ic_dirty   = b1(1)
                else:
                  if (trunc(ic_hi_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                    ic_hi_next = ic_hi_next & (~(b64(1) << zext(sidx[0:6], 64)))
                    ic_dirty   = b1(1)
              s.head_state <<= b3(HEAD_SPLIT_WAIT)
          elif s.head_state == b3(HEAD_SPLIT_WAIT):
            if (s.dmem_owner == b3(DM_SPLIT)) & s.dmem.resp.val:
              if s.dmem.resp.msg.test != b2(0):
                do_trap    = b1(1)
                trap_epc   = s.head_pc
                trap_cause = b6(CAUSE_STORE_ACCESS_FAULT) if s.head_is_store else b6(CAUSE_LOAD_ACCESS_FAULT)
                trap_tval  = s.head_vaddr + zext(s.head_byte_idx, 64)
                flush_all  = b1(1)
              else:
                raw_b = s.dmem.resp.msg.data & b64(0xFF)
                sh_b  = zext(s.head_byte_idx, 64) << b64(3)
                acc   = s.head_rdata_acc | (raw_b << sh_b)
                if (s.head_is_store == b1(1)) & s.lr_valid & ((s.lr_addr & b64(0xFFFFFFFFFFFFFFF8)) == (s.head_paddr & b64(0xFFFFFFFFFFFFFFF8))):
                  s.lr_valid <<= b1(0)
                if (s.head_byte_idx + b4(1)) < s.head_size:
                  s.head_rdata_acc <<= acc
                  s.head_byte_idx  <<= s.head_byte_idx + b4(1)
                  s.head_state     <<= b3(HEAD_SPLIT_XLATE)
                else:
                  # Final byte completed -> retire ROB head (and SQ head if store)!
                  fin_v = acc
                  if s.head_is_store == b1(0):
                    if s.head_is_fp == b1(1):
                      if s.head_size == b4(4):
                        fin_v = b64(NAN_BOX_PREFIX) | (acc & b64(0xFFFFFFFF))
                      s.freg[s.head_rd] <<= fin_v
                      fs_set_dirty = b1(1)
                      if s.frat_valid[s.head_rd] & (s.frat_tag[s.head_rd] == s.rob_head):
                        s.frat_valid[s.head_rd] <<= b1(0)
                    elif s.head_rd != b5(0):
                      if s.head_size == b4(2):
                        fin_v = concat(b48(0), acc[0:16]) if s.head_is_uns else sext(acc[0:16], 64)
                      elif s.head_size == b4(4):
                        fin_v = concat(b32(0), acc[0:32]) if s.head_is_uns else sext(acc[0:32], 64)
                      s.xreg[s.head_rd] <<= fin_v
                      if s.rat_valid[s.head_rd] & (s.rat_tag[s.head_rd] == s.rob_head):
                        s.rat_valid[s.head_rd] <<= b1(0)
                    # Also wake up any waiting IQ entries depending on this misaligned load!
                    for i in range(IQ_SIZE):
                      if s.iq_valid[i] == b1(1):
                        if (~s.iq_s1_rdy[i]) & (s.iq_s1_tag[i] == s.rob_head):
                          s.iq_s1_rdy[i] <<= b1(1); s.iq_s1_val[i] <<= fin_v
                        if (~s.iq_s2_rdy[i]) & (s.iq_s2_tag[i] == s.rob_head):
                          s.iq_s2_rdy[i] <<= b1(1); s.iq_s2_val[i] <<= fin_v
                        if (~s.iq_s3_rdy[i]) & (s.iq_s3_tag[i] == s.rob_head):
                          s.iq_s3_rdy[i] <<= b1(1); s.iq_s3_val[i] <<= fin_v
                  else:
                    s.sq_valid[s.sq_head] <<= b1(0)
                    next_sq_head = s.sq_head + b3(1)
                    next_sq_cnt  = s.sq_cnt - b4(1)

                  s.rob_valid[s.rob_head] <<= b1(0)
                  next_rob_head = s.rob_head + b5(1)
                  next_rob_cnt  = s.rob_cnt - b6(1)
                  next_arch_pc  = s.head_next_pc
                  s.arch_pc    <<= next_arch_pc
                  retire_cnt    = b4(1)
                  c_pc          = s.head_pc
                  c_inst        = zext(s.head_raw[0:16], 32) if s.head_is_rvc else s.head_raw
                  s.head_state <<= b3(HEAD_IDLE)
          elif s.head_state == b3(HEAD_AMO_XLATE):
            if s.mem_fault == b1(1):
              do_trap    = b1(1)
              trap_epc   = s.head_pc
              trap_cause = b6(CAUSE_STORE_PAGE_FAULT) if (s.head_is_sc | s.head_is_amo) else b6(CAUSE_LOAD_PAGE_FAULT)
              trap_tval  = s.head_vaddr
              flush_all  = b1(1)
            elif s.head_sc_fail == b1(1):
              s.lr_valid <<= b1(0)
              if s.head_rd != b5(0):
                s.xreg[s.head_rd] <<= b64(1)
              next_arch_pc = s.head_next_pc
              s.arch_pc    <<= next_arch_pc
              retire_cnt    = b4(1)
              c_pc          = s.head_pc
              c_inst        = s.head_raw
              s.head_state <<= b3(HEAD_IDLE)
            elif s.dmem_req_kind == b3(DM_AMO_RD):
              s.head_paddr <<= s.mem_paddr
              if s.head_is_sc == b1(1):
                sidx = s.mem_paddr[3:10]
                stag = s.mem_paddr[10:56]
                if sidx[6:7] == b1(0):
                  if (trunc(ic_lo_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                    ic_lo_next = ic_lo_next & (~(b64(1) << zext(sidx[0:6], 64)))
                    ic_dirty   = b1(1)
                else:
                  if (trunc(ic_hi_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                    ic_hi_next = ic_hi_next & (~(b64(1) << zext(sidx[0:6], 64)))
                    ic_dirty   = b1(1)
              s.head_state <<= b3(HEAD_AMO_RD_WAIT)
          elif s.head_state == b3(HEAD_AMO_RD_WAIT):
            if (s.dmem_owner == b3(DM_AMO_RD)) & s.dmem.resp.val:
              if s.dmem.resp.msg.test != b2(0):
                do_trap    = b1(1)
                trap_epc   = s.head_pc
                trap_cause = b6(CAUSE_STORE_ACCESS_FAULT) if (s.head_is_sc | s.head_is_amo) else b6(CAUSE_LOAD_ACCESS_FAULT)
                trap_tval  = s.head_vaddr
                flush_all  = b1(1)
              elif s.head_is_amo == b1(1):
                s.head_amo_old <<= s.dmem.resp.msg.data
                s.head_state   <<= b3(HEAD_AMO_WR_REQ)
              else:
                if s.head_is_lr == b1(1):
                  s.lr_valid <<= b1(1)
                  s.lr_addr  <<= s.head_paddr
                  if s.head_rd != b5(0):
                    raw_d = s.dmem.resp.msg.data
                    s.xreg[s.head_rd] <<= sext(raw_d[0:32], 64) if s.head_is_w32 == b1(1) else raw_d
                else:
                  s.lr_valid <<= b1(0)
                  if s.head_rd != b5(0):
                    s.xreg[s.head_rd] <<= b64(0)
                next_arch_pc = s.head_next_pc
                s.arch_pc    <<= next_arch_pc
                retire_cnt    = b4(1)
                c_pc          = s.head_pc
                c_inst        = s.head_raw
                s.head_state <<= b3(HEAD_IDLE)
          elif s.head_state == b3(HEAD_AMO_WR_REQ):
            if s.dmem_req_kind == b3(DM_AMO_WR):
              sidx = s.head_paddr[3:10]
              stag = s.head_paddr[10:56]
              if sidx[6:7] == b1(0):
                if (trunc(ic_lo_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                  ic_lo_next = ic_lo_next & (~(b64(1) << zext(sidx[0:6], 64)))
                  ic_dirty   = b1(1)
              else:
                if (trunc(ic_hi_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                  ic_hi_next = ic_hi_next & (~(b64(1) << zext(sidx[0:6], 64)))
                  ic_dirty   = b1(1)
              s.head_state <<= b3(HEAD_AMO_WR_WAIT)
          elif s.head_state == b3(HEAD_AMO_WR_WAIT):
            if (s.dmem_owner == b3(DM_AMO_WR)) & s.dmem.resp.val:
              if s.dmem.resp.msg.test != b2(0):
                do_trap    = b1(1)
                trap_epc   = s.head_pc
                trap_cause = b6(CAUSE_STORE_ACCESS_FAULT)
                trap_tval  = s.head_vaddr
                flush_all  = b1(1)
              else:
                s.lr_valid <<= b1(0)
                if s.head_rd != b5(0):
                  s.xreg[s.head_rd] <<= sext(s.head_amo_old[0:32], 64) if s.head_is_w32 == b1(1) else s.head_amo_old
                next_arch_pc = s.head_next_pc
                s.arch_pc    <<= next_arch_pc
                retire_cnt    = b4(1)
                c_pc          = s.head_pc
                c_inst        = s.head_raw
                s.head_state <<= b3(HEAD_IDLE)
        elif s.head_split_start == b1(1):
          hi = s.rob_head
          s.head_vaddr     <<= s.rob_mem_vaddr[hi]
          s.head_wdata     <<= s.rob_mem_wdata[hi]
          s.head_rdata_acc <<= b64(0)
          s.head_size      <<= s.rob_mem_size[hi]
          s.head_byte_idx  <<= b4(0)
          s.head_is_store  <<= s.rob_is_store[hi]
          s.head_is_fp     <<= s.rob_mem_is_fp[hi]
          s.head_is_uns    <<= s.rob_mem_uns[hi]
          s.head_is_lr     <<= b1(0)
          s.head_is_sc     <<= b1(0)
          s.head_is_amo    <<= b1(0)
          s.head_rd        <<= s.rob_rd[hi]
          s.head_pc        <<= s.rob_pc[hi]
          s.head_next_pc   <<= s.rob_next_pc[hi]
          s.head_raw       <<= s.rob_raw[hi]
          s.head_is_rvc    <<= s.rob_is_rvc[hi]
          s.head_state     <<= b3(HEAD_SPLIT_XLATE)
        else:
          # Normal W-Wide Commit from ROB Head!
          if s.st_head_issue & (s.dmem_req_kind == b3(DM_COMMIT_ST)):
            # Snoop I-cache and LR reservation on committed store issue
            spa  = s.sq_paddr[s.sq_head]
            if s.lr_valid & ((s.lr_addr & b64(0xFFFFFFFFFFFFFFF8)) == (spa & b64(0xFFFFFFFFFFFFFFF8))):
              s.lr_valid <<= b1(0)
            sidx = spa[3:10]
            stag = spa[10:56]
            if sidx[6:7] == b1(0):
              if (trunc(ic_lo_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                ic_lo_next = ic_lo_next & (~(b64(1) << zext(sidx[0:6], 64)))
                ic_dirty   = b1(1)
            else:
              if (trunc(ic_hi_next >> zext(sidx[0:6], 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                ic_hi_next = ic_hi_next & (~(b64(1) << zext(sidx[0:6], 64)))
                ic_dirty   = b1(1)

          if s.st_head_done == b1(1):
            s.sq_valid[s.sq_head] <<= b1(0)
            next_sq_head = s.sq_head + b3(1)
            next_sq_cnt  = s.sq_cnt - b4(1)

          if s.commit_cnt != b4(0):
            for c in range(W):
              if b4(c) < s.commit_cnt:
                ci = s.rob_head + b5(c)
                rd_c = s.rob_rd[ci]
                if s.rob_we_x[ci] & (rd_c != b5(0)):
                  s.xreg[rd_c] <<= s.rob_val[ci]
                  if s.rat_valid[rd_c] & (s.rat_tag[rd_c] == ci):
                    s.rat_valid[rd_c] <<= b1(0)
                if s.rob_we_f[ci] == b1(1):
                  s.freg[rd_c] <<= s.rob_val[ci]
                  fs_set_dirty = b1(1)
                  if s.frat_valid[rd_c] & (s.frat_tag[rd_c] == ci):
                    s.frat_valid[rd_c] <<= b1(0)
                # Train BTB & GShare BHT at commit (zero wrong-path pollution!)
                if s.rob_is_ctrl[ci] == b1(1):
                  bidx = s.rob_pc[ci][1:7]
                  if s.rob_br_taken[ci] == b1(1):
                    s.btb_valid        <<= s.btb_valid | (b64(1) << zext(bidx, 64))
                    s.btb_tag[bidx]    <<= s.rob_pc[ci][7:64]
                    s.btb_target[bidx] <<= s.rob_next_pc[ci]
                    s.btb_type[bidx]   <<= s.rob_br_type[ci]
                  if s.rob_is_br[ci] == b1(1):
                    hidx = bidx ^ s.rob_ghr[ci]
                    cnt  = s.bht[hidx]
                    if s.rob_br_taken[ci] == b1(1):
                      s.bht[hidx] <<= b2(3) if cnt == b2(3) else (cnt + b2(1))
                    else:
                      s.bht[hidx] <<= b2(0) if cnt == b2(0) else (cnt - b2(1))
                s.rob_valid[ci] <<= b1(0)
                next_arch_pc = s.rob_next_pc[ci]
                c_pc         = s.rob_pc[ci]
                c_inst       = zext(s.rob_raw[ci][0:16], 32) if s.rob_is_rvc[ci] else s.rob_raw[ci]

            s.arch_pc    <<= next_arch_pc
            next_rob_head = s.rob_head + zext(s.commit_cnt, 5)
            next_rob_cnt  = s.rob_cnt - zext(s.commit_cnt, 6)
            retire_cnt    = s.commit_cnt

        if fs_set_dirty == b1(1):
          s.csr_mstatus <<= s.csr_mstatus | b64(0x6000)

        # ==============================================================
        # 2. Asynchronous Interrupt (at clean boundary after commit)
        # ==============================================================
        if (do_trap == b1(0)) & (s.take_irq == b1(1)):
          do_trap     = b1(1)
          trap_is_irq = b1(1)
          trap_epc    = next_arch_pc
          trap_cause  = s.irq_cause
          trap_tval   = b64(0)
          flush_all   = b1(1)
          s.wfi_stall <<= b1(0)

        # ==============================================================
        # 3. Serialized Lane 0 Execution (when ROB & LSU are empty)
        # ==============================================================
        if (flush_all == b1(0)) & (s.launch_amo == b1(1)):
          # Launch RV64A LR/SC/AMO in head engine (with ROB empty, xreg is exact!)
          rs1_a = s.dec_rs1[0]
          rs2_a = s.dec_rs2[0]
          va_a  = b64(0) if rs1_a == b5(0) else s.xreg[rs1_a]
          wd_a  = b64(0) if rs2_a == b5(0) else s.xreg[rs2_a]
          mis_a = (va_a[0:2] != b2(0)) if s.dec_is_w32[0] == b1(1) else (va_a[0:3] != b3(0))
          if mis_a == b1(1):
            do_trap    = b1(1)
            trap_epc   = s.f2d_pc[0]
            trap_cause = b6(CAUSE_LOAD_MISALIGNED) if s.dec_is_lr[0] else b6(CAUSE_STORE_MISALIGNED)
            trap_tval  = va_a
            flush_all  = b1(1)
          else:
            s.head_vaddr     <<= va_a
            s.head_wdata     <<= wd_a
            s.head_rdata_acc <<= b64(0)
            s.head_size      <<= s.dec_mem_size[0]
            s.head_byte_idx  <<= b4(0)
            s.head_is_store  <<= b1(0)
            s.head_is_fp     <<= b1(0)
            s.head_is_uns    <<= b1(0)
            s.head_is_lr     <<= s.dec_is_lr[0]
            s.head_is_sc     <<= s.dec_is_sc[0]
            s.head_is_amo    <<= s.dec_is_amo[0]
            s.head_amo_op    <<= s.dec_amo_op[0]
            s.head_is_w32    <<= s.dec_is_w32[0]
            s.head_rd        <<= s.dec_rd[0]
            s.head_pc        <<= s.f2d_pc[0]
            s.head_next_pc   <<= s.f2d_pc[0] + s.dec_inst_len[0]
            s.head_raw       <<= s.f2d_raw[0]
            s.head_is_rvc    <<= s.dec_is_rvc[0]
            s.head_state     <<= b3(HEAD_AMO_XLATE)
            # Consume lane 0 from F2D (shift remaining down)
            if s.f2d_cnt > b4(1):
              for k in range(W - 1):
                s.f2d_pc[k]          <<= s.f2d_pc[k + 1]
                s.f2d_raw[k]         <<= s.f2d_raw[k + 1]
                s.f2d_pred_taken[k]  <<= s.f2d_pred_taken[k + 1]
                s.f2d_pred_target[k] <<= s.f2d_pred_target[k + 1]
                s.f2d_ghr[k]         <<= s.f2d_ghr[k + 1]
                s.f2d_ras_sp[k]      <<= s.f2d_ras_sp[k + 1]
                s.f2d_exc[k]         <<= s.f2d_exc[k + 1]
                s.f2d_exc_cause[k]   <<= s.f2d_exc_cause[k + 1]
                s.f2d_exc_tval[k]    <<= s.f2d_exc_tval[k + 1]
              s.f2d_cnt <<= s.f2d_cnt - b4(1)
            else:
              s.f2d_cnt <<= b4(0)
        elif (flush_all == b1(0)) & (s.exec_serial == b1(1)):
          inst    = s.dec_inst[0]
          opcode  = inst[0:7]
          rd      = inst[7:12]
          funct3  = inst[12:15]
          rs1     = inst[15:20]
          funct7  = inst[25:32]
          csr_ad  = inst[20:32]
          next_pc = s.f2d_pc[0] + s.dec_inst_len[0]
          bad_tv  = zext(s.f2d_raw[0][0:16], 64) if s.dec_is_rvc[0] else zext(inst, 64)
          rx1_0   = b64(0) if rs1 == b5(0) else s.xreg[rs1]

          if s.f2d_exc[0] == b1(1):
            do_trap    = b1(1)
            trap_epc   = s.f2d_pc[0]
            trap_cause = s.f2d_exc_cause[0]
            trap_tval  = s.f2d_exc_tval[0]
            flush_all  = b1(1)
          elif s.dec_illegal[0] == b1(1):
            do_trap    = b1(1)
            trap_epc   = s.f2d_pc[0]
            trap_cause = b6(CAUSE_ILLEGAL_INST)
            trap_tval  = zext(s.f2d_raw[0][0:16], 64) if s.rvc[0].illegal else bad_tv
            flush_all  = b1(1)
          elif opcode == b7(OP_MISC_MEM):
            # FENCE or FENCE.I
            s.arch_pc   <<= next_pc
            retire_cnt   = b4(1)
            c_pc         = s.f2d_pc[0]
            c_inst       = zext(s.f2d_raw[0][0:16], 32) if s.dec_is_rvc[0] else s.f2d_raw[0]
            flush_all    = b1(1)
            flush_icache = b1(1) if funct3 == b3(1) else b1(0)
            redirect_en  = b1(1)
            redirect_pc  = next_pc
          elif opcode == b7(OP_SYSTEM):
            if funct3 == b3(0):
              if inst == b32(0x00000073):
                do_trap   = b1(1); trap_epc = s.f2d_pc[0]; trap_tval = b64(0); flush_all = b1(1)
                if   s.priv == b2(PRIV_U): trap_cause = b6(CAUSE_ECALL_U)
                elif s.priv == b2(PRIV_S): trap_cause = b6(CAUSE_ECALL_S)
                else:                      trap_cause = b6(CAUSE_ECALL_M)
              elif inst == b32(0x00100073):
                do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_BREAKPOINT); trap_tval = s.f2d_pc[0]; flush_all = b1(1)
              elif inst == b32(0x30200073):
                if s.priv != b2(PRIV_M):
                  do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
                else:
                  mpp  = s.csr_mstatus[11:13]
                  mpie = s.csr_mstatus[7:8]
                  ms = s.csr_mstatus & b64(0xFFFFFFFFFFFFE777)
                  ms = ms | (zext(mpie, 64) << b64(3)) | b64(1 << 7)
                  if mpp != b2(PRIV_M):
                    ms = ms & b64(0xFFFFFFFFFFFDFFFF)
                  ret_pc = s.csr_mepc & b64(0xFFFFFFFFFFFFFFFE)
                  s.csr_mstatus <<= ms
                  s.priv        <<= mpp
                  s.arch_pc     <<= ret_pc
                  s.lr_valid    <<= b1(0)
                  retire_cnt  = b4(1); c_pc = s.f2d_pc[0]; c_inst = inst
                  flush_all   = b1(1); redirect_en = b1(1); redirect_pc = ret_pc
              elif inst == b32(0x10200073):
                if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[22:23] == b1(1))):
                  do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
                else:
                  spp  = s.csr_mstatus[8:9]
                  spie = s.csr_mstatus[5:6]
                  ms = s.csr_mstatus & b64(0xFFFFFFFFFFFDFEDD)
                  ms = ms | (zext(spie, 64) << b64(1)) | b64(1 << 5)
                  ret_pc = s.csr_sepc & b64(0xFFFFFFFFFFFFFFFE)
                  s.csr_mstatus <<= ms
                  s.priv        <<= zext(spp, 2)
                  s.arch_pc     <<= ret_pc
                  s.lr_valid    <<= b1(0)
                  retire_cnt  = b4(1); c_pc = s.f2d_pc[0]; c_inst = inst
                  flush_all   = b1(1); redirect_en = b1(1); redirect_pc = ret_pc
              elif inst == b32(0x10500073):
                if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[21:22] == b1(1))):
                  do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
                else:
                  s.arch_pc   <<= next_pc
                  s.wfi_stall <<= b1(1)
                  retire_cnt   = b4(1); c_pc = s.f2d_pc[0]; c_inst = inst
                  flush_all    = b1(1); redirect_en = b1(1); redirect_pc = next_pc
              elif (funct7 == b7(0x09)) & (rd == b5(0)):
                if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[20:21] == b1(1))):
                  do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
                else:
                  s.arch_pc   <<= next_pc
                  retire_cnt   = b4(1); c_pc = s.f2d_pc[0]; c_inst = inst
                  flush_all    = b1(1); flush_icache = b1(1); redirect_en = b1(1); redirect_pc = next_pc
              else:
                do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
            elif funct3 == b3(4):
              do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
            else:
              is_imm = funct3[2:3]
              src_v  = zext(rs1, 64) if is_imm == b1(1) else rx1_0
              old_v  = s.lane0_csr_rval
              do_wr  = (funct3[0:2] == b2(1)) | (rs1 != b5(0))
              ro_csr = csr_ad[10:12] == b2(3)

              if (s.lane0_csr_valid == b1(0)) | (do_wr & ro_csr):
                do_trap = b1(1); trap_epc = s.f2d_pc[0]; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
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
                    elif csr_ad == b12(CSR_SSTATUS):
                      s.csr_mstatus <<= (s.csr_mstatus & (~b64(SSTATUS_WR_MASK))) | (new_v & b64(SSTATUS_WR_MASK))
                    elif csr_ad == b12(CSR_SIE):
                      smask = s.csr_mideleg & b64(MIE_WR_MASK)
                      s.csr_mie <<= (s.csr_mie & (~smask)) | (new_v & smask)
                    elif csr_ad == b12(CSR_STVEC):      s.csr_stvec <<= new_v & b64(0xFFFFFFFFFFFFFFFD)
                    elif csr_ad == b12(CSR_SCOUNTEREN): s.csr_scounteren <<= new_v & b64(0xFFFFFFFF)
                    elif csr_ad == b12(CSR_SSCRATCH):   s.csr_sscratch <<= new_v
                    elif csr_ad == b12(CSR_SEPC):       s.csr_sepc <<= new_v & b64(0xFFFFFFFFFFFFFFFE)
                    elif csr_ad == b12(CSR_SCAUSE):     s.csr_scause <<= new_v
                    elif csr_ad == b12(CSR_STVAL):      s.csr_stval <<= new_v
                    elif csr_ad == b12(CSR_SIP):
                      if s.csr_mideleg[1:2] == b1(1):
                        s.csr_mip_sw <<= (s.csr_mip_sw & (~b64(2))) | (new_v & b64(2))
                    elif csr_ad == b12(CSR_SATP):
                      nmode = new_v[60:64]
                      if (nmode == b4(SATP_MODE_BARE)) | (nmode == b4(SATP_MODE_SV39)):
                        s.csr_satp <<= new_v
                        flush_icache = b1(1)
                    elif csr_ad == b12(CSR_MSTATUS):
                      w_ms = (new_v & b64(MSTATUS_WR_MASK)) | b64(MSTATUS_FIXED_HI)
                      if w_ms[11:13] == b2(2):
                        w_ms = w_ms & b64(0xFFFFFFFFFFFFE7FF)
                      s.csr_mstatus <<= w_ms
                    elif csr_ad == b12(CSR_MEDELEG):       s.csr_medeleg <<= new_v & b64(MEDELEG_WR_MASK)
                    elif csr_ad == b12(CSR_MIDELEG):       s.csr_mideleg <<= new_v & b64(MIDELEG_WR_MASK)
                    elif csr_ad == b12(CSR_MIE):           s.csr_mie <<= new_v & b64(MIE_WR_MASK)
                    elif csr_ad == b12(CSR_MTVEC):         s.csr_mtvec <<= new_v & b64(0xFFFFFFFFFFFFFFFD)
                    elif csr_ad == b12(CSR_MCOUNTEREN):    s.csr_mcounteren <<= new_v & b64(0xFFFFFFFF)
                    elif csr_ad == b12(CSR_MCOUNTINHIBIT): s.csr_mcountinhibit <<= new_v & b64(0x5)
                    elif csr_ad == b12(CSR_MSCRATCH):      s.csr_mscratch <<= new_v
                    elif csr_ad == b12(CSR_MEPC):          s.csr_mepc <<= new_v & b64(0xFFFFFFFFFFFFFFFE)
                    elif csr_ad == b12(CSR_MCAUSE):        s.csr_mcause <<= new_v
                    elif csr_ad == b12(CSR_MTVAL):         s.csr_mtval <<= new_v
                    elif csr_ad == b12(CSR_MIP):
                      if   funct3[0:2] == b2(1): mip_new = src_v
                      elif funct3[0:2] == b2(2): mip_new = s.csr_mip_sw | src_v
                      else:                      mip_new = s.csr_mip_sw & (~src_v)
                      s.csr_mip_sw <<= mip_new & b64(MIP_SW_WR_MASK)
                    elif csr_ad == b12(CSR_PMPCFG0): s.csr_pmpcfg0 <<= new_v
                    elif csr_ad == b12(CSR_PMPCFG2): s.csr_pmpcfg2 <<= new_v
                    elif (csr_ad >= b12(CSR_PMPADDR0)) & (csr_ad <= b12(CSR_PMPADDR15)):
                      s.csr_pmpaddr[csr_ad[0:4]] <<= new_v
                    elif csr_ad == b12(CSR_MCYCLE):   s.csr_mcycle <<= new_v
                    elif csr_ad == b12(CSR_MINSTRET):
                      s.csr_minstret <<= new_v
                      wrote_instret = b1(1)
                    elif csr_ad == b12(CSR_STATS_EN):
                      s.csr_stats_en <<= new_v

                  s.arch_pc  <<= next_pc
                  retire_cnt  = b4(1)
                  c_pc        = s.f2d_pc[0]
                  c_inst      = inst
                  flush_all   = b1(1)
                  redirect_en = b1(1)
                  redirect_pc = next_pc

        # ==============================================================
        # 4. Full Flush vs. Out-of-Order Execution, Branch Squash, Dispatch & Fetch
        # ==============================================================
        if flush_all == b1(1):
          s.rob_head    <<= b5(0)
          s.rob_tail    <<= b5(0)
          s.rob_cnt     <<= b6(0)
          s.sq_head     <<= b3(0)
          s.sq_tail     <<= b3(0)
          s.sq_cnt      <<= b4(0)
          s.f2d_cnt     <<= b4(0)
          s.head_state  <<= b3(HEAD_IDLE)
          s.if_hi_pending <<= b1(0)
          s.if_exc_hold   <<= b1(0)
          s.if_wait_imem  <<= b1(0)
          s.if_epoch      <<= s.if_epoch + b2(1)
          for i in range(32):
            s.rat_valid[i]  <<= b1(0)
            s.frat_valid[i] <<= b1(0)
          for i in range(ROB_SIZE):
            s.rob_valid[i] <<= b1(0)
            s.rob_done[i]  <<= b1(0)
          for i in range(IQ_SIZE):
            s.iq_valid[i] <<= b1(0)
          for i in range(SQ_SIZE):
            s.sq_valid[i] <<= b1(0)
          if ((s.fpu_busy_ooo == b1(1)) | (s.sel_fpu_v == b1(1))) & (s.fpu.resp_val == b1(0)):
            s.fpu_busy_ooo <<= b1(1)
            s.fpu_killed   <<= b1(1)
          if (dmem_owner_next == b3(DM_SPEC_LD)):
            s.dmem_ld_killed <<= b1(1)
          if s.ptw_state == b2(PTW_REQ):
            s.ptw_state  <<= b2(PTW_IDLE)
            s.ptw_killed <<= b1(0)
          elif s.ptw_state == b2(PTW_WAIT):
            if (s.dmem_owner == b3(DM_PTW)) & s.dmem.resp.val:
              s.ptw_state  <<= b2(PTW_IDLE)
              s.ptw_killed <<= b1(0)
            else:
              s.ptw_killed <<= b1(1)
          if flush_icache == b1(1):
            ic_lo_next = b64(0)
            ic_hi_next = b64(0)
            ic_dirty   = b1(1)
          if redirect_en == b1(1):
            s.fetch_pc <<= redirect_pc
        else:
          # ------------------------------------------------------------
          # 4a. Shared Sv39 PTW State Machine Update
          # ------------------------------------------------------------
          ptw_imem_fault  = b1(0)
          ptw_fault_cause = b6(0)
          ptw_fault_tval  = s.ptw_vaddr

          if s.ptw_state == b2(PTW_IDLE):
            if s.ptw_start_dmem == b1(1):
              s.ptw_vaddr    <<= s.mem_cur_va
              s.ptw_base     <<= concat(b8(0), s.csr_satp[0:44], b12(0))
              s.ptw_level    <<= b2(2)
              s.ptw_kind     <<= b2(MMU_ACCESS_STORE) if s.mem_is_st_k else b2(MMU_ACCESS_LOAD)
              s.ptw_eff_priv <<= s.mem_eff_priv
              s.ptw_for_dmem <<= b1(1)
              s.ptw_killed   <<= b1(0)
              s.ptw_is_iq_mem <<= b1(1) if s.head_state == b3(HEAD_IDLE) else b1(0)
              s.ptw_iq_idx   <<= s.sel_mem_iq
              s.ptw_rob      <<= s.iq_rob[s.sel_mem_iq] if s.head_state == b3(HEAD_IDLE) else s.rob_head
              s.ptw_sq_idx   <<= s.iq_sq_idx[s.sel_mem_iq]
              s.ptw_is_st_op <<= s.iq_is_store[s.sel_mem_iq]
              s.ptw_state    <<= b2(PTW_REQ)
            elif s.ptw_start_imem == b1(1):
              s.ptw_vaddr    <<= s.if_va
              s.ptw_base     <<= concat(b8(0), s.csr_satp[0:44], b12(0))
              s.ptw_level    <<= b2(2)
              s.ptw_kind     <<= b2(MMU_ACCESS_FETCH)
              s.ptw_eff_priv <<= s.priv
              s.ptw_for_dmem <<= b1(0)
              s.ptw_killed   <<= b1(0)
              s.ptw_is_iq_mem <<= b1(0)
              s.ptw_state    <<= b2(PTW_REQ)
          elif s.ptw_state == b2(PTW_REQ):
            if (s.ptw_for_dmem == b1(0)) & s.br_mispred:
              s.ptw_state <<= b2(PTW_IDLE)
            elif s.ptw_for_dmem & s.ptw_is_iq_mem & s.br_mispred & ((s.ptw_rob - s.rob_head) > (s.br_mispred_rob - s.rob_head)):
              s.ptw_state <<= b2(PTW_IDLE)
            elif s.dmem_req_kind == b3(DM_PTW):
              s.ptw_state <<= b2(PTW_WAIT)
          elif s.ptw_state == b2(PTW_WAIT):
            kill_ptw_now = s.ptw_killed | ((~s.ptw_for_dmem) & s.br_mispred) | (
                s.ptw_for_dmem & s.ptw_is_iq_mem & s.br_mispred & ((s.ptw_rob - s.rob_head) > (s.br_mispred_rob - s.rob_head))
            )
            if (s.dmem_owner == b3(DM_PTW)) & s.dmem.resp.val:
              if kill_ptw_now == b1(1):
                s.ptw_state  <<= b2(PTW_IDLE)
                s.ptw_killed <<= b1(0)
              elif s.dmem.resp.msg.test != b2(0):
                s.ptw_state <<= b2(PTW_IDLE)
                if s.ptw_for_dmem == b1(1):
                  ac_c = b6(CAUSE_STORE_ACCESS_FAULT) if s.ptw_kind == b2(MMU_ACCESS_STORE) else b6(CAUSE_LOAD_ACCESS_FAULT)
                  if s.ptw_is_iq_mem == b1(1):
                    s.rob_exc[s.ptw_rob]       <<= b1(1)
                    s.rob_exc_cause[s.ptw_rob] <<= ac_c
                    s.rob_exc_tval[s.ptw_rob]  <<= s.ptw_vaddr
                    s.rob_done[s.ptw_rob]      <<= b1(1)
                    s.iq_valid[s.ptw_iq_idx]   <<= b1(0)
                    if s.ptw_is_st_op == b1(1):
                      s.sq_addr_rdy[s.ptw_sq_idx] <<= b1(1)
                      s.sq_exc[s.ptw_sq_idx]      <<= b1(1)
                  else:
                    do_trap    = b1(1)
                    trap_epc   = s.head_pc
                    trap_cause = ac_c
                    trap_tval  = s.ptw_vaddr
                    flush_all  = b1(1)
                else:
                  ptw_imem_fault  = b1(1)
                  ptw_fault_cause = b6(CAUSE_INST_ACCESS_FAULT)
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

                pf_c = b6(CAUSE_STORE_PAGE_FAULT)
                if   s.ptw_kind == b2(MMU_ACCESS_FETCH): pf_c = b6(CAUSE_INST_PAGE_FAULT)
                elif s.ptw_kind == b2(MMU_ACCESS_LOAD):  pf_c = b6(CAUSE_LOAD_PAGE_FAULT)

                ptw_bad = b1(0)
                if (p_v == b1(0)) | ((p_r == b1(0)) & (p_w == b1(1))) | (p_hi != b10(0)):
                  ptw_bad = b1(1)
                elif (p_r == b1(1)) | (p_x == b1(1)):
                  if s.ptw_leaf_ok == b1(0):
                    ptw_bad = b1(1)
                else:
                  if (s.ptw_level == b2(0)) | (p_d == b1(1)) | (p_a == b1(1)) | (p_u == b1(1)):
                    ptw_bad = b1(1)

                if ptw_bad == b1(1):
                  s.ptw_state <<= b2(PTW_IDLE)
                  if s.ptw_for_dmem == b1(1):
                    if s.ptw_is_iq_mem == b1(1):
                      s.rob_exc[s.ptw_rob]       <<= b1(1)
                      s.rob_exc_cause[s.ptw_rob] <<= pf_c
                      s.rob_exc_tval[s.ptw_rob]  <<= s.ptw_vaddr
                      s.rob_done[s.ptw_rob]      <<= b1(1)
                      s.iq_valid[s.ptw_iq_idx]   <<= b1(0)
                      if s.ptw_is_st_op == b1(1):
                        s.sq_addr_rdy[s.ptw_sq_idx] <<= b1(1)
                        s.sq_exc[s.ptw_sq_idx]      <<= b1(1)
                    else:
                      do_trap    = b1(1)
                      trap_epc   = s.head_pc
                      trap_cause = pf_c
                      trap_tval  = s.ptw_vaddr
                      flush_all  = b1(1)
                  else:
                    ptw_imem_fault  = b1(1)
                    ptw_fault_cause = pf_c
                elif (p_r == b1(1)) | (p_x == b1(1)):
                  s.ptw_state <<= b2(PTW_IDLE)
                else:
                  s.ptw_base  <<= concat(b8(0), p_ppn, b12(0))
                  s.ptw_level <<= s.ptw_level - b2(1)
                  s.ptw_state <<= b2(PTW_REQ)
            elif kill_ptw_now == b1(1):
              s.ptw_killed <<= b1(1)

          # Handle rare PTW head fault flush immediately
          if flush_all == b1(1):
            s.rob_head    <<= b5(0)
            s.rob_tail    <<= b5(0)
            s.rob_cnt     <<= b6(0)
            s.sq_head     <<= b3(0)
            s.sq_tail     <<= b3(0)
            s.sq_cnt      <<= b4(0)
            s.f2d_cnt     <<= b4(0)
            s.head_state  <<= b3(HEAD_IDLE)
            s.if_hi_pending <<= b1(0)
            s.if_exc_hold   <<= b1(0)
            s.if_wait_imem  <<= b1(0)
            s.if_epoch      <<= s.if_epoch + b2(1)
            for i in range(32):
              s.rat_valid[i]  <<= b1(0)
              s.frat_valid[i] <<= b1(0)
            for i in range(ROB_SIZE):
              s.rob_valid[i] <<= b1(0)
              s.rob_done[i]  <<= b1(0)
            for i in range(IQ_SIZE):
              s.iq_valid[i] <<= b1(0)
            for i in range(SQ_SIZE):
              s.sq_valid[i] <<= b1(0)
            if ((s.fpu_busy_ooo == b1(1)) | (s.sel_fpu_v == b1(1))) & (s.fpu.resp_val == b1(0)):
              s.fpu_busy_ooo <<= b1(1)
              s.fpu_killed   <<= b1(1)
            if dmem_owner_next == b3(DM_SPEC_LD):
              s.dmem_ld_killed <<= b1(1)
          else:
            # ----------------------------------------------------------
            # 4b. Writeback Active CDBs into ROB & Deallocate Issued IQ Slots
            # ----------------------------------------------------------
            # W Parallel ALU CDBs
            for p in range(W):
              if s.alu_cdb_v[p] == b1(1):
                r_p = s.alu_cdb_rob[p]
                keep_p = (~s.br_mispred) | ((r_p - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
                if keep_p == b1(1):
                  s.rob_val[r_p]      <<= s.alu_cdb_val[p]
                  s.rob_done[r_p]     <<= b1(1)
                  s.rob_br_taken[r_p] <<= s.alu_br_tkn[p]
                  s.rob_next_pc[r_p]  <<= s.alu_br_tgt[p]
                s.iq_valid[s.sel_alu_iq[p]] <<= b1(0)

            # Returning Speculative Load CDB (`lsu_resp_cdb`)
            if s.lsu_resp_cdb_v == b1(1):
              r_l = s.lsu_resp_cdb_rob
              keep_l = (~s.br_mispred) | ((r_l - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
              if keep_l == b1(1):
                s.rob_val[r_l]  <<= s.lsu_resp_cdb_val
                s.rob_done[r_l] <<= b1(1)
            elif s.lsu_resp_exc == b1(1):
              r_l = s.lsu_resp_cdb_rob
              keep_l = (~s.br_mispred) | ((r_l - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
              if keep_l == b1(1):
                s.rob_exc[r_l]       <<= b1(1)
                s.rob_exc_cause[r_l] <<= s.lsu_resp_exc_c
                s.rob_exc_tval[r_l]  <<= s.lsu_resp_exc_tv
                s.rob_done[r_l]      <<= b1(1)

            # Store-to-Load Forwarding CDB (`lsu_fwd_cdb`)
            if s.lsu_fwd_cdb_v == b1(1):
              r_f = s.lsu_fwd_cdb_rob
              keep_f = (~s.br_mispred) | ((r_f - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
              if keep_f == b1(1):
                s.rob_val[r_f]  <<= s.lsu_fwd_cdb_val
                s.rob_done[r_f] <<= b1(1)
              s.iq_valid[s.sel_mem_iq] <<= b1(0)

            # Speculative Aligned Load Issued to dmem
            if s.dmem_req_kind == b3(DM_SPEC_LD):
              miq = s.sel_mem_iq
              s.dmem_ld_rob    <<= s.iq_rob[miq]
              s.dmem_ld_vaddr  <<= s.mem_iq_va
              s.dmem_ld_size   <<= s.iq_mem_size[miq]
              s.dmem_ld_uns    <<= s.iq_mem_uns[miq]
              s.dmem_ld_fp     <<= s.iq_is_fp_mem[miq]
              s.dmem_ld_killed <<= b1(0)
              s.iq_valid[miq]  <<= b1(0)

            # Store-AGU Completion (populates SQ, marks ROB done)
            if s.st_agu_fire == b1(1):
              miq = s.sel_mem_iq
              r_s = s.iq_rob[miq]
              sqi = s.iq_sq_idx[miq]
              keep_s = (~s.br_mispred) | ((r_s - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
              if keep_s == b1(1):
                s.sq_vaddr[sqi]    <<= s.mem_iq_va
                s.sq_paddr[sqi]    <<= s.mem_paddr
                s.sq_data[sqi]     <<= s.iq_s2_val[miq]
                s.sq_addr_rdy[sqi] <<= b1(1)
                s.sq_mis[sqi]      <<= b1(0)
                s.sq_exc[sqi]      <<= b1(0)
                s.rob_done[r_s]    <<= b1(1)
              s.iq_valid[miq] <<= b1(0)

            # Misaligned Load/Store detected in LSU-AGU -> defer to ROB head
            if s.mem_iq_mis_fire == b1(1):
              miq = s.sel_mem_iq
              r_m = s.iq_rob[miq]
              keep_m = (~s.br_mispred) | ((r_m - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
              if keep_m == b1(1):
                s.rob_mis_mem[r_m]   <<= b1(1)
                s.rob_mem_vaddr[r_m] <<= s.mem_iq_va
                s.rob_mem_wdata[r_m] <<= s.iq_s2_val[miq]
                if s.iq_is_store[miq] == b1(1):
                  sqi = s.iq_sq_idx[miq]
                  s.sq_addr_rdy[sqi] <<= b1(1)
                  s.sq_mis[sqi]      <<= b1(1)
              s.iq_valid[miq] <<= b1(0)

            # DTLB Canonical/Page Fault detected in LSU-AGU -> record in ROB
            if s.mem_iq_flt_fire == b1(1):
              miq = s.sel_mem_iq
              r_m = s.iq_rob[miq]
              keep_m = (~s.br_mispred) | ((r_m - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
              if keep_m == b1(1):
                s.rob_exc[r_m]       <<= b1(1)
                s.rob_exc_cause[r_m] <<= b6(CAUSE_STORE_PAGE_FAULT) if s.iq_is_store[miq] else b6(CAUSE_LOAD_PAGE_FAULT)
                s.rob_exc_tval[r_m]  <<= s.mem_iq_va
                s.rob_done[r_m]      <<= b1(1)
                if s.iq_is_store[miq] == b1(1):
                  sqi = s.iq_sq_idx[miq]
                  s.sq_addr_rdy[sqi] <<= b1(1)
                  s.sq_exc[sqi]      <<= b1(1)
              s.iq_valid[miq] <<= b1(0)

            # FPU Completion / Iterative Launch
            if s.fpu_cdb_v == b1(1):
              r_fp = s.fpu_cdb_rob
              keep_fp = (~s.br_mispred) | ((r_fp - s.rob_head) <= (s.br_mispred_rob - s.rob_head))
              if keep_fp == b1(1):
                s.rob_val[r_fp]  <<= s.fpu_cdb_val
                s.rob_done[r_fp] <<= b1(1)
            if s.sel_fpu_v == b1(1):
              fiq = s.sel_fpu_iq
              s.iq_valid[fiq] <<= b1(0)
              if s.fpu.resp_val == b1(0):
                # Launched multi-cycle FDIV / FSQRT
                r_fp = s.iq_rob[fiq]
                s.fpu_busy_ooo <<= b1(1)
                s.fpu_rob_r    <<= r_fp
                s.fpu_killed   <<= b1(1) if (s.br_mispred & ((r_fp - s.rob_head) > (s.br_mispred_rob - s.rob_head))) else b1(0)
            elif (s.fpu_busy_ooo == b1(1)) & (~s.fpu.resp_val) & s.br_mispred & ((s.fpu_rob_r - s.rob_head) > (s.br_mispred_rob - s.rob_head)):
              s.fpu_killed <<= b1(1)

            # ----------------------------------------------------------
            # 4c. Multi-CDB Wakeup of Waiting IQ Entries (W + 3 CDBs!)
            # ----------------------------------------------------------
            for i in range(IQ_SIZE):
              if s.iq_valid[i] == b1(1):
                # Wake src1
                if s.iq_s1_rdy[i] == b1(0):
                  t1 = s.iq_s1_tag[i]
                  for p in range(W):
                    if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == t1):
                      s.iq_s1_rdy[i] <<= b1(1); s.iq_s1_val[i] <<= s.alu_cdb_val[p]
                  if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == t1):
                    s.iq_s1_rdy[i] <<= b1(1); s.iq_s1_val[i] <<= s.lsu_resp_cdb_val
                  if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == t1):
                    s.iq_s1_rdy[i] <<= b1(1); s.iq_s1_val[i] <<= s.lsu_fwd_cdb_val
                  if s.fpu_cdb_v & (s.fpu_cdb_rob == t1):
                    s.iq_s1_rdy[i] <<= b1(1); s.iq_s1_val[i] <<= s.fpu_cdb_val
                # Wake src2
                if s.iq_s2_rdy[i] == b1(0):
                  t2 = s.iq_s2_tag[i]
                  for p in range(W):
                    if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == t2):
                      s.iq_s2_rdy[i] <<= b1(1); s.iq_s2_val[i] <<= s.alu_cdb_val[p]
                  if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == t2):
                    s.iq_s2_rdy[i] <<= b1(1); s.iq_s2_val[i] <<= s.lsu_resp_cdb_val
                  if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == t2):
                    s.iq_s2_rdy[i] <<= b1(1); s.iq_s2_val[i] <<= s.lsu_fwd_cdb_val
                  if s.fpu_cdb_v & (s.fpu_cdb_rob == t2):
                    s.iq_s2_rdy[i] <<= b1(1); s.iq_s2_val[i] <<= s.fpu_cdb_val
                # Wake src3 (FP FMA)
                if s.iq_s3_rdy[i] == b1(0):
                  t3 = s.iq_s3_tag[i]
                  for p in range(W):
                    if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == t3):
                      s.iq_s3_rdy[i] <<= b1(1); s.iq_s3_val[i] <<= s.alu_cdb_val[p]
                  if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == t3):
                    s.iq_s3_rdy[i] <<= b1(1); s.iq_s3_val[i] <<= s.lsu_resp_cdb_val
                  if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == t3):
                    s.iq_s3_rdy[i] <<= b1(1); s.iq_s3_val[i] <<= s.lsu_fwd_cdb_val
                  if s.fpu_cdb_v & (s.fpu_cdb_rob == t3):
                    s.iq_s3_rdy[i] <<= b1(1); s.iq_s3_val[i] <<= s.fpu_cdb_val

            # ----------------------------------------------------------
            # 4d. Eager Out-of-Order Branch Misprediction Recovery!
            # ----------------------------------------------------------
            if s.br_mispred == b1(1):
              br_age = s.br_mispred_rob - s.rob_head
              # Squash ROB entries strictly younger than br_mispred_rob
              for i in range(ROB_SIZE):
                if s.rob_valid[i] & ((b5(i) - s.rob_head) > br_age):
                  s.rob_valid[i] <<= b1(0)
                  s.rob_done[i]  <<= b1(0)

              new_tail = s.br_mispred_rob + b5(1)
              surv_cnt = zext(s.br_mispred_rob - next_rob_head, 6) + b6(1)
              s.rob_head <<= next_rob_head
              s.rob_tail <<= new_tail
              s.rob_cnt  <<= surv_cnt

              # Squash IQ entries strictly younger than br_mispred_rob
              for i in range(IQ_SIZE):
                if s.iq_valid[i] & ((s.iq_rob[i] - s.rob_head) > br_age):
                  s.iq_valid[i] <<= b1(0)

              # Squash SQ entries strictly younger than br_mispred_rob
              surv_sq = b4(0)
              for k in range(SQ_SIZE):
                if b4(k) < next_sq_cnt:
                  si = next_sq_head + b3(k)
                  if s.sq_valid[si] & ((s.sq_rob[si] - s.rob_head) > br_age):
                    s.sq_valid[si] <<= b1(0)
                  elif s.sq_valid[si] == b1(1):
                    surv_sq = surv_sq + b4(1)
              s.sq_head <<= next_sq_head
              s.sq_tail <<= next_sq_head + trunc(surv_sq, 3)
              s.sq_cnt  <<= surv_sq

              # Kill speculative dmem load if younger than mispredicted branch
              if (dmem_owner_next == b3(DM_SPEC_LD)) & ((s.dmem_ld_rob - s.rob_head) > br_age):
                s.dmem_ld_killed <<= b1(1)

              # Exact 1-cycle RAT & FRAT reconstruction from surviving ROB entries
              for r in range(32):
                s.rat_valid[r]  <<= b1(0)
                s.frat_valid[r] <<= b1(0)
              for k in range(ROB_SIZE):
                if b6(k) < surv_cnt:
                  ri   = next_rob_head + b5(k)
                  rd_r = s.rob_rd[ri]
                  if s.rob_we_x[ri] & (rd_r != b5(0)):
                    s.rat_valid[rd_r] <<= b1(1)
                    s.rat_tag[rd_r]   <<= ri
                  if s.rob_we_f[ri] == b1(1):
                    s.frat_valid[rd_r] <<= b1(1)
                    s.frat_tag[rd_r]   <<= ri

              # Flush Front-End & Restore BPU GHR / RAS
              s.f2d_cnt       <<= b4(0)
              s.fetch_pc      <<= s.br_mispred_tgt
              s.if_hi_pending <<= b1(0)
              s.if_exc_hold   <<= b1(0)
              s.if_wait_imem  <<= b1(0)
              s.if_epoch      <<= s.if_epoch + b2(1)
              if s.br_mispred_isbr == b1(1):
                s.ghr <<= concat(s.br_mispred_ghr[0:5], s.br_mispred_tkn)
              else:
                s.ghr <<= s.br_mispred_ghr
              if s.br_mispred_type == b2(BTB_CALL):
                s.ras[s.br_mispred_rsp] <<= s.br_mispred_link
                s.ras_sp                <<= s.br_mispred_rsp + b3(1)
              elif s.br_mispred_type == b2(BTB_RET):
                s.ras_sp <<= s.br_mispred_rsp - b3(1)
              else:
                s.ras_sp <<= s.br_mispred_rsp
            else:
              # --------------------------------------------------------
              # 4e. W-Wide Rename & Dispatch from F2D into ROB + IQ + SQ
              # --------------------------------------------------------
              disp_cnt   = b4(0)
              rob_t_cur  = s.rob_tail
              rob_c_cur  = next_rob_cnt
              sq_t_cur   = s.sq_tail
              sq_c_cur   = next_sq_cnt
              iq_alloc_m = b16(0)
              # Mark currently occupied IQ slots (excluding slots freed this cycle!)
              for i in range(IQ_SIZE):
                freed_i = b1(0)
                for p in range(W):
                  if s.sel_alu_v[p] & (s.sel_alu_iq[p] == b4(i)):
                    freed_i = b1(1)
                if s.sel_fpu_v & (s.sel_fpu_iq == b4(i)):
                  freed_i = b1(1)
                if (s.lsu_fwd_cdb_v | (s.dmem_req_kind == b3(DM_SPEC_LD)) | s.st_agu_fire | s.mem_iq_mis_fire | s.mem_iq_flt_fire) & (s.sel_mem_iq == b4(i)):
                  freed_i = b1(1)
                if s.iq_valid[i] & (~freed_i):
                  iq_alloc_m = iq_alloc_m | (b16(1) << b16(i))

              # Commit mask for bypassing newly committed values into dispatched operands
              stop_d = b1(0)
              if (s.head_state != b3(HEAD_IDLE)) | (s.launch_amo == b1(1)):
                stop_d = b1(1)

              # Track intra-bundle destination registers across lanes 0..W-1
              # (using simple scalar checks inside the unrolled W-iteration loop)
              for k in range(W):
                if (stop_d == b1(0)) & (b4(k) < s.f2d_cnt):
                  if s.dec_is_serial[k] == b1(1):
                    stop_d = b1(1)
                  else:
                    need_sq = s.dec_is_store[k]
                    has_rob = rob_c_cur < b6(ROB_SIZE)
                    has_sq  = (~need_sq) | (sq_c_cur < b4(SQ_SIZE))
                    # Find first free IQ slot
                    iq_fnd  = b1(0)
                    iq_slot = b4(0)
                    for ii in range(IQ_SIZE):
                      if (iq_fnd == b1(0)) & (trunc(iq_alloc_m >> b16(ii), 1) == b1(0)):
                        iq_fnd  = b1(1)
                        iq_slot = b4(ii)
                    if has_rob & has_sq & iq_fnd:
                      r_new = rob_t_cur
                      iq_alloc_m = iq_alloc_m | (b16(1) << zext(iq_slot, 16))

                      # --- Resolve Operand 1 (Intra-bundle > RAT/ROB/CDB > Committed ARF) ---
                      s1_rdy = b1(1)
                      s1_tag = b5(0)
                      s1_val = b64(0)
                      if s.dec_use_rs1_x[k] == b1(1):
                        rs1_k = s.dec_rs1[k]
                        if rs1_k == b5(0):
                          s1_rdy = b1(1); s1_val = b64(0)
                        else:
                          # Check intra-bundle earlier lanes j < k
                          intra1 = b1(0)
                          for j in range(k):
                            if s.dec_we_x[j] & (s.dec_rd[j] == rs1_k):
                              intra1 = b1(1)
                              s1_rdy = b1(0)
                              s1_tag = s.rob_tail + b5(j)
                          if intra1 == b1(0):
                            if s.rat_valid[rs1_k] == b1(1):
                              rt = s.rat_tag[rs1_k]
                              # Check if rt is committing THIS cycle
                              comm_hit = b1(0)
                              for c in range(W):
                                if (b4(c) < s.commit_cnt) & ((s.rob_head + b5(c)) == rt):
                                  comm_hit = b1(1)
                              if (comm_hit == b1(1)) | (s.rob_done[rt] == b1(1)):
                                s1_rdy = b1(1); s1_val = s.rob_val[rt]
                              else:
                                s1_rdy = b1(0); s1_tag = rt
                                for p in range(W):
                                  if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == rt):
                                    s1_rdy = b1(1); s1_val = s.alu_cdb_val[p]
                                if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == rt):
                                  s1_rdy = b1(1); s1_val = s.lsu_resp_cdb_val
                                if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == rt):
                                  s1_rdy = b1(1); s1_val = s.lsu_fwd_cdb_val
                                if s.fpu_cdb_v & (s.fpu_cdb_rob == rt):
                                  s1_rdy = b1(1); s1_val = s.fpu_cdb_val
                            else:
                              s1_rdy = b1(1); s1_val = s.xreg[rs1_k]
                              for c in range(W):
                                if b4(c) < s.commit_cnt:
                                  ci = s.rob_head + b5(c)
                                  if s.rob_we_x[ci] & (s.rob_rd[ci] == rs1_k):
                                    s1_val = s.rob_val[ci]
                      elif s.dec_use_rs1_f[k] == b1(1):
                        rs1_k = s.dec_rs1[k]
                        intra1 = b1(0)
                        for j in range(k):
                          if s.dec_we_f[j] & (s.dec_rd[j] == rs1_k):
                            intra1 = b1(1)
                            s1_rdy = b1(0)
                            s1_tag = s.rob_tail + b5(j)
                        if intra1 == b1(0):
                          if s.frat_valid[rs1_k] == b1(1):
                            rt = s.frat_tag[rs1_k]
                            comm_hit = b1(0)
                            for c in range(W):
                              if (b4(c) < s.commit_cnt) & ((s.rob_head + b5(c)) == rt):
                                comm_hit = b1(1)
                            if (comm_hit == b1(1)) | (s.rob_done[rt] == b1(1)):
                              s1_rdy = b1(1); s1_val = s.rob_val[rt]
                            else:
                              s1_rdy = b1(0); s1_tag = rt
                              for p in range(W):
                                if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == rt):
                                  s1_rdy = b1(1); s1_val = s.alu_cdb_val[p]
                              if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == rt):
                                s1_rdy = b1(1); s1_val = s.lsu_resp_cdb_val
                              if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == rt):
                                s1_rdy = b1(1); s1_val = s.lsu_fwd_cdb_val
                              if s.fpu_cdb_v & (s.fpu_cdb_rob == rt):
                                s1_rdy = b1(1); s1_val = s.fpu_cdb_val
                          else:
                            s1_rdy = b1(1); s1_val = s.freg[rs1_k]
                            for c in range(W):
                              if b4(c) < s.commit_cnt:
                                ci = s.rob_head + b5(c)
                                if s.rob_we_f[ci] & (s.rob_rd[ci] == rs1_k):
                                  s1_val = s.rob_val[ci]

                      # --- Resolve Operand 2 ---
                      s2_rdy = b1(1)
                      s2_tag = b5(0)
                      s2_val = b64(0)
                      if s.dec_use_rs2_x[k] == b1(1):
                        rs2_k = s.dec_rs2[k]
                        if rs2_k == b5(0):
                          s2_rdy = b1(1); s2_val = b64(0)
                        else:
                          intra2 = b1(0)
                          for j in range(k):
                            if s.dec_we_x[j] & (s.dec_rd[j] == rs2_k):
                              intra2 = b1(1)
                              s2_rdy = b1(0)
                              s2_tag = s.rob_tail + b5(j)
                          if intra2 == b1(0):
                            if s.rat_valid[rs2_k] == b1(1):
                              rt = s.rat_tag[rs2_k]
                              comm_hit = b1(0)
                              for c in range(W):
                                if (b4(c) < s.commit_cnt) & ((s.rob_head + b5(c)) == rt):
                                  comm_hit = b1(1)
                              if (comm_hit == b1(1)) | (s.rob_done[rt] == b1(1)):
                                s2_rdy = b1(1); s2_val = s.rob_val[rt]
                              else:
                                s2_rdy = b1(0); s2_tag = rt
                                for p in range(W):
                                  if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == rt):
                                    s2_rdy = b1(1); s2_val = s.alu_cdb_val[p]
                                if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == rt):
                                  s2_rdy = b1(1); s2_val = s.lsu_resp_cdb_val
                                if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == rt):
                                  s2_rdy = b1(1); s2_val = s.lsu_fwd_cdb_val
                                if s.fpu_cdb_v & (s.fpu_cdb_rob == rt):
                                  s2_rdy = b1(1); s2_val = s.fpu_cdb_val
                            else:
                              s2_rdy = b1(1); s2_val = s.xreg[rs2_k]
                              for c in range(W):
                                if b4(c) < s.commit_cnt:
                                  ci = s.rob_head + b5(c)
                                  if s.rob_we_x[ci] & (s.rob_rd[ci] == rs2_k):
                                    s2_val = s.rob_val[ci]
                      elif s.dec_use_rs2_f[k] == b1(1):
                        rs2_k = s.dec_rs2[k]
                        intra2 = b1(0)
                        for j in range(k):
                          if s.dec_we_f[j] & (s.dec_rd[j] == rs2_k):
                            intra2 = b1(1)
                            s2_rdy = b1(0)
                            s2_tag = s.rob_tail + b5(j)
                        if intra2 == b1(0):
                          if s.frat_valid[rs2_k] == b1(1):
                            rt = s.frat_tag[rs2_k]
                            comm_hit = b1(0)
                            for c in range(W):
                              if (b4(c) < s.commit_cnt) & ((s.rob_head + b5(c)) == rt):
                                comm_hit = b1(1)
                            if (comm_hit == b1(1)) | (s.rob_done[rt] == b1(1)):
                              s2_rdy = b1(1); s2_val = s.rob_val[rt]
                            else:
                              s2_rdy = b1(0); s2_tag = rt
                              for p in range(W):
                                if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == rt):
                                  s2_rdy = b1(1); s2_val = s.alu_cdb_val[p]
                              if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == rt):
                                s2_rdy = b1(1); s2_val = s.lsu_resp_cdb_val
                              if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == rt):
                                s2_rdy = b1(1); s2_val = s.lsu_fwd_cdb_val
                              if s.fpu_cdb_v & (s.fpu_cdb_rob == rt):
                                s2_rdy = b1(1); s2_val = s.fpu_cdb_val
                          else:
                            s2_rdy = b1(1); s2_val = s.freg[rs2_k]
                            for c in range(W):
                              if b4(c) < s.commit_cnt:
                                ci = s.rob_head + b5(c)
                                if s.rob_we_f[ci] & (s.rob_rd[ci] == rs2_k):
                                  s2_val = s.rob_val[ci]

                      # --- Resolve Operand 3 (FP FMA) ---
                      s3_rdy = b1(1)
                      s3_tag = b5(0)
                      s3_val = b64(0)
                      if s.dec_use_rs3_f[k] == b1(1):
                        rs3_k = s.dec_rs3[k]
                        intra3 = b1(0)
                        for j in range(k):
                          if s.dec_we_f[j] & (s.dec_rd[j] == rs3_k):
                            intra3 = b1(1)
                            s3_rdy = b1(0)
                            s3_tag = s.rob_tail + b5(j)
                        if intra3 == b1(0):
                          if s.frat_valid[rs3_k] == b1(1):
                            rt = s.frat_tag[rs3_k]
                            comm_hit = b1(0)
                            for c in range(W):
                              if (b4(c) < s.commit_cnt) & ((s.rob_head + b5(c)) == rt):
                                comm_hit = b1(1)
                            if (comm_hit == b1(1)) | (s.rob_done[rt] == b1(1)):
                              s3_rdy = b1(1); s3_val = s.rob_val[rt]
                            else:
                              s3_rdy = b1(0); s3_tag = rt
                              for p in range(W):
                                if s.alu_cdb_v[p] & (s.alu_cdb_rob[p] == rt):
                                  s3_rdy = b1(1); s3_val = s.alu_cdb_val[p]
                              if s.lsu_resp_cdb_v & (s.lsu_resp_cdb_rob == rt):
                                s3_rdy = b1(1); s3_val = s.lsu_resp_cdb_val
                              if s.lsu_fwd_cdb_v & (s.lsu_fwd_cdb_rob == rt):
                                s3_rdy = b1(1); s3_val = s.lsu_fwd_cdb_val
                              if s.fpu_cdb_v & (s.fpu_cdb_rob == rt):
                                s3_rdy = b1(1); s3_val = s.fpu_cdb_val
                          else:
                            s3_rdy = b1(1); s3_val = s.freg[rs3_k]
                            for c in range(W):
                              if b4(c) < s.commit_cnt:
                                ci = s.rob_head + b5(c)
                                if s.rob_we_f[ci] & (s.rob_rd[ci] == rs3_k):
                                  s3_val = s.rob_val[ci]

                      # --- Allocate ROB Entry ---
                      s.rob_valid[r_new]     <<= b1(1)
                      s.rob_done[r_new]      <<= b1(0)
                      s.rob_pc[r_new]        <<= s.f2d_pc[k]
                      s.rob_next_pc[r_new]   <<= s.f2d_pc[k] + s.dec_inst_len[k]
                      s.rob_raw[r_new]       <<= s.f2d_raw[k]
                      s.rob_is_rvc[r_new]    <<= s.dec_is_rvc[k]
                      s.rob_rd[r_new]        <<= s.dec_rd[k]
                      s.rob_we_x[r_new]      <<= s.dec_we_x[k]
                      s.rob_we_f[r_new]      <<= s.dec_we_f[k]
                      s.rob_val[r_new]       <<= b64(0)
                      s.rob_is_store[r_new]  <<= s.dec_is_store[k]
                      s.rob_is_ctrl[r_new]   <<= s.dec_is_br[k] | s.dec_is_jal[k] | s.dec_is_jalr[k]
                      s.rob_is_br[r_new]     <<= s.dec_is_br[k]
                      s.rob_br_type[r_new]   <<= s.dec_br_type[k]
                      s.rob_br_taken[r_new]  <<= b1(0)
                      s.rob_ghr[r_new]       <<= s.f2d_ghr[k]
                      s.rob_ras_sp[r_new]    <<= s.f2d_ras_sp[k]
                      s.rob_mis_mem[r_new]   <<= b1(0)
                      s.rob_mem_is_fp[r_new] <<= s.dec_is_fp_mem[k]
                      s.rob_mem_size[r_new]  <<= s.dec_mem_size[k]
                      s.rob_mem_uns[r_new]   <<= s.dec_mem_uns[k]
                      s.rob_mem_vaddr[r_new] <<= b64(0)
                      s.rob_mem_wdata[r_new] <<= b64(0)
                      s.rob_exc[r_new]       <<= b1(0)
                      s.rob_exc_cause[r_new] <<= b6(0)
                      s.rob_exc_tval[r_new]  <<= b64(0)

                      # --- Allocate Store Queue Entry (if Store) ---
                      my_sq = sq_t_cur
                      if need_sq == b1(1):
                        s.sq_valid[my_sq]    <<= b1(1)
                        s.sq_rob[my_sq]      <<= r_new
                        s.sq_addr_rdy[my_sq] <<= b1(0)
                        s.sq_vaddr[my_sq]    <<= b64(0)
                        s.sq_paddr[my_sq]    <<= b64(0)
                        s.sq_data[my_sq]     <<= b64(0)
                        s.sq_size[my_sq]     <<= s.dec_mem_size[k]
                        s.sq_mis[my_sq]      <<= b1(0)
                        s.sq_exc[my_sq]      <<= b1(0)
                        sq_t_cur = sq_t_cur + b3(1)
                        sq_c_cur = sq_c_cur + b4(1)

                      # --- Allocate Issue Queue Entry ---
                      s.iq_valid[iq_slot]     <<= b1(1)
                      s.iq_rob[iq_slot]       <<= r_new
                      s.iq_fu[iq_slot]        <<= s.dec_fu[k]
                      s.iq_pc[iq_slot]        <<= s.f2d_pc[k]
                      s.iq_inst_len[iq_slot]  <<= s.dec_inst_len[k]
                      s.iq_imm[iq_slot]       <<= s.dec_imm[k]
                      s.iq_alu_op[iq_slot]    <<= s.dec_alu_op[k]
                      s.iq_alu_a_pc[iq_slot]  <<= s.dec_alu_a_pc[k]
                      s.iq_alu_b_imm[iq_slot] <<= s.dec_alu_b_imm[k]
                      s.iq_is_br[iq_slot]     <<= s.dec_is_br[k]
                      s.iq_br_f3[iq_slot]     <<= s.dec_br_f3[k]
                      s.iq_is_jal[iq_slot]    <<= s.dec_is_jal[k]
                      s.iq_is_jalr[iq_slot]   <<= s.dec_is_jalr[k]
                      s.iq_br_type[iq_slot]   <<= s.dec_br_type[k]
                      s.iq_pred_tkn[iq_slot]  <<= s.f2d_pred_taken[k]
                      s.iq_pred_tgt[iq_slot]  <<= s.f2d_pred_target[k]
                      s.iq_ghr[iq_slot]       <<= s.f2d_ghr[k]
                      s.iq_ras_sp[iq_slot]    <<= s.f2d_ras_sp[k]
                      s.iq_is_store[iq_slot]  <<= s.dec_is_store[k]
                      s.iq_is_fp_mem[iq_slot] <<= s.dec_is_fp_mem[k]
                      s.iq_mem_size[iq_slot]  <<= s.dec_mem_size[k]
                      s.iq_mem_uns[iq_slot]   <<= s.dec_mem_uns[k]
                      s.iq_sq_idx[iq_slot]    <<= my_sq
                      s.iq_fpu_op[iq_slot]    <<= s.dec_fpu_op[k]
                      s.iq_fpu_dbl[iq_slot]   <<= s.dec_fpu_dbl[k]
                      s.iq_fpu_rm[iq_slot]    <<= s.dec_fpu_rm[k]
                      s.iq_s1_rdy[iq_slot]    <<= s1_rdy
                      s.iq_s1_tag[iq_slot]    <<= s1_tag
                      s.iq_s1_val[iq_slot]    <<= s1_val
                      s.iq_s2_rdy[iq_slot]    <<= s2_rdy
                      s.iq_s2_tag[iq_slot]    <<= s2_tag
                      s.iq_s2_val[iq_slot]    <<= s2_val
                      s.iq_s3_rdy[iq_slot]    <<= s3_rdy
                      s.iq_s3_tag[iq_slot]    <<= s3_tag
                      s.iq_s3_val[iq_slot]    <<= s3_val

                      # --- Update RAT / FRAT in Program Order ---
                      rd_k = s.dec_rd[k]
                      if s.dec_we_x[k] & (rd_k != b5(0)):
                        s.rat_valid[rd_k] <<= b1(1)
                        s.rat_tag[rd_k]   <<= r_new
                      if s.dec_we_f[k] == b1(1):
                        s.frat_valid[rd_k] <<= b1(1)
                        s.frat_tag[rd_k]   <<= r_new

                      rob_t_cur = rob_t_cur + b5(1)
                      rob_c_cur = rob_c_cur + b6(1)
                      disp_cnt  = disp_cnt + b4(1)
                    else:
                      stop_d = b1(1)

              s.rob_head <<= next_rob_head
              s.rob_tail <<= rob_t_cur
              s.rob_cnt  <<= rob_c_cur
              s.sq_head  <<= next_sq_head
              s.sq_tail  <<= sq_t_cur
              s.sq_cnt   <<= sq_c_cur

              # Shift remaining F2D entries if partial dispatch occurred
              f2d_rem = s.f2d_cnt - disp_cnt
              if (s.launch_amo == b1(0)) & (disp_cnt != b4(0)):
                if f2d_rem == b4(0):
                  s.f2d_cnt <<= b4(0)
                else:
                  for dst in range(W):
                    if b4(dst) < f2d_rem:
                      src_idx = b4(dst) + disp_cnt
                      s.f2d_pc[dst]          <<= s.f2d_pc[src_idx]
                      s.f2d_raw[dst]         <<= s.f2d_raw[src_idx]
                      s.f2d_pred_taken[dst]  <<= s.f2d_pred_taken[src_idx]
                      s.f2d_pred_target[dst] <<= s.f2d_pred_target[src_idx]
                      s.f2d_ghr[dst]         <<= s.f2d_ghr[src_idx]
                      s.f2d_ras_sp[dst]      <<= s.f2d_ras_sp[src_idx]
                      s.f2d_exc[dst]         <<= s.f2d_exc[src_idx]
                      s.f2d_exc_cause[dst]   <<= s.f2d_exc_cause[src_idx]
                      s.f2d_exc_tval[dst]    <<= s.f2d_exc_tval[src_idx]
                  s.f2d_cnt <<= f2d_rem

              # --------------------------------------------------------
              # 4f. W-Wide Front-End Fetch (Multi-Line 1 KiB L1 I-Cache + BPU)
              # --------------------------------------------------------
              imem_ok_resp  = s.if_wait_imem & s.imem.resp.val & (s.imem.resp.msg.opaque[0:2] == s.if_epoch)
              imem_err_resp = imem_ok_resp & (s.imem.resp.msg.test != b2(0))
              imem_val_resp = imem_ok_resp & (s.imem.resp.msg.test == b2(0))

              ic_lo_pre = ic_lo_next
              ic_hi_pre = ic_hi_next
              if imem_val_resp == b1(1):
                fidx = s.if_fill_paddr[3:10]
                if fidx[6:7] == b1(0):
                  ic_lo_next = ic_lo_next | (b64(1) << zext(fidx[0:6], 64))
                else:
                  ic_hi_next = ic_hi_next | (b64(1) << zext(fidx[0:6], 64))
                ic_dirty        = b1(1)
                s.ic_tag[fidx]  <<= s.if_fill_paddr[10:56]
                s.ic_data[fidx] <<= s.imem.resp.msg.data
                s.if_wait_imem  <<= b1(0)
              elif imem_err_resp == b1(1):
                s.if_wait_imem  <<= b1(0)

              # Refill F2D whenever it is empty or completely drained on this cycle!
              f2d_can_refill = (s.f2d_cnt == b4(0)) | ((s.launch_amo == b1(0)) & (f2d_rem == b4(0)))
              if f2d_can_refill & (s.launch_amo == b1(0)) & (s.wfi_stall == b1(0)) & (s.if_exc_hold == b1(0)):
                if ptw_imem_fault == b1(1):
                  s.f2d_cnt            <<= b4(1)
                  s.f2d_pc[0]          <<= s.fetch_pc
                  s.f2d_raw[0]         <<= b32(0)
                  s.f2d_pred_taken[0]  <<= b1(0)
                  s.f2d_pred_target[0] <<= s.fetch_pc
                  s.f2d_ghr[0]         <<= s.ghr
                  s.f2d_ras_sp[0]      <<= s.ras_sp
                  s.f2d_exc[0]         <<= b1(1)
                  s.f2d_exc_cause[0]   <<= ptw_fault_cause
                  s.f2d_exc_tval[0]    <<= ptw_fault_tval
                  s.if_hi_pending      <<= b1(0)
                  s.if_exc_hold        <<= b1(1)
                elif imem_err_resp == b1(1):
                  s.f2d_cnt            <<= b4(1)
                  s.f2d_pc[0]          <<= s.fetch_pc
                  s.f2d_raw[0]         <<= b32(0)
                  s.f2d_pred_taken[0]  <<= b1(0)
                  s.f2d_pred_target[0] <<= s.fetch_pc
                  s.f2d_ghr[0]         <<= s.ghr
                  s.f2d_ras_sp[0]      <<= s.ras_sp
                  s.f2d_exc[0]         <<= b1(1)
                  s.f2d_exc_cause[0]   <<= b6(CAUSE_INST_ACCESS_FAULT)
                  s.f2d_exc_tval[0]    <<= s.if_va
                  s.if_hi_pending      <<= b1(0)
                  s.if_exc_hold        <<= b1(1)
                elif s.if_fault == b1(1):
                  s.f2d_cnt            <<= b4(1)
                  s.f2d_pc[0]          <<= s.fetch_pc
                  s.f2d_raw[0]         <<= b32(0)
                  s.f2d_pred_taken[0]  <<= b1(0)
                  s.f2d_pred_target[0] <<= s.fetch_pc
                  s.f2d_ghr[0]         <<= s.ghr
                  s.f2d_ras_sp[0]      <<= s.ras_sp
                  s.f2d_exc[0]         <<= b1(1)
                  s.f2d_exc_cause[0]   <<= b6(CAUSE_INST_PAGE_FAULT)
                  s.f2d_exc_tval[0]    <<= s.if_va
                  s.if_hi_pending      <<= b1(0)
                  s.if_exc_hold        <<= b1(1)
                elif s.if_tlb_ok == b1(1):
                  pa0    = s.if_paddr
                  pa0_al = pa0 & b64(0xFFFFFFFFFFFFFFF8)
                  pg_off = pa0[3:12]  # 8-byte word index within 4 KiB page (0..511)

                  # Look up 4 consecutive 8-byte I-Cache lines (up to 32 bytes!)
                  # Use pre-fill valid masks so an in-flight fill never falsely
                  # hits stale ic_tag/ic_data before the clock edge flips.
                  i0 = pa0_al[3:10]; t0 = pa0_al[10:56]
                  v0 = trunc(ic_lo_pre >> zext(i0[0:6], 64), 1) if i0[6:7] == b1(0) else trunc(ic_hi_pre >> zext(i0[0:6], 64), 1)
                  h0 = (v0 == b1(1)) & (s.ic_tag[i0] == t0)
                  fill0 = imem_val_resp & (s.if_fill_paddr == pa0_al)
                  ok0 = fill0 | h0
                  w0  = s.imem.resp.msg.data if fill0 else s.ic_data[i0]

                  pa1_al = pa0_al + b64(8)
                  i1 = pa1_al[3:10]; t1 = pa1_al[10:56]
                  v1 = trunc(ic_lo_pre >> zext(i1[0:6], 64), 1) if i1[6:7] == b1(0) else trunc(ic_hi_pre >> zext(i1[0:6], 64), 1)
                  ok1 = (pg_off < b9(511)) & (v1 == b1(1)) & (s.ic_tag[i1] == t1)
                  w1  = s.ic_data[i1]

                  pa2_al = pa0_al + b64(16)
                  i2 = pa2_al[3:10]; t2 = pa2_al[10:56]
                  v2 = trunc(ic_lo_pre >> zext(i2[0:6], 64), 1) if i2[6:7] == b1(0) else trunc(ic_hi_pre >> zext(i2[0:6], 64), 1)
                  ok2 = (pg_off < b9(510)) & (v2 == b1(1)) & (s.ic_tag[i2] == t2)
                  w2  = s.ic_data[i2]

                  pa3_al = pa0_al + b64(24)
                  i3 = pa3_al[3:10]; t3 = pa3_al[10:56]
                  v3 = trunc(ic_lo_pre >> zext(i3[0:6], 64), 1) if i3[6:7] == b1(0) else trunc(ic_hi_pre >> zext(i3[0:6], 64), 1)
                  ok3 = (pg_off < b9(509)) & (v3 == b1(1)) & (s.ic_tag[i3] == t3)
                  w3  = s.ic_data[i3]

                  if ok0 == b1(1):
                    if s.if_hi_pending == b1(1):
                      # Finish straddling 32-bit instruction in Lane 0
                      raw32 = concat(trunc(w0, 16), s.if_lo16)
                      ilen  = b64(4)
                      bidx  = s.fetch_pc[1:7]
                      bhit  = (trunc(s.btb_valid >> zext(bidx, 64), 1) == b1(1)) & (s.btb_tag[bidx] == s.fetch_pc[7:64])
                      btp   = s.btb_type[bidx]
                      hidx  = bidx ^ s.ghr
                      ptkn  = b1(0)
                      ptgt  = s.fetch_pc + ilen
                      if bhit == b1(1):
                        if btp == b2(BTB_COND):
                          ptkn = s.bht[hidx][1:2]
                          if ptkn == b1(1): ptgt = s.btb_target[bidx]
                        elif btp == b2(BTB_RET):
                          ptkn = b1(1)
                          ptgt = s.ras[s.ras_sp - b3(1)]
                        else:
                          ptkn = b1(1)
                          ptgt = s.btb_target[bidx]
                      s.f2d_cnt            <<= b4(1)
                      s.f2d_pc[0]          <<= s.fetch_pc
                      s.f2d_raw[0]         <<= raw32
                      s.f2d_pred_taken[0]  <<= ptkn
                      s.f2d_pred_target[0] <<= ptgt
                      s.f2d_ghr[0]         <<= s.ghr
                      s.f2d_ras_sp[0]      <<= s.ras_sp
                      s.f2d_exc[0]         <<= b1(0)
                      s.if_hi_pending      <<= b1(0)
                      s.fetch_pc           <<= ptgt
                      if bhit & (btp == b2(BTB_COND)):
                        s.ghr <<= concat(s.ghr[0:5], ptkn)
                      elif bhit & (btp == b2(BTB_CALL)):
                        s.ras[s.ras_sp] <<= s.fetch_pc + ilen
                        s.ras_sp        <<= s.ras_sp + b3(1)
                      elif bhit & (btp == b2(BTB_RET)):
                        s.ras_sp <<= s.ras_sp - b3(1)
                    else:
                      # Extract up to W mixed 16/32-bit instructions across w0..w3!
                      cur_off    = zext(pa0[0:3], 6)
                      cur_pc     = s.fetch_pc
                      cur_ghr    = s.ghr
                      cur_rsp    = s.ras_sp
                      fcnt       = b4(0)
                      stop_f     = b1(0)

                      for lane in range(W):
                        if (stop_f == b1(0)) & (cur_off[5:6] == b1(0)):
                          wsel = cur_off[3:5]
                          boff = cur_off[0:3]
                          if   wsel == b2(0): wc = w0; wc_ok = ok0; wn = w1; wn_ok = ok1
                          elif wsel == b2(1): wc = w1; wc_ok = ok1; wn = w2; wn_ok = ok2
                          elif wsel == b2(2): wc = w2; wc_ok = ok2; wn = w3; wn_ok = ok3
                          else:               wc = w3; wc_ok = ok3; wn = b64(0); wn_ok = b1(0)

                          if wc_ok == b1(1):
                            sh_b    = zext(boff, 64) << b64(3)
                            shifted = wc >> sh_b
                            lo16    = trunc(shifted, 16)
                            got_i   = b1(0)
                            raw32   = b32(0)
                            ilen    = b64(4)
                            if lo16[0:2] != b2(3):
                              raw32 = zext(lo16, 32); ilen = b64(2); got_i = b1(1)
                            elif boff != b3(6):
                              raw32 = trunc(shifted, 32); ilen = b64(4); got_i = b1(1)
                            elif wn_ok == b1(1):
                              raw32 = concat(trunc(wn, 16), lo16); ilen = b64(4); got_i = b1(1)
                            else:
                              stop_f = b1(1)
                              if lane == 0:
                                s.if_lo16       <<= lo16
                                s.if_hi_pending <<= b1(1)

                            if got_i == b1(1):
                              bidx = cur_pc[1:7]
                              bhit = (trunc(s.btb_valid >> zext(bidx, 64), 1) == b1(1)) & (s.btb_tag[bidx] == cur_pc[7:64])
                              btp  = s.btb_type[bidx]
                              hidx = bidx ^ cur_ghr
                              ptkn = b1(0)
                              ptgt = cur_pc + ilen
                              if bhit == b1(1):
                                if btp == b2(BTB_COND):
                                  ptkn = s.bht[hidx][1:2]
                                  if ptkn == b1(1): ptgt = s.btb_target[bidx]
                                elif btp == b2(BTB_RET):
                                  ptkn = b1(1)
                                  ptgt = s.ras[cur_rsp - b3(1)]
                                else:
                                  ptkn = b1(1)
                                  ptgt = s.btb_target[bidx]

                              s.f2d_pc[lane]          <<= cur_pc
                              s.f2d_raw[lane]         <<= raw32
                              s.f2d_pred_taken[lane]  <<= ptkn
                              s.f2d_pred_target[lane] <<= ptgt
                              s.f2d_ghr[lane]         <<= cur_ghr
                              s.f2d_ras_sp[lane]      <<= cur_rsp
                              s.f2d_exc[lane]         <<= b1(0)
                              fcnt = fcnt + b4(1)

                              if bhit & (btp == b2(BTB_COND)):
                                cur_ghr = concat(cur_ghr[0:5], ptkn)
                              elif bhit & (btp == b2(BTB_CALL)):
                                s.ras[cur_rsp] <<= cur_pc + ilen
                                cur_rsp = cur_rsp + b3(1)
                              elif bhit & (btp == b2(BTB_RET)):
                                cur_rsp = cur_rsp - b3(1)

                              cur_pc  = ptgt
                              cur_off = cur_off + trunc(ilen, 6)
                              if ptkn == b1(1):
                                stop_f = b1(1)
                          else:
                            stop_f = b1(1)

                      if fcnt != b4(0):
                        s.f2d_cnt  <<= fcnt
                        s.fetch_pc <<= cur_pc
                        s.ghr      <<= cur_ghr
                        s.ras_sp   <<= cur_rsp
                  else:
                    # Only enter wait state when up_ifcs_and_arb actually fired imem.req
                    if s.imem_req_fire == b1(1):
                      s.if_wait_imem  <<= b1(1)
                      s.if_fill_paddr <<= pa0_al

        if ic_dirty == b1(1):
          s.ic_val_lo <<= ic_lo_next
          s.ic_val_hi <<= ic_hi_next

        # ==============================================================
        # 5. Commit Strobe & Multi-Commit Retired Instruction Counter
        # ==============================================================
        if retire_cnt != b4(0):
          s.commit_r      <<= b1(1)
          s.commit_pc_r   <<= c_pc
          s.commit_inst_r <<= c_inst
          if (s.csr_mcountinhibit[2:3] == b1(0)) & (wrote_instret == b1(0)):
            s.csr_minstret <<= s.csr_minstret + zext(retire_cnt, 64)

        # ==============================================================
        # 6. Unified RISC-V Trap Controller (M-mode & Delegated S-mode)
        # ==============================================================
        if do_trap == b1(1):
          s.lr_valid <<= b1(0)
          deleg_mask = s.csr_mideleg if trap_is_irq == b1(1) else s.csr_medeleg
          deleg_bit  = trunc(deleg_mask >> zext(trap_cause, 64), 1)
          to_s       = (s.priv != b2(PRIV_M)) & (deleg_bit == b1(1))
          cause_val  = (b64(1) << b64(63)) | zext(trap_cause, 64) if trap_is_irq == b1(1) else zext(trap_cause, 64)

          ms_base = (s.csr_mstatus | b64(0x6000)) if fs_set_dirty == b1(1) else s.csr_mstatus
          if to_s == b1(1):
            s.csr_sepc   <<= trap_epc
            s.csr_scause <<= cause_val
            s.csr_stval  <<= trap_tval
            old_sie = ms_base[1:2]
            ms = ms_base & b64(0xFFFFFFFFFFFFFEDD)
            ms = ms | (zext(old_sie, 64) << b64(5)) | (zext(s.priv[0:1], 64) << b64(8))
            s.csr_mstatus <<= ms
            s.priv        <<= b2(PRIV_S)
            base_tvec = s.csr_stvec & b64(0xFFFFFFFFFFFFFFFC)
            if (s.csr_stvec[0:1] == b1(1)) & (trap_is_irq == b1(1)):
              tpc = base_tvec + (zext(trap_cause, 64) << b64(2))
            else:
              tpc = base_tvec
            s.arch_pc  <<= tpc
            s.fetch_pc <<= tpc
          else:
            s.csr_mepc   <<= trap_epc
            s.csr_mcause <<= cause_val
            s.csr_mtval  <<= trap_tval
            old_mie = ms_base[3:4]
            ms = ms_base & b64(0xFFFFFFFFFFFFE777)
            ms = ms | (zext(old_mie, 64) << b64(7)) | (zext(s.priv, 64) << b64(11))
            s.csr_mstatus <<= ms
            s.priv        <<= b2(PRIV_M)
            base_tvec = s.csr_mtvec & b64(0xFFFFFFFFFFFFFFFC)
            if (s.csr_mtvec[0:1] == b1(1)) & (trap_is_irq == b1(1)):
              tpc = base_tvec + (zext(trap_cause, 64) << b64(2))
            else:
              tpc = base_tvec
            s.arch_pc  <<= tpc
            s.fetch_pc <<= tpc

  def line_trace( s ):
    w       = s.width
    slot_w  = w * 5 - 1
    misp    = bool( int( s.br_mispred ) )
    trap    = bool( int( s.commit_trap ) or int( s.take_irq ) )
    f2d_n   = int( s.f2d_cnt )
    ser     = bool( int( s.exec_serial ) )
    ser0    = bool( int( s.dec_is_serial[ 0 ] ) )
    ser_blk = bool(
      ser and (
        ( int( s.mngr2proc.rdy ) and not int( s.mngr2proc.val ) ) or
        ( int( s.proc2mngr.val ) and not int( s.proc2mngr.rdy ) )
      )
    )
    d_stall = bool( f2d_n > 0 and ( ( ser0 and not ser ) or ser_blk ) )

    # F stage (8 chars)
    if misp or trap:
      f_s = "~".ljust( 8 )
    elif int( s.if_wait_imem ) or d_stall:
      f_s = "#".ljust( 8 )
    else:
      f_s = f"{int( s.fetch_pc ):08x}"

    # D stage (W-wide dispatch)
    if misp or trap:
      d_s = "~".ljust( slot_w )
    elif f2d_n == 0:
      d_s = " ".ljust( slot_w )
    elif d_stall:
      d_s = "#".ljust( slot_w )
    elif ser:
      d_s = disassemble_inst_tiny( int( s.f2d_raw[ 0 ] ) ).ljust( slot_w )
    else:
      d_toks = []
      for i in range( min( f2d_n, w ) ):
        if int( s.dec_is_serial[ i ] ):
          break
        d_toks.append( disassemble_inst_tiny( int( s.f2d_raw[ i ] ) ) )
      d_s = ( " ".join( d_toks ) if d_toks else "#" ).ljust( slot_w )

    # X: ALU issue lanes (W-wide)
    alu_toks = []
    for lane in range( w ):
      if int( s.sel_alu_v[ lane ] ):
        qi  = int( s.sel_alu_iq[ lane ] )
        rid = int( s.iq_rob[ qi ] )
        alu_toks.append( disassemble_inst_tiny( int( s.rob_raw[ rid ] ) ) )
      else:
        alu_toks.append( "    " )
    alu_s = " ".join( alu_toks )

    # X: MEM pipe (4 chars)
    dm_own = int( s.dmem_owner )
    if int( s.sel_mem_v ):
      rid = int( s.iq_rob[ int( s.sel_mem_iq ) ] )
      m_s = disassemble_inst_tiny( int( s.rob_raw[ rid ] ) )
    elif int( s.dmem.resp.val ):
      m_s = "st* " if dm_own == DM_COMMIT_ST else "ld* "
    elif dm_own != DM_NONE or int( s.head_state ) != HEAD_IDLE:
      m_s = "#   "
    else:
      m_s = "    "

    # X: FPU pipe (4 chars)
    if int( s.sel_fpu_v ):
      rid = int( s.iq_rob[ int( s.sel_fpu_iq ) ] )
      fp_s = disassemble_inst_tiny( int( s.rob_raw[ rid ] ) )
    elif int( s.fpu_busy_ooo ) and int( s.fpu.resp_val ):
      fp_s = "fp* "
    elif int( s.fpu_busy_ooo ):
      fp_s = "#   "
    else:
      fp_s = "    "

    # ROB occupancy strip (16 chars, head -> tail; '.' pending, '*' done)
    head = int( s.rob_head )
    cnt  = int( s.rob_cnt )
    rob_chars = [
      "*" if int( s.rob_done[ ( head + k ) & 31 ] ) else "."
      for k in range( min( cnt, 16 ) )
    ]
    if cnt > 16:
      rob_chars[ -1 ] = "+"
    rob_s = "".join( rob_chars ).ljust( 16 )

    # C stage (W-wide in-order commit)
    ccnt = int( s.commit_cnt )
    if trap:
      c_s = "~".ljust( slot_w )
    elif ser and not ser_blk:
      c_s = disassemble_inst_tiny( int( s.f2d_raw[ 0 ] ) ).ljust( slot_w )
    elif ccnt > 0:
      c_toks = [
        disassemble_inst_tiny( int( s.rob_raw[ ( head + k ) & 31 ] ) )
        for k in range( min( ccnt, w ) )
      ]
      c_s = " ".join( c_toks ).ljust( slot_w )
    else:
      c_s = " ".ljust( slot_w )

    return f"[{f_s}|{d_s}|{alu_s}|{m_s}|{fp_s}|{rob_s}|{c_s}]"
