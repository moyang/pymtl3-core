"""
========================================================================
rv64gc_linux/cores/inorder/core.py
========================================================================
5-stage pipelined single-issue in-order Linux-capable PyMTL3 RTL RISC-V
RV64GC processor core (`in-order`, RV64IMAFDC + Zicsr + Zifencei +
RISC-V Privileged v1.12 M/S/U + Sv39).

Microarchitecture (inspired by UC Berkeley's Rocket scalar core):
  - Five-stage in-order pipeline: Fetch (IF) -> Decode (ID) ->
    Execute (EX) -> Memory (MEM) -> Writeback (WB).
  - Full EX-to-EX and MEM/WB-to-EX integer and floating-point bypass
    (forwarding) network, plus WB-to-ID register-file bypass; 1-cycle
    load-use stall and 0-cycle ALU-to-ALU back-to-back execution.
  - Dynamic front-end Branch Prediction Unit (BPU): 64-entry Branch
    Target Buffer (BTB), 64-entry 2-bit GShare Branch History Table
    (BHT) with 6-bit Global History Register (GHR), and 8-entry Return
    Address Stack (RAS), achieving 0-bubble predicted branches and a
    2-cycle misprediction penalty resolved in EX.
  - 64-entry x 8-byte (512 B) direct-mapped L1 Instruction Cache with
    single-cycle `FENCE.I`/`SFENCE.VMA` flush, store-address coherence
    snooping, epoch-tagged `imem` responses, and page-boundary-straddling
    32-bit RVC fetch support.
  - Split Sv39 Instruction TLB (`itlb`) and Data TLB (`dtlb`) backed by
    a shared hardware 3-level Sv39 Page Table Walker (PTW) and hardware
    misaligned load/store byte decomposition.
  - Reuses shared subunits from `rv64gc_linux.rtl`: `RvcDecompressorRTL`,
    `AluMulDivRTL`, `FpuRTL`, and `Sv39TlbRTL`.

Conforms to `rv64gc_linux.cores.interface`, compiles with zero Python
fallback blocks (`python_blocks == 0`) under both `CppCompiledPassGroup`
and `RustCompiledPassGroup`, and runs natively under `DefaultPassGroup`.

Author : Moyang Wang (moyangwang@gmail.com)
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

from ...isa.disasm import disassemble_inst, disassemble_inst_tiny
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

# ------------------------------------------------------------------------
# Sub-FSM Encodings (PTW, LSU, BTB entry type)
# ------------------------------------------------------------------------
PTW_IDLE = 0
PTW_REQ  = 1
PTW_WAIT = 2

LSU_IDLE        = 0
LSU_SPLIT_WAIT  = 1
LSU_AMO_RD_WAIT = 2
LSU_AMO_WR_REQ  = 3
LSU_AMO_WR_WAIT = 4

BTB_COND = 0
BTB_JMP  = 1
BTB_CALL = 2
BTB_RET  = 3


class InOrderRV64GCCoreRTL(Component):
  """5-stage pipelined single-issue in-order RV64GC (M/S/U + Sv39) core."""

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
    # Shared RTL Submodules (RVC, ALU/MulDiv, FPU, Split ITLB & DTLB)
    # ------------------------------------------------------------------
    s.rvc  = RvcDecompressorRTL()
    s.alu  = AluMulDivRTL()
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
    # Front-End: Fetch PC, L1 I-Cache (64 x 8 B), BTB, GShare BHT, RAS
    # ------------------------------------------------------------------
    s.fetch_pc       = Wire(Bits64)
    s.if_epoch       = Wire(Bits2)
    s.if_wait_imem   = Wire(Bits1)
    s.if_fill_paddr  = Wire(Bits64)
    s.if_hi_pending  = Wire(Bits1)
    s.if_lo16        = Wire(Bits16)
    s.if_exc_hold    = Wire(Bits1)  # pause IF after injecting a fetch fault until flush

    s.ic_valid = Wire(Bits64)
    s.ic_tag   = [Wire(Bits47) for _ in range(64)]  # paddr[9:56]
    s.ic_data  = [Wire(Bits64) for _ in range(64)]

    s.btb_valid  = Wire(Bits64)
    s.btb_tag    = [Wire(Bits57) for _ in range(64)]  # pc[7:64]
    s.btb_target = [Wire(Bits64) for _ in range(64)]
    s.btb_type   = [Wire(Bits2)  for _ in range(64)]
    s.bht        = [Wire(Bits2)  for _ in range(64)]
    s.ghr        = Wire(Bits6)
    s.ras        = [Wire(Bits64) for _ in range(8)]
    s.ras_sp     = Wire(Bits3)

    # ------------------------------------------------------------------
    # Pipeline Register 1: IF / ID
    # ------------------------------------------------------------------
    s.if_id_valid       = Wire(Bits1)
    s.if_id_pc          = Wire(Bits64)
    s.if_id_raw         = Wire(Bits32)
    s.if_id_pred_taken  = Wire(Bits1)
    s.if_id_pred_target = Wire(Bits64)
    s.if_id_ghr         = Wire(Bits6)
    s.if_id_ras_sp      = Wire(Bits3)
    s.if_id_exc         = Wire(Bits1)
    s.if_id_exc_cause   = Wire(Bits6)
    s.if_id_exc_tval    = Wire(Bits64)

    # ------------------------------------------------------------------
    # Pipeline Register 2: ID / EX
    # ------------------------------------------------------------------
    s.id_ex_valid       = Wire(Bits1)
    s.id_ex_pc          = Wire(Bits64)
    s.id_ex_raw         = Wire(Bits32)
    s.id_ex_is_rvc      = Wire(Bits1)
    s.id_ex_inst_len    = Wire(Bits64)
    s.id_ex_rs1         = Wire(Bits5)
    s.id_ex_rs2         = Wire(Bits5)
    s.id_ex_rs3         = Wire(Bits5)
    s.id_ex_rd          = Wire(Bits5)
    s.id_ex_use_rs1_x   = Wire(Bits1)
    s.id_ex_use_rs2_x   = Wire(Bits1)
    s.id_ex_use_rs1_f   = Wire(Bits1)
    s.id_ex_use_rs2_f   = Wire(Bits1)
    s.id_ex_use_rs3_f   = Wire(Bits1)
    s.id_ex_rs1_val     = Wire(Bits64)
    s.id_ex_rs2_val     = Wire(Bits64)
    s.id_ex_rs3_val     = Wire(Bits64)
    s.id_ex_imm         = Wire(Bits64)
    s.id_ex_alu_op      = Wire(Bits5)
    s.id_ex_alu_a_pc    = Wire(Bits1)  # 1 => ALU A = PC (AUIPC)
    s.id_ex_alu_b_imm   = Wire(Bits1)  # 1 => ALU B = imm
    s.id_ex_we_x        = Wire(Bits1)
    s.id_ex_we_f        = Wire(Bits1)
    s.id_ex_is_br       = Wire(Bits1)
    s.id_ex_br_f3       = Wire(Bits3)
    s.id_ex_is_jal      = Wire(Bits1)
    s.id_ex_is_jalr     = Wire(Bits1)
    s.id_ex_br_type     = Wire(Bits2)
    s.id_ex_pred_taken  = Wire(Bits1)
    s.id_ex_pred_target = Wire(Bits64)
    s.id_ex_ghr         = Wire(Bits6)
    s.id_ex_ras_sp      = Wire(Bits3)
    s.id_ex_is_load     = Wire(Bits1)
    s.id_ex_is_store    = Wire(Bits1)
    s.id_ex_is_fp_mem   = Wire(Bits1)
    s.id_ex_mem_size    = Wire(Bits4)
    s.id_ex_mem_uns     = Wire(Bits1)
    s.id_ex_is_lr       = Wire(Bits1)
    s.id_ex_is_sc       = Wire(Bits1)
    s.id_ex_is_amo      = Wire(Bits1)
    s.id_ex_amo_op      = Wire(Bits5)
    s.id_ex_is_w32      = Wire(Bits1)
    s.id_ex_is_fpu      = Wire(Bits1)
    s.id_ex_fpu_op      = Wire(Bits5)
    s.id_ex_fpu_dbl     = Wire(Bits1)
    s.id_ex_fpu_rm      = Wire(Bits3)
    s.id_ex_fpu_from_x  = Wire(Bits1)

    # EX multi-cycle FPU tracking
    s.ex_fpu_started = Wire(Bits1)
    s.ex_fpu_done_r  = Wire(Bits1)
    s.ex_fpu_res_r   = Wire(Bits64)
    s.ex_fpu_killed  = Wire(Bits1)

    # ------------------------------------------------------------------
    # Pipeline Register 3: EX / MEM
    # ------------------------------------------------------------------
    s.ex_mem_valid     = Wire(Bits1)
    s.ex_mem_pc        = Wire(Bits64)
    s.ex_mem_next_pc   = Wire(Bits64)
    s.ex_mem_raw       = Wire(Bits32)
    s.ex_mem_is_rvc    = Wire(Bits1)
    s.ex_mem_rd        = Wire(Bits5)
    s.ex_mem_we_x      = Wire(Bits1)
    s.ex_mem_we_f      = Wire(Bits1)
    s.ex_mem_val       = Wire(Bits64)  # ALU/FPU/link result OR effective vaddr
    s.ex_mem_wdata     = Wire(Bits64)
    s.ex_mem_is_load   = Wire(Bits1)
    s.ex_mem_is_store  = Wire(Bits1)
    s.ex_mem_is_fp_mem = Wire(Bits1)
    s.ex_mem_mem_size  = Wire(Bits4)
    s.ex_mem_mem_uns   = Wire(Bits1)
    s.ex_mem_split     = Wire(Bits1)
    s.ex_mem_is_lr     = Wire(Bits1)
    s.ex_mem_is_sc     = Wire(Bits1)
    s.ex_mem_is_amo    = Wire(Bits1)
    s.ex_mem_amo_op    = Wire(Bits5)
    s.ex_mem_is_w32    = Wire(Bits1)
    s.ex_mem_exc       = Wire(Bits1)
    s.ex_mem_exc_cause = Wire(Bits6)
    s.ex_mem_exc_tval  = Wire(Bits64)

    # MEM sub-FSM (misaligned split + AMO RMW) & Shared Sv39 PTW
    s.lsu_state     = Wire(Bits3)
    s.lsu_byte_idx  = Wire(Bits4)
    s.lsu_rdata_acc = Wire(Bits64)
    s.lsu_paddr_r   = Wire(Bits64)
    s.amo_old_r     = Wire(Bits64)

    s.ptw_state    = Wire(Bits2)
    s.ptw_for_dmem = Wire(Bits1)
    s.ptw_killed   = Wire(Bits1)
    s.ptw_vaddr    = Wire(Bits64)
    s.ptw_base     = Wire(Bits64)
    s.ptw_level    = Wire(Bits2)
    s.ptw_kind     = Wire(Bits2)
    s.ptw_eff_priv = Wire(Bits2)

    # ------------------------------------------------------------------
    # Pipeline Register 4: MEM / WB
    # ------------------------------------------------------------------
    s.mem_wb_valid     = Wire(Bits1)
    s.mem_wb_pc        = Wire(Bits64)
    s.mem_wb_next_pc   = Wire(Bits64)
    s.mem_wb_raw       = Wire(Bits32)
    s.mem_wb_is_rvc    = Wire(Bits1)
    s.mem_wb_rd        = Wire(Bits5)
    s.mem_wb_we_x      = Wire(Bits1)
    s.mem_wb_we_f      = Wire(Bits1)
    s.mem_wb_val       = Wire(Bits64)
    s.mem_wb_wait_dmem = Wire(Bits1)
    s.mem_wb_is_store  = Wire(Bits1)
    s.mem_wb_is_sc     = Wire(Bits1)
    s.mem_wb_is_lr     = Wire(Bits1)
    s.mem_wb_is_fp_mem = Wire(Bits1)
    s.mem_wb_mem_size  = Wire(Bits4)
    s.mem_wb_mem_uns   = Wire(Bits1)
    s.mem_wb_vaddr     = Wire(Bits64)
    s.mem_wb_exc       = Wire(Bits1)
    s.mem_wb_exc_cause = Wire(Bits6)
    s.mem_wb_exc_tval  = Wire(Bits64)

    # Commit trace registers
    s.commit_r      = Wire(Bits1)
    s.commit_pc_r   = Wire(Bits64)
    s.commit_inst_r = Wire(Bits32)

    # ------------------------------------------------------------------
    # Combinational Internal Wires (Acyclic DAG)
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

    s.mem_cur_va    = Wire(Bits64)
    s.mem_cur_len   = Wire(Bits3)
    s.mem_cur_wdata = Wire(Bits64)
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

    # WB stage resolved outputs
    s.wb_stall      = Wire(Bits1)
    s.wb_trap       = Wire(Bits1)
    s.wb_trap_cause = Wire(Bits6)
    s.wb_trap_tval  = Wire(Bits64)
    s.wb_final_val  = Wire(Bits64)
    s.wb_we_x       = Wire(Bits1)
    s.wb_we_f       = Wire(Bits1)
    s.wb_retiring   = Wire(Bits1)

    # ID decoded signals
    s.id_inst        = Wire(Bits32)
    s.id_inst_len    = Wire(Bits64)
    s.id_is_rvc      = Wire(Bits1)
    s.id_illegal     = Wire(Bits1)
    s.id_is_serial   = Wire(Bits1)
    s.id_rs1         = Wire(Bits5)
    s.id_rs2         = Wire(Bits5)
    s.id_rs3         = Wire(Bits5)
    s.id_rd          = Wire(Bits5)
    s.id_use_rs1_x   = Wire(Bits1)
    s.id_use_rs2_x   = Wire(Bits1)
    s.id_use_rs1_f   = Wire(Bits1)
    s.id_use_rs2_f   = Wire(Bits1)
    s.id_use_rs3_f   = Wire(Bits1)
    s.id_rs1_val     = Wire(Bits64)
    s.id_rs2_val     = Wire(Bits64)
    s.id_rs3_val     = Wire(Bits64)
    s.id_imm         = Wire(Bits64)
    s.id_alu_op      = Wire(Bits5)
    s.id_alu_a_pc    = Wire(Bits1)
    s.id_alu_b_imm   = Wire(Bits1)
    s.id_we_x        = Wire(Bits1)
    s.id_we_f        = Wire(Bits1)
    s.id_is_br       = Wire(Bits1)
    s.id_br_f3       = Wire(Bits3)
    s.id_is_jal      = Wire(Bits1)
    s.id_is_jalr     = Wire(Bits1)
    s.id_br_type     = Wire(Bits2)
    s.id_is_load     = Wire(Bits1)
    s.id_is_store    = Wire(Bits1)
    s.id_is_fp_mem   = Wire(Bits1)
    s.id_mem_size    = Wire(Bits4)
    s.id_mem_uns     = Wire(Bits1)
    s.id_is_lr       = Wire(Bits1)
    s.id_is_sc       = Wire(Bits1)
    s.id_is_amo      = Wire(Bits1)
    s.id_amo_op      = Wire(Bits5)
    s.id_is_w32      = Wire(Bits1)
    s.id_is_fpu      = Wire(Bits1)
    s.id_fpu_op      = Wire(Bits5)
    s.id_fpu_dbl     = Wire(Bits1)
    s.id_fpu_rm      = Wire(Bits3)
    s.id_fpu_from_x  = Wire(Bits1)
    s.id_csr_rval    = Wire(Bits64)
    s.id_csr_valid   = Wire(Bits1)

    # EX forwarded / branch resolution signals
    s.ex_rs1_fwd      = Wire(Bits64)
    s.ex_rs2_fwd      = Wire(Bits64)
    s.ex_rs3_fwd      = Wire(Bits64)
    s.ex_actual_taken = Wire(Bits1)
    s.ex_actual_tgt   = Wire(Bits64)
    s.ex_mispred      = Wire(Bits1)
    s.ex_fpu_wait     = Wire(Bits1)
    s.ex_fpu_val      = Wire(Bits64)

    # Pipeline control / hazard / arbitration signals
    s.pipe_ahead_empty = Wire(Bits1)
    s.id_exec_serial   = Wire(Bits1)
    s.take_irq         = Wire(Bits1)
    s.load_use_stall   = Wire(Bits1)
    s.id_serial_stall  = Wire(Bits1)
    s.ex_stall         = Wire(Bits1)
    s.mem_stall        = Wire(Bits1)
    s.id_stall         = Wire(Bits1)
    s.if_stall         = Wire(Bits1)
    s.mem_wants_dmem   = Wire(Bits1)
    s.mem_issue_fast   = Wire(Bits1)
    s.mem_sc_fail      = Wire(Bits1)
    s.ptw_leaf_ok      = Wire(Bits1)
    s.ptw_start_dmem   = Wire(Bits1)
    s.ptw_start_imem   = Wire(Bits1)

    # Connect RVC input directly
    s.rvc.inst_in //= s.if_id_raw

    # ------------------------------------------------------------------
    # Stage 1a: Effective CSRs, IRQ Arbitration & ITLB/DTLB Lookup Drive
    # ------------------------------------------------------------------
    @update
    def up_ctrl_and_tlb_req():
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

      # IF address & ITLB lookup
      if_va = (s.fetch_pc + b64(2)) if s.if_hi_pending == b1(1) else s.fetch_pc
      s.if_va @= if_va
      s.itlb.lookup_vpn  @= if_va[12:39]
      s.itlb.lookup_asid @= s.csr_satp[44:60]
      satp_sv39 = s.csr_satp[60:64] == b4(SATP_MODE_SV39)
      s.if_mmu_en   @= satp_sv39 & (s.priv != b2(PRIV_M))
      if_hi = if_va[38:64]
      s.if_canon_ok @= (if_hi == b26(0)) | (if_hi == b26(0x3FFFFFF))

      # MEM address & DTLB lookup
      if s.ex_mem_split == b1(1):
        cur_va  = s.ex_mem_val + zext(s.lsu_byte_idx, 64)
        cur_len = b3(1)
        sh_w    = zext(s.lsu_byte_idx, 64) << b64(3)
        cur_wd  = (s.ex_mem_wdata >> sh_w) & b64(0xFF)
      else:
        cur_va  = s.ex_mem_val
        cur_len = b3(0) if s.ex_mem_mem_size == b4(8) else trunc(s.ex_mem_mem_size, 3)
        cur_wd  = s.ex_mem_wdata
      s.mem_cur_va    @= cur_va
      s.mem_cur_len   @= cur_len
      s.mem_cur_wdata @= cur_wd

      if (s.priv == b2(PRIV_M)) & (eff_ms[17:18] == b1(1)):
        m_epriv = eff_ms[11:13]
      else:
        m_epriv = s.priv
      s.mem_eff_priv @= m_epriv
      s.mem_is_st_k  @= s.ex_mem_is_store | s.ex_mem_is_sc | s.ex_mem_is_amo

      s.dtlb.lookup_vpn  @= cur_va[12:39]
      s.dtlb.lookup_asid @= s.csr_satp[44:60]
      s.mem_mmu_en   @= satp_sv39 & (m_epriv != b2(PRIV_M))
      mem_hi = cur_va[38:64]
      s.mem_canon_ok @= (mem_hi == b26(0)) | (mem_hi == b26(0x3FFFFFF))

      # Shared PTW PTE physical address
      if s.ptw_level == b2(2):
        vpn_sel = s.ptw_vaddr[30:39]
      elif s.ptw_level == b2(1):
        vpn_sel = s.ptw_vaddr[21:30]
      else:
        vpn_sel = s.ptw_vaddr[12:21]
      s.ptw_pte_addr @= s.ptw_base + (zext(vpn_sel, 64) << b64(3))

    # ------------------------------------------------------------------
    # Stage 1b: ITLB/DTLB Response, AMO ALU, and WB Stage Resolution
    # ------------------------------------------------------------------
    @update
    def up_mmu_resp_and_wb():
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
      old_v = s.amo_old_r
      src_v = s.ex_mem_wdata
      op    = s.ex_mem_amo_op
      is_w  = s.ex_mem_is_w32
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
        if   op == b5(AMO_SWAP): wres = b32_v
        elif op == b5(AMO_ADD):  wres = a32 + b32_v
        elif op == b5(AMO_XOR):  wres = a32 ^ b32_v
        elif op == b5(AMO_AND):  wres = a32 & b32_v
        elif op == b5(AMO_OR):   wres = a32 | b32_v
        elif op == b5(AMO_MIN):  wres = a32 if slt_w == b1(1) else b32_v
        elif op == b5(AMO_MAX):  wres = b32_v if slt_w == b1(1) else a32
        elif op == b5(AMO_MINU): wres = a32 if ult_w == b1(1) else b32_v
        else:                    wres = b32_v if ult_w == b1(1) else a32
        ares = zext(wres, 64)
      else:
        a_neg = old_v[63:64]
        b_neg = src_v[63:64]
        if a_neg != b_neg:
          slt_d = b1(1) if a_neg == b1(1) else b1(0)
        else:
          slt_d = b1(1) if old_v < src_v else b1(0)
        ult_d = b1(1) if old_v < src_v else b1(0)
        if   op == b5(AMO_SWAP): ares = src_v
        elif op == b5(AMO_ADD):  ares = old_v + src_v
        elif op == b5(AMO_XOR):  ares = old_v ^ src_v
        elif op == b5(AMO_AND):  ares = old_v & src_v
        elif op == b5(AMO_OR):   ares = old_v | src_v
        elif op == b5(AMO_MIN):  ares = old_v if slt_d == b1(1) else src_v
        elif op == b5(AMO_MAX):  ares = src_v if slt_d == b1(1) else old_v
        elif op == b5(AMO_MINU): ares = old_v if ult_d == b1(1) else src_v
        else:                    ares = src_v if ult_d == b1(1) else old_v
      s.amo_calc_val @= ares

      # --- WB Stage Resolution (feeds bypass + trap gate) ---
      wb_st   = b1(0)
      wb_tr   = b1(0)
      wb_tc   = b6(0)
      wb_tv   = b64(0)
      wb_val  = s.mem_wb_val
      wb_wx   = b1(0)
      wb_wf   = b1(0)
      wb_ret  = b1(0)

      if s.mem_wb_valid == b1(1):
        if s.mem_wb_exc == b1(1):
          wb_tr = b1(1)
          wb_tc = s.mem_wb_exc_cause
          wb_tv = s.mem_wb_exc_tval
        elif s.mem_wb_wait_dmem == b1(1):
          if s.dmem.resp.val == b1(0):
            wb_st = b1(1)
          elif s.dmem.resp.msg.test != b2(0):
            wb_tr = b1(1)
            wb_tc = b6(CAUSE_STORE_ACCESS_FAULT) if (s.mem_wb_is_store | s.mem_wb_is_sc) else b6(CAUSE_LOAD_ACCESS_FAULT)
            wb_tv = s.mem_wb_vaddr
          else:
            wb_ret = b1(1)
            raw_d = s.dmem.resp.msg.data
            if s.mem_wb_is_sc == b1(1):
              wb_val = b64(0)
            elif s.mem_wb_is_store == b1(0):
              if s.mem_wb_is_fp_mem == b1(1):
                if s.mem_wb_mem_size == b4(4):
                  wb_val = b64(NAN_BOX_PREFIX) | zext(trunc(raw_d, 32), 64)
                else:
                  wb_val = raw_d
              else:
                if s.mem_wb_mem_size == b4(1):
                  wb_val = concat(b56(0), raw_d[0:8]) if s.mem_wb_mem_uns else sext(raw_d[0:8], 64)
                elif s.mem_wb_mem_size == b4(2):
                  wb_val = concat(b48(0), raw_d[0:16]) if s.mem_wb_mem_uns else sext(raw_d[0:16], 64)
                elif s.mem_wb_mem_size == b4(4):
                  wb_val = concat(b32(0), raw_d[0:32]) if s.mem_wb_mem_uns else sext(raw_d[0:32], 64)
                else:
                  wb_val = raw_d
            wb_wx = s.mem_wb_we_x & (s.mem_wb_rd != b5(0))
            wb_wf = s.mem_wb_we_f
        else:
          wb_ret = b1(1)
          wb_wx  = s.mem_wb_we_x & (s.mem_wb_rd != b5(0))
          wb_wf  = s.mem_wb_we_f

      s.wb_stall      @= wb_st
      s.wb_trap       @= wb_tr
      s.wb_trap_cause @= wb_tc
      s.wb_trap_tval  @= wb_tv
      s.wb_final_val  @= wb_val
      s.wb_we_x       @= wb_wx
      s.wb_we_f       @= wb_wf
      s.wb_retiring   @= wb_ret

    # ------------------------------------------------------------------
    # Stage 2 & 3: ID Decode + Regfile Read (with WB Bypass) +
    #              EX Forwarding, Branch Resolution, ALU & FPU Drive
    # ------------------------------------------------------------------
    @update
    def up_id_ex_drive():
      inst   = s.rvc.inst_out
      is_rvc = s.rvc.is_compressed
      ilen   = b64(2) if is_rvc else b64(4)

      opcode = inst[0:7]
      rd     = inst[7:12]
      funct3 = inst[12:15]
      rs1    = inst[15:20]
      rs2    = inst[20:25]
      funct7 = inst[25:32]
      rs3    = inst[27:32]
      csr_ad = inst[20:32]
      fs_on  = s.csr_mstatus[13:15] != b2(0)

      # Integer & FP register reads with WB-to-ID bypass
      rx1 = b64(0) if rs1 == b5(0) else (s.wb_final_val if (s.wb_we_x & (s.mem_wb_rd == rs1)) else s.xreg[rs1])
      rx2 = b64(0) if rs2 == b5(0) else (s.wb_final_val if (s.wb_we_x & (s.mem_wb_rd == rs2)) else s.xreg[rs2])
      rf1 = s.wb_final_val if (s.wb_we_f & (s.mem_wb_rd == rs1)) else s.freg[rs1]
      rf2 = s.wb_final_val if (s.wb_we_f & (s.mem_wb_rd == rs2)) else s.freg[rs2]
      rf3 = s.wb_final_val if (s.wb_we_f & (s.mem_wb_rd == rs3)) else s.freg[rs3]

      imm_i = sext(inst[20:32], 64)
      imm_s = sext(concat(inst[25:32], inst[7:12]), 64)
      imm_b = sext(concat(inst[31:32], inst[7:8], inst[25:31], inst[8:12], b1(0)), 64)
      imm_u = sext(concat(inst[12:32], b12(0)), 64)
      imm_j = sext(concat(inst[31:32], inst[12:20], inst[20:21], inst[21:31], b1(0)), 64)

      # CSR read & legality (used when serialized SYSTEM CSR runs at ID)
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

      s.id_csr_rval  @= csr_val
      s.id_csr_valid @= csr_ok

      # Decode instruction controls
      ill        = s.rvc.illegal
      serial     = s.if_id_exc | s.rvc.illegal
      u_rs1_x    = b1(0)
      u_rs2_x    = b1(0)
      u_rs1_f    = b1(0)
      u_rs2_f    = b1(0)
      u_rs3_f    = b1(0)
      imm        = b64(0)
      alu_op     = b5(ALU_ADD)
      alu_a_pc   = b1(0)
      alu_b_imm  = b1(0)
      we_x       = b1(0)
      we_f       = b1(0)
      is_br      = b1(0)
      is_jal     = b1(0)
      is_jalr    = b1(0)
      br_type    = b2(BTB_COND)
      is_ld      = b1(0)
      is_st      = b1(0)
      is_fp_mem  = b1(0)
      mem_sz     = b4(8)
      mem_uns    = b1(0)
      is_lr      = b1(0)
      is_sc      = b1(0)
      is_amo     = b1(0)
      amo_op     = b5(0)
      is_w32     = b1(0)
      is_fpu     = b1(0)
      fpu_op     = b5(FPU_ADD)
      fmt2       = inst[25:27]
      fpu_dbl    = b1(1) if fmt2 == b2(1) else b1(0)
      eff_rm     = s.csr_fcsr[5:8] if funct3 == b3(7) else funct3
      fpu_from_x = b1(0)

      if (s.if_id_exc == b1(0)) & (s.rvc.illegal == b1(0)):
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
            if is_rd_link:
              br_type = b2(BTB_CALL)
            elif is_rs1_link:
              br_type = b2(BTB_RET)
            else:
              br_type = b2(BTB_JMP)
        elif (opcode == b7(OP_LOAD)) | (opcode == b7(OP_LOAD_FP)):
          is_fp = opcode == b7(OP_LOAD_FP)
          if is_fp:
            ld_ok = fs_on & ((funct3 == b3(2)) | (funct3 == b3(3)))
          else:
            ld_ok = funct3 != b3(7)
          if ld_ok == b1(0):
            ill = b1(1)
          else:
            u_rs1_x = b1(1); alu_op = b5(ALU_ADD); alu_b_imm = b1(1); imm = imm_i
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
          if is_fp:
            st_ok = fs_on & ((funct3 == b3(2)) | (funct3 == b3(3)))
          else:
            st_ok = funct3 <= b3(3)
          if st_ok == b1(0):
            ill = b1(1)
          else:
            u_rs1_x = b1(1)
            u_rs2_f = b1(1) if is_fp else b1(0)
            u_rs2_x = b1(0) if is_fp else b1(1)
            alu_op = b5(ALU_ADD); alu_b_imm = b1(1); imm = imm_s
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
            u_rs1_x = b1(1); u_rs2_x = b1(1); we_x = b1(1)
            is_w32  = b1(1) if funct3 == b3(2) else b1(0)
            mem_sz  = b4(4) if is_w32 == b1(1) else b4(8)
            is_lr   = b1(1) if amo5 == b5(AMO_LR) else b1(0)
            is_sc   = b1(1) if amo5 == b5(AMO_SC) else b1(0)
            is_amo  = b1(1) if (amo5 != b5(AMO_LR)) & (amo5 != b5(AMO_SC)) else b1(0)
            amo_op  = amo5
            serial  = b1(1)
        elif (opcode == b7(OP_FMADD)) | (opcode == b7(OP_FMSUB)) | \
             (opcode == b7(OP_FNMSUB)) | (opcode == b7(OP_FNMADD)):
          fp_ok = fs_on & ((fmt2 == b2(0)) | (fmt2 == b2(1))) & (eff_rm <= b3(4))
          if fp_ok == b1(0):
            ill = b1(1)
          else:
            is_fpu = b1(1); we_f = b1(1)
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
            fpu_from_x = b1(1); u_rs1_x = b1(1)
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
            fpu_from_x = b1(1); u_rs1_x = b1(1)
            if (rs2 == b5(0)) & (funct3 == b3(0)): fpu_op = b5(FPU_MV_F_X)
            else:                                  fp_ok  = b1(0)
          else:
            fp_ok = b1(0)
          if fp_ok == b1(0):
            ill = b1(1)
          else:
            is_fpu = b1(1)
            we_x   = to_x
            we_f   = ~to_x
        elif opcode == b7(OP_MISC_MEM):
          if funct3 == b3(0):
            # FENCE: pure NOP on single-hart in-order pipeline
            pass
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

      s.id_inst        @= inst
      s.id_inst_len    @= ilen
      s.id_is_rvc      @= is_rvc
      s.id_illegal     @= ill
      s.id_is_serial   @= serial
      s.id_rs1         @= rs1
      s.id_rs2         @= rs2
      s.id_rs3         @= rs3
      s.id_rd          @= rd
      s.id_use_rs1_x   @= u_rs1_x
      s.id_use_rs2_x   @= u_rs2_x
      s.id_use_rs1_f   @= u_rs1_f
      s.id_use_rs2_f   @= u_rs2_f
      s.id_use_rs3_f   @= u_rs3_f
      s.id_rs1_val     @= rx1 if (u_rs1_x | fpu_from_x | serial) else rf1
      s.id_rs2_val     @= rx2 if (u_rs2_x | serial) else rf2
      s.id_rs3_val     @= rf3
      s.id_imm         @= imm
      s.id_alu_op      @= alu_op
      s.id_alu_a_pc    @= alu_a_pc
      s.id_alu_b_imm   @= alu_b_imm
      s.id_we_x        @= we_x
      s.id_we_f        @= we_f
      s.id_is_br       @= is_br
      s.id_br_f3       @= funct3
      s.id_is_jal      @= is_jal
      s.id_is_jalr     @= is_jalr
      s.id_br_type     @= br_type
      s.id_is_load     @= is_ld
      s.id_is_store    @= is_st
      s.id_is_fp_mem   @= is_fp_mem
      s.id_mem_size    @= mem_sz
      s.id_mem_uns     @= mem_uns
      s.id_is_lr       @= is_lr
      s.id_is_sc       @= is_sc
      s.id_is_amo      @= is_amo
      s.id_amo_op      @= amo_op
      s.id_is_w32      @= is_w32
      s.id_is_fpu      @= is_fpu
      s.id_fpu_op      @= fpu_op
      s.id_fpu_dbl     @= fpu_dbl
      s.id_fpu_rm      @= eff_rm
      s.id_fpu_from_x  @= fpu_from_x

      # ----------------------------------------------------------------
      # EX Stage Forwarding Muxes (MEM > WB > ID/EX)
      # ----------------------------------------------------------------
      mem_fwd_x_ok = s.ex_mem_valid & (~s.ex_mem_exc) & s.ex_mem_we_x & (~s.ex_mem_is_load) & (~s.ex_mem_is_lr) & (~s.ex_mem_is_sc) & (~s.ex_mem_is_amo) & (s.ex_mem_rd != b5(0))
      mem_fwd_f_ok = s.ex_mem_valid & (~s.ex_mem_exc) & s.ex_mem_we_f & (~s.ex_mem_is_load)

      # Operand 1 forwarding
      ex_r1 = s.id_ex_rs1_val
      if s.id_ex_use_rs1_x == b1(1):
        if s.id_ex_rs1 == b5(0):
          ex_r1 = b64(0)
        elif mem_fwd_x_ok & (s.ex_mem_rd == s.id_ex_rs1):
          ex_r1 = s.ex_mem_val
        elif s.wb_we_x & (s.mem_wb_rd == s.id_ex_rs1):
          ex_r1 = s.wb_final_val
      elif s.id_ex_use_rs1_f == b1(1):
        if mem_fwd_f_ok & (s.ex_mem_rd == s.id_ex_rs1):
          ex_r1 = s.ex_mem_val
        elif s.wb_we_f & (s.mem_wb_rd == s.id_ex_rs1):
          ex_r1 = s.wb_final_val

      # Operand 2 forwarding
      ex_r2 = s.id_ex_rs2_val
      if s.id_ex_use_rs2_x == b1(1):
        if s.id_ex_rs2 == b5(0):
          ex_r2 = b64(0)
        elif mem_fwd_x_ok & (s.ex_mem_rd == s.id_ex_rs2):
          ex_r2 = s.ex_mem_val
        elif s.wb_we_x & (s.mem_wb_rd == s.id_ex_rs2):
          ex_r2 = s.wb_final_val
      elif s.id_ex_use_rs2_f == b1(1):
        if mem_fwd_f_ok & (s.ex_mem_rd == s.id_ex_rs2):
          ex_r2 = s.ex_mem_val
        elif s.wb_we_f & (s.mem_wb_rd == s.id_ex_rs2):
          ex_r2 = s.wb_final_val

      # Operand 3 forwarding (FP FMA)
      ex_r3 = s.id_ex_rs3_val
      if s.id_ex_use_rs3_f == b1(1):
        if mem_fwd_f_ok & (s.ex_mem_rd == s.id_ex_rs3):
          ex_r3 = s.ex_mem_val
        elif s.wb_we_f & (s.mem_wb_rd == s.id_ex_rs3):
          ex_r3 = s.wb_final_val

      s.ex_rs1_fwd @= ex_r1
      s.ex_rs2_fwd @= ex_r2
      s.ex_rs3_fwd @= ex_r3

      # Drive ALU
      s.alu.op @= s.id_ex_alu_op
      s.alu.a  @= s.id_ex_pc if s.id_ex_alu_a_pc == b1(1) else ex_r1
      s.alu.b  @= s.id_ex_imm if s.id_ex_alu_b_imm == b1(1) else ex_r2

      # Drive FPU (trigger once per EX instruction when WB/MEM are not stalling
      # and no previously squashed iterative FDIV/FSQRT is still draining).
      wb_st_pre = s.mem_wb_valid & s.mem_wb_wait_dmem & (~s.dmem.resp.val)
      mem_is_op_pre = s.ex_mem_valid & (~s.ex_mem_exc) & (
          s.ex_mem_is_load | s.ex_mem_is_store | s.ex_mem_is_lr | s.ex_mem_is_sc | s.ex_mem_is_amo
      )
      sc_fail_pre = s.ex_mem_is_sc & (~(s.lr_valid & (s.lr_addr == s.mem_paddr)))
      mem_busy_pre = (
          wb_st_pre
          | (s.ptw_state != b2(PTW_IDLE))
          | (s.lsu_state != b3(LSU_IDLE))
          | (
              mem_is_op_pre
              & (~s.mem_fault)
              & (~sc_fail_pre)
              & (s.mem_need_walk | s.ex_mem_split | s.ex_mem_is_amo | (~s.dmem.req.rdy))
          )
      )
      s.fpu.req_val @= (
          b1(1)
          if (
              s.id_ex_valid
              & s.id_ex_is_fpu
              & (~s.ex_fpu_started)
              & (~s.ex_fpu_done_r)
              & (~s.ex_fpu_killed)
              & (~s.wb_trap)
              & (~mem_busy_pre)
          )
          else b1(0)
      )
      s.fpu.op        @= s.id_ex_fpu_op
      s.fpu.is_double @= s.id_ex_fpu_dbl
      s.fpu.rm        @= s.id_ex_fpu_rm
      s.fpu.a         @= ex_r1
      s.fpu.b         @= ex_r2
      s.fpu.c         @= ex_r3

      # Branch & Jump Resolution in EX
      a_neg = ex_r1[63:64]
      b_neg = ex_r2[63:64]
      if a_neg != b_neg:
        s_lt = b1(1) if a_neg == b1(1) else b1(0)
      else:
        s_lt = b1(1) if ex_r1 < ex_r2 else b1(0)
      u_lt = b1(1) if ex_r1 < ex_r2 else b1(0)

      br_cond = b1(0)
      if   s.id_ex_br_f3 == b3(0): br_cond = b1(1) if ex_r1 == ex_r2 else b1(0)
      elif s.id_ex_br_f3 == b3(1): br_cond = b1(1) if ex_r1 != ex_r2 else b1(0)
      elif s.id_ex_br_f3 == b3(4): br_cond = s_lt
      elif s.id_ex_br_f3 == b3(5): br_cond = ~s_lt
      elif s.id_ex_br_f3 == b3(6): br_cond = u_lt
      elif s.id_ex_br_f3 == b3(7): br_cond = ~u_lt

      ex_seq_pc = s.id_ex_pc + s.id_ex_inst_len
      if s.id_ex_is_jal == b1(1):
        act_tkn = b1(1)
        act_tgt = s.id_ex_pc + s.id_ex_imm
      elif s.id_ex_is_jalr == b1(1):
        act_tkn = b1(1)
        act_tgt = (ex_r1 + s.id_ex_imm) & b64(0xFFFFFFFFFFFFFFFE)
      elif s.id_ex_is_br == b1(1):
        act_tkn = br_cond
        act_tgt = (s.id_ex_pc + s.id_ex_imm) if br_cond == b1(1) else ex_seq_pc
      else:
        act_tkn = b1(0)
        act_tgt = ex_seq_pc

      s.ex_actual_taken @= act_tkn
      s.ex_actual_tgt   @= act_tgt
      s.ex_mispred      @= s.id_ex_valid & (
          (act_tkn != s.id_ex_pred_taken)
          | ((act_tkn == b1(1)) & (act_tgt != s.id_ex_pred_target))
      )

    # ------------------------------------------------------------------
    # Stage 4: Hazards, Stalls, PTW/Memory Arbitration, & Port Drive
    # ------------------------------------------------------------------
    @update
    def up_hazard_and_ifcs():
      # EX FPU wait / result mux (ignore completion of a previously killed op)
      fpu_ready = (s.ex_fpu_done_r == b1(1)) | ((~s.ex_fpu_killed) & (s.fpu.resp_val == b1(1)))
      ex_fpu_w  = s.id_ex_valid & s.id_ex_is_fpu & (~fpu_ready)
      s.ex_fpu_wait @= ex_fpu_w
      s.ex_fpu_val  @= s.ex_fpu_res_r if s.ex_fpu_done_r == b1(1) else s.fpu.out

      # PTW leaf permission validation (when PTW response arrives)
      ptw_leaf = b1(0)
      ptw_ppn  = b44(0)
      ptw_fl   = b8(0)
      if (s.ptw_state == b2(PTW_WAIT)) & (~s.ptw_killed) & s.dmem.resp.val & (s.dmem.resp.msg.test == b2(0)):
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
      s.ptw_leaf_ok @= ptw_leaf

      # Asynchronous interrupt trigger (only at clean architectural boundary)
      dmem_busy_for_irq = (s.ptw_state != b2(PTW_IDLE)) | (s.lsu_state != b3(LSU_IDLE)) | s.wb_stall
      s.take_irq @= s.irq_pending & (~s.wb_trap) & (~dmem_busy_for_irq)

      # MEM stage status
      mem_is_op = s.ex_mem_valid & (~s.ex_mem_exc) & (
          s.ex_mem_is_load | s.ex_mem_is_store | s.ex_mem_is_lr | s.ex_mem_is_sc | s.ex_mem_is_amo
      )
      sc_fail = s.ex_mem_is_sc & (~(s.lr_valid & (s.lr_addr == s.mem_paddr)))
      s.mem_sc_fail @= sc_fail

      # MEM stalls if:
      #  - WB is stalled
      #  - PTW is busy for DTLB
      #  - LSU sub-FSM is executing multi-beat misaligned or AMO RMW
      #  - MEM needs DTLB walk (and PTW is starting/busy)
      #  - MEM needs dmem.req but PTW (for ITLB) currently owns dmem or dmem.req.rdy==0
      mem_needs_dmem_now = mem_is_op & (s.lsu_state == b3(LSU_IDLE)) & s.mem_tlb_ok & (~sc_fail)
      mem_fast_ok = (
          mem_is_op
          & (s.lsu_state == b3(LSU_IDLE))
          & (~s.ex_mem_split)
          & (~s.ex_mem_is_amo)
          & s.mem_tlb_ok
          & (~sc_fail)
          & (s.ptw_state == b2(PTW_IDLE))
          & (~s.wb_trap)
          & (~s.wb_stall)
          & (~s.take_irq)
          & s.dmem.req.rdy
      )
      s.mem_issue_fast @= mem_fast_ok
      s.mem_wants_dmem @= mem_is_op | (s.lsu_state != b3(LSU_IDLE))

      mem_st = b1(0)
      if s.wb_stall == b1(1):
        mem_st = b1(1)
      elif (s.wb_trap == b1(0)) & (s.take_irq == b1(0)):
        if (s.ptw_state != b2(PTW_IDLE)) & (s.ptw_for_dmem == b1(1)):
          # Only advance on PTW fault; on refill we retry DTLB next cycle
          mem_st = b1(1)
        elif s.lsu_state == b3(LSU_SPLIT_WAIT):
          # Wait until final byte completes
          if (~s.dmem.resp.val) | ((s.dmem.resp.msg.test == b2(0)) & ((s.lsu_byte_idx + b4(1)) < s.ex_mem_mem_size)):
            mem_st = b1(1)
        elif s.lsu_state == b3(LSU_AMO_RD_WAIT):
          if (~s.dmem.resp.val) | (s.dmem.resp.msg.test == b2(0)):
            mem_st = b1(1)
        elif s.lsu_state == b3(LSU_AMO_WR_REQ):
          mem_st = b1(1)
        elif s.lsu_state == b3(LSU_AMO_WR_WAIT):
          if ~s.dmem.resp.val:
            mem_st = b1(1)
        elif mem_is_op == b1(1):
          if s.mem_fault == b1(1):
            mem_st = b1(0)  # pass page fault to WB
          elif s.mem_need_walk == b1(1):
            mem_st = b1(1)
          elif sc_fail == b1(1):
            mem_st = b1(0)  # SC fail completes immediately to WB
          elif (s.ex_mem_split == b1(1)) | (s.ex_mem_is_amo == b1(1)):
            mem_st = b1(1)  # enters LSU_SPLIT_WAIT or LSU_AMO_RD_WAIT
          elif (s.ptw_state != b2(PTW_IDLE)) | (~s.dmem.req.rdy):
            mem_st = b1(1)
      s.mem_stall @= mem_st

      # EX stall
      ex_st = mem_st | ex_fpu_w
      s.ex_stall @= ex_st

      # Load-use hazard detection (EX load/LR/SC/AMO -> ID consumer)
      ex_is_ld_haz = s.id_ex_valid & (s.id_ex_is_load | s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo)
      lu_x = ex_is_ld_haz & s.id_ex_we_x & (s.id_ex_rd != b5(0)) & (
          (s.id_use_rs1_x & (s.id_rs1 == s.id_ex_rd))
          | (s.id_use_rs2_x & (s.id_rs2 == s.id_ex_rd))
      )
      lu_f = ex_is_ld_haz & s.id_ex_we_f & (
          (s.id_use_rs1_f & (s.id_rs1 == s.id_ex_rd))
          | (s.id_use_rs2_f & (s.id_rs2 == s.id_ex_rd))
          | (s.id_use_rs3_f & (s.id_rs3 == s.id_ex_rd))
      )
      lu_st = s.if_id_valid & (~s.id_is_serial) & (lu_x | lu_f)
      s.load_use_stall @= lu_st

      # Serialized instruction at ID waits until EX, MEM, WB, LSU, PTW are empty
      ahead_empty = (
          (~s.id_ex_valid)
          & (~s.ex_mem_valid)
          & (~s.mem_wb_valid)
          & (s.lsu_state == b3(LSU_IDLE))
          & (s.ptw_state == b2(PTW_IDLE))
          & (~s.wfi_stall)
      )
      s.pipe_ahead_empty @= ahead_empty

      # AMO in flight in EX/MEM stalls younger instructions in ID
      amo_inflight = (
          (s.id_ex_valid & (s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo))
          | (s.ex_mem_valid & (s.ex_mem_is_lr | s.ex_mem_is_sc | s.ex_mem_is_amo))
      )
      id_ser_st = (s.if_id_valid & s.id_is_serial & (~ahead_empty)) | (s.if_id_valid & amo_inflight)
      s.id_serial_stall @= id_ser_st

      # Serialized non-AMO instruction executes directly in ID when ahead is empty
      id_is_amo_op = s.id_is_lr | s.id_is_sc | s.id_is_amo
      exec_ser = s.if_id_valid & s.id_is_serial & (~id_is_amo_op) & ahead_empty & (~s.take_irq)
      s.id_exec_serial @= exec_ser

      id_st = ex_st | lu_st | id_ser_st | exec_ser
      s.id_stall @= id_st

      # IF stall
      s.if_stall @= id_st | s.wfi_stall | s.if_exc_hold

      # PTW launch arbitration (DTLB has strict priority over ITLB)
      can_ptw = (~s.reset) & (s.ptw_state == b2(PTW_IDLE)) & (s.lsu_state == b3(LSU_IDLE)) & (~s.wb_trap) & (~s.wb_stall) & (~s.take_irq)
      st_d_ptw = can_ptw & mem_is_op & (~s.mem_fault) & s.mem_need_walk
      st_i_ptw = can_ptw & (~st_d_ptw) & (~mem_is_op) & (~s.ex_mispred) & (~exec_ser) & (~s.if_stall) & (~s.if_wait_imem) & (~s.if_fault) & s.if_need_walk
      s.ptw_start_dmem @= st_d_ptw
      s.ptw_start_imem @= st_i_ptw

      # ----------------------------------------------------------------
      # Drive imem (Instruction Fetch Port; val/rdy)
      # ----------------------------------------------------------------
      s.imem.req.val        @= b1(0)
      s.imem.req.msg.type_  @= b4(MemMsgType.READ)
      s.imem.req.msg.opaque @= zext(s.if_epoch, 8)
      s.imem.req.msg.addr   @= s.if_paddr & b64(0xFFFFFFFFFFFFFFF8)
      s.imem.req.msg.len    @= b3(0)
      s.imem.req.msg.data   @= b64(0)
      s.imem.resp.rdy       @= b1(1)

      if_pa_al = s.if_paddr & b64(0xFFFFFFFFFFFFFFF8)
      ic_idx   = s.if_paddr[3:9]
      ic_tag   = s.if_paddr[9:56]
      ic_hit   = (trunc(s.ic_valid >> zext(ic_idx, 64), 1) == b1(1)) & (s.ic_tag[ic_idx] == ic_tag)

      imem_resp_match = s.if_wait_imem & s.imem.resp.val & (s.imem.resp.msg.opaque[0:2] == s.if_epoch)

      if (~s.reset) & (~s.if_stall) & (~s.wb_trap) & (~s.take_irq) & (~s.ex_mispred) & (~exec_ser) & (~s.if_wait_imem) & s.if_tlb_ok & (~ic_hit):
        s.imem.req.val      @= b1(1)
        s.imem.req.msg.addr @= if_pa_al

      # ----------------------------------------------------------------
      # Drive dmem (Shared by MEM LSU, AMO, and Sv39 PTW; val/rdy)
      # ----------------------------------------------------------------
      s.dmem.req.val        @= b1(0)
      s.dmem.req.msg.type_  @= b4(MemMsgType.READ)
      s.dmem.req.msg.opaque @= b8(1)
      s.dmem.req.msg.addr   @= s.mem_paddr
      s.dmem.req.msg.len    @= s.mem_cur_len
      s.dmem.req.msg.data   @= s.mem_cur_wdata
      s.dmem.resp.rdy       @= b1(1)

      if ~s.reset:
        if (s.ptw_state == b2(PTW_REQ)) & (~s.ptw_killed) & (~s.wb_trap) & (~s.take_irq):
          if (s.ptw_for_dmem == b1(1)) | ((~s.ex_mispred) & (~exec_ser)):
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.READ)
            s.dmem.req.msg.addr  @= s.ptw_pte_addr
            s.dmem.req.msg.len   @= b3(0)
            s.dmem.req.msg.data  @= b64(0)
        elif (s.ptw_state == b2(PTW_IDLE)) & (~s.wb_trap) & (~s.wb_stall) & (~s.take_irq):
          if s.lsu_state == b3(LSU_AMO_WR_REQ):
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.WRITE)
            s.dmem.req.msg.addr  @= s.lsu_paddr_r
            s.dmem.req.msg.len   @= b3(4) if s.ex_mem_is_w32 == b1(1) else b3(0)
            s.dmem.req.msg.data  @= s.amo_calc_val
          elif (s.lsu_state == b3(LSU_IDLE)) & mem_is_op & (~s.mem_fault) & s.mem_tlb_ok & (~sc_fail):
            s.dmem.req.val       @= b1(1)
            s.dmem.req.msg.type_ @= b4(MemMsgType.WRITE) if (s.ex_mem_is_store | s.ex_mem_is_sc) else b4(MemMsgType.READ)
            s.dmem.req.msg.addr  @= s.mem_paddr
            s.dmem.req.msg.len   @= s.mem_cur_len
            s.dmem.req.msg.data  @= s.mem_cur_wdata

      # ----------------------------------------------------------------
      # Drive ITLB & DTLB Flush and Refill
      # ----------------------------------------------------------------
      is_sfence = (
          exec_ser
          & (~s.if_id_exc)
          & (~s.id_illegal)
          & (s.id_inst[0:7] == b7(OP_SYSTEM))
          & (s.id_inst[12:15] == b3(0))
          & (s.id_inst[7:12] == b5(0))
          & (s.id_inst[25:32] == b7(0x09))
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
      csr_f3     = s.id_inst[12:15]
      csr_rs1    = s.id_inst[15:20]
      csr_ad_if  = s.id_inst[20:32]
      csr_is_op  = (
          (~s.reset)
          & exec_ser
          & (~s.if_id_exc)
          & (~s.id_illegal)
          & (s.id_inst[0:7] == b7(OP_SYSTEM))
          & (csr_f3 != b3(0))
          & (csr_f3 != b3(4))
          & s.id_csr_valid
      )
      csr_do_wr  = (csr_f3[0:2] == b2(1)) | (csr_rs1 != b5(0))
      csr_src_if = zext(csr_rs1, 64) if csr_f3[2:3] == b1(1) else s.id_rs1_val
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
    # Stage 5: Sequential Pipeline Update, Architectural State & Traps
    # ------------------------------------------------------------------
    @update_ff
    def up_pipe_ff():
      if s.reset:
        init_pc = s.reset_pc if s.reset_pc != b64(0) else b64(s.default_reset_pc)
        s.priv              <<= b2(PRIV_M)
        s.arch_pc           <<= init_pc
        s.fetch_pc          <<= init_pc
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
        s.wfi_stall         <<= b1(0)

        s.if_epoch          <<= b2(0)
        s.if_wait_imem      <<= b1(0)
        s.if_fill_paddr     <<= b64(0)
        s.if_hi_pending     <<= b1(0)
        s.if_lo16           <<= b16(0)
        s.if_exc_hold       <<= b1(0)
        s.ic_valid          <<= b64(0)
        s.btb_valid         <<= b64(0)
        for i in range(64):
          s.ic_tag[i]     <<= b47(0)
          s.ic_data[i]    <<= b64(0)
          s.btb_tag[i]    <<= b57(0)
          s.btb_target[i] <<= b64(0)
          s.btb_type[i]   <<= b2(0)
          s.bht[i]        <<= b2(1)
        s.ghr               <<= b6(0)
        for i in range(8):
          s.ras[i] <<= b64(0)
        s.ras_sp            <<= b3(0)

        s.if_id_valid       <<= b1(0)
        s.if_id_pc          <<= b64(0)
        s.if_id_raw         <<= b32(0)
        s.if_id_pred_taken  <<= b1(0)
        s.if_id_pred_target <<= b64(0)
        s.if_id_ghr         <<= b6(0)
        s.if_id_ras_sp      <<= b3(0)
        s.if_id_exc         <<= b1(0)
        s.if_id_exc_cause   <<= b6(0)
        s.if_id_exc_tval    <<= b64(0)

        s.id_ex_valid       <<= b1(0)
        s.id_ex_pc          <<= b64(0)
        s.id_ex_raw         <<= b32(0)
        s.id_ex_is_rvc      <<= b1(0)
        s.id_ex_inst_len    <<= b64(4)
        s.id_ex_rs1         <<= b5(0)
        s.id_ex_rs2         <<= b5(0)
        s.id_ex_rs3         <<= b5(0)
        s.id_ex_rd          <<= b5(0)
        s.id_ex_use_rs1_x   <<= b1(0)
        s.id_ex_use_rs2_x   <<= b1(0)
        s.id_ex_use_rs1_f   <<= b1(0)
        s.id_ex_use_rs2_f   <<= b1(0)
        s.id_ex_use_rs3_f   <<= b1(0)
        s.id_ex_rs1_val     <<= b64(0)
        s.id_ex_rs2_val     <<= b64(0)
        s.id_ex_rs3_val     <<= b64(0)
        s.id_ex_imm         <<= b64(0)
        s.id_ex_alu_op      <<= b5(0)
        s.id_ex_alu_a_pc    <<= b1(0)
        s.id_ex_alu_b_imm   <<= b1(0)
        s.id_ex_we_x        <<= b1(0)
        s.id_ex_we_f        <<= b1(0)
        s.id_ex_is_br       <<= b1(0)
        s.id_ex_br_f3       <<= b3(0)
        s.id_ex_is_jal      <<= b1(0)
        s.id_ex_is_jalr     <<= b1(0)
        s.id_ex_br_type     <<= b2(0)
        s.id_ex_pred_taken  <<= b1(0)
        s.id_ex_pred_target <<= b64(0)
        s.id_ex_ghr         <<= b6(0)
        s.id_ex_ras_sp      <<= b3(0)
        s.id_ex_is_load     <<= b1(0)
        s.id_ex_is_store    <<= b1(0)
        s.id_ex_is_fp_mem   <<= b1(0)
        s.id_ex_mem_size    <<= b4(8)
        s.id_ex_mem_uns     <<= b1(0)
        s.id_ex_is_lr       <<= b1(0)
        s.id_ex_is_sc       <<= b1(0)
        s.id_ex_is_amo      <<= b1(0)
        s.id_ex_amo_op      <<= b5(0)
        s.id_ex_is_w32      <<= b1(0)
        s.id_ex_is_fpu      <<= b1(0)
        s.id_ex_fpu_op      <<= b5(0)
        s.id_ex_fpu_dbl     <<= b1(0)
        s.id_ex_fpu_rm      <<= b3(0)
        s.id_ex_fpu_from_x  <<= b1(0)
        s.ex_fpu_started    <<= b1(0)
        s.ex_fpu_done_r     <<= b1(0)
        s.ex_fpu_res_r      <<= b64(0)
        s.ex_fpu_killed     <<= b1(0)

        s.ex_mem_valid      <<= b1(0)
        s.ex_mem_pc         <<= b64(0)
        s.ex_mem_next_pc    <<= b64(0)
        s.ex_mem_raw        <<= b32(0)
        s.ex_mem_is_rvc     <<= b1(0)
        s.ex_mem_rd         <<= b5(0)
        s.ex_mem_we_x       <<= b1(0)
        s.ex_mem_we_f       <<= b1(0)
        s.ex_mem_val        <<= b64(0)
        s.ex_mem_wdata      <<= b64(0)
        s.ex_mem_is_load    <<= b1(0)
        s.ex_mem_is_store   <<= b1(0)
        s.ex_mem_is_fp_mem  <<= b1(0)
        s.ex_mem_mem_size   <<= b4(8)
        s.ex_mem_mem_uns    <<= b1(0)
        s.ex_mem_split      <<= b1(0)
        s.ex_mem_is_lr      <<= b1(0)
        s.ex_mem_is_sc      <<= b1(0)
        s.ex_mem_is_amo     <<= b1(0)
        s.ex_mem_amo_op     <<= b5(0)
        s.ex_mem_is_w32     <<= b1(0)
        s.ex_mem_exc        <<= b1(0)
        s.ex_mem_exc_cause  <<= b6(0)
        s.ex_mem_exc_tval   <<= b64(0)

        s.lsu_state         <<= b3(LSU_IDLE)
        s.lsu_byte_idx      <<= b4(0)
        s.lsu_rdata_acc     <<= b64(0)
        s.lsu_paddr_r       <<= b64(0)
        s.amo_old_r         <<= b64(0)

        s.ptw_state         <<= b2(PTW_IDLE)
        s.ptw_for_dmem      <<= b1(0)
        s.ptw_killed        <<= b1(0)
        s.ptw_vaddr         <<= b64(0)
        s.ptw_base          <<= b64(0)
        s.ptw_level         <<= b2(0)
        s.ptw_kind          <<= b2(0)
        s.ptw_eff_priv      <<= b2(0)

        s.mem_wb_valid      <<= b1(0)
        s.mem_wb_pc         <<= b64(0)
        s.mem_wb_next_pc    <<= b64(0)
        s.mem_wb_raw        <<= b32(0)
        s.mem_wb_is_rvc     <<= b1(0)
        s.mem_wb_rd         <<= b5(0)
        s.mem_wb_we_x       <<= b1(0)
        s.mem_wb_we_f       <<= b1(0)
        s.mem_wb_val        <<= b64(0)
        s.mem_wb_wait_dmem  <<= b1(0)
        s.mem_wb_is_store   <<= b1(0)
        s.mem_wb_is_sc      <<= b1(0)
        s.mem_wb_is_lr      <<= b1(0)
        s.mem_wb_is_fp_mem  <<= b1(0)
        s.mem_wb_mem_size   <<= b4(8)
        s.mem_wb_mem_uns    <<= b1(0)
        s.mem_wb_vaddr      <<= b64(0)
        s.mem_wb_exc        <<= b1(0)
        s.mem_wb_exc_cause  <<= b6(0)
        s.mem_wb_exc_tval   <<= b64(0)

        s.commit_r          <<= b1(0)
        s.commit_pc_r       <<= b64(0)
        s.commit_inst_r     <<= b32(0)
      else:
        if s.csr_mcountinhibit[0:1] == b1(0):
          s.csr_mcycle <<= s.csr_mcycle + b64(1)
        s.commit_r <<= b1(0)

        # Unified trap / redirect control variables
        do_trap       = b1(0)
        trap_is_irq   = b1(0)
        trap_epc      = s.arch_pc
        trap_cause    = b6(0)
        trap_tval     = b64(0)
        did_commit    = b1(0)
        c_pc          = b64(0)
        c_inst        = b32(0)
        wrote_instret = b1(0)
        flush_all     = b1(0)
        redirect_en   = b1(0)
        redirect_pc   = b64(0)
        flush_icache  = b1(0)
        ic_val_next   = s.ic_valid
        ic_dirty      = b1(0)

        # Drain any previously squashed multi-cycle FPU op (FDIV / FSQRT)
        if (s.ex_fpu_killed == b1(1)) & (s.fpu.resp_val == b1(1)):
          s.ex_fpu_killed <<= b1(0)

        # WFI wakeup check
        if s.wfi_stall == b1(1):
          if (s.eff_mip & s.csr_mie) != b64(0):
            s.wfi_stall <<= b1(0)

        # ==============================================================
        # 1. WB Stage Commit & Synchronous Trap
        # ==============================================================
        next_arch_pc = s.arch_pc
        if s.wb_trap == b1(1):
          do_trap    = b1(1)
          trap_epc   = s.mem_wb_pc
          trap_cause = s.wb_trap_cause
          trap_tval  = s.wb_trap_tval
          flush_all  = b1(1)
        elif s.wb_retiring == b1(1):
          if s.wb_we_x == b1(1):
            s.xreg[s.mem_wb_rd] <<= s.wb_final_val
          if s.wb_we_f == b1(1):
            s.freg[s.mem_wb_rd] <<= s.wb_final_val
            s.csr_mstatus       <<= s.csr_mstatus | b64(0x6000)
          next_arch_pc = s.mem_wb_next_pc
          s.arch_pc <<= next_arch_pc
          did_commit = b1(1)
          c_pc       = s.mem_wb_pc
          c_inst     = zext(s.mem_wb_raw[0:16], 32) if s.mem_wb_is_rvc else s.mem_wb_raw

        # ==============================================================
        # 2. Asynchronous Interrupt (at clean boundary after WB retire)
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
        # 3. Serialized Instruction Execution in ID (when ahead is empty)
        # ==============================================================
        if (flush_all == b1(0)) & (s.id_exec_serial == b1(1)):
          inst    = s.id_inst
          opcode  = inst[0:7]
          rd      = inst[7:12]
          funct3  = inst[12:15]
          rs1     = inst[15:20]
          funct7  = inst[25:32]
          csr_ad  = inst[20:32]
          next_pc = s.if_id_pc + s.id_inst_len
          bad_tv  = zext(s.if_id_raw[0:16], 64) if s.id_is_rvc else zext(inst, 64)

          if s.if_id_exc == b1(1):
            do_trap    = b1(1)
            trap_epc   = s.if_id_pc
            trap_cause = s.if_id_exc_cause
            trap_tval  = s.if_id_exc_tval
            flush_all  = b1(1)
          elif s.id_illegal == b1(1):
            do_trap    = b1(1)
            trap_epc   = s.if_id_pc
            trap_cause = b6(CAUSE_ILLEGAL_INST)
            trap_tval  = zext(s.if_id_raw[0:16], 64) if s.rvc.illegal else bad_tv
            flush_all  = b1(1)
          elif opcode == b7(OP_MISC_MEM):
            # FENCE.I
            s.arch_pc   <<= next_pc
            did_commit   = b1(1)
            c_pc         = s.if_id_pc
            c_inst       = zext(s.if_id_raw[0:16], 32) if s.id_is_rvc else s.if_id_raw
            flush_all    = b1(1)
            flush_icache = b1(1)
            redirect_en  = b1(1)
            redirect_pc  = next_pc
          elif opcode == b7(OP_SYSTEM):
            if funct3 == b3(0):
              if inst == b32(0x00000073):
                # ECALL
                do_trap   = b1(1)
                trap_epc  = s.if_id_pc
                trap_tval = b64(0)
                if   s.priv == b2(PRIV_U): trap_cause = b6(CAUSE_ECALL_U)
                elif s.priv == b2(PRIV_S): trap_cause = b6(CAUSE_ECALL_S)
                else:                      trap_cause = b6(CAUSE_ECALL_M)
                flush_all = b1(1)
              elif inst == b32(0x00100073):
                # EBREAK
                do_trap    = b1(1)
                trap_epc   = s.if_id_pc
                trap_cause = b6(CAUSE_BREAKPOINT)
                trap_tval  = s.if_id_pc
                flush_all  = b1(1)
              elif inst == b32(0x30200073):
                # MRET
                if s.priv != b2(PRIV_M):
                  do_trap = b1(1); trap_epc = s.if_id_pc; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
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
                  did_commit  = b1(1); c_pc = s.if_id_pc; c_inst = inst
                  flush_all   = b1(1); redirect_en = b1(1); redirect_pc = ret_pc
              elif inst == b32(0x10200073):
                # SRET
                if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[22:23] == b1(1))):
                  do_trap = b1(1); trap_epc = s.if_id_pc; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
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
                  did_commit  = b1(1); c_pc = s.if_id_pc; c_inst = inst
                  flush_all   = b1(1); redirect_en = b1(1); redirect_pc = ret_pc
              elif inst == b32(0x10500073):
                # WFI
                if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[21:22] == b1(1))):
                  do_trap = b1(1); trap_epc = s.if_id_pc; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
                else:
                  s.arch_pc   <<= next_pc
                  s.wfi_stall <<= b1(1)
                  did_commit   = b1(1); c_pc = s.if_id_pc; c_inst = inst
                  flush_all    = b1(1); redirect_en = b1(1); redirect_pc = next_pc
              elif (funct7 == b7(0x09)) & (rd == b5(0)):
                # SFENCE.VMA
                if (s.priv == b2(PRIV_U)) | ((s.priv == b2(PRIV_S)) & (s.csr_mstatus[20:21] == b1(1))):
                  do_trap = b1(1); trap_epc = s.if_id_pc; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
                else:
                  s.arch_pc   <<= next_pc
                  did_commit   = b1(1); c_pc = s.if_id_pc; c_inst = inst
                  flush_all    = b1(1); flush_icache = b1(1); redirect_en = b1(1); redirect_pc = next_pc
              else:
                do_trap = b1(1); trap_epc = s.if_id_pc; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
            elif funct3 == b3(4):
              do_trap = b1(1); trap_epc = s.if_id_pc; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
            else:
              # Zicsr
              is_imm = funct3[2:3]
              src_v  = zext(rs1, 64) if is_imm == b1(1) else s.id_rs1_val
              old_v  = s.id_csr_rval
              do_wr  = (funct3[0:2] == b2(1)) | (rs1 != b5(0))
              ro_csr = csr_ad[10:12] == b2(3)

              if (s.id_csr_valid == b1(0)) | (do_wr & ro_csr):
                do_trap = b1(1); trap_epc = s.if_id_pc; trap_cause = b6(CAUSE_ILLEGAL_INST); trap_tval = bad_tv; flush_all = b1(1)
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
                  did_commit  = b1(1)
                  c_pc        = s.if_id_pc
                  c_inst      = inst
                  flush_all   = b1(1)
                  redirect_en = b1(1)
                  redirect_pc = next_pc

        # ==============================================================
        # 4. Pipeline Stage Progression (if no full flush)
        # ==============================================================
        if flush_all == b1(1):
          s.if_id_valid    <<= b1(0)
          s.id_ex_valid    <<= b1(0)
          s.ex_mem_valid   <<= b1(0)
          s.mem_wb_valid   <<= b1(0)
          s.ex_fpu_started <<= b1(0)
          s.ex_fpu_done_r  <<= b1(0)
          if ((s.ex_fpu_started == b1(1)) | (s.fpu.req_val == b1(1))) & (s.fpu.resp_val == b1(0)):
            s.ex_fpu_killed <<= b1(1)
          s.lsu_state      <<= b3(LSU_IDLE)
          s.lsu_byte_idx   <<= b4(0)
          s.lsu_rdata_acc  <<= b64(0)
          s.if_hi_pending  <<= b1(0)
          s.if_exc_hold    <<= b1(0)
          s.if_wait_imem   <<= b1(0)
          s.if_epoch       <<= s.if_epoch + b2(1)
          if flush_icache == b1(1):
            ic_val_next = b64(0)
            ic_dirty    = b1(1)
          if redirect_en == b1(1):
            s.fetch_pc <<= redirect_pc
          # Cleanly drain/abort any in-flight PTW
          if s.ptw_state == b2(PTW_REQ):
            s.ptw_state  <<= b2(PTW_IDLE)
            s.ptw_killed <<= b1(0)
          elif s.ptw_state == b2(PTW_WAIT):
            if s.dmem.resp.val == b1(1):
              s.ptw_state  <<= b2(PTW_IDLE)
              s.ptw_killed <<= b1(0)
            else:
              s.ptw_killed <<= b1(1)
        else:
          # ------------------------------------------------------------
          # 4a. Shared Sv39 PTW Sub-FSM Update
          # ------------------------------------------------------------
          ptw_dmem_fault  = b1(0)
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
              s.ptw_state    <<= b2(PTW_REQ)
            elif s.ptw_start_imem == b1(1):
              s.ptw_vaddr    <<= s.if_va
              s.ptw_base     <<= concat(b8(0), s.csr_satp[0:44], b12(0))
              s.ptw_level    <<= b2(2)
              s.ptw_kind     <<= b2(MMU_ACCESS_FETCH)
              s.ptw_eff_priv <<= s.priv
              s.ptw_for_dmem <<= b1(0)
              s.ptw_killed   <<= b1(0)
              s.ptw_state    <<= b2(PTW_REQ)
          elif s.ptw_state == b2(PTW_REQ):
            if (s.ptw_for_dmem == b1(0)) & s.ex_mispred & (~s.ex_stall):
              s.ptw_state <<= b2(PTW_IDLE)
            elif s.dmem.req.rdy:
              s.ptw_state <<= b2(PTW_WAIT)
          elif s.ptw_state == b2(PTW_WAIT):
            if s.dmem.resp.val:
              if s.ptw_killed == b1(1):
                s.ptw_state  <<= b2(PTW_IDLE)
                s.ptw_killed <<= b1(0)
              elif (s.ptw_for_dmem == b1(0)) & s.ex_mispred & (~s.ex_stall):
                s.ptw_state  <<= b2(PTW_IDLE)
              elif s.dmem.resp.msg.test != b2(0):
                s.ptw_state <<= b2(PTW_IDLE)
                if s.ptw_for_dmem == b1(1):
                  ptw_dmem_fault  = b1(1)
                  ptw_fault_cause = b6(CAUSE_STORE_ACCESS_FAULT) if s.ptw_kind == b2(MMU_ACCESS_STORE) else b6(CAUSE_LOAD_ACCESS_FAULT)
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

                if (p_v == b1(0)) | ((p_r == b1(0)) & (p_w == b1(1))) | (p_hi != b10(0)):
                  s.ptw_state <<= b2(PTW_IDLE)
                  if s.ptw_for_dmem == b1(1): ptw_dmem_fault = b1(1)
                  else:                       ptw_imem_fault = b1(1)
                  ptw_fault_cause = pf_c
                elif (p_r == b1(1)) | (p_x == b1(1)):
                  s.ptw_state <<= b2(PTW_IDLE)
                  if s.ptw_leaf_ok == b1(0):
                    if s.ptw_for_dmem == b1(1): ptw_dmem_fault = b1(1)
                    else:                       ptw_imem_fault = b1(1)
                    ptw_fault_cause = pf_c
                else:
                  if (s.ptw_level == b2(0)) | (p_d == b1(1)) | (p_a == b1(1)) | (p_u == b1(1)):
                    s.ptw_state <<= b2(PTW_IDLE)
                    if s.ptw_for_dmem == b1(1): ptw_dmem_fault = b1(1)
                    else:                       ptw_imem_fault = b1(1)
                    ptw_fault_cause = pf_c
                  else:
                    s.ptw_base  <<= concat(b8(0), p_ppn, b12(0))
                    s.ptw_level <<= s.ptw_level - b2(1)
                    s.ptw_state <<= b2(PTW_REQ)
            elif (s.ptw_for_dmem == b1(0)) & s.ex_mispred & (~s.ex_stall):
              s.ptw_killed <<= b1(1)

          # ------------------------------------------------------------
          # 4b. MEM -> MEM/WB Progression
          # ------------------------------------------------------------
          if s.wb_stall == b1(0):
            if ptw_dmem_fault == b1(1):
              # DTLB PTW fault -> send precise exception to WB & free MEM
              s.mem_wb_valid     <<= b1(1)
              s.mem_wb_pc        <<= s.ex_mem_pc
              s.mem_wb_next_pc   <<= s.ex_mem_next_pc
              s.mem_wb_raw       <<= s.ex_mem_raw
              s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
              s.mem_wb_rd        <<= b5(0)
              s.mem_wb_we_x      <<= b1(0)
              s.mem_wb_we_f      <<= b1(0)
              s.mem_wb_val       <<= b64(0)
              s.mem_wb_wait_dmem <<= b1(0)
              s.mem_wb_is_store  <<= s.ex_mem_is_store
              s.mem_wb_is_sc     <<= s.ex_mem_is_sc
              s.mem_wb_is_lr     <<= s.ex_mem_is_lr
              s.mem_wb_is_fp_mem <<= s.ex_mem_is_fp_mem
              s.mem_wb_mem_size  <<= s.ex_mem_mem_size
              s.mem_wb_mem_uns   <<= s.ex_mem_mem_uns
              s.mem_wb_vaddr     <<= ptw_fault_tval
              s.mem_wb_exc       <<= b1(1)
              s.mem_wb_exc_cause <<= ptw_fault_cause
              s.mem_wb_exc_tval  <<= ptw_fault_tval
              s.lsu_state        <<= b3(LSU_IDLE)
              s.lsu_byte_idx     <<= b4(0)
              s.lsu_rdata_acc    <<= b64(0)
              s.ex_mem_valid     <<= b1(0)
            elif s.lsu_state == b3(LSU_SPLIT_WAIT):
              if s.dmem.resp.val:
                if s.dmem.resp.msg.test != b2(0):
                  s.mem_wb_valid     <<= b1(1)
                  s.mem_wb_pc        <<= s.ex_mem_pc
                  s.mem_wb_next_pc   <<= s.ex_mem_next_pc
                  s.mem_wb_raw       <<= s.ex_mem_raw
                  s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
                  s.mem_wb_rd        <<= b5(0)
                  s.mem_wb_we_x      <<= b1(0)
                  s.mem_wb_we_f      <<= b1(0)
                  s.mem_wb_wait_dmem <<= b1(0)
                  s.mem_wb_exc       <<= b1(1)
                  s.mem_wb_exc_cause <<= b6(CAUSE_STORE_ACCESS_FAULT) if s.ex_mem_is_store else b6(CAUSE_LOAD_ACCESS_FAULT)
                  s.mem_wb_exc_tval  <<= s.mem_cur_va
                  s.lsu_state        <<= b3(LSU_IDLE)
                  s.lsu_byte_idx     <<= b4(0)
                  s.lsu_rdata_acc    <<= b64(0)
                else:
                  raw_b = s.dmem.resp.msg.data & b64(0xFF)
                  sh_b  = zext(s.lsu_byte_idx, 64) << b64(3)
                  acc   = s.lsu_rdata_acc | (raw_b << sh_b)
                  if (s.ex_mem_is_store == b1(1)) & s.lr_valid & ((s.lr_addr & b64(0xFFFFFFFFFFFFFFF8)) == (s.lsu_paddr_r & b64(0xFFFFFFFFFFFFFFF8))):
                    s.lr_valid <<= b1(0)
                  if (s.lsu_byte_idx + b4(1)) < s.ex_mem_mem_size:
                    s.lsu_rdata_acc <<= acc
                    s.lsu_byte_idx  <<= s.lsu_byte_idx + b4(1)
                    s.lsu_state     <<= b3(LSU_IDLE)
                    s.mem_wb_valid  <<= b1(0)
                  else:
                    fin_v = acc
                    if s.ex_mem_is_store == b1(0):
                      if s.ex_mem_is_fp_mem == b1(1):
                        if s.ex_mem_mem_size == b4(4):
                          fin_v = b64(NAN_BOX_PREFIX) | (acc & b64(0xFFFFFFFF))
                      else:
                        if s.ex_mem_mem_size == b4(2):
                          fin_v = concat(b48(0), acc[0:16]) if s.ex_mem_mem_uns else sext(acc[0:16], 64)
                        elif s.ex_mem_mem_size == b4(4):
                          fin_v = concat(b32(0), acc[0:32]) if s.ex_mem_mem_uns else sext(acc[0:32], 64)
                    s.mem_wb_valid     <<= b1(1)
                    s.mem_wb_pc        <<= s.ex_mem_pc
                    s.mem_wb_next_pc   <<= s.ex_mem_next_pc
                    s.mem_wb_raw       <<= s.ex_mem_raw
                    s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
                    s.mem_wb_rd        <<= s.ex_mem_rd
                    s.mem_wb_we_x      <<= s.ex_mem_we_x
                    s.mem_wb_we_f      <<= s.ex_mem_we_f
                    s.mem_wb_val       <<= fin_v
                    s.mem_wb_wait_dmem <<= b1(0)
                    s.mem_wb_is_store  <<= s.ex_mem_is_store
                    s.mem_wb_is_sc     <<= b1(0)
                    s.mem_wb_is_lr     <<= b1(0)
                    s.mem_wb_is_fp_mem <<= s.ex_mem_is_fp_mem
                    s.mem_wb_mem_size  <<= s.ex_mem_mem_size
                    s.mem_wb_mem_uns   <<= s.ex_mem_mem_uns
                    s.mem_wb_vaddr     <<= s.ex_mem_val
                    s.mem_wb_exc       <<= b1(0)
                    s.lsu_state        <<= b3(LSU_IDLE)
                    s.lsu_byte_idx     <<= b4(0)
                    s.lsu_rdata_acc    <<= b64(0)
              else:
                s.mem_wb_valid <<= b1(0)
            elif s.lsu_state == b3(LSU_AMO_RD_WAIT):
              if s.dmem.resp.val:
                if s.dmem.resp.msg.test != b2(0):
                  s.mem_wb_valid     <<= b1(1)
                  s.mem_wb_pc        <<= s.ex_mem_pc
                  s.mem_wb_next_pc   <<= s.ex_mem_next_pc
                  s.mem_wb_raw       <<= s.ex_mem_raw
                  s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
                  s.mem_wb_rd        <<= b5(0)
                  s.mem_wb_we_x      <<= b1(0)
                  s.mem_wb_we_f      <<= b1(0)
                  s.mem_wb_wait_dmem <<= b1(0)
                  s.mem_wb_exc       <<= b1(1)
                  s.mem_wb_exc_cause <<= b6(CAUSE_STORE_ACCESS_FAULT)
                  s.mem_wb_exc_tval  <<= s.ex_mem_val
                  s.lsu_state        <<= b3(LSU_IDLE)
                else:
                  s.amo_old_r    <<= s.dmem.resp.msg.data
                  s.lsu_state    <<= b3(LSU_AMO_WR_REQ)
                  s.mem_wb_valid <<= b1(0)
              else:
                s.mem_wb_valid <<= b1(0)
            elif s.lsu_state == b3(LSU_AMO_WR_REQ):
              s.mem_wb_valid <<= b1(0)
              if s.dmem.req.rdy:
                # Snoop I-cache for AMO write
                sidx = s.lsu_paddr_r[3:9]
                stag = s.lsu_paddr_r[9:56]
                if (trunc(ic_val_next >> zext(sidx, 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                  ic_val_next = ic_val_next & (~(b64(1) << zext(sidx, 64)))
                  ic_dirty    = b1(1)
                s.lsu_state <<= b3(LSU_AMO_WR_WAIT)
            elif s.lsu_state == b3(LSU_AMO_WR_WAIT):
              if s.dmem.resp.val:
                s.lsu_state <<= b3(LSU_IDLE)
                if s.dmem.resp.msg.test != b2(0):
                  s.mem_wb_valid     <<= b1(1)
                  s.mem_wb_pc        <<= s.ex_mem_pc
                  s.mem_wb_next_pc   <<= s.ex_mem_next_pc
                  s.mem_wb_raw       <<= s.ex_mem_raw
                  s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
                  s.mem_wb_rd        <<= b5(0)
                  s.mem_wb_we_x      <<= b1(0)
                  s.mem_wb_we_f      <<= b1(0)
                  s.mem_wb_wait_dmem <<= b1(0)
                  s.mem_wb_exc       <<= b1(1)
                  s.mem_wb_exc_cause <<= b6(CAUSE_STORE_ACCESS_FAULT)
                  s.mem_wb_exc_tval  <<= s.ex_mem_val
                else:
                  s.lr_valid         <<= b1(0)
                  s.mem_wb_valid     <<= b1(1)
                  s.mem_wb_pc        <<= s.ex_mem_pc
                  s.mem_wb_next_pc   <<= s.ex_mem_next_pc
                  s.mem_wb_raw       <<= s.ex_mem_raw
                  s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
                  s.mem_wb_rd        <<= s.ex_mem_rd
                  s.mem_wb_we_x      <<= s.ex_mem_we_x
                  s.mem_wb_we_f      <<= b1(0)
                  s.mem_wb_val       <<= sext(s.amo_old_r[0:32], 64) if s.ex_mem_is_w32 == b1(1) else s.amo_old_r
                  s.mem_wb_wait_dmem <<= b1(0)
                  s.mem_wb_is_store  <<= b1(0)
                  s.mem_wb_is_sc     <<= b1(0)
                  s.mem_wb_is_lr     <<= b1(0)
                  s.mem_wb_is_fp_mem <<= b1(0)
                  s.mem_wb_mem_size  <<= s.ex_mem_mem_size
                  s.mem_wb_mem_uns   <<= b1(0)
                  s.mem_wb_vaddr     <<= s.ex_mem_val
                  s.mem_wb_exc       <<= b1(0)
              else:
                s.mem_wb_valid <<= b1(0)
            elif s.mem_stall == b1(1):
              # Launch split beat or AMO read when DTLB hits in LSU_IDLE
              mem_op_now = s.ex_mem_valid & (~s.ex_mem_exc) & (s.ex_mem_is_load | s.ex_mem_is_store | s.ex_mem_is_amo)
              if (s.ptw_state == b2(PTW_IDLE)) & mem_op_now & (~s.mem_fault) & s.mem_tlb_ok & s.dmem.req.rdy:
                s.lsu_paddr_r <<= s.mem_paddr
                if s.ex_mem_split == b1(1):
                  if s.ex_mem_is_store == b1(1):
                    sidx = s.mem_paddr[3:9]
                    stag = s.mem_paddr[9:56]
                    if (trunc(ic_val_next >> zext(sidx, 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                      ic_val_next = ic_val_next & (~(b64(1) << zext(sidx, 64)))
                      ic_dirty    = b1(1)
                  s.lsu_state <<= b3(LSU_SPLIT_WAIT)
                elif s.ex_mem_is_amo == b1(1):
                  s.lsu_state <<= b3(LSU_AMO_RD_WAIT)
              s.mem_wb_valid <<= b1(0)
            elif s.ex_mem_valid == b1(1):
              # Fast-path MEM -> WB advance (ALU/FPU/Branch, aligned Load/Store, LR, SC, or MEM fault)
              mem_op_now = (~s.ex_mem_exc) & (s.ex_mem_is_load | s.ex_mem_is_store | s.ex_mem_is_lr | s.ex_mem_is_sc | s.ex_mem_is_amo)
              s.mem_wb_valid     <<= b1(1)
              s.mem_wb_pc        <<= s.ex_mem_pc
              s.mem_wb_next_pc   <<= s.ex_mem_next_pc
              s.mem_wb_raw       <<= s.ex_mem_raw
              s.mem_wb_is_rvc    <<= s.ex_mem_is_rvc
              s.mem_wb_rd        <<= s.ex_mem_rd
              s.mem_wb_we_x      <<= s.ex_mem_we_x
              s.mem_wb_we_f      <<= s.ex_mem_we_f
              s.mem_wb_val       <<= s.ex_mem_val
              s.mem_wb_is_store  <<= s.ex_mem_is_store
              s.mem_wb_is_sc     <<= s.ex_mem_is_sc
              s.mem_wb_is_lr     <<= s.ex_mem_is_lr
              s.mem_wb_is_fp_mem <<= s.ex_mem_is_fp_mem
              s.mem_wb_mem_size  <<= s.ex_mem_mem_size
              s.mem_wb_mem_uns   <<= s.ex_mem_mem_uns
              s.mem_wb_vaddr     <<= s.ex_mem_val

              if s.ex_mem_exc == b1(1):
                s.mem_wb_wait_dmem <<= b1(0)
                s.mem_wb_exc       <<= b1(1)
                s.mem_wb_exc_cause <<= s.ex_mem_exc_cause
                s.mem_wb_exc_tval  <<= s.ex_mem_exc_tval
              elif mem_op_now & s.mem_fault:
                s.mem_wb_wait_dmem <<= b1(0)
                s.mem_wb_exc       <<= b1(1)
                s.mem_wb_exc_cause <<= b6(CAUSE_STORE_PAGE_FAULT) if s.mem_is_st_k else b6(CAUSE_LOAD_PAGE_FAULT)
                s.mem_wb_exc_tval  <<= s.mem_cur_va
              elif mem_op_now & s.mem_sc_fail:
                s.lr_valid         <<= b1(0)
                s.mem_wb_val       <<= b64(1)
                s.mem_wb_wait_dmem <<= b1(0)
                s.mem_wb_exc       <<= b1(0)
              elif mem_op_now == b1(1):
                # Issued fast-path dmem request on this edge
                s.mem_wb_wait_dmem <<= b1(1)
                s.mem_wb_exc       <<= b1(0)
                if s.ex_mem_is_lr == b1(1):
                  s.lr_valid <<= b1(1)
                  s.lr_addr  <<= s.mem_paddr
                elif s.ex_mem_is_sc == b1(1):
                  s.lr_valid <<= b1(0)
                  sidx = s.mem_paddr[3:9]
                  stag = s.mem_paddr[9:56]
                  if (trunc(ic_val_next >> zext(sidx, 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                    ic_val_next = ic_val_next & (~(b64(1) << zext(sidx, 64)))
                    ic_dirty    = b1(1)
                elif s.ex_mem_is_store == b1(1):
                  if s.lr_valid & ((s.lr_addr & b64(0xFFFFFFFFFFFFFFF8)) == (s.mem_paddr & b64(0xFFFFFFFFFFFFFFF8))):
                    s.lr_valid <<= b1(0)
                  sidx = s.mem_paddr[3:9]
                  stag = s.mem_paddr[9:56]
                  if (trunc(ic_val_next >> zext(sidx, 64), 1) == b1(1)) & (s.ic_tag[sidx] == stag):
                    ic_val_next = ic_val_next & (~(b64(1) << zext(sidx, 64)))
                    ic_dirty    = b1(1)
              else:
                s.mem_wb_wait_dmem <<= b1(0)
                s.mem_wb_exc       <<= b1(0)
            else:
              s.mem_wb_valid <<= b1(0)

          # ------------------------------------------------------------
          # 4c. EX -> EX/MEM Progression & Branch Predictor Update
          # ------------------------------------------------------------
          if (ptw_dmem_fault == b1(0)) & (s.mem_stall == b1(0)):
            if s.ex_fpu_wait == b1(1):
              if s.ex_fpu_killed == b1(0):
                s.ex_fpu_started <<= b1(1)
              s.ex_mem_valid   <<= b1(0)
            elif s.id_ex_valid == b1(1):
              s.ex_fpu_started <<= b1(0)
              s.ex_fpu_done_r  <<= b1(0)

              # Compute EX result & check AMO alignment
              ex_is_mem = s.id_ex_is_load | s.id_ex_is_store | s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo
              ex_link   = s.id_ex_pc + s.id_ex_inst_len
              if (s.id_ex_is_jal == b1(1)) | (s.id_ex_is_jalr == b1(1)):
                ex_val = ex_link
              elif s.id_ex_is_fpu == b1(1):
                ex_val = s.ex_fpu_val
              elif (s.id_ex_is_lr == b1(1)) | (s.id_ex_is_sc == b1(1)) | (s.id_ex_is_amo == b1(1)):
                ex_val = s.ex_rs1_fwd
              else:
                ex_val = s.alu.out

              # Misalignment check
              mis = b1(0)
              if   s.id_ex_mem_size == b4(2): mis = ex_val[0:1] != b1(0)
              elif s.id_ex_mem_size == b4(4): mis = ex_val[0:2] != b2(0)
              elif s.id_ex_mem_size == b4(8): mis = ex_val[0:3] != b3(0)

              amo_mis_exc = (s.id_ex_is_lr | s.id_ex_is_sc | s.id_ex_is_amo) & mis
              mem_split   = (s.id_ex_is_load | s.id_ex_is_store) & mis

              s.ex_mem_valid     <<= b1(1)
              s.ex_mem_pc        <<= s.id_ex_pc
              s.ex_mem_next_pc   <<= s.ex_actual_tgt
              s.ex_mem_raw       <<= s.id_ex_raw
              s.ex_mem_is_rvc    <<= s.id_ex_is_rvc
              s.ex_mem_rd        <<= s.id_ex_rd
              s.ex_mem_we_x      <<= s.id_ex_we_x
              s.ex_mem_we_f      <<= s.id_ex_we_f
              s.ex_mem_val       <<= ex_val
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
              s.ex_mem_exc       <<= amo_mis_exc
              s.ex_mem_exc_cause <<= b6(CAUSE_LOAD_MISALIGNED) if s.id_ex_is_lr else b6(CAUSE_STORE_MISALIGNED)
              s.ex_mem_exc_tval  <<= ex_val

              # BPU Training (BTB + GShare BHT)
              ex_is_ctrl = s.id_ex_is_br | s.id_ex_is_jal | s.id_ex_is_jalr
              if ex_is_ctrl == b1(1):
                bidx = s.id_ex_pc[1:7]
                if s.ex_actual_taken == b1(1):
                  s.btb_valid        <<= s.btb_valid | (b64(1) << zext(bidx, 64))
                  s.btb_tag[bidx]    <<= s.id_ex_pc[7:64]
                  s.btb_target[bidx] <<= s.ex_actual_tgt
                  s.btb_type[bidx]   <<= s.id_ex_br_type
                if s.id_ex_is_br == b1(1):
                  hidx = bidx ^ s.id_ex_ghr
                  cnt  = s.bht[hidx]
                  if s.ex_actual_taken == b1(1):
                    s.bht[hidx] <<= b2(3) if cnt == b2(3) else (cnt + b2(1))
                  else:
                    s.bht[hidx] <<= b2(0) if cnt == b2(0) else (cnt - b2(1))
            else:
              s.ex_mem_valid <<= b1(0)
          elif s.id_ex_valid & s.id_ex_is_fpu & s.ex_fpu_started & s.fpu.resp_val:
            # Capture iterative FPU completion if MEM stalled on the exact done cycle
            s.ex_fpu_done_r <<= b1(1)
            s.ex_fpu_res_r  <<= s.fpu.out

          # ------------------------------------------------------------
          # 4d. Branch Misprediction Squash (EX -> flushes IF & ID)
          # ------------------------------------------------------------
          ex_fire_mispred = (ptw_dmem_fault == b1(0)) & (~s.ex_stall) & s.ex_mispred
          if ex_fire_mispred == b1(1):
            s.if_id_valid   <<= b1(0)
            s.id_ex_valid   <<= b1(0)
            s.fetch_pc      <<= s.ex_actual_tgt
            s.if_hi_pending <<= b1(0)
            s.if_exc_hold   <<= b1(0)
            s.if_wait_imem  <<= b1(0)
            s.if_epoch      <<= s.if_epoch + b2(1)
            # Restore GHR & RAS accurately
            if s.id_ex_is_br == b1(1):
              s.ghr <<= concat(s.id_ex_ghr[0:5], s.ex_actual_taken)
            else:
              s.ghr <<= s.id_ex_ghr
            if s.id_ex_br_type == b2(BTB_CALL):
              s.ras[s.id_ex_ras_sp] <<= s.id_ex_pc + s.id_ex_inst_len
              s.ras_sp              <<= s.id_ex_ras_sp + b3(1)
            elif s.id_ex_br_type == b2(BTB_RET):
              s.ras_sp <<= s.id_ex_ras_sp - b3(1)
            else:
              s.ras_sp <<= s.id_ex_ras_sp
          else:
            # ----------------------------------------------------------
            # 4e. ID -> ID/EX Progression
            # ----------------------------------------------------------
            if s.ex_stall == b1(0):
              if (s.if_id_valid == b1(1)) & (s.load_use_stall == b1(0)) & (s.id_serial_stall == b1(0)) & (s.id_exec_serial == b1(0)):
                s.id_ex_valid       <<= b1(1)
                s.id_ex_pc          <<= s.if_id_pc
                s.id_ex_raw         <<= s.if_id_raw
                s.id_ex_is_rvc      <<= s.id_is_rvc
                s.id_ex_inst_len    <<= s.id_inst_len
                s.id_ex_rs1         <<= s.id_rs1
                s.id_ex_rs2         <<= s.id_rs2
                s.id_ex_rs3         <<= s.id_rs3
                s.id_ex_rd          <<= s.id_rd
                s.id_ex_use_rs1_x   <<= s.id_use_rs1_x
                s.id_ex_use_rs2_x   <<= s.id_use_rs2_x
                s.id_ex_use_rs1_f   <<= s.id_use_rs1_f
                s.id_ex_use_rs2_f   <<= s.id_use_rs2_f
                s.id_ex_use_rs3_f   <<= s.id_use_rs3_f
                s.id_ex_rs1_val     <<= s.id_rs1_val
                s.id_ex_rs2_val     <<= s.id_rs2_val
                s.id_ex_rs3_val     <<= s.id_rs3_val
                s.id_ex_imm         <<= s.id_imm
                s.id_ex_alu_op      <<= s.id_alu_op
                s.id_ex_alu_a_pc    <<= s.id_alu_a_pc
                s.id_ex_alu_b_imm   <<= s.id_alu_b_imm
                s.id_ex_we_x        <<= s.id_we_x
                s.id_ex_we_f        <<= s.id_we_f
                s.id_ex_is_br       <<= s.id_is_br
                s.id_ex_br_f3       <<= s.id_br_f3
                s.id_ex_is_jal      <<= s.id_is_jal
                s.id_ex_is_jalr     <<= s.id_is_jalr
                s.id_ex_br_type     <<= s.id_br_type
                s.id_ex_pred_taken  <<= s.if_id_pred_taken
                s.id_ex_pred_target <<= s.if_id_pred_target
                s.id_ex_ghr         <<= s.if_id_ghr
                s.id_ex_ras_sp      <<= s.if_id_ras_sp
                s.id_ex_is_load     <<= s.id_is_load
                s.id_ex_is_store    <<= s.id_is_store
                s.id_ex_is_fp_mem   <<= s.id_is_fp_mem
                s.id_ex_mem_size    <<= s.id_mem_size
                s.id_ex_mem_uns     <<= s.id_mem_uns
                s.id_ex_is_lr       <<= s.id_is_lr
                s.id_ex_is_sc       <<= s.id_is_sc
                s.id_ex_is_amo      <<= s.id_is_amo
                s.id_ex_amo_op      <<= s.id_amo_op
                s.id_ex_is_w32      <<= s.id_is_w32
                s.id_ex_is_fpu      <<= s.id_is_fpu
                s.id_ex_fpu_op      <<= s.id_fpu_op
                s.id_ex_fpu_dbl     <<= s.id_fpu_dbl
                s.id_ex_fpu_rm      <<= s.id_fpu_rm
                s.id_ex_fpu_from_x  <<= s.id_fpu_from_x
              else:
                s.id_ex_valid <<= b1(0)
            else:
              # Capture WB/MEM-forwarded operands into held ID/EX registers before WB drains
              if s.id_ex_valid == b1(1):
                s.id_ex_rs1_val <<= s.ex_rs1_fwd
                s.id_ex_rs2_val <<= s.ex_rs2_fwd
                s.id_ex_rs3_val <<= s.ex_rs3_fwd

            # ----------------------------------------------------------
            # 4f. IF -> IF/ID Progression (I-Cache + ITLB + BPU + Straddle)
            # ----------------------------------------------------------
            # Always capture returning imem fill into I-cache if epoch matches
            imem_ok_resp = s.if_wait_imem & s.imem.resp.val & (s.imem.resp.msg.opaque[0:2] == s.if_epoch)
            imem_err_resp = imem_ok_resp & (s.imem.resp.msg.test != b2(0))
            imem_val_resp = imem_ok_resp & (s.imem.resp.msg.test == b2(0))

            if imem_val_resp == b1(1):
              fidx = s.if_fill_paddr[3:9]
              ic_val_next      = ic_val_next | (b64(1) << zext(fidx, 64))
              ic_dirty         = b1(1)
              s.ic_tag[fidx]   <<= s.if_fill_paddr[9:56]
              s.ic_data[fidx]  <<= s.imem.resp.msg.data
              s.if_wait_imem   <<= b1(0)
            elif imem_err_resp == b1(1):
              s.if_wait_imem   <<= b1(0)

            if s.id_stall == b1(0):
              if (s.wfi_stall == b1(1)) | (s.if_exc_hold == b1(1)):
                s.if_id_valid <<= b1(0)
              elif ptw_imem_fault == b1(1):
                s.if_id_valid       <<= b1(1)
                s.if_id_pc          <<= s.fetch_pc
                s.if_id_raw         <<= b32(0)
                s.if_id_pred_taken  <<= b1(0)
                s.if_id_pred_target <<= s.fetch_pc
                s.if_id_ghr         <<= s.ghr
                s.if_id_ras_sp      <<= s.ras_sp
                s.if_id_exc         <<= b1(1)
                s.if_id_exc_cause   <<= ptw_fault_cause
                s.if_id_exc_tval    <<= ptw_fault_tval
                s.if_hi_pending     <<= b1(0)
                s.if_exc_hold       <<= b1(1)
              elif imem_err_resp == b1(1):
                s.if_id_valid       <<= b1(1)
                s.if_id_pc          <<= s.fetch_pc
                s.if_id_raw         <<= b32(0)
                s.if_id_pred_taken  <<= b1(0)
                s.if_id_pred_target <<= s.fetch_pc
                s.if_id_ghr         <<= s.ghr
                s.if_id_ras_sp      <<= s.ras_sp
                s.if_id_exc         <<= b1(1)
                s.if_id_exc_cause   <<= b6(CAUSE_INST_ACCESS_FAULT)
                s.if_id_exc_tval    <<= s.if_va
                s.if_hi_pending     <<= b1(0)
                s.if_exc_hold       <<= b1(1)
              elif s.if_fault == b1(1):
                s.if_id_valid       <<= b1(1)
                s.if_id_pc          <<= s.fetch_pc
                s.if_id_raw         <<= b32(0)
                s.if_id_pred_taken  <<= b1(0)
                s.if_id_pred_target <<= s.fetch_pc
                s.if_id_ghr         <<= s.ghr
                s.if_id_ras_sp      <<= s.ras_sp
                s.if_id_exc         <<= b1(1)
                s.if_id_exc_cause   <<= b6(CAUSE_INST_PAGE_FAULT)
                s.if_id_exc_tval    <<= s.if_va
                s.if_hi_pending     <<= b1(0)
                s.if_exc_hold       <<= b1(1)
              elif s.if_tlb_ok == b1(1):
                pa_al  = s.if_paddr & b64(0xFFFFFFFFFFFFFFF8)
                ic_i   = s.if_paddr[3:9]
                ic_t   = s.if_paddr[9:56]
                ic_h   = (trunc(s.ic_valid >> zext(ic_i, 64), 1) == b1(1)) & (s.ic_tag[ic_i] == ic_t)
                have_w = ic_h | (imem_val_resp & (s.if_fill_paddr == pa_al))
                word   = s.ic_data[ic_i] if ic_h else s.imem.resp.msg.data

                if have_w == b1(1):
                  if s.if_hi_pending == b1(1):
                    # Second half of page-straddling 32-bit instruction
                    raw32 = concat(trunc(word, 16), s.if_lo16)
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

                    s.if_id_valid       <<= b1(1)
                    s.if_id_pc          <<= s.fetch_pc
                    s.if_id_raw         <<= raw32
                    s.if_id_pred_taken  <<= ptkn
                    s.if_id_pred_target <<= ptgt
                    s.if_id_ghr         <<= s.ghr
                    s.if_id_ras_sp      <<= s.ras_sp
                    s.if_id_exc         <<= b1(0)
                    s.if_hi_pending     <<= b1(0)
                    s.fetch_pc          <<= ptgt
                    if bhit & (btp == b2(BTB_COND)):
                      s.ghr <<= concat(s.ghr[0:5], ptkn)
                    elif bhit & (btp == b2(BTB_CALL)):
                      s.ras[s.ras_sp] <<= s.fetch_pc + ilen
                      s.ras_sp        <<= s.ras_sp + b3(1)
                    elif bhit & (btp == b2(BTB_RET)):
                      s.ras_sp <<= s.ras_sp - b3(1)
                  else:
                    off     = s.if_paddr[0:3]
                    sh_bits = zext(off, 64) << b64(3)
                    shifted = word >> sh_bits
                    lo16    = trunc(shifted, 16)
                    if (off == b3(6)) & (lo16[0:2] == b2(3)):
                      # Start straddling 32-bit fetch
                      s.if_lo16       <<= lo16
                      s.if_hi_pending <<= b1(1)
                      s.if_id_valid   <<= b1(0)
                    else:
                      raw32 = trunc(shifted, 32)
                      ilen  = b64(2) if lo16[0:2] != b2(3) else b64(4)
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

                      s.if_id_valid       <<= b1(1)
                      s.if_id_pc          <<= s.fetch_pc
                      s.if_id_raw         <<= raw32
                      s.if_id_pred_taken  <<= ptkn
                      s.if_id_pred_target <<= ptgt
                      s.if_id_ghr         <<= s.ghr
                      s.if_id_ras_sp      <<= s.ras_sp
                      s.if_id_exc         <<= b1(0)
                      s.fetch_pc          <<= ptgt
                      if bhit & (btp == b2(BTB_COND)):
                        s.ghr <<= concat(s.ghr[0:5], ptkn)
                      elif bhit & (btp == b2(BTB_CALL)):
                        s.ras[s.ras_sp] <<= s.fetch_pc + ilen
                        s.ras_sp        <<= s.ras_sp + b3(1)
                      elif bhit & (btp == b2(BTB_RET)):
                        s.ras_sp <<= s.ras_sp - b3(1)
                else:
                  # I-Cache miss -> imem.req was driven in up_hazard_and_ifcs
                  s.if_id_valid <<= b1(0)
                  if (~s.if_wait_imem) & s.imem.req.rdy:
                    s.if_wait_imem  <<= b1(1)
                    s.if_fill_paddr <<= pa_al
              else:
                s.if_id_valid <<= b1(0)

        if ic_dirty == b1(1):
          s.ic_valid <<= ic_val_next

        # ==============================================================
        # 5. Commit Strobe & Retired Instruction Counter
        # ==============================================================
        if did_commit == b1(1):
          s.commit_r      <<= b1(1)
          s.commit_pc_r   <<= c_pc
          s.commit_inst_r <<= c_inst
          if (s.csr_mcountinhibit[2:3] == b1(0)) & (wrote_instret == b1(0)):
            s.csr_minstret <<= s.csr_minstret + b64(1)

        # ==============================================================
        # 6. Unified RISC-V Trap Controller (M-mode & Delegated S-mode)
        # ==============================================================
        if do_trap == b1(1):
          s.lr_valid <<= b1(0)
          deleg_mask = s.csr_mideleg if trap_is_irq == b1(1) else s.csr_medeleg
          deleg_bit  = trunc(deleg_mask >> zext(trap_cause, 64), 1)
          to_s       = (s.priv != b2(PRIV_M)) & (deleg_bit == b1(1))
          cause_val  = (b64(1) << b64(63)) | zext(trap_cause, 64) if trap_is_irq == b1(1) else zext(trap_cause, 64)

          ms_base = (s.csr_mstatus | b64(0x6000)) if (s.wb_retiring & s.wb_we_f) else s.csr_mstatus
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
    flush_wb = bool( int( s.wb_trap ) or int( s.take_irq ) )
    flush_ex = bool( flush_wb or int( s.ex_mispred ) )
    mngr_blk = bool(
      int( s.id_exec_serial ) and (
        ( int( s.mngr2proc.rdy ) and not int( s.mngr2proc.val ) ) or
        ( int( s.proc2mngr.val ) and not int( s.proc2mngr.rdy ) )
      )
    )

    # F stage (8 chars)
    if flush_ex:
      f_s = "~".ljust( 8 )
    elif int( s.if_stall ) or int( s.if_wait_imem ):
      f_s = "#".ljust( 8 )
    else:
      f_s = f"{int( s.fetch_pc ):08x}"

    # D stage (22 chars: full disassembly)
    if not int( s.if_id_valid ):
      d_s = " ".ljust( 22 )
    elif flush_ex:
      d_s = "~".ljust( 22 )
    elif ( int( s.id_stall ) and not int( s.id_exec_serial ) ) or mngr_blk:
      d_s = "#".ljust( 22 )
    else:
      d_s = disassemble_inst( int( s.if_id_raw ) )[ :22 ].ljust( 22 )

    # X stage (4 chars: tiny mnemonic)
    if not int( s.id_ex_valid ):
      x_s = "    "
    elif flush_wb:
      x_s = "~   "
    elif int( s.ex_stall ):
      x_s = "#   "
    else:
      x_s = disassemble_inst_tiny( int( s.id_ex_raw ) )

    # M stage (4 chars: tiny mnemonic)
    if not int( s.ex_mem_valid ):
      m_s = "    "
    elif flush_wb:
      m_s = "~   "
    elif int( s.mem_stall ):
      m_s = "#   "
    else:
      m_s = disassemble_inst_tiny( int( s.ex_mem_raw ) )

    # W stage (4 chars: tiny mnemonic)
    if not int( s.mem_wb_valid ):
      w_s = "    "
    elif int( s.wb_stall ):
      w_s = "#   "
    else:
      w_s = disassemble_inst_tiny( int( s.mem_wb_raw ) )

    return f"[{f_s}|{d_s}|{x_s}|{m_s}|{w_s}]"
