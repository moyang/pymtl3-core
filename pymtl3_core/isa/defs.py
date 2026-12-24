"""
========================================================================
defs.py
========================================================================
ISA constants, opcodes, ALU/FPU/AMO encodings, RISC-V Privileged v1.12
CSR addresses, trap causes, privilege modes, and Sv39 MMU constants for
the Linux-capable PyMTL3 RTL RV64GC processor core.

Adapted in part from Moyang Wang's RV64GC gem5 co-simulation core and
extended with complete RISC-V Privileged v1.12 (M/S/U) and Sv39 MMU
definitions.

Author : Moyang Wang (moyangwang@gmail.com)
"""

# ------------------------------------------------------------------------
# Privilege Modes (2-bit encoding per RISC-V Privileged Spec)
# ------------------------------------------------------------------------
PRIV_U = 0
PRIV_S = 1
PRIV_M = 3

# ------------------------------------------------------------------------
# Base RV64GC 7-bit Major Opcodes (inst[6:0])
# ------------------------------------------------------------------------
OP_LOAD      = 0x03
OP_LOAD_FP   = 0x07
OP_MISC_MEM  = 0x0F
OP_OP_IMM    = 0x13
OP_AUIPC     = 0x17
OP_OP_IMM_32 = 0x1B
OP_STORE     = 0x23
OP_STORE_FP  = 0x27
OP_AMO       = 0x2F
OP_OP        = 0x33
OP_LUI       = 0x37
OP_OP_32     = 0x3B
OP_FMADD     = 0x43
OP_FMSUB     = 0x47
OP_FNMSUB    = 0x4B
OP_FNMADD    = 0x4F
OP_OP_FP     = 0x53
OP_VEC       = 0x57
OP_BRANCH    = 0x63
OP_JALR      = 0x67
OP_JAL       = 0x6F
OP_SYSTEM    = 0x73

# ------------------------------------------------------------------------
# Internal ALU / M-extension Operation Codes (5-bit)
# ------------------------------------------------------------------------
ALU_ADD    = 0
ALU_SUB    = 1
ALU_SLL    = 2
ALU_SLT    = 3
ALU_SLTU   = 4
ALU_XOR    = 5
ALU_SRL    = 6
ALU_SRA    = 7
ALU_OR     = 8
ALU_AND    = 9
ALU_ADDW   = 10
ALU_SUBW   = 11
ALU_SLLW   = 12
ALU_SRLW   = 13
ALU_SRAW   = 14
ALU_MUL    = 16
ALU_MULH   = 17
ALU_MULHSU = 18
ALU_MULHU  = 19
ALU_DIV    = 20
ALU_DIVU   = 21
ALU_REM    = 22
ALU_REMU   = 23
ALU_MULW   = 24
ALU_DIVW   = 25
ALU_DIVUW  = 26
ALU_REMW   = 27
ALU_REMUW  = 28
ALU_PASS_B = 29

# ------------------------------------------------------------------------
# Internal FPU Operation Codes (5-bit)
# ------------------------------------------------------------------------
FPU_ADD      = 0
FPU_SUB      = 1
FPU_MUL      = 2
FPU_DIV      = 3
FPU_SQRT     = 4
FPU_FMADD    = 5
FPU_FMSUB    = 6
FPU_FNMSUB   = 7
FPU_FNMADD   = 8
FPU_SGNJ     = 9
FPU_SGNJN    = 10
FPU_SGNJX    = 11
FPU_MIN      = 12
FPU_MAX      = 13
FPU_FEQ      = 14
FPU_FLT      = 15
FPU_FLE      = 16
FPU_FCLASS   = 17
FPU_CVT_W_F  = 18   # float/double -> int32 (sign-ext to 64)
FPU_CVT_WU_F = 19   # float/double -> uint32 (sign-ext to 64)
FPU_CVT_L_F  = 20   # float/double -> int64
FPU_CVT_LU_F = 21   # float/double -> uint64
FPU_CVT_F_W  = 22   # int32 -> float/double
FPU_CVT_F_WU = 23   # uint32 -> float/double
FPU_CVT_F_L  = 24   # int64 -> float/double
FPU_CVT_F_LU = 25   # uint64 -> float/double
FPU_CVT_S_D  = 26   # double -> float (NaN-boxed)
FPU_CVT_D_S  = 27   # float -> double
FPU_MV_X_F   = 28   # FMV.X.W / FMV.X.D
FPU_MV_F_X   = 29   # FMV.W.X / FMV.D.X

# ------------------------------------------------------------------------
# RV64A Atomic Sub-Operation Codes (funct5 = inst[31:27])
# ------------------------------------------------------------------------
AMO_ADD  = 0x00
AMO_SWAP = 0x01
AMO_LR   = 0x02
AMO_SC   = 0x03
AMO_XOR  = 0x04
AMO_OR   = 0x08
AMO_AND  = 0x0C
AMO_MIN  = 0x10
AMO_MAX  = 0x14
AMO_MINU = 0x18
AMO_MAXU = 0x1C

# ------------------------------------------------------------------------
# RISC-V Privileged v1.12 CSR Addresses
# ------------------------------------------------------------------------
# User Floating-Point CSRs
CSR_FFLAGS        = 0x001
CSR_FRM           = 0x002
CSR_FCSR          = 0x003

# User Vector CSRs (RVV 1.0)
CSR_VSTART        = 0x008
CSR_VXSAT         = 0x009
CSR_VXRM          = 0x00A
CSR_VCSR          = 0x00F
CSR_VL            = 0xC20
CSR_VTYPE         = 0xC21
CSR_VLENB         = 0xC22

# Supervisor Trap Setup & Handling
CSR_SSTATUS       = 0x100
CSR_SIE           = 0x104
CSR_STVEC         = 0x105
CSR_SCOUNTEREN    = 0x106
CSR_SENVCFG       = 0x10A
CSR_SSCRATCH      = 0x140
CSR_SEPC          = 0x141
CSR_SCAUSE        = 0x142
CSR_STVAL         = 0x143
CSR_SIP           = 0x144
CSR_SATP          = 0x180

# Machine Information Registers (Read-Only)
CSR_MVENDORID     = 0xF11
CSR_MARCHID       = 0xF12
CSR_MIMPID        = 0xF13
CSR_MHARTID       = 0xF14
CSR_MCONFIGPTR    = 0xF15

# Machine Trap Setup
CSR_MSTATUS       = 0x300
CSR_MISA          = 0x301
CSR_MEDELEG       = 0x302
CSR_MIDELEG       = 0x303
CSR_MIE           = 0x304
CSR_MTVEC         = 0x305
CSR_MCOUNTEREN    = 0x306
CSR_MENVCFG       = 0x30A
CSR_MCOUNTINHIBIT = 0x320

# Machine Trap Handling
CSR_MSCRATCH      = 0x340
CSR_MEPC          = 0x341
CSR_MCAUSE        = 0x342
CSR_MTVAL         = 0x343
CSR_MIP           = 0x344

# Machine PMP Configuration & Address Registers (16 regions)
CSR_PMPCFG0       = 0x3A0
CSR_PMPCFG2       = 0x3A2
CSR_PMPADDR0      = 0x3B0
CSR_PMPADDR15     = 0x3BF

# Machine Performance Counters & Events
CSR_MCYCLE        = 0xB00
CSR_MINSTRET      = 0xB02
CSR_MHPMCOUNTER3  = 0xB03
CSR_MHPMCOUNTER31 = 0xB1F
CSR_MHPMEVENT3    = 0x323
CSR_MHPMEVENT31   = 0x33F

# User Read-Only Counters / Timers
CSR_CYCLE         = 0xC00
CSR_TIME          = 0xC01
CSR_INSTRET       = 0xC02

# Batten / ECE 4750 Custom M-Mode Test & Stats CSRs
# (0x7C0..0x7FF = M-mode custom R/W; 0xFC0..0xFFF = M-mode custom R/O)
CSR_PROC2MNGR     = 0x7C0
CSR_STATS_EN      = 0x7C1
CSR_MNGR2PROC     = 0xFC0
CSR_NUMCORES      = 0xFC1

# ------------------------------------------------------------------------
# MISA Value: RV64IMAFDCSU (MXL=2 + A, C, D, F, I, M, S, U)
# ------------------------------------------------------------------------
MISA_RV64GC_SU = (
    (2 << 62)
    | (1 << 0)   # A - Atomic
    | (1 << 2)   # C - Compressed
    | (1 << 3)   # D - Double-precision FP
    | (1 << 5)   # F - Single-precision FP
    | (1 << 8)   # I - Base Integer
    | (1 << 12)  # M - Integer Multiply/Divide
    | (1 << 18)  # S - Supervisor mode
    | (1 << 20)  # U - User mode
)
MISA_RV64GCV_SU = MISA_RV64GC_SU | (1 << 21)  # V - Vector Extension (RVV 1.0)

# ------------------------------------------------------------------------
# mstatus / sstatus Bit Positions and Masks (RV64)
# ------------------------------------------------------------------------
MSTATUS_SIE_BIT   = 1
MSTATUS_MIE_BIT   = 3
MSTATUS_SPIE_BIT  = 5
MSTATUS_MPIE_BIT  = 7
MSTATUS_SPP_BIT   = 8
MSTATUS_VS_LO     = 9
MSTATUS_MPP_LO    = 11
MSTATUS_FS_LO     = 13
MSTATUS_MPRV_BIT  = 17
MSTATUS_SUM_BIT   = 18
MSTATUS_MXR_BIT   = 19
MSTATUS_TVM_BIT   = 20
MSTATUS_TW_BIT    = 21
MSTATUS_TSR_BIT   = 22
MSTATUS_UXL_LO    = 32
MSTATUS_SXL_LO    = 34
MSTATUS_SD_BIT    = 63

# Writable bits in mstatus: SIE(1), MIE(3), SPIE(5), MPIE(7), SPP(8),
# MPP(12:11), FS(14:13), MPRV(17), SUM(18), MXR(19), TVM(20), TW(21), TSR(22)
MSTATUS_WR_MASK   = 0x00000000007E79AA
# Vector-enabled mstatus/sstatus masks include VS(10:9) = 0x600
MSTATUS_V_WR_MASK = MSTATUS_WR_MASK | 0x0000000000000600
# Fixed read-only RV64 bits: UXL=2 (bits 33:32), SXL=2 (bits 35:34)
MSTATUS_FIXED_HI  = 0x0000000A00000000
# Visible bits in sstatus: SIE(1), SPIE(5), SPP(8), FS(14:13), XS(16:15, RO 0), SUM(18), MXR(19), UXL(33:32), SD(63)
SSTATUS_RD_MASK   = 0x80000003000DE122
SSTATUS_WR_MASK   = 0x00000000000C6122
SSTATUS_V_RD_MASK = SSTATUS_RD_MASK | 0x0000000000000600
SSTATUS_V_WR_MASK = SSTATUS_WR_MASK | 0x0000000000000600

# Interrupt bit masks in mip / mie / mideleg
IRQ_SSIP_BIT = 1
IRQ_MSIP_BIT = 3
IRQ_STIP_BIT = 5
IRQ_MTIP_BIT = 7
IRQ_SEIP_BIT = 9
IRQ_MEIP_BIT = 11

MIE_WR_MASK     = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11)
MIDELEG_WR_MASK = (1 << 1) | (1 << 5) | (1 << 9)
MIP_SW_WR_MASK  = (1 << 1) | (1 << 5) | (1 << 9)
# medeleg: bits 0..15 excluding bit 11 (M-mode ECALL cannot be delegated)
MEDELEG_WR_MASK = 0x000000000000F7FF

# ------------------------------------------------------------------------
# Trap Cause Codes (RISC-V Privileged Spec Table 3.6)
# ------------------------------------------------------------------------
CAUSE_INST_MISALIGNED   = 0
CAUSE_INST_ACCESS_FAULT = 1
CAUSE_ILLEGAL_INST      = 2
CAUSE_BREAKPOINT        = 3
CAUSE_LOAD_MISALIGNED   = 4
CAUSE_LOAD_ACCESS_FAULT = 5
CAUSE_STORE_MISALIGNED  = 6
CAUSE_STORE_ACCESS_FAULT = 7
CAUSE_ECALL_U           = 8
CAUSE_ECALL_S           = 9
CAUSE_ECALL_M           = 11
CAUSE_INST_PAGE_FAULT   = 12
CAUSE_LOAD_PAGE_FAULT   = 13
CAUSE_STORE_PAGE_FAULT  = 15

# Interrupt cause codes (with bit 63 set in mcause/scause)
CAUSE_IRQ_SSI = 1
CAUSE_IRQ_MSI = 3
CAUSE_IRQ_STI = 5
CAUSE_IRQ_MTI = 7
CAUSE_IRQ_SEI = 9
CAUSE_IRQ_MEI = 11

# ------------------------------------------------------------------------
# Sv39 MMU Constants
# ------------------------------------------------------------------------
SATP_MODE_BARE = 0
SATP_MODE_SV39 = 8

PTE_V = 0x01
PTE_R = 0x02
PTE_W = 0x04
PTE_X = 0x08
PTE_U = 0x10
PTE_G = 0x20
PTE_A = 0x40
PTE_D = 0x80

# Memory access kinds for MMU / PTW
MMU_ACCESS_FETCH = 0
MMU_ACCESS_LOAD  = 1
MMU_ACCESS_STORE = 2

# ------------------------------------------------------------------------
# Canonical quiet NaNs, NaN-boxing, and IEEE-754 fflags (RISC-V F/D)
# ------------------------------------------------------------------------
CANONICAL_QNAN_F32 = 0xFFFFFFFF7FC00000
CANONICAL_QNAN_F64 = 0x7FF8000000000000
NAN_BOX_PREFIX     = 0xFFFFFFFF00000000

FFLAG_NX = 0x01  # Inexact
FFLAG_UF = 0x02  # Underflow
FFLAG_OF = 0x04  # Overflow
FFLAG_DZ = 0x08  # Divide by Zero
FFLAG_NV = 0x10  # Invalid Operation

# ------------------------------------------------------------------------
# Branch Predictor Entry Types (BTB / RAS)
# ------------------------------------------------------------------------
BTB_COND = 0
BTB_JMP  = 1
BTB_CALL = 2
BTB_RET  = 3
