"""
==========================================================================
inst_priv.py
==========================================================================
Batten-style RISC-V Privileged v1.12 & Sv39 MMU integration tests:
  - `gen_trap_delegation_test`: M/S/U privilege transitions, `FS=0` lazy
    FP illegal-instruction trap, `medeleg` delegation of U-mode `ecall`
    to S-mode, `sret`, and non-delegated S-mode `ecall` back to M-mode.
  - `gen_sv39_mmu_test`: live 3-level Sv39 page table walk (1 GiB
    identity gigapage + 4 KiB 3-level data mapping), `satp` activation,
    `sfence.vma`, translated load/store, unmapped load page fault
    (`mcause = 13`), and unmapped instruction page fault (`mcause = 12`).
  - `gen_priv_exceptions_and_fencei_test`: `ebreak`, read-only CSR write
    trap, `mstatus.TVM`/`TSR` S-mode traps, U-mode privileged traps, and
    self-modifying code synchronized by `fence.i` via `mngr2proc`.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

#-------------------------------------------------------------------------
# gen_trap_delegation_test
#-------------------------------------------------------------------------

def gen_trap_delegation_test():
  return """
    # Configure M-mode and S-mode trap vectors
    la   x1, m_trap
    csrw mtvec, x1
    la   x2, s_trap
    csrw stvec, x2

    # Delegate U-mode ECALL (cause 8) to S-mode; keep S-mode ECALL (9) in M
    li   x3, 0x100
    csrw medeleg, x3

    # Marker accumulator in x20
    li   x20, 0

    # 1. With mstatus.FS = 0, executing fadd.d must raise illegal inst (2)
    fadd.d f1, f2, f3
    csrw proc2mngr, x20 > 2

    # 2. Drop M -> U via MRET (MPP = 00)
    li   x4, 0x1800
    csrc mstatus, x4
    la   x5, u_entry
    csrw mepc, x5
    mret

  u_entry:
    # 3. U-mode ECALL -> delegated to S-mode (scause = 8)
    ecall
    # Returned from S-mode via SRET; trigger second ECALL to enter S-mode
    # and have S-mode escalate to M-mode via non-delegated S-ECALL.
    ecall
    j    u_entry

  s_trap:
    csrr x6, scause
    add  x20, x20, x6
    csrr x7, sepc
    addi x7, x7, 4
    csrw sepc, x7
    # First U-ECALL: x20 == 2 + 8 == 10 -> SRET back to U-mode
    li   x8, 10
    beq  x20, x8, s_do_sret
    # Second U-ECALL: x20 == 18 -> S-mode ECALL traps to M-mode (cause 9)
    ecall
  s_do_sret:
    sret

  m_trap:
    csrr x10, mcause
    add  x20, x20, x10
    li   x11, 2
    beq  x10, x11, m_resume
    # Non-delegated S-ECALL arrived (x20 == 18 + 9 == 27)
    csrw proc2mngr, x10 > 9
    csrw proc2mngr, x20 > 27
    j    done
  m_resume:
    csrr x12, mepc
    addi x12, x12, 4
    csrw mepc, x12
    mret

  done:
    nop
  """

#-------------------------------------------------------------------------
# gen_sv39_mmu_test
#-------------------------------------------------------------------------

def gen_sv39_mmu_test():
  return """
    # Set M-mode trap handler (medeleg = 0 -> page faults trap to M-mode)
    la   x1, m_trap
    csrw mtvec, x1
    csrw medeleg, x0

    # Load 4 KiB-aligned page table bases
    la   x10, pt_l2
    la   x11, pt_l1
    la   x12, pt_l0
    la   x13, phys_page

    # pt_l2[0]: 1 GiB identity gigapage (PPN=0, V|R|W|X|A|D = 0xCF)
    li   x2, 0xCF
    sd   x2, 0(x10)

    # pt_l2[1]: non-leaf pointer -> pt_l1 (V = 0x01)
    srli x3, x11, 12
    slli x3, x3, 10
    ori  x3, x3, 0x01
    sd   x3, 8(x10)

    # pt_l1[0]: non-leaf pointer -> pt_l0 (V = 0x01)
    srli x4, x12, 12
    slli x4, x4, 10
    ori  x4, x4, 0x01
    sd   x4, 0(x11)

    # pt_l0[1]: 4 KiB leaf -> phys_page (V|R|W|A|D = 0xC7)
    # Maps VA 0x0000_0000_4000_1000 (VPN2=1, VPN1=0, VPN0=1) -> phys_page
    srli x5, x13, 12
    slli x5, x5, 10
    ori  x5, x5, 0xC7
    sd   x5, 8(x12)

    # Enable Sv39: satp = (8 << 60) | (pt_l2 >> 12)
    srli x6, x10, 12
    li   x7, 8
    slli x7, x7, 60
    or   x6, x6, x7
    csrw satp, x6
    sfence.vma

    # Drop M -> S via MRET (MPP = 01 -> bit 11 set, bit 12 clear)
    li   x8, 0x1800
    csrc mstatus, x8
    li   x8, 0x0800
    csrs mstatus, x8
    la   x9, s_entry
    csrw mepc, x9
    mret

  s_entry:
    # 1. Translated 3-level Sv39 load from VA 0x40001000 -> phys_page[0]
    li   x14, 0x40001000
    ld   x15, 0(x14)

    # 2. Translated store to VA 0x40001008, then verify via identity PA
    ld   x16, 16(x13)
    sd   x16, 8(x14)
    ld   x17, 8(x13)

    # 3. Unmapped VA 0x40002000 (pt_l0[2] == 0) -> Load Page Fault (13)
    li   x18, 0x40002000
    ld   x19, 0(x18)
    j    s_entry

  m_trap:
    # Back in M-mode: capture load-fault mcause & mtval
    csrr x21, mcause
    csrr x22, mtval

    # 4. Drop back to S-mode at unmapped VA 0x40003000 -> Inst Page Fault (12)
    la   x23, m_trap_ifetch
    csrw mtvec, x23
    li   x8, 0x1800
    csrc mstatus, x8
    li   x8, 0x0800
    csrs mstatus, x8
    li   x24, 0x40003000
    csrw mepc, x24
    mret

  m_trap_ifetch:
    csrr x25, mcause
    csrr x26, mtval
    csrr x27, mepc
    csrw satp, x0
    sfence.vma
    csrw proc2mngr, x15 > 0x1122334455667788
    csrw proc2mngr, x17 > 0xcafebabe12345678
    csrw proc2mngr, x21 > 13
    csrw proc2mngr, x22 > 0x40002000
    csrw proc2mngr, x25 > 12
    csrw proc2mngr, x26 > 0x40003000
    csrw proc2mngr, x27 > 0x40003000

    .data
    .align 12
  pt_l2:
    .dword 0
    .align 12
  pt_l1:
    .dword 0
    .align 12
  pt_l0:
    .dword 0
    .align 12
  phys_page:
    .dword 0x1122334455667788
    .dword 0
    .dword 0xcafebabe12345678
  """

#-------------------------------------------------------------------------
# gen_priv_exceptions_and_fencei_test
#-------------------------------------------------------------------------
# Tests `ebreak` (cause 3 + exact `mepc`/`mtval`), read-only CSR write
# trap (cause 2), `mstatus.TVM`/`TSR` S-mode illegal-instruction traps,
# and self-modifying code synchronized via `fence.i` using an instruction
# word streamed from `mngr2proc`.

def gen_priv_exceptions_and_fencei_test():
  # Replacement instruction: `addi x10, x0, 99` = (99 << 20) | (10 << 7) | 0x13
  patched_inst = ( 99 << 20 ) | ( 10 << 7 ) | 0x13

  return f"""
    la   x1, m_trap_rec
    csrw mtvec, x1
    csrw medeleg, x0

    # 1. EBREAK -> mcause == 3, mepc == ebreak_pc, mtval == ebreak_pc
    la   x28, ebreak_resume
  ebreak_site:
    ebreak
  ebreak_resume:
    la   x2, ebreak_site
    sub  x3, x25, x2
    sub  x4, x26, x2
    csrw proc2mngr, x24 > 3
    csrw proc2mngr, x3  > 0
    csrw proc2mngr, x4  > 0

    # 2. Write to read-only CSR (mhartid = 0xF14) -> Illegal Inst (2)
    la   x28, ro_resume
    addi x5, x0, 1
    csrw mhartid, x5
  ro_resume:
    csrw proc2mngr, x24 > 2

    # 3. mstatus.TVM (bit 20) & TSR (bit 22) trap S-mode satp / sret
    li   x6, 0x500000
    csrs mstatus, x6
    # Drop M -> S (MPP = 01)
    li   x7, 0x1800
    csrc mstatus, x7
    li   x7, 0x0800
    csrs mstatus, x7
    la   x8, s_tvm_entry
    csrw mepc, x8
    la   x28, m_after_tvm
    mret

  s_tvm_entry:
    csrr x9, satp
    j    s_tvm_entry

  m_after_tvm:
    csrw proc2mngr, x24 > 2

    # Now enter S-mode to execute `sret` with TSR=1 -> Illegal Inst (2)
    li   x7, 0x1800
    csrc mstatus, x7
    li   x7, 0x0800
    csrs mstatus, x7
    la   x8, s_tsr_entry
    csrw mepc, x8
    la   x28, m_after_tsr
    mret

  s_tsr_entry:
    sret
    j    s_tsr_entry

  m_after_tsr:
    csrw proc2mngr, x24 > 2
    li   x6, 0x500000
    csrc mstatus, x6

    # 4. Self-modifying code + fence.i: call stub once (-> 11), patch
    #    instruction word streamed via mngr2proc, execute fence.i, call
    #    stub again (-> 99) to verify I-cache coherency.
    jal  ra, smc_stub
    csrw proc2mngr, x10 > 11

    csrr x11, mngr2proc < {patched_inst:#x}
    la   x12, smc_stub
    sw   x11, 0(x12)
    fence.i
    jal  ra, smc_stub
    csrw proc2mngr, x10 > 99
    j    priv_done

  smc_stub:
    addi x10, x0, 11
    ret

  m_trap_rec:
    csrr x24, mcause
    csrr x25, mepc
    csrr x26, mtval
    csrw mepc, x28
    # Return to M-mode (MPP = 11 -> bits 12:11)
    li   x27, 0x1800
    csrs mstatus, x27
    mret

  priv_done:
    nop
  """
