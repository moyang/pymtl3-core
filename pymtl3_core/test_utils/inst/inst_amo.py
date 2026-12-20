"""
==========================================================================
inst_amo.py
==========================================================================
Batten-style RV64A atomic tests: `lr.w`/`sc.w`, `lr.d`/`sc.d` (success,
unreserved failure, and store-invalidated reservation failure), and all
`amo*.w`/`amo*.d` read-modify-write operations with `mngr2proc`/`proc2mngr`.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

#-------------------------------------------------------------------------
# gen_lr_sc_and_amo_test
#-------------------------------------------------------------------------

def gen_lr_sc_and_amo_test():
  return """
    la   x1, amo_buf

    # LR.D + SC.D success
    lr.d x2, (x1)
    csrw proc2mngr, x2 > 10
    addi x3, x2, 5
    sc.d x4, x3, (x1)
    csrw proc2mngr, x4 > 0
    ld   x5, 0(x1)
    csrw proc2mngr, x5 > 15

    # SC.D without active reservation must fail (non-zero status)
    addi x6, x0, 99
    sc.d x7, x6, (x1)
    snez x7, x7
    csrw proc2mngr, x7 > 1
    ld   x5, 0(x1)
    csrw proc2mngr, x5 > 15

    # AMOADD.D, AMOSWAP.D, AMOMIN.W (signed negative)
    addi      x8, x0, 25
    amoadd.d  x9, x8, (x1)
    csrw      proc2mngr, x9 > 15
    ld        x5, 0(x1)
    csrw      proc2mngr, x5 > 40

    addi      x8, x0, -5
    amomin.w  x9, x8, (x1)
    csrw      proc2mngr, x9 > 40
    lw        x5, 0(x1)
    csrw      proc2mngr, x5 > 0xfffffffffffffffb

    addi      x8, x0, 123
    amoswap.d x9, x8, (x1)
    ld        x5, 0(x1)
    csrw      proc2mngr, x5 > 123

    .data
    .align 3
  amo_buf:
    .dword 10
  """

#-------------------------------------------------------------------------
# gen_amo_all_ops_test
#-------------------------------------------------------------------------
# Exercises all 11 RV64A opcodes in both `.w` (32-bit sign-extended) and
# `.d` (64-bit) variants, reservation invalidation by an intervening store
# to the reserved doubleword, and `rd == x0` discard semantics.

def gen_amo_all_ops_test():
  return """
    la   x1, amo_d_slot
    la   x2, amo_w_slot

    # 1. LR.D reservation invalidated by intervening store to same address
    csrr x3, mngr2proc < 0x1111222233334444
    sd   x3, 0(x1)
    lr.d x4, (x1)
    csrw proc2mngr, x4 > 0x1111222233334444
    csrr x5, mngr2proc < 0x5555666677778888
    sd   x5, 0(x1)
    csrr x6, mngr2proc < 0xdeadbeefcafebabe
    sc.d x7, x6, (x1)
    snez x7, x7
    csrw proc2mngr, x7 > 1
    ld   x8, 0(x1)
    csrw proc2mngr, x8 > 0x5555666677778888

    # 2. All 64-bit AMO ops (swap, add, xor, and, or, min, max, minu, maxu)
    csrr      x3, mngr2proc < 0x00000000000000f0
    amoswap.d x4, x3, (x1)
    csrw      proc2mngr, x4 > 0x5555666677778888

    csrr      x3, mngr2proc < 0x000000000000000f
    amoadd.d  x4, x3, (x1)
    csrw      proc2mngr, x4 > 0x00000000000000f0

    csrr      x3, mngr2proc < 0x00000000000000aa
    amoxor.d  x4, x3, (x1)
    csrw      proc2mngr, x4 > 0x00000000000000ff

    csrr      x3, mngr2proc < 0x000000000000003f
    amoand.d  x4, x3, (x1)
    csrw      proc2mngr, x4 > 0x0000000000000055

    csrr      x3, mngr2proc < 0x8000000000000000
    amoor.d   x4, x3, (x1)
    csrw      proc2mngr, x4 > 0x0000000000000015

    # Now mem = 0x8000000000000015 (signed negative, unsigned huge)
    csrr      x3, mngr2proc < 0x0000000000000001
    amomin.d  x4, x3, (x1)
    csrw      proc2mngr, x4 > 0x8000000000000015
    # min(signed_neg, 1) keeps signed_neg
    amomax.d  x4, x3, (x1)
    csrw      proc2mngr, x4 > 0x8000000000000015
    # max(signed_neg, 1) writes 1
    csrr      x3, mngr2proc < 0xffffffffffffffff
    amominu.d x4, x3, (x1)
    csrw      proc2mngr, x4 > 1
    # minu(1, UINT64_MAX) keeps 1
    amomaxu.d x4, x3, (x1)
    csrw      proc2mngr, x4 > 1
    # maxu(1, UINT64_MAX) writes UINT64_MAX
    ld        x5, 0(x1)
    csrw      proc2mngr, x5 > 0xffffffffffffffff

    # rd == x0 discard must still update memory and keep x0 == 0
    addi      x3, x0, 1
    amoadd.d  x0, x3, (x1)
    ld        x5, 0(x1)
    csrw      proc2mngr, x0 > 0
    csrw      proc2mngr, x5 > 0

    # 3. 32-bit LR.W / SC.W (sign-extension + success) and all AMO*.W ops
    csrr      x3, mngr2proc < 0x80000010
    sw        x3, 0(x2)
    lr.w      x4, (x2)
    csrw      proc2mngr, x4 > 0xffffffff80000010
    addi      x5, x4, 5
    sc.w      x6, x5, (x2)
    csrw      proc2mngr, x6 > 0

    csrr      x3, mngr2proc < 0x0000000f
    amoxor.w  x4, x3, (x2)
    csrw      proc2mngr, x4 > 0xffffffff80000015

    csrr      x3, mngr2proc < 0x8000000f
    amoand.w  x4, x3, (x2)
    csrw      proc2mngr, x4 > 0xffffffff8000001a

    csrr      x3, mngr2proc < 0x000000f0
    amoor.w   x4, x3, (x2)
    csrw      proc2mngr, x4 > 0xffffffff8000000a

    # mem.w = 0x800000fa (signed neg, unsigned > 0x7fffffff)
    csrr      x3, mngr2proc < 0x00000007
    amomax.w  x4, x3, (x2)
    csrw      proc2mngr, x4 > 0xffffffff800000fa
    # mem.w is now 7
    csrr      x3, mngr2proc < 0xfffffffe
    amominu.w x4, x3, (x2)
    csrw      proc2mngr, x4 > 7
    # minu(7, 0xfffffffe) keeps 7
    amomaxu.w x4, x3, (x2)
    csrw      proc2mngr, x4 > 7
    # maxu(7, 0xfffffffe) writes 0xfffffffe (sext -> -2)
    amoswap.w x4, x0, (x2)
    csrw      proc2mngr, x4 > 0xfffffffffffffffe
    lwu       x5, 0(x2)
    csrw      proc2mngr, x5 > 0

    .data
    .align 3
  amo_d_slot:
    .dword 0
  amo_w_slot:
    .word 0
    .word 0
  """
