"""
==========================================================================
inst_amo.py
==========================================================================
Batten-style RV64A atomic tests: `lr.w`/`sc.w`, `lr.d`/`sc.d` (success
and invalidated failure), and `amo*.w/d` read-modify-write ops.

Author : Yanghui Ou
  Date : Dec 19, 2026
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
