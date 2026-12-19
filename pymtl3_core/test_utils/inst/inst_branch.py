"""
==========================================================================
inst_branch.py
==========================================================================
Batten-style RV64I control-flow tests: `beq`/`bne`/`blt`/`bge`/`bltu`/
`bgeu`, tight loops, `jal`/`jalr` nested call/return (exercising BTB,
GShare BHT, RAS, and misprediction squash).

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

#-------------------------------------------------------------------------
# gen_branches_test
#-------------------------------------------------------------------------

def gen_branches_test():
  return """
    csrr x1, mngr2proc < 5
    csrr x2, mngr2proc < 5
    csrr x3, mngr2proc < -3

    addi x10, x0, 0

    beq  x1, x2, L_beq_ok
    addi x10, x10, 100
  L_beq_ok:
    bne  x1, x3, L_bne_ok
    addi x10, x10, 100
  L_bne_ok:
    blt  x3, x1, L_blt_ok
    addi x10, x10, 100
  L_blt_ok:
    bge  x1, x3, L_bge_ok
    addi x10, x10, 100
  L_bge_ok:
    bltu x1, x3, L_bltu_ok
    addi x10, x10, 100
  L_bltu_ok:
    bgeu x3, x1, L_bgeu_ok
    addi x10, x10, 100
  L_bgeu_ok:
    addi x10, x10, 42
    csrw proc2mngr, x10 > 42
  """

#-------------------------------------------------------------------------
# gen_loop_and_call_ret_test
#-------------------------------------------------------------------------

def gen_loop_and_call_ret_test():
  return """
    # Sum 1..16 via loop, calling a helper on even iterations
    addi x10, x0, 1
    addi x11, x0, 17
    addi x12, x0, 0

  loop_top:
    andi x13, x10, 1
    bnez x13, odd_path
    jal  ra, add_double
    j    loop_next
  odd_path:
    add  x12, x12, x10
  loop_next:
    addi x10, x10, 1
    bne  x10, x11, loop_top

    # sum(odd 1..15) = 64; 2*sum(even 2..16) = 2*72 = 144; total = 208
    csrw proc2mngr, x12 > 208
    j    done_lbl

  add_double:
    add  x14, x10, x10
    add  x12, x12, x14
    ret

  done_lbl:
    nop
  """
