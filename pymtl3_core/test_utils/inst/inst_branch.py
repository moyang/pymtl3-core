"""
==========================================================================
inst_branch.py
==========================================================================
Batten-style RV64I control-flow tests: `beq`/`bne`/`blt`/`bge`/`bltu`/
`bgeu` (both taken and not-taken across signed/unsigned boundaries),
branch bypass dependencies, wrong-path squash verification, tight loops,
and deep `jal`/`jalr` recursion exercising BTB, GShare BHT, and RAS.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

from ..inst_utils import gen_br2_value_test, gen_mngr_in, gen_mngr_out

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
# gen_branch_edge_and_deps_test
#-------------------------------------------------------------------------
# Tests both taken and not-taken directions of all 6 branch instructions
# across signed/unsigned extremes, bypass NOP spacings, load-to-branch
# hazards, and speculative wrong-path register/store squashing.

def gen_branch_edge_and_deps_test():
  m64  = 0xFFFFFFFFFFFFFFFF
  smin = 0x8000000000000000
  smax = 0x7FFFFFFFFFFFFFFF
  cases = [
    # (inst, src0, src1, taken, n0, n1)
    ( "beq",  42,   42,   True,  0, 0 ),
    ( "beq",  42,   43,   False, 0, 0 ),
    ( "beq",  smin, smin, True,  1, 0 ),
    ( "bne",  42,   43,   True,  0, 0 ),
    ( "bne",  42,   42,   False, 0, 1 ),
    ( "blt",  m64,  0,    True,  0, 0 ),
    ( "blt",  0,    m64,  False, 0, 0 ),
    ( "blt",  smin, smax, True,  0, 0 ),
    ( "blt",  smin, smin, False, 0, 0 ),
    ( "bge",  0,    m64,  True,  0, 0 ),
    ( "bge",  smin, smin, True,  0, 0 ),
    ( "bge",  m64,  0,    False, 0, 0 ),
    ( "bltu", 0,    m64,  True,  0, 0 ),
    ( "bltu", smax, smin, True,  0, 0 ),
    ( "bltu", smin, smax, False, 0, 0 ),
    ( "bltu", m64,  m64,  False, 0, 0 ),
    ( "bgeu", m64,  0,    True,  0, 0 ),
    ( "bgeu", m64,  m64,  True,  0, 0 ),
    ( "bgeu", smax, smin, False, 0, 0 ),
  ]
  asm = [
    gen_br2_value_test( idx, *c ) for idx, c in enumerate( cases )
  ]

  # Load-to-branch hazard + speculative wrong-path store/reg squash check
  asm.append( """
    la   x10, br_guard
    csrr x11, mngr2proc < 0x123456789abcdef0
    sd   x11, 0(x10)

    # Load-use directly feeding a taken branch; wrong-path store & ALU
    # instructions must be completely squashed on pipelined & OOO cores.
    ld   x12, 0(x10)
    addi x13, x0, 77
    beq  x12, x11, L_squash_ok
    addi x13, x13, 999
    sd   x13, 0(x10)
    addi x13, x0, -1
  L_squash_ok:
    ld   x14, 0(x10)
    csrw proc2mngr, x13 > 77
    csrw proc2mngr, x14 > 0x123456789abcdef0

    .data
    .align 3
  br_guard:
    .dword 0
  """ )
  return asm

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

#-------------------------------------------------------------------------
# gen_jal_jalr_ras_test
#-------------------------------------------------------------------------
# Streams inputs `n` from `mngr2proc`, evaluates recursive `fib(n)` using
# a real call stack (exercising RAS push/pop beyond depth 8), and also
# verifies non-`ra` `jal`/`jalr` link registers, odd-address LSB clearing
# in `jalr`, and `jalr rd == rs1` aliasing.

def gen_jal_jalr_ras_test():
  ns   = [ 0, 1, 2, 5, 7, 9 ]
  fibs = [ 0, 1, 1, 5, 13, 34 ]

  return f"""
    la   sp, stack_top
    csrr s0, mngr2proc < {len( ns )}

  fib_driver:
    csrr a0, mngr2proc
    jal  ra, fib
    csrw proc2mngr, a0
    addi s0, s0, -1
    bnez s0, fib_driver
{gen_mngr_in( ns )}
{gen_mngr_out( fibs )}

    # Non-ra jal + jalr with odd offset (+5 -> LSB cleared to +4)
    jal  x5, L_jal_tgt
    addi x20, x0, 111
    addi x20, x0, 222
    j    L_jalr_done
  L_jal_tgt:
    # x5 holds PC of `addi x20, x0, 111`.
    # Jumping to x5 + 5 clears bit 0 -> x5 + 4 (`addi x20, x0, 222`)!
    jalr x6, x5, 5
  L_jalr_done:
    csrw proc2mngr, x20 > 222

    # jalr with rd == rs1 (must read old rs1 before writing link PC)
    la   x7, L_self_tgt
    jalr x7, x7, 0
  L_self_ret:
    j    L_all_done
  L_self_tgt:
    la   x8, L_self_ret
    sub  x9, x7, x8
    csrw proc2mngr, x9 > 0
    jalr x0, x7, 0

  fib:
    addi t0, x0, 2
    blt  a0, t0, fib_base
    addi sp, sp, -24
    sd   ra, 16(sp)
    sd   s1,  8(sp)
    sd   s2,  0(sp)
    mv   s1, a0
    addi a0, s1, -1
    jal  ra, fib
    mv   s2, a0
    addi a0, s1, -2
    jal  ra, fib
    add  a0, a0, s2
    ld   s2,  0(sp)
    ld   s1,  8(sp)
    ld   ra, 16(sp)
    addi sp, sp, 24
    ret
  fib_base:
    ret

  L_all_done:
    nop

    .data
    .align 3
  stack_bottom:
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
    .dword 0, 0, 0, 0, 0, 0, 0, 0
  stack_top:
    .dword 0
  """
