"""
==========================================================================
inst_rvc.py
==========================================================================
Batten-style RV64C (16-bit compressed) instruction tests mixing 16-bit
and 32-bit instructions across 8-byte fetch-line boundaries, covering
compressed ALU, memory, and control-flow instructions with `mngr2proc`/
`proc2mngr`.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

#-------------------------------------------------------------------------
# gen_rvc_mixed_test
#-------------------------------------------------------------------------

def gen_rvc_mixed_test():
  return """
    # Mix 16-bit RVC and 32-bit RV64I across 2-byte aligned PCs
    c.li    x8, 5
    c.li    x9, 0
  rvc_loop:
    c.add   x9, x8
    c.addi  x8, -1
    c.bnez  x8, rvc_loop

    # 5 + 4 + 3 + 2 + 1 = 15
    csrw    proc2mngr, x9 > 15

    la      x10, rvc_buf
    c.sd    x9, 0(x10)
    c.li    x11, 7
    c.ld    x12, 0(x10)
    c.sub   x12, x11
    c.nop
    csrw    proc2mngr, x12 > 8

    .data
    .align 3
  rvc_buf:
    .dword 0
  """

#-------------------------------------------------------------------------
# gen_rvc_alu_mem_ctrl_test
#-------------------------------------------------------------------------
# Covers `c.addiw`, `c.mv`, `c.xor`, `c.or`, `c.and`, `c.lw`, `c.sw`,
# `c.beqz`, `c.j`, `c.jalr`, and `c.jr` interleaved with 32-bit
# `mngr2proc`/`proc2mngr` instructions at 2-byte aligned (straddling) PCs.

def gen_rvc_alu_mem_ctrl_test():
  return """
    # Odd number of 16-bit ops forces 32-bit csrr/csrw onto +2/+6 offsets
    c.nop
    csrr    x8, mngr2proc < 0x000000007fffffff
    c.addiw x8, 1
    csrw    proc2mngr, x8 > 0xffffffff80000000

    csrr    x9,  mngr2proc < 0x0f0f0f0f0f0f0f0f
    csrr    x10, mngr2proc < 0x3333333333333333
    c.mv    x11, x9
    c.xor   x11, x10
    csrw    proc2mngr, x11 > 0x3c3c3c3c3c3c3c3c

    c.mv    x12, x9
    c.or    x12, x10
    csrw    proc2mngr, x12 > 0x3f3f3f3f3f3f3f3f

    c.mv    x13, x9
    c.and   x13, x10
    csrw    proc2mngr, x13 > 0x0303030303030303

    # Compressed 32-bit word store/load (`c.sw` / `c.lw` sign-extends!)
    la      x14, rvc_word_buf
    csrr    x15, mngr2proc < 0x80001234
    c.sw    x15, 4(x14)
    c.lw    x8,  4(x14)
    csrw    proc2mngr, x8 > 0xffffffff80001234

    # Compressed control flow: `c.beqz`, `c.j`, `c.jalr`, `c.jr`
    c.li    x8, 0
    c.li    x9, 10
    c.beqz  x8, rvc_taken
    c.addi  x9, 15
  rvc_taken:
    c.j     rvc_after_skip
    c.addi  x9, 15
  rvc_after_skip:
    la      x10, rvc_helper
    c.jalr  x10
    csrw    proc2mngr, x9 > 27
    c.j     rvc_done

  rvc_helper:
    c.addi  x9, 17
    c.jr    ra

  rvc_done:
    c.nop

    .data
    .align 3
  rvc_word_buf:
    .word 0, 0
  """
