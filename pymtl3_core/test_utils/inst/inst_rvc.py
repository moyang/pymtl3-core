"""
==========================================================================
inst_rvc.py
==========================================================================
Batten-style RV64C (16-bit compressed) instruction tests mixing 16-bit
and 32-bit instructions across 8-byte fetch-line boundaries.

Author : Yanghui Ou
  Date : Dec 19, 2026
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
