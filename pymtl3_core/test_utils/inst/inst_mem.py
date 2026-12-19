"""
==========================================================================
inst_mem.py
==========================================================================
Batten-style RV64I load/store tests: `ld`/`lw`/`lwu`/`lh`/`lhu`/`lb`/
`lbu`, `sd`/`sw`/`sh`/`sb`, load-use hazards, store-to-load forwarding
(same-width & partial-overlap), and hardware misaligned accesses.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

#-------------------------------------------------------------------------
# gen_ld_st_widths_test
#-------------------------------------------------------------------------

def gen_ld_st_widths_test():
  return """
    la   x1, data_buf

    # 64-bit load & subword signed/unsigned loads
    ld   x2, 0(x1)
    csrw proc2mngr, x2 > 0xfedcba9876543210

    lw   x2, 0(x1)
    csrw proc2mngr, x2 > 0x0000000076543210

    lw   x2, 4(x1)
    csrw proc2mngr, x2 > 0xfffffffffedcba98

    lwu  x2, 4(x1)
    csrw proc2mngr, x2 > 0x00000000fedcba98

    lh   x2, 6(x1)
    csrw proc2mngr, x2 > 0xfffffffffffffedc

    lhu  x2, 6(x1)
    csrw proc2mngr, x2 > 0x000000000000fedc

    lb   x2, 7(x1)
    csrw proc2mngr, x2 > 0xfffffffffffffffe

    lbu  x2, 7(x1)
    csrw proc2mngr, x2 > 0x00000000000000fe

    # Back-to-back load-use hazard chain
    ld   x3, 8(x1)
    addi x4, x3, 1
    csrw proc2mngr, x4 > 0x1122334455667789

    .data
    .align 3
  data_buf:
    .dword 0xfedcba9876543210
    .dword 0x1122334455667788
  """

#-------------------------------------------------------------------------
# gen_stlf_and_misaligned_test
#-------------------------------------------------------------------------

def gen_stlf_and_misaligned_test():
  return """
    la   x1, scratch_buf

    # Store-to-load forwarding (same size + partial subword overlap)
    csrr x2, mngr2proc < 0x0123456789abcdef
    sd   x2, 0(x1)
    ld   x3, 0(x1)
    csrw proc2mngr, x3 > 0x0123456789abcdef

    csrr x4, mngr2proc < 0xaa
    sb   x4, 1(x1)
    ld   x5, 0(x1)
    csrw proc2mngr, x5 > 0x0123456789abaaef

    csrr x6, mngr2proc < 0x5566
    sh   x6, 2(x1)
    lwu  x7, 0(x1)
    csrw proc2mngr, x7 > 0x000000005566aaef

    # Hardware misaligned load and store (offset +3)
    csrr x8, mngr2proc < 0xdeadbeefcafebabe
    sd   x8, 3(x1)
    ld   x9, 3(x1)
    csrw proc2mngr, x9 > 0xdeadbeefcafebabe

    .data
    .align 3
  scratch_buf:
    .dword 0x0
    .dword 0x0
  """
