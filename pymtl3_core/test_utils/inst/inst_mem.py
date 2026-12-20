"""
==========================================================================
inst_mem.py
==========================================================================
Batten-style RV64I load/store tests: `ld`/`lw`/`lwu`/`lh`/`lhu`/`lb`/
`lbu`, `sd`/`sw`/`sh`/`sb`, load-use hazards, store-addr/store-data
bypasses, negative offsets, store-to-load forwarding (same-width &
partial-overlap), and hardware misaligned accesses across all widths.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

import random

from ..inst_utils import gen_mngr_in, gen_mngr_out, gen_nops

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

#-------------------------------------------------------------------------
# gen_mem_deps_and_offsets_test
#-------------------------------------------------------------------------
# Tests load-use hazards at 0..2 NOPs feeding rs1/rs2/store-data/branch,
# pointer-chasing loads (ld -> ld), store-addr & store-data forwarding,
# negative signed offsets, and `ld x0` discard semantics.

def gen_mem_deps_and_offsets_test():
  return f"""
    la   x1, base_buf

    # Store-data bypass at 0, 1, 2 NOPs from mngr2proc
    csrr x2, mngr2proc < 0x1111222233334444
    sd   x2, 0(x1)
    csrr x3, mngr2proc < 0x5555666677778888
    {gen_nops( 1 )}
    sd   x3, 8(x1)
    csrr x4, mngr2proc < 0x9999aaaabbbbcccc
    {gen_nops( 2 )}
    sd   x4, 16(x1)

    # Load-use hazard into ALU rs1 & rs2 (0 NOPs)
    ld   x5, 0(x1)
    add  x6, x5, x5
    csrw proc2mngr, x6 > 0x2222444466668888

    ld   x7, 8(x1)
    sub  x8, x7, x5
    csrw proc2mngr, x8 > 0x4444444444444444

    # Load-use hazard directly into store data (0 NOPs)
    ld   x9, 16(x1)
    sd   x9, 24(x1)
    ld   x10, 24(x1)
    csrw proc2mngr, x10 > 0x9999aaaabbbbcccc

    # Load-use hazard directly into base address (pointer chasing)
    addi x11, x1, 16
    sd   x11, 32(x1)
    ld   x12, 32(x1)
    ld   x13, 0(x12)
    csrw proc2mngr, x13 > 0x9999aaaabbbbcccc

    # Negative signed byte offsets from mid-buffer pointer
    addi x14, x1, 16
    ld   x15, -16(x14)
    csrw proc2mngr, x15 > 0x1111222233334444
    lwu  x16, -4(x14)
    csrw proc2mngr, x16 > 0x0000000055556666
    lhu  x17, -2(x14)
    csrw proc2mngr, x17 > 0x0000000000005555
    lb   x18, -1(x14)
    csrw proc2mngr, x18 > 0x0000000000000055

    # Store with negative offset and verify via positive offset
    csrr x19, mngr2proc < 0xdead
    sh   x19, -2(x14)
    lh   x20, 14(x1)
    csrw proc2mngr, x20 > 0xffffffffffffdead

    # Load into x0 must discard without corrupting x0 bypass
    ld   x0, 0(x1)
    addi x21, x0, 42
    csrw proc2mngr, x0  > 0
    csrw proc2mngr, x21 > 42

    .data
    .align 3
  base_buf:
    .dword 0, 0, 0, 0, 0
  """

#-------------------------------------------------------------------------
# gen_misaligned_all_widths_test
#-------------------------------------------------------------------------
# Sweeps misaligned `sh`/`lh`/`lhu`, `sw`/`lw`/`lwu`, and `sd`/`ld`
# across odd and 8-byte-boundary-straddling offsets (+1..+7) using
# streamed 64-bit random values via `mngr2proc`/`proc2mngr`.

def gen_misaligned_all_widths_test():
  rng  = random.Random( 0x99aa1122 )
  m64  = 0xFFFFFFFFFFFFFFFF
  body = [ "    la x1, mis_buf" ]

  # Misaligned halfwords (offsets 1, 3, 5, 7 — +7 straddles 8-byte line!)
  for off in ( 1, 3, 5, 7 ):
    v   = rng.getrandbits( 16 ) | 0x8000
    s16 = ( v | 0xFFFFFFFFFFFF0000 ) & m64
    body.append( f"""
      csrr x2, mngr2proc < {v:#x}
      sh   x2, {off}(x1)
      lhu  x3, {off}(x1)
      lh   x4, {off}(x1)
      csrw proc2mngr, x3 > {v:#x}
      csrw proc2mngr, x4 > {s16:#x}
    """ )

  # Misaligned words (offsets 1..3, 5..7; +5..+7 straddle 8-byte lines)
  for off in ( 1, 2, 3, 5, 6, 7 ):
    v   = rng.getrandbits( 32 ) | 0x80000000
    s32 = ( v | 0xFFFFFFFF00000000 ) & m64
    body.append( f"""
      csrr x2, mngr2proc < {v:#x}
      sw   x2, {off}(x1)
      lwu  x3, {off}(x1)
      lw   x4, {off}(x1)
      csrw proc2mngr, x3 > {v:#x}
      csrw proc2mngr, x4 > {s32:#x}
    """ )

  # Misaligned doublewords (all 7 unaligned byte offsets +1..+7)
  for off in range( 1, 8 ):
    v = rng.getrandbits( 64 )
    body.append( f"""
      csrr x2, mngr2proc < {v:#x}
      sd   x2, {off}(x1)
      ld   x3, {off}(x1)
      csrw proc2mngr, x3 > {v:#x}
    """ )

  # Streamed array roundtrip in memory using a loop
  arr_n  = 8
  arr_in = [ rng.getrandbits( 64 ) for _ in range( arr_n ) ]
  arr_ex = [ ( x ^ 0x55aa55aa55aa55aa ) & m64 for x in arr_in ]
  body.append( f"""
    la   x10, arr_buf
    addi x11, x0, {arr_n}
    mv   x12, x10
  fill_loop:
    csrr x13, mngr2proc
    sd   x13, 0(x12)
    addi x12, x12, 8
    addi x11, x11, -1
    bnez x11, fill_loop
{gen_mngr_in( arr_in )}

    csrr x14, mngr2proc < 0x55aa55aa55aa55aa
    addi x11, x0, {arr_n}
    mv   x12, x10
  xor_loop:
    ld   x15, 0(x12)
    xor  x15, x15, x14
    sd   x15, 0(x12)
    ld   x16, 0(x12)
    csrw proc2mngr, x16
    addi x12, x12, 8
    addi x11, x11, -1
    bnez x11, xor_loop
{gen_mngr_out( arr_ex )}

    .data
    .align 3
  mis_buf:
    .dword 0, 0, 0
  arr_buf:
    .dword 0, 0, 0, 0, 0, 0, 0, 0
  """ )
  return body
