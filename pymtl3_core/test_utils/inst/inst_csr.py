"""
==========================================================================
inst_csr.py
==========================================================================
Batten-style CSR tests: `mngr2proc`, `proc2mngr`, `stats_en`, `coreid`,
`numcores`, CSR RMW/immediate ops (`csrrw`/`csrrs`/`csrrc`/`csrrwi`/
`csrrsi`/`csrrci`), and backpressured streaming loops.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

import random

from ..inst_utils import gen_mngr_in, gen_mngr_out, gen_nops

#-------------------------------------------------------------------------
# gen_basic_test
#-------------------------------------------------------------------------

def gen_basic_test():
  return """
    csrr x2, mngr2proc < 1
    nop
    nop
    nop
    nop
    csrw proc2mngr, x2 > 1
  """

#-------------------------------------------------------------------------
# gen_bypass_test
#-------------------------------------------------------------------------

def gen_bypass_test():
  return f"""
    csrr x2, mngr2proc < 0xdeadbeefcafebabe
    {gen_nops( 3 )}
    csrw proc2mngr, x2 > 0xdeadbeefcafebabe

    csrr x2, mngr2proc < 0x0000000100000eef
    {gen_nops( 2 )}
    csrw proc2mngr, x2 > 0x0000000100000eef

    csrr x2, mngr2proc < 0x12345678deadbee0
    {gen_nops( 1 )}
    csrw proc2mngr, x2 > 0x12345678deadbee0

    csrr x2, mngr2proc < 0xfedcba9876543210
    csrw proc2mngr, x2 > 0xfedcba9876543210

    csrr x1, mngr2proc < 0xcafecafe11223344
    csrw proc2mngr, x1 > 0xcafecafe11223344
  """

#-------------------------------------------------------------------------
# gen_value_test
#-------------------------------------------------------------------------

def gen_value_test():
  return """
    csrw proc2mngr, x0 > 0x0000000000000000
    csrr x0, mngr2proc < 0xabcabcff12345678
    csrw proc2mngr, x0 > 0x0000000000000000
  """

#-------------------------------------------------------------------------
# gen_core_stats_test
#-------------------------------------------------------------------------

def gen_core_stats_test():
  return """
    addi x1, x0, 1
    csrw stats_en, x1

    csrr x2, stats_en
    csrw proc2mngr, x2 > 1

    csrr x2, numcores
    csrw proc2mngr, x2 > 1

    csrr x2, coreid
    csrw proc2mngr, x2 > 0

    csrw stats_en, x0
    csrr x2, stats_en
    csrw proc2mngr, x2 > 0
  """

#-------------------------------------------------------------------------
# gen_csr_rmw_and_imm_test
#-------------------------------------------------------------------------
# Verifies atomic CSR read-modify-write (`csrrw`, `csrrs`, `csrrc`) and
# immediate variants (`csrrwi`, `csrrsi`, `csrrci`) on `mscratch` and
# `sscratch`, including `rs1=x0` / `uimm=0` non-mutating reads and
# `rd=x0` discard semantics.

def gen_csr_rmw_and_imm_test():
  return """
    # Initialize mscratch via mngr2proc + csrrw
    csrr  x1, mngr2proc < 0x1122334455667788
    csrrw x0, mscratch, x1

    # csrrw swaps old value into rd while writing new value
    csrr  x2, mngr2proc < 0xaabbccdd000000f0
    csrrw x3, mscratch, x2
    csrw  proc2mngr, x3 > 0x1122334455667788

    # csrrs with rs1 != x0 sets bits and returns previous value
    csrr  x4, mngr2proc < 0x000000000000000f
    csrrs x5, mscratch, x4
    csrw  proc2mngr, x5 > 0xaabbccdd000000f0

    # csrrs with rs1 == x0 is a pure read (no mutation)
    csrrs x6, mscratch, x0
    csrw  proc2mngr, x6 > 0xaabbccdd000000ff

    # csrrc clears masked bits and returns previous value
    csrr  x7, mngr2proc < 0x00000000000000a5
    csrrc x8, mscratch, x7
    csrw  proc2mngr, x8 > 0xaabbccdd000000ff
    csrrc x9, mscratch, x0
    csrw  proc2mngr, x9 > 0xaabbccdd0000005a

    # Immediate CSR ops on sscratch: csrrwi, csrrsi, csrrci (5-bit uimm)
    csrrwi x0,  sscratch, 0x15
    csrrsi x10, sscratch, 0x0a
    csrw   proc2mngr, x10 > 0x15
    csrrci x11, sscratch, 0x11
    csrw   proc2mngr, x11 > 0x1f
    csrrsi x12, sscratch, 0
    csrw   proc2mngr, x12 > 0x0e

    # Same-register destination and source (csrrw x1, mscratch, x1)
    csrr  x13, mngr2proc < 0x0123456789abcdef
    csrrw x13, mscratch, x13
    csrw  proc2mngr, x13 > 0xaabbccdd0000005a
    csrr  x14, mscratch
    csrw  proc2mngr, x14 > 0x0123456789abcdef
  """

#-------------------------------------------------------------------------
# gen_stream_interleave_test
#-------------------------------------------------------------------------
# Exercises back-to-back `mngr2proc` and `proc2mngr` handshakes inside a
# loop interleaved with ALU ops and `stats_en` toggling, stressing stream
# backpressure under `rand_delays`.

def gen_stream_interleave_test():
  rng    = random.Random( 0x51a3e001 )
  m64    = 0xFFFFFFFFFFFFFFFF
  n      = 16
  inputs = [ rng.getrandbits( 64 ) for _ in range( n ) ]
  outs   = []
  acc    = 0x9e3779b97f4a7c15
  for x in inputs:
    acc = ( ( ( ( acc << 1 ) + acc + x ) & m64 ) ^ ( x >> 3 ) ) & m64
    outs.append( acc )

  return f"""
    csrr x1, mngr2proc < {n}
    csrr x2, mngr2proc < 0x9e3779b97f4a7c15
    addi x3, x0, 1
    csrw stats_en, x3

  stream_loop:
    csrr x4, mngr2proc
    slli x5, x2, 1
    add  x5, x5, x2
    add  x5, x5, x4
    srli x6, x4, 3
    xor  x2, x5, x6
    csrw proc2mngr, x2
    addi x1, x1, -1
    bnez x1, stream_loop

    # Queued stream inputs and expected outputs for the loop above
{gen_mngr_in( inputs )}
{gen_mngr_out( outs )}

    csrw stats_en, x0
    csrw proc2mngr, x2 > {acc:#x}
  """

#-------------------------------------------------------------------------
# gen_random_test
#-------------------------------------------------------------------------

def gen_random_test():
  rng = random.Random( 0x12345678 )
  asm = []
  for _ in range( 25 ):
    val = rng.getrandbits( 64 )
    asm.append( f"""
      csrr x1, mngr2proc < {val:#x}
      csrw proc2mngr, x1 > {val:#x}
    """ )
  return asm
