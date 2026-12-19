"""
==========================================================================
inst_csr.py
==========================================================================
Batten-style CSR tests: `mngr2proc`, `proc2mngr`, `stats_en`, `coreid`,
and `numcores`.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import random

from ..inst_utils import gen_nops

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
