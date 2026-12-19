"""
==========================================================================
inst_utils.py
==========================================================================
Helper templates for generating Batten-style RV64GC assembly tests with
`<` (`.mngr2proc`) and `>` (`.proc2mngr`) annotations.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from typing import List

#-------------------------------------------------------------------------
# gen_nops
#-------------------------------------------------------------------------

def gen_nops( num_nops: int ) -> str:
  if num_nops > 0:
    return "nop\n" + ( "    nop\n" * ( num_nops - 1 ) )
  return ""

#-------------------------------------------------------------------------
# gen_rr_src01_template
#-------------------------------------------------------------------------

def gen_rr_src01_template(
  num_nops_src0: int, num_nops_src1: int, num_nops_dest: int,
  reg_src0: str, reg_src1: str,
  inst: str, src0: int, src1: int, result: int,
) -> str:
  nops_src0 = gen_nops( num_nops_src0 )
  nops_src1 = gen_nops( num_nops_src1 )
  nops_dest = gen_nops( num_nops_dest )
  return f"""
    csrr {reg_src0}, mngr2proc < {src0:#x}
    {nops_src0}
    csrr {reg_src1}, mngr2proc < {src1:#x}
    {nops_src1}
    {inst} x3, {reg_src0}, {reg_src1}
    {nops_dest}
    csrw proc2mngr, x3 > {result:#x}
  """

#-------------------------------------------------------------------------
# gen_rr_dest_dep_test / src0 / src1 / value
#-------------------------------------------------------------------------

def gen_rr_dest_dep_test(
  num_nops: int, inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, 0, num_nops, "x1", "x2", inst, src0, src1, result
  )

def gen_rr_src0_dep_test(
  num_nops: int, inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    num_nops, 0, 0, "x1", "x2", inst, src0, src1, result
  )

def gen_rr_src1_dep_test(
  num_nops: int, inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, num_nops, 0, "x1", "x2", inst, src0, src1, result
  )

def gen_rr_value_test(
  inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, 0, 0, "x1", "x2", inst, src0, src1, result
  )

#-------------------------------------------------------------------------
# gen_imm_value_test
#-------------------------------------------------------------------------

def gen_imm_value_test(
  inst: str, src0: int, imm: int, result: int, num_nops: int = 0
) -> str:
  nops = gen_nops( num_nops )
  return f"""
    csrr x1, mngr2proc < {src0:#x}
    {nops}
    {inst} x3, x1, {imm}
    {nops}
    csrw proc2mngr, x3 > {result:#x}
  """

#-------------------------------------------------------------------------
# gen_dword_data / gen_word_data
#-------------------------------------------------------------------------

def gen_dword_data( data_list: List[ int ] ) -> str:
  lines = [ ".data", ".align 3" ]
  for d in data_list:
    lines.append( f".dword {d:#x}" )
  return "\n".join( lines ) + "\n"

def gen_word_data( data_list: List[ int ] ) -> str:
  lines = [ ".data", ".align 2" ]
  for d in data_list:
    lines.append( f".word {d:#x}" )
  return "\n".join( lines ) + "\n"
