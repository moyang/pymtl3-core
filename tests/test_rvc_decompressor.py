"""
========================================================================
tests/test_rvc_decompressor.py
========================================================================
Unit tests for `RvcDecompressorRTL` covering RV64C Quadrants 0, 1, 2
and reserved/illegal 16-bit encodings.

Author : Moyang Wang (moyangwang@gmail.com)
"""

from pymtl3 import DefaultPassGroup
from rv64gc_linux.rtl.rvc_decompressor import RvcDecompressorRTL


def _mk_rvc():
  dut = RvcDecompressorRTL()
  dut.elaborate()
  dut.apply(DefaultPassGroup())

  def decomp(inst):
    dut.inst_in @= inst & 0xFFFFFFFF
    dut.sim_eval_combinational()
    return int(dut.inst_out), int(dut.is_compressed), int(dut.illegal)

  return decomp


def test_rvc_passthrough_and_quadrants():
  d = _mk_rvc()

  # Uncompressed 32-bit instruction passes through untouched
  addi = 0x02A00093
  assert d(addi) == (addi, 0, 0)

  # Q0: C.ADDI4SPN x8 (rd'=0), x2, 4 -> addi x8, x2, 4
  c_addi4spn = (0b000 << 13) | (1 << 6) | (0 << 2) | 0b00
  out, is_c, ill = d(c_addi4spn)
  assert (is_c, ill) == (1, 0)
  assert out == ((4 << 20) | (2 << 15) | (0 << 12) | (8 << 7) | 0x13)

  # Q0: C.LD x9 (rd'=1), 8(x8 (rs1'=0)) -> ld x9, 8(x8)
  c_ld = (0b011 << 13) | (1 << 10) | (0 << 7) | (1 << 2) | 0b00
  out, is_c, ill = d(c_ld)
  assert (is_c, ill) == (1, 0)
  assert out == ((8 << 20) | (8 << 15) | (3 << 12) | (9 << 7) | 0x03)

  # Q1: C.LI a0 (x10), 5 -> addi x10, x0, 5
  c_li = (0b010 << 13) | (10 << 7) | (5 << 2) | 0b01
  out, is_c, ill = d(c_li)
  assert (is_c, ill) == (1, 0)
  assert out == ((5 << 20) | (0 << 15) | (0 << 12) | (10 << 7) | 0x13)

  # Q1: C.ADDIW x10, -1 -> addiw x10, x10, -1
  c_addiw = (0b001 << 13) | (1 << 12) | (10 << 7) | (0x1F << 2) | 0b01
  out, is_c, ill = d(c_addiw)
  assert (is_c, ill) == (1, 0)
  assert out == ((0xFFF << 20) | (10 << 15) | (0 << 12) | (10 << 7) | 0x1B)

  # Q2: C.RET (C.JR x1 = 0x8082) -> jalr x0, 0(x1)
  out, is_c, ill = d(0x8082)
  assert (is_c, ill) == (1, 0)
  assert out == ((1 << 15) | 0x67)

  # Q2: C.EBREAK (0x9002) -> ebreak (0x00100073)
  assert d(0x9002) == (0x00100073, 1, 0)

  # Q2: C.ADD x10, x11 -> add x10, x10, x11
  c_add = (0b100 << 13) | (1 << 12) | (10 << 7) | (11 << 2) | 0b10
  out, is_c, ill = d(c_add)
  assert (is_c, ill) == (1, 0)
  assert out == ((11 << 20) | (10 << 15) | (0 << 12) | (10 << 7) | 0x33)


def test_rvc_illegal_encodings():
  d = _mk_rvc()

  # All-zero 16-bit instruction (C.ADDI4SPN with nzuimm=0) is illegal
  assert d(0x0000)[2] == 1
  # C.ADDIW with rd=0 is reserved/illegal
  assert d((0b001 << 13) | (0 << 7) | (1 << 2) | 0b01)[2] == 1
  # C.LUI with nzimm=0 is reserved/illegal
  assert d((0b011 << 13) | (10 << 7) | 0b01)[2] == 1
  # C.LWSP with rd=0 is reserved/illegal
  assert d((0b010 << 13) | (0 << 7) | (1 << 2) | 0b10)[2] == 1
  # C.LDSP with rd=0 is reserved/illegal
  assert d((0b011 << 13) | (0 << 7) | (1 << 2) | 0b10)[2] == 1
  # C.JR with rs1=0 is reserved/illegal
  assert d((0b100 << 13) | (0 << 12) | (0 << 7) | (0 << 2) | 0b10)[2] == 1
