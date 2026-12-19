"""
========================================================================
clint.py
========================================================================
SiFive-compatible Core-Local Interruptor (CLINT) peripheral model.

Register Map (offset from CLINT_BASE = 0x0200_0000):
  - 0x0000: msip[0]     (32-bit, bit 0 drives Machine Software Interrupt)
  - 0x4000: mtimecmp[0] (64-bit, drives Machine Timer Interrupt when
                         mtime >= mtimecmp)
  - 0xBFF8: mtime       (64-bit real-time counter incremented every
                         `mtime_div` CPU cycles)

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .memory_map import (
    CLINT_MSIP_OFFSET,
    CLINT_MTIMECMP_OFFSET,
    CLINT_MTIME_OFFSET,
)


class Clint:
  """Single-hart SiFive CLINT peripheral."""

  def __init__(self, mtime_div: int = 10):
    if mtime_div < 1:
      raise ValueError("mtime_div must be >= 1")
    self.mtime_div = mtime_div
    self.reset()

  def reset(self) -> None:
    self.msip = 0
    self.mtime = 0
    self.mtimecmp = 0xFFFFFFFFFFFFFFFF
    self._div_cnt = 0

  def tick(self) -> None:
    self._div_cnt += 1
    if self._div_cnt >= self.mtime_div:
      self._div_cnt = 0
      self.mtime = (self.mtime + 1) & 0xFFFFFFFFFFFFFFFF

  @property
  def msip_irq(self) -> int:
    return self.msip & 1

  @property
  def mtip_irq(self) -> int:
    return 1 if self.mtime >= self.mtimecmp else 0

  def read(self, offset: int, size: int) -> int:
    if offset == CLINT_MSIP_OFFSET:
      val = self.msip & 1
    elif CLINT_MTIMECMP_OFFSET <= offset < CLINT_MTIMECMP_OFFSET + 8:
      shift = (offset - CLINT_MTIMECMP_OFFSET) * 8
      val = (self.mtimecmp >> shift) & 0xFFFFFFFFFFFFFFFF
    elif CLINT_MTIME_OFFSET <= offset < CLINT_MTIME_OFFSET + 8:
      shift = (offset - CLINT_MTIME_OFFSET) * 8
      val = (self.mtime >> shift) & 0xFFFFFFFFFFFFFFFF
    else:
      val = 0
    mask = (1 << (size * 8)) - 1
    return val & mask

  def write(self, offset: int, size: int, data: int) -> None:
    mask = (1 << (size * 8)) - 1
    data &= mask
    if offset == CLINT_MSIP_OFFSET:
      self.msip = data & 1
    elif CLINT_MTIMECMP_OFFSET <= offset < CLINT_MTIMECMP_OFFSET + 8:
      shift = (offset - CLINT_MTIMECMP_OFFSET) * 8
      wmask = (mask << shift) & 0xFFFFFFFFFFFFFFFF
      self.mtimecmp = ((self.mtimecmp & ~wmask) | ((data << shift) & wmask)) & 0xFFFFFFFFFFFFFFFF
    elif CLINT_MTIME_OFFSET <= offset < CLINT_MTIME_OFFSET + 8:
      shift = (offset - CLINT_MTIME_OFFSET) * 8
      wmask = (mask << shift) & 0xFFFFFFFFFFFFFFFF
      self.mtime = ((self.mtime & ~wmask) | ((data << shift) & wmask)) & 0xFFFFFFFFFFFFFFFF
