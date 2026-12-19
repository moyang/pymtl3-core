"""
========================================================================
plic.py
========================================================================
SiFive-compatible Platform-Level Interrupt Controller (PLIC) model.

Supports 31 external interrupt sources (IDs 1..31) and 2 contexts:
  - Context 0: Hart 0 M-mode (drives `meip`)
  - Context 1: Hart 0 S-mode (drives `seip`)

Register Map (offset from PLIC_BASE = 0x0C00_0000):
  - 0x000000 + 4*id  : Priority[id] (bits [2:0])
  - 0x001000         : Pending bitmask [31:0] (read-only)
  - 0x002000         : Enable bitmask for Context 0 (M-mode)
  - 0x002080         : Enable bitmask for Context 1 (S-mode)
  - 0x200000         : Priority threshold for Context 0 (M-mode)
  - 0x200004         : Claim / Complete for Context 0 (M-mode)
  - 0x201000         : Priority threshold for Context 1 (S-mode)
  - 0x201004         : Claim / Complete for Context 1 (S-mode)

Author : Moyang Wang (moyangwang@gmail.com)
"""


class Plic:
  """SiFive PLIC supporting 31 IRQ sources and M/S contexts."""

  NUM_SOURCES = 32  # ID 0 is reserved (never triggers); valid IDs 1..31

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self.priority = [0] * self.NUM_SOURCES
    self.enable = [0, 0]       # [ctx0_M, ctx1_S] 32-bit masks
    self.threshold = [0, 0]    # [ctx0_M, ctx1_S]
    self.claimed = 0           # 32-bit mask of currently claimed IRQs
    self.irq_lines = 0         # live level-triggered IRQ input lines

  def set_irq_level(self, irq_id: int, level: bool) -> None:
    if 1 <= irq_id < self.NUM_SOURCES:
      bit = 1 << irq_id
      if level:
        self.irq_lines |= bit
      else:
        self.irq_lines &= ~bit

  @property
  def pending(self) -> int:
    return (self.irq_lines & ~self.claimed) & 0xFFFFFFFE

  def _best_irq(self, ctx: int) -> int:
    active = self.pending & self.enable[ctx]
    if not active:
      return 0
    best_id = 0
    best_prio = self.threshold[ctx]
    for irq_id in range(1, self.NUM_SOURCES):
      if active & (1 << irq_id):
        prio = self.priority[irq_id]
        if prio > best_prio:
          best_prio = prio
          best_id = irq_id
    return best_id

  @property
  def meip(self) -> int:
    return 1 if self._best_irq(0) != 0 else 0

  @property
  def seip(self) -> int:
    return 1 if self._best_irq(1) != 0 else 0

  def read(self, offset: int, size: int) -> int:
    val = 0
    if 0x000004 <= offset < 0x000080:
      irq_id = offset >> 2
      if irq_id < self.NUM_SOURCES:
        val = self.priority[irq_id]
    elif offset == 0x001000:
      val = self.pending
    elif offset == 0x002000:
      val = self.enable[0]
    elif offset == 0x002080:
      val = self.enable[1]
    elif offset == 0x200000:
      val = self.threshold[0]
    elif offset == 0x200004:
      irq_id = self._best_irq(0)
      if irq_id != 0:
        self.claimed |= 1 << irq_id
      val = irq_id
    elif offset == 0x201000:
      val = self.threshold[1]
    elif offset == 0x201004:
      irq_id = self._best_irq(1)
      if irq_id != 0:
        self.claimed |= 1 << irq_id
      val = irq_id
    mask = (1 << (size * 8)) - 1
    return val & mask

  def write(self, offset: int, size: int, data: int) -> None:
    mask = (1 << (size * 8)) - 1
    data &= mask
    if 0x000004 <= offset < 0x000080:
      irq_id = offset >> 2
      if irq_id < self.NUM_SOURCES:
        self.priority[irq_id] = data & 0x7
    elif offset == 0x002000:
      self.enable[0] = data & 0xFFFFFFFE
    elif offset == 0x002080:
      self.enable[1] = data & 0xFFFFFFFE
    elif offset == 0x200000:
      self.threshold[0] = data & 0x7
    elif offset == 0x200004:
      if 1 <= data < self.NUM_SOURCES and (self.enable[0] & (1 << data)):
        self.claimed &= ~(1 << data)
    elif offset == 0x201000:
      self.threshold[1] = data & 0x7
    elif offset == 0x201004:
      if 1 <= data < self.NUM_SOURCES and (self.enable[1] & (1 << data)):
        self.claimed &= ~(1 << data)
