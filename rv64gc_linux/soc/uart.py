"""
========================================================================
uart.py
========================================================================
NS16550A-compatible UART serial console peripheral model.

Compatible with both OpenSBI's `uart8250` driver and Linux's `8250` /
`of_serial` driver (including DLAB divisor latch, FIFO control, LSR
status polling, and RX/THRE interrupt generation to the PLIC).

Author : Moyang Wang (moyangwang@gmail.com)
"""

from collections import deque
from typing import Callable, Deque, Optional


class Uart16550:
  """NS16550A UART peripheral with TX capture and RX input FIFO."""

  # Register offsets
  REG_RBR_THR_DLL = 0
  REG_IER_DLM     = 1
  REG_IIR_FCR     = 2
  REG_LCR         = 3
  REG_MCR         = 4
  REG_LSR         = 5
  REG_MSR         = 6
  REG_SCR         = 7

  # LSR bits
  LSR_DR   = 0x01  # Data Ready (RX FIFO non-empty)
  LSR_THRE = 0x20  # Transmitter Holding Register Empty
  LSR_TEMT = 0x40  # Transmitter Empty

  # IER bits
  IER_ERBFI = 0x01  # Enable Received Data Available Interrupt
  IER_ETBEI = 0x02  # Enable Transmitter Holding Register Empty Interrupt

  def __init__(self, tx_callback: Optional[Callable[[int], None]] = None):
    self.tx_callback = tx_callback
    self.tx_buffer = bytearray()
    self.rx_fifo: Deque[int] = deque()
    self.reset()

  def reset(self) -> None:
    self.ier = 0
    self.fcr = 0
    self.lcr = 0
    self.mcr = 0
    self.scr = 0
    self.dll = 0
    self.dlm = 0
    self.thre_ip = False
    self.tx_irq_delay = 0
    self.tx_buffer.clear()
    self.rx_fifo.clear()

  def tick(self) -> None:
    """Advance TX shift-register countdown to raise THRE IRQ after ISR exit."""
    if self.tx_irq_delay > 0:
      self.tx_irq_delay -= 1
      if self.tx_irq_delay == 0:
        self.thre_ip = True

  def push_rx(self, data: bytes) -> None:
    for b in data:
      self.rx_fifo.append(b & 0xFF)

  def get_tx_text(self) -> str:
    return self.tx_buffer.decode("utf-8", errors="replace")

  @property
  def irq_level(self) -> bool:
    rx_irq = bool((self.ier & self.IER_ERBFI) and len(self.rx_fifo) > 0)
    tx_irq = bool((self.ier & self.IER_ETBEI) and self.thre_ip)
    return rx_irq or tx_irq

  def read(self, offset: int, size: int = 1) -> int:
    reg = offset & 0x7
    dlab = bool(self.lcr & 0x80)
    if reg == self.REG_RBR_THR_DLL:
      if dlab:
        val = self.dll
      elif self.rx_fifo:
        val = self.rx_fifo.popleft()
      else:
        val = 0
    elif reg == self.REG_IER_DLM:
      val = self.dlm if dlab else self.ier
    elif reg == self.REG_IIR_FCR:
      fifo_bits = 0xC0 if (self.fcr & 0x01) else 0x00
      if (self.ier & self.IER_ERBFI) and len(self.rx_fifo) > 0:
        val = fifo_bits | 0x04  # Received Data Available
      elif (self.ier & self.IER_ETBEI) and self.thre_ip:
        val = fifo_bits | 0x02  # THR Empty
        self.thre_ip = False    # Reading IIR clears THRE interrupt
      else:
        val = fifo_bits | 0x01  # No interrupt pending
    elif reg == self.REG_LCR:
      val = self.lcr
    elif reg == self.REG_MCR:
      val = self.mcr
    elif reg == self.REG_LSR:
      val = self.LSR_THRE | self.LSR_TEMT | (self.LSR_DR if self.rx_fifo else 0)
    elif reg == self.REG_MSR:
      if self.mcr & 0x10:
        # NS16550A loopback: MCR[3:0] (OUT2,OUT1,RTS,DTR) -> MSR[7:4] (DCD,RI,DSR,CTS)
        val = (
            (((self.mcr >> 3) & 1) << 7)
            | (((self.mcr >> 2) & 1) << 6)
            | ((self.mcr & 1) << 5)
            | (((self.mcr >> 1) & 1) << 4)
        )
      else:
        val = 0xB0  # DCD | DSR | CTS
    elif reg == self.REG_SCR:
      val = self.scr
    else:
      val = 0
    return val & ((1 << (size * 8)) - 1)

  def write(self, offset: int, size: int, data: int) -> None:
    reg = offset & 0x7
    byte = data & 0xFF
    dlab = bool(self.lcr & 0x80)
    if reg == self.REG_RBR_THR_DLL:
      if dlab:
        self.dll = byte
      elif self.mcr & 0x10:
        # Loopback mode routes TX byte into RX FIFO
        self.rx_fifo.append(byte)
        self.thre_ip = False
        self.tx_irq_delay = 64
      else:
        self.tx_buffer.append(byte)
        if self.tx_callback is not None:
          self.tx_callback(byte)
        # Deassert THRE while burst is in flight; uart.tick() raises THRE after ISR exit
        self.thre_ip = False
        self.tx_irq_delay = 64
    elif reg == self.REG_IER_DLM:
      if dlab:
        self.dlm = byte
      else:
        self.ier = byte & 0x0F
        if (self.ier & self.IER_ETBEI) and self.tx_irq_delay == 0:
          self.thre_ip = True
    elif reg == self.REG_IIR_FCR:
      self.fcr = byte
      if byte & 0x02:
        self.rx_fifo.clear()
    elif reg == self.REG_LCR:
      self.lcr = byte
    elif reg == self.REG_MCR:
      self.mcr = byte
    elif reg == self.REG_SCR:
      self.scr = byte
