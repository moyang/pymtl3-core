"""
========================================================================
soc_cl.py
========================================================================
Cycle-level PyMTL3 SoC bus and top-level system (`LinuxSoCCL` and
`LinuxSoCSystem`) connecting any registered RV64GC core to DRAM, BootROM+DTB,
SiFive Test Finisher (syscon), CLINT, SiFive PLIC, and NS16550A UART.

Works seamlessly under `DefaultPassGroup`, `CppSimPassGroup`,
`CppCompiledPassGroup`, `RustSimPassGroup`, and `RustCompiledPassGroup`!

Author : Moyang Wang (moyangwang@gmail.com)
"""

import struct
from typing import Callable, Optional, Type

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MinionIfcRTL

from ..cores import DEFAULT_CORE, create_core
from .clint import Clint
from .dtb import build_virt_dtb
from .memory_map import (
    BOOTROM_BASE,
    BOOTROM_SIZE,
    CLINT_BASE,
    CLINT_SIZE,
    DEFAULT_DRAM_SIZE,
    DRAM_BASE,
    OPENSBI_LOAD_ADDR,
    PLIC_BASE,
    PLIC_SIZE,
    SYSCON_BASE,
    SYSCON_FAIL,
    SYSCON_PASS,
    SYSCON_RESET,
    SYSCON_SIZE,
    UART_BASE,
    UART_IRQ_ID,
    UART_SIZE,
    build_bootrom,
)
from .plic import Plic
from .uart import Uart16550


class LinuxBus:
  """Pure-Python physical address bus backing BootROM, DRAM, and MMIO."""

  def __init__(
      self,
      dram_size: int = DEFAULT_DRAM_SIZE,
      mtime_div: int = 10,
      tx_callback: Optional[Callable[[int], None]] = None,
  ):
    self.dram_size = dram_size
    self.dram = bytearray(dram_size)
    self.bootrom = bytearray(BOOTROM_SIZE)
    self.clint = Clint(mtime_div=mtime_div)
    self.plic = Plic()
    self.uart = Uart16550(tx_callback=tx_callback)

    self.poweroff_requested = False
    self.reboot_requested = False
    self.exit_code = 0

  def reset_devices(self) -> None:
    self.clint.reset()
    self.plic.reset()
    self.uart.reset()
    self.poweroff_requested = False
    self.reboot_requested = False
    self.exit_code = 0

  def load_bootrom(self, jump_addr: int = OPENSBI_LOAD_ADDR, dtb_bytes: bytes = b"") -> None:
    rom = build_bootrom(jump_addr=jump_addr, dtb_bytes=dtb_bytes)
    self.bootrom[:] = rom

  def load_dram(self, phys_addr: int, data: bytes) -> None:
    if phys_addr < DRAM_BASE or (phys_addr + len(data)) > (DRAM_BASE + self.dram_size):
      raise ValueError(
          f"Image [{phys_addr:#x}, {phys_addr + len(data):#x}) out of DRAM "
          f"[{DRAM_BASE:#x}, {DRAM_BASE + self.dram_size:#x})"
      )
    off = phys_addr - DRAM_BASE
    self.dram[off : off + len(data)] = data

  def tick(self) -> None:
    self.clint.tick()
    self.uart.tick()
    self.plic.set_irq_level(UART_IRQ_ID, self.uart.irq_level)

  def read(self, addr: int, size: int) -> tuple:
    """Return `(data_u64, fault_code)` where `fault_code == 0` means OK."""
    # Fast path: DRAM
    if DRAM_BASE <= addr and (addr + size) <= (DRAM_BASE + self.dram_size):
      off = addr - DRAM_BASE
      if size == 8:
        return struct.unpack_from("<Q", self.dram, off)[0], 0
      if size == 4:
        return struct.unpack_from("<I", self.dram, off)[0], 0
      if size == 2:
        return struct.unpack_from("<H", self.dram, off)[0], 0
      return self.dram[off], 0

    # BootROM
    if BOOTROM_BASE <= addr and (addr + size) <= (BOOTROM_BASE + BOOTROM_SIZE):
      off = addr - BOOTROM_BASE
      if size == 8:
        return struct.unpack_from("<Q", self.bootrom, off)[0], 0
      if size == 4:
        return struct.unpack_from("<I", self.bootrom, off)[0], 0
      if size == 2:
        return struct.unpack_from("<H", self.bootrom, off)[0], 0
      return self.bootrom[off], 0

    # UART (NS16550A)
    if UART_BASE <= addr < (UART_BASE + UART_SIZE):
      val = self.uart.read(addr - UART_BASE, size)
      self.plic.set_irq_level(UART_IRQ_ID, self.uart.irq_level)
      return val, 0

    # CLINT
    if CLINT_BASE <= addr < (CLINT_BASE + CLINT_SIZE):
      return self.clint.read(addr - CLINT_BASE, size), 0

    # PLIC
    if PLIC_BASE <= addr < (PLIC_BASE + PLIC_SIZE):
      return self.plic.read(addr - PLIC_BASE, size), 0

    # SiFive Test Finisher
    if SYSCON_BASE <= addr < (SYSCON_BASE + SYSCON_SIZE):
      return 0, 0

    # Unmapped physical address -> bus access fault
    return 0, 1

  def write(self, addr: int, size: int, data: int) -> int:
    """Return `fault_code` (`0` = OK, `1` = bus access fault)."""
    # Fast path: DRAM
    if DRAM_BASE <= addr and (addr + size) <= (DRAM_BASE + self.dram_size):
      off = addr - DRAM_BASE
      if size == 8:
        struct.pack_into("<Q", self.dram, off, data & 0xFFFFFFFFFFFFFFFF)
      elif size == 4:
        struct.pack_into("<I", self.dram, off, data & 0xFFFFFFFF)
      elif size == 2:
        struct.pack_into("<H", self.dram, off, data & 0xFFFF)
      else:
        self.dram[off] = data & 0xFF
      return 0

    # UART (NS16550A)
    if UART_BASE <= addr < (UART_BASE + UART_SIZE):
      self.uart.write(addr - UART_BASE, size, data)
      self.plic.set_irq_level(UART_IRQ_ID, self.uart.irq_level)
      return 0

    # CLINT
    if CLINT_BASE <= addr < (CLINT_BASE + CLINT_SIZE):
      self.clint.write(addr - CLINT_BASE, size, data)
      return 0

    # PLIC
    if PLIC_BASE <= addr < (PLIC_BASE + PLIC_SIZE):
      self.plic.write(addr - PLIC_BASE, size, data)
      return 0

    # SiFive Test Finisher (poweroff / reboot)
    if SYSCON_BASE <= addr < (SYSCON_BASE + SYSCON_SIZE):
      code = data & 0xFFFF
      if code == SYSCON_PASS:
        self.poweroff_requested = True
        self.exit_code = 0
      elif code == SYSCON_FAIL:
        self.poweroff_requested = True
        self.exit_code = ((data >> 16) & 0xFFFF) or 1
      elif code == SYSCON_RESET:
        self.reboot_requested = True
      return 0

    return 1


class LinuxSoCCL(Component):
  """PyMTL3 CL SoC component bridging a registered RV64GC core to `LinuxBus`."""

  def construct(s, bus: LinuxBus):
    s.bus = bus
    req_cls, resp_cls = mk_mem_msg(8, 64, 64)

    s.imem  = MinionIfcRTL(req_cls, resp_cls)
    s.dmem  = MinionIfcRTL(req_cls, resp_cls)
    s.mtime = OutPort(Bits64)
    s.meip  = OutPort(Bits1)
    s.seip  = OutPort(Bits1)
    s.mtip  = OutPort(Bits1)
    s.msip  = OutPort(Bits1)

    # Registered PyMTL3 signals ensure exact shared-memory parity across
    # DefaultPassGroup, CppCompiledPassGroup, and RustCompiledPassGroup.
    s.imem_resp_val_r = Wire(Bits1)
    s.imem_resp_msg_r = Wire(resp_cls)
    s.dmem_resp_val_r = Wire(Bits1)
    s.dmem_resp_msg_r = Wire(resp_cls)
    s.mtime_r         = Wire(Bits64)
    s.meip_r          = Wire(Bits1)
    s.seip_r          = Wire(Bits1)
    s.mtip_r          = Wire(Bits1)
    s.msip_r          = Wire(Bits1)

    s.imem.resp.val //= s.imem_resp_val_r
    s.imem.resp.msg //= s.imem_resp_msg_r
    s.dmem.resp.val //= s.dmem_resp_val_r
    s.dmem.resp.msg //= s.dmem_resp_msg_r
    s.mtime         //= s.mtime_r
    s.meip          //= s.meip_r
    s.seip          //= s.seip_r
    s.mtip          //= s.mtip_r
    s.msip          //= s.msip_r

    s._resp_cls = resp_cls

    @update
    def up_req_rdy():
      s.imem.req.rdy @= (~s.imem_resp_val_r) | s.imem.resp.rdy
      s.dmem.req.rdy @= (~s.dmem_resp_val_r) | s.dmem.resp.rdy

    @update_ff
    def up_service_bus():
      if s.reset:
        s.imem_resp_val_r <<= b1(0)
        s.dmem_resp_val_r <<= b1(0)
        s.mtime_r         <<= b64(s.bus.clint.mtime)
        s.meip_r          <<= b1(0)
        s.seip_r          <<= b1(0)
        s.mtip_r          <<= b1(0)
        s.msip_r          <<= b1(0)
        return

      s.bus.tick()

      # Instruction fetch port (always 8-byte aligned physical read)
      imem_accept = s.imem.req.val & ((~s.imem_resp_val_r) | s.imem.resp.rdy)
      if imem_accept:
        addr = int(s.imem.req.msg.addr)
        data, fault = s.bus.read(addr, 8)
        s.imem_resp_msg_r <<= s._resp_cls(
            MemMsgType.READ, int(s.imem.req.msg.opaque), fault, 0, data
        )
        s.imem_resp_val_r <<= b1(1)
      elif s.imem.resp.rdy:
        s.imem_resp_val_r <<= b1(0)

      # Data port (1/2/4/8-byte read or write)
      dmem_accept = s.dmem.req.val & ((~s.dmem_resp_val_r) | s.dmem.resp.rdy)
      if dmem_accept:
        addr = int(s.dmem.req.msg.addr)
        mlen = int(s.dmem.req.msg.len)
        size = 8 if mlen == 0 else mlen
        mtype = int(s.dmem.req.msg.type_)
        opaque = int(s.dmem.req.msg.opaque)
        if mtype == MemMsgType.WRITE:
          fault = s.bus.write(addr, size, int(s.dmem.req.msg.data))
          s.dmem_resp_msg_r <<= s._resp_cls(MemMsgType.WRITE, opaque, fault, mlen, 0)
        else:
          data, fault = s.bus.read(addr, size)
          s.dmem_resp_msg_r <<= s._resp_cls(MemMsgType.READ, opaque, fault, mlen, data)
        s.dmem_resp_val_r <<= b1(1)
      elif s.dmem.resp.rdy:
        s.dmem_resp_val_r <<= b1(0)

      s.mtime_r <<= b64(s.bus.clint.mtime)
      s.meip_r  <<= b1(s.bus.plic.meip)
      s.seip_r  <<= b1(s.bus.plic.seip)
      s.mtip_r  <<= b1(s.bus.clint.mtip_irq)
      s.msip_r  <<= b1(s.bus.clint.msip_irq)


class LinuxSoCSystem(Component):
  """Complete top-level PyMTL3 Linux-capable RV64GC System-on-Chip.

  Accepts any registered CPU core by name (`core="fsm"`, etc.) or an
  explicit PyMTL3 `Component` class via `core_cls` conforming to
  `pymtl3_core.cores.interface`.
  """

  def construct(
      s,
      dram_size: int = DEFAULT_DRAM_SIZE,
      mtime_div: int = 10,
      reset_pc: int = BOOTROM_BASE,
      tx_callback: Optional[Callable[[int], None]] = None,
      core: str = DEFAULT_CORE,
      core_cls: Optional[Type[Component]] = None,
  ):
    s.core_name = core
    s.bus = LinuxBus(dram_size=dram_size, mtime_div=mtime_div, tx_callback=tx_callback)
    if core_cls is not None:
      s.core = core_cls(default_reset_pc=reset_pc)
    else:
      s.core = create_core(core, default_reset_pc=reset_pc)
    s.soc = LinuxSoCCL(s.bus)

    s.core.imem    //= s.soc.imem
    s.core.dmem    //= s.soc.dmem
    s.core.mtime   //= s.soc.mtime
    s.core.meip    //= s.soc.meip
    s.core.seip    //= s.soc.seip
    s.core.mtip    //= s.soc.mtip
    s.core.msip    //= s.soc.msip
    s.core.core_id        //= 0
    s.core.reset_pc       //= reset_pc
    s.core.mngr2proc.val  //= 0
    s.core.mngr2proc.msg  //= 0
    s.core.proc2mngr.rdy  //= 1

  def configure_boot(
      s,
      jump_addr: int = OPENSBI_LOAD_ADDR,
      bootargs: str = "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init",
      initrd_start: Optional[int] = None,
      initrd_end: Optional[int] = None,
      dtb_isa: Optional[str] = None,
      dtb_isa_extensions: Optional[list] = None,
      advertise_rvv: bool = False,
  ) -> bytes:
    """Generate a matching DTB and install it with the reset vector in BootROM."""
    dtb = build_virt_dtb(
        ram_base=DRAM_BASE,
        ram_size=s.bus.dram_size,
        bootargs=bootargs,
        initrd_start=initrd_start,
        initrd_end=initrd_end,
        isa=dtb_isa,
        isa_extensions=dtb_isa_extensions,
        advertise_rvv=advertise_rvv,
    )
    s.bus.load_bootrom(jump_addr=jump_addr, dtb_bytes=dtb)
    return dtb

  def line_trace(s):
    return s.core.line_trace()
