"""
==========================================================================
CsrFile_test.py
==========================================================================
Co-located unit tests for `CsrFile`: WARL `mstatus`/`satp`, `mip` RMW
never latching live `seip`, M-mode IRQ priority over S-mode,
`mcounteren`/`scounteren` gating, M/S trap delegation + vectored tvec +
`mret`/`sret`, Batten CSRs, multi-retire `minstret`, and zero-fallback
compilation.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.isa import (
  CAUSE_ECALL_U,
  CAUSE_IRQ_MEI,
  CAUSE_IRQ_MTI,
  CAUSE_IRQ_SEI,
  CAUSE_IRQ_SSI,
  CSR_CYCLE,
  CSR_FCSR,
  CSR_FFLAGS,
  CSR_INSTRET,
  CSR_MCAUSE,
  CSR_MCOUNTEREN,
  CSR_MCYCLE,
  CSR_MEDELEG,
  CSR_MEPC,
  CSR_MHARTID,
  CSR_MIDELEG,
  CSR_MIE,
  CSR_MINSTRET,
  CSR_MIP,
  CSR_MNGR2PROC,
  CSR_MSTATUS,
  CSR_MTVAL,
  CSR_MTVEC,
  CSR_NUMCORES,
  CSR_PMPADDR0,
  CSR_SATP,
  CSR_SCAUSE,
  CSR_SCOUNTEREN,
  CSR_SEPC,
  CSR_STATS_EN,
  CSR_STVAL,
  CSR_STVEC,
  CSR_TIME,
  MSTATUS_FIXED_HI,
  PRIV_M,
  PRIV_S,
  PRIV_U,
  SATP_MODE_SV39,
)
from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.CsrFile import CsrFile

#-------------------------------------------------------------------------
# Helpers
#-------------------------------------------------------------------------

def _mk_csr():
  dut = CsrFile()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()
  return dut

def _read( dut, addr ):
  dut.raddr @= addr
  dut.sim_eval_combinational()
  return int( dut.rdata ), int( dut.rvalid ), int( dut.ro_csr )

def _write( dut, addr, data, wop=0, wsrc=0 ):
  dut.wen   @= 1
  dut.waddr @= addr
  dut.wop   @= wop
  dut.wsrc  @= wsrc
  dut.wdata @= data
  dut.sim_tick()
  dut.wen   @= 0

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_warl_mstatus_satp_and_batten_csrs():
  dut = _mk_csr()
  dut.core_id       @= 3
  dut.numcores      @= 4
  dut.mngr2proc_msg @= 0xDEADBEEFCAFEBABE

  # mhartid, numcores, mngr2proc
  assert _read( dut, CSR_MHARTID )   == ( 3, 1, 1 )
  assert _read( dut, CSR_NUMCORES )  == ( 4, 1, 1 )
  assert _read( dut, CSR_MNGR2PROC ) == ( 0xDEADBEEFCAFEBABE, 1, 1 )

  # stats_en write/read + output port
  _write( dut, CSR_STATS_EN, 1 )
  assert _read( dut, CSR_STATS_EN ) == ( 1, 1, 0 )
  assert int( dut.stats_en_out )    == 1

  # mstatus WARL: MPP=2 coerced to U(0), FS=3 sets live SD bit 63
  _write( dut, CSR_MSTATUS, ( 2 << 11 ) | ( 3 << 13 ) )
  ms, ok, _ = _read( dut, CSR_MSTATUS )
  assert ok == 1
  assert ( ms >> 11 ) & 0x3 == 0
  assert ( ms >> 13 ) & 0x3 == 3
  assert ( ms >> 63 ) & 0x1 == 1
  assert ( ms & MSTATUS_FIXED_HI ) == MSTATUS_FIXED_HI

  # satp WARL: Sv39 (8) accepted; Sv48 (9) ignored
  sv39_val = ( SATP_MODE_SV39 << 60 ) | ( 5 << 44 ) | 0x80000
  _write( dut, CSR_SATP, sv39_val )
  assert _read( dut, CSR_SATP )[ 0 ] == sv39_val

  _write( dut, CSR_SATP, ( 9 << 60 ) | 0x12345 )
  assert _read( dut, CSR_SATP )[ 0 ] == sv39_val

  # PMP register read/write
  _write( dut, CSR_PMPADDR0, 0x3FFFFFFF )
  assert _read( dut, CSR_PMPADDR0 ) == ( 0x3FFFFFFF, 1, 0 )

def test_mip_rmw_and_irq_priority():
  dut = _mk_csr()

  # Enable all IRQs, delegate S-mode IRQs, enable MIE + SIE
  mie_val = ( 1 << 11 ) | ( 1 << 9 ) | ( 1 << 7 ) | ( 1 << 1 )
  _write( dut, CSR_MIE,     mie_val )
  _write( dut, CSR_MIDELEG, ( 1 << 9 ) | ( 1 << 5 ) | ( 1 << 1 ) )
  _write( dut, CSR_MSTATUS, ( 1 << 3 ) | ( 1 << 1 ) )

  # Assert live external seip=1, then CSRRS mip with SSIP (bit 1):
  # must NOT latch seip (bit 9) into csr_mip_sw!
  dut.seip @= 1
  dut.sim_eval_combinational()
  assert ( _read( dut, CSR_MIP )[ 0 ] >> 9 ) & 1 == 1

  _write( dut, CSR_MIP, 0, wop=2, wsrc=( 1 << 1 ) )
  dut.seip @= 0
  dut.sim_eval_combinational()
  mip_after = _read( dut, CSR_MIP )[ 0 ]
  assert ( mip_after >> 9 ) & 1 == 0
  assert ( mip_after >> 1 ) & 1 == 1

  # M-mode takes MEI > MTI strictly over delegated SSI
  dut.meip @= 1
  dut.mtip @= 1
  dut.sim_eval_combinational()
  assert ( int( dut.irq_pending ), int( dut.irq_cause ) ) == (
    1, CAUSE_IRQ_MEI,
  )

  dut.meip @= 0
  dut.sim_eval_combinational()
  assert ( int( dut.irq_pending ), int( dut.irq_cause ) ) == (
    1, CAUSE_IRQ_MTI,
  )

  # Drop mtip; in M-mode, delegated SSI is NOT taken (only taken in S/U)
  dut.mtip @= 0
  dut.sim_eval_combinational()
  assert int( dut.irq_pending ) == 0
  assert int( dut.wfi_wake )    == 1

def test_delegated_trap_vectored_tvec_and_sret_mret():
  dut = _mk_csr()

  # Configure vectored mtvec/stvec and delegate ECALL_U + SEI to S-mode
  _write( dut, CSR_MTVEC,   0x80000100 | 1 )
  _write( dut, CSR_STVEC,   0x80000200 | 1 )
  _write( dut, CSR_MEDELEG, 1 << CAUSE_ECALL_U )
  _write( dut, CSR_MIDELEG, 1 << CAUSE_IRQ_SEI )
  _write( dut, CSR_MIE,     1 << CAUSE_IRQ_SEI )
  _write( dut, CSR_MEPC,    0x80001000 )

  # MRET to U-mode (MPP=0, MPIE=1, SIE=1)
  _write( dut, CSR_MSTATUS, ( 0 << 11 ) | ( 1 << 7 ) | ( 1 << 1 ) )
  assert int( dut.mret_pc ) == 0x80001000
  dut.mret_en @= 1
  dut.sim_tick()
  dut.mret_en @= 0
  assert int( dut.priv_out ) == PRIV_U

  # Delegated ECALL_U traps into S-mode (direct base = 0x80000200)
  dut.trap_en      @= 1
  dut.trap_is_irq  @= 0
  dut.trap_epc     @= 0x80001004
  dut.trap_cause   @= CAUSE_ECALL_U
  dut.trap_tval    @= 0
  dut.fs_set_dirty @= 1
  dut.sim_eval_combinational()
  assert int( dut.trap_pc ) == 0x80000200
  dut.sim_tick()
  dut.trap_en      @= 0
  dut.fs_set_dirty @= 0

  assert int( dut.priv_out )         == PRIV_S
  assert _read( dut, CSR_SEPC )[ 0 ] == 0x80001004
  assert _read( dut, CSR_SCAUSE )[ 0 ] == CAUSE_ECALL_U
  assert ( int( dut.mstatus_out ) >> 13 ) & 3 == 3

  # SRET returns to U-mode
  assert int( dut.sret_pc ) == 0x80001004
  dut.sret_en @= 1
  dut.sim_tick()
  dut.sret_en @= 0
  assert int( dut.priv_out ) == PRIV_U

  # Delegated vectored SEI jumps to stvec_base + 4 * 9
  dut.trap_en     @= 1
  dut.trap_is_irq @= 1
  dut.trap_epc    @= 0x80001008
  dut.trap_cause  @= CAUSE_IRQ_SEI
  dut.trap_tval   @= 0
  dut.sim_eval_combinational()
  assert int( dut.trap_pc ) == 0x80000200 + 4 * CAUSE_IRQ_SEI
  dut.sim_tick()
  dut.trap_en @= 0
  assert int( dut.priv_out ) == PRIV_S
  assert _read( dut, CSR_SCAUSE )[ 0 ] == ( ( 1 << 63 ) | CAUSE_IRQ_SEI )

def test_counteren_gating_and_multi_retire():
  dut = _mk_csr()
  dut.mtime @= 0x123456

  # Multi-retire minstret increment (3 instructions in one cycle)
  dut.retire_cnt @= 3
  dut.sim_tick()
  dut.retire_cnt @= 0
  assert int( dut.minstret_out ) == 3

  # Explicit write to minstret overrides retire_cnt on that cycle
  dut.retire_cnt @= 2
  _write( dut, CSR_MINSTRET, 100 )
  dut.retire_cnt @= 0
  assert int( dut.minstret_out ) == 100

  # Drop to S-mode with mcounteren = 0b010 (TIME only, no CYCLE/INSTRET)
  _write( dut, CSR_MCOUNTEREN, 0x2 )
  _write( dut, CSR_SCOUNTEREN, 0x0 )
  _write( dut, CSR_MSTATUS, ( PRIV_S << 11 ) )
  dut.mret_en @= 1
  dut.sim_tick()
  dut.mret_en @= 0
  assert int( dut.priv_out ) == PRIV_S

  assert _read( dut, CSR_CYCLE )[ 1 ]   == 0
  assert _read( dut, CSR_TIME )         == ( 0x123456, 1, 1 )
  assert _read( dut, CSR_INSTRET )[ 1 ] == 0

  # FP CSRs require FS != 0 (currently FS == 0 -> rvalid == 0)
  assert _read( dut, CSR_FCSR )[ 1 ] == 0
  assert _read( dut, CSR_FFLAGS )[ 1 ] == 0

  # Writing to M-mode CSR from S-mode is illegal (rvalid == 0)
  assert _read( dut, CSR_MSTATUS )[ 1 ] == 0
  assert _read( dut, CSR_MTVAL )[ 1 ]   == 0
  assert _read( dut, CSR_MCAUSE )[ 1 ]  == 0
  assert _read( dut, CSR_MCYCLE )[ 1 ]  == 0

def test_zero_fallback_compilation():
  assert_zero_fallback( CsrFile )
