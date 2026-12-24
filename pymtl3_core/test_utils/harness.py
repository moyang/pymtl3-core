"""
==========================================================================
harness.py
==========================================================================
Classic Batten-style `val`/`rdy` processor test harness (`ProcTestHarness`),
sparse multi-port test memory (`SparseTestMemCL`), and test runner
(`run_proc_test`) for RV64GC PyMTL3 processor cores.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from collections import deque
import gc
import os
from random import Random
import struct
import subprocess
import sys
from typing import Any, Callable, Dict, Optional, Tuple, Type

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType, mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MinionIfcRTL
from pymtl3.stdlib.stream.SinkRTL import SinkRTL
from pymtl3.stdlib.stream.SourceRTL import SourceRTL

from ..isa.rv64_asm import assemble

#-------------------------------------------------------------------------
# asm_test
#-------------------------------------------------------------------------
# Pytest parametrize helper stripping leading `gen_` and trailing `_test`.

def asm_test( func: Callable ):
  name = func.__name__
  if name.startswith( "gen_" ):
    name = name[ 4: ]
  if name.endswith( "_test" ):
    name = name[ :-5 ]
  return ( name, func )

#-------------------------------------------------------------------------
# SparseTestMemCL
#-------------------------------------------------------------------------
# Multi-port sparse byte-addressed `val`/`rdy` test memory with optional
# configurable latency and deterministic random request backpressure.

class SparseTestMemCL( Component ):

  def construct(
    s,
    nports      : int   = 2,
    latency     : int   = 1,
    stall_prob  : float = 0.0,
    seed        : int   = 0xdeadbeef,
  ):
    assert latency >= 1
    req_cls, resp_cls = mk_mem_msg( 8, 64, 64 )

    s.ifc = [ MinionIfcRTL( req_cls, resp_cls ) for _ in range( nports ) ]

    s._nports     = nports
    s._latency    = latency
    s._stall_prob = stall_prob
    s._resp_cls   = resp_cls
    s._mem        : Dict[ int, int ] = {}
    s._rgen       = Random( seed )
    s._pipes      = [
      deque( [ None ] * ( latency - 1 ) ) for _ in range( nports )
    ]

    s.stall_r     = [ Wire( Bits1 )    for _ in range( nports ) ]
    s.resp_val_r  = [ Wire( Bits1 )    for _ in range( nports ) ]
    s.resp_msg_r  = [ Wire( resp_cls ) for _ in range( nports ) ]

    for i in range( nports ):
      s.ifc[ i ].resp.val //= s.resp_val_r[ i ]
      s.ifc[ i ].resp.msg //= s.resp_msg_r[ i ]

    @update
    def up_req_rdy():
      for i in range( nports ):
        s.ifc[ i ].req.rdy @= (
          ( ~s.stall_r[ i ] ) &
          ( ( ~s.resp_val_r[ i ] ) | s.ifc[ i ].resp.rdy )
        )

    @update_ff
    def up_mem():
      if s.reset:
        s._rgen = Random( seed )
        for i in range( nports ):
          s._pipes[ i ]     = deque( [ None ] * ( latency - 1 ) )
          s.stall_r[ i ]    <<= b1( 0 )
          s.resp_val_r[ i ] <<= b1( 0 )
          s.resp_msg_r[ i ] <<= resp_cls()
        return

      for i in range( nports ):
        pipe     = s._pipes[ i ]
        head_val = s.resp_val_r[ i ] == b1( 1 )
        head_rdy = s.ifc[ i ].resp.rdy == b1( 1 )
        can_adv  = ( not head_val ) or head_rdy

        new_resp = None
        if s.ifc[ i ].req.val & s.ifc[ i ].req.rdy:
          req    = s.ifc[ i ].req.msg
          addr   = int( req.addr )
          mlen   = int( req.len )
          size   = 8 if mlen == 0 else mlen
          mtype  = int( req.type_ )
          opaque = int( req.opaque )
          if mtype == MemMsgType.WRITE:
            wdata = int( req.data )
            for b in range( size ):
              s._mem[ addr + b ] = ( wdata >> ( 8 * b ) ) & 0xff
            new_resp = resp_cls( MemMsgType.WRITE, opaque, 0, mlen, 0 )
          else:
            rdata = 0
            for b in range( size ):
              rdata |= s._mem.get( addr + b, 0 ) << ( 8 * b )
            new_resp = resp_cls( MemMsgType.READ, opaque, 0, mlen, rdata )

        if can_adv:
          if latency == 1:
            if new_resp is not None:
              s.resp_val_r[ i ] <<= b1( 1 )
              s.resp_msg_r[ i ] <<= new_resp
            else:
              s.resp_val_r[ i ] <<= b1( 0 )
          else:
            pipe.append( new_resp )
            out = pipe.popleft()
            if out is not None:
              s.resp_val_r[ i ] <<= b1( 1 )
              s.resp_msg_r[ i ] <<= out
            else:
              s.resp_val_r[ i ] <<= b1( 0 )

        stall = ( stall_prob > 0.0 ) and ( s._rgen.random() < stall_prob )
        s.stall_r[ i ] <<= b1( 1 if stall else 0 )

  def write_mem( s, addr: int, data: bytes ) -> None:
    for idx, b in enumerate( data ):
      s._mem[ addr + idx ] = b

  def read_mem( s, addr: int, size: int ) -> bytes:
    return bytes( s._mem.get( addr + idx, 0 ) for idx in range( size ) )

  def line_trace( s ) -> str:
    return "|".join( f"{ifc.req}>{ifc.resp}" for ifc in s.ifc )

#-------------------------------------------------------------------------
# ProcTestHarness
#-------------------------------------------------------------------------
# Composes a `val`/`rdy` processor core with `SourceRTL` (mngr2proc),
# `SinkRTL` (proc2mngr), and `SparseTestMemCL` (imem/dmem).

class ProcTestHarness( Component ):

  def construct(
    s,
    proc_cls       : Type[ Component ],
    src_delay      : int   = 0,
    sink_delay     : int   = 0,
    mem_stall_prob : float = 0.0,
    mem_latency    : int   = 1,
    reset_pc       : int   = 0x00000200,
    core_id        : int   = 0,
    proc_kwargs    : Optional[ Dict[ str, Any ] ] = None,
  ):
    kw = dict( proc_kwargs or {} )
    kw.setdefault( "default_reset_pc", reset_pc )

    s.commit_inst = OutPort( Bits1 )
    s.stats_en    = OutPort( Bits1 )

    s.src  = SourceRTL( Bits64, [], src_delay, src_delay )
    s.sink = SinkRTL  ( Bits64, [], sink_delay, sink_delay )
    s.proc = proc_cls ( **kw )
    s.mem  = SparseTestMemCL(
      nports     = 2,
      latency    = mem_latency,
      stall_prob = mem_stall_prob,
    )

    s.mtime_r = Wire( Bits64 )

    @update_ff
    def up_mtime():
      if s.reset:
        s.mtime_r <<= b64( 0 )
      else:
        s.mtime_r <<= s.mtime_r + b64( 1 )

    # Observability
    s.proc.commit_inst //= s.commit_inst
    s.proc.stats_en    //= s.stats_en

    # Manager stream interfaces
    s.src.send       //= s.proc.mngr2proc
    s.proc.proc2mngr //= s.sink.recv

    # Memory master interfaces
    s.proc.imem //= s.mem.ifc[ 0 ]
    s.proc.dmem //= s.mem.ifc[ 1 ]

    # Static system tie-offs for standalone unit tests
    s.proc.core_id  //= core_id
    s.proc.reset_pc //= reset_pc
    s.proc.mtime    //= s.mtime_r
    s.proc.meip     //= 0
    s.proc.seip     //= 0
    s.proc.mtip     //= 0
    s.proc.msip     //= 0

  #-----------------------------------------------------------------------
  # load
  #-----------------------------------------------------------------------

  def load( s, mem_image ) -> None:
    for section in mem_image.get_sections():
      if section.name == ".mngr2proc":
        s.src.msgs.extend(
          Bits64( val[ 0 ] )
          for val in struct.iter_unpack( "<Q", section.data )
        )
      elif section.name == ".proc2mngr":
        s.sink.msgs.extend(
          Bits64( val[ 0 ] )
          for val in struct.iter_unpack( "<Q", section.data )
        )
      else:
        s.mem.write_mem( section.addr, section.data )

  #-----------------------------------------------------------------------
  # done
  #-----------------------------------------------------------------------

  def done( s ) -> bool:
    return s.src.done() and s.sink.done()

  #-----------------------------------------------------------------------
  # line_trace
  #-----------------------------------------------------------------------

  def line_trace( s ) -> str:
    return (
      f"{s.src.line_trace()} > "
      f"{s.proc.line_trace()} > "
      f"{s.sink.line_trace()}"
    )

#-------------------------------------------------------------------------
# run_proc_test
#-------------------------------------------------------------------------
# Assemble `gen_test`, run it inside `ProcTestHarness` on the requested
# backend (defaulting to `rust_compiled`), and assert completion.

def run_proc_test(
  proc_cls       : Type[ Component ],
  gen_test       : Callable,
  cmdline_opts   : Optional[ Dict[ str, Any ] ] = None,
  *,
  backend        : str   = "rust_compiled",
  src_delay      : int   = 0,
  sink_delay     : int   = 0,
  mem_stall_prob : float = 0.0,
  mem_latency    : int   = 1,
  max_cycles     : int   = 20_000,
  reset_pc       : int   = 0x00000200,
  core_id        : int   = 0,
  proc_kwargs    : Optional[ Dict[ str, Any ] ] = None,
) -> Tuple[ int, int, int ]:
  asm_code  = gen_test()
  halt_tail = "\n.text\n__harness_halt:\n  j __harness_halt\n"
  if isinstance( asm_code, list ):
    asm_code = list( asm_code ) + [ halt_tail ]
  else:
    asm_code = asm_code + halt_tail

  mem_image = assemble( asm_code, text_addr=reset_pc )

  th = ProcTestHarness(
    proc_cls       = proc_cls,
    src_delay      = src_delay,
    sink_delay     = sink_delay,
    mem_stall_prob = mem_stall_prob,
    mem_latency    = mem_latency,
    reset_pc       = reset_pc,
    core_id        = core_id,
    proc_kwargs    = proc_kwargs,
  )
  th.elaborate()
  th.load( mem_image )

  opts      = dict( cmdline_opts or {} )
  dump_vcd  = opts.get( "dump_vcd", None )
  linetrace = bool( opts.get( "linetrace", False ) )

  if backend == "python" or dump_vcd:
    th.apply( DefaultPassGroup( linetrace=linetrace, vcdwave=dump_vcd ) )
  elif backend == "rust_compiled":
    from pymtl3.passes.sim_rust import RustCompiledPassGroup
    th.apply( RustCompiledPassGroup( linetrace=linetrace ) )
  elif backend == "cpp_compiled":
    from pymtl3.passes.sim_cpp import CppCompiledPassGroup
    th.apply( CppCompiledPassGroup( linetrace=linetrace ) )
  else:
    raise ValueError( f"Unsupported ProcTestHarness backend: {backend!r}" )

  th.sim_reset()

  cycles       = 0
  stats_cycles = 0
  while not th.done() and cycles < max_cycles:
    th.sim_tick()
    cycles += 1
    if int( th.stats_en ) == 1:
      stats_cycles += 1

  assert th.done(), (
    f"ProcTestHarness timed out after {max_cycles} cycles "
    f"(src.idx={th.src.idx}/{len( th.src.msgs )}, "
    f"sink.idx={th.sink.idx}/{len( th.sink.msgs )}, "
    f"last trace: {th.line_trace()})"
  )

  minstret = int( th.proc.minstret_out )
  del th
  gc.collect()
  return cycles, minstret, stats_cycles

#-------------------------------------------------------------------------
# assert_zero_fallback
#-------------------------------------------------------------------------
# Verify `comp_cls(**kwargs)` compiles with `python_blocks == 0` under
# both `RustCompiledPassGroup` and `CppCompiledPassGroup` in isolated
# sequential subprocesses so peak RSS stays bounded for large RTL designs.

def assert_zero_fallback( comp_cls: Type[ Component ], **kwargs ) -> None:
  gc.collect()
  mod_name = comp_cls.__module__
  cls_name = comp_cls.__name__

  env_rs = dict( os.environ )
  env_rs.pop( "PYMTL_CPP_BITS", None )
  env_rs.pop( "PYMTL_BITS", None )
  code_rs = (
    f"from {mod_name} import {cls_name}; "
    "from pymtl3.passes.sim_rust import RustCompiledPassGroup; "
    f"dut = {cls_name}( **{kwargs!r} ); dut.elaborate(); "
    "dut.apply( RustCompiledPassGroup() ); "
    "st = dut._sim.rust_stats; "
    "assert st[ 'python_blocks' ] == 0, st; "
    "assert st[ 'compiled_blocks' ] > 0, st"
  )
  subprocess.run(
    [ sys.executable, "-c", code_rs ], env=env_rs, check=True
  )

  env_cpp = dict( os.environ )
  env_cpp[ "PYMTL_CPP_BITS" ] = "1"
  env_cpp.pop( "PYMTL_BITS", None )
  code_cpp = (
    f"from {mod_name} import {cls_name}; "
    "from pymtl3.passes.sim_cpp import CppCompiledPassGroup; "
    f"dut = {cls_name}( **{kwargs!r} ); dut.elaborate(); "
    "dut.apply( CppCompiledPassGroup() ); "
    "st = dut._sim.cpp_stats; "
    "assert st[ 'python_blocks' ] == 0, st; "
    "assert st[ 'compiled_blocks' ] > 0, st"
  )
  subprocess.run(
    [ sys.executable, "-c", code_cpp ], env=env_cpp, check=True
  )
