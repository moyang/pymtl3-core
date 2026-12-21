"""
========================================================================
cpp_exporter.py
========================================================================
Exports a registered RV64GC core (`FsmProc`, `InOrderProc`, `OooProc`,
etc.) to a 100% standalone, zero-Python C++17 model class using PyMTL3's
`pymtl3.passes.sim_cpp` scheduling and AST-to-C++17 compiler
(`CppGenDAGPass`, `CppSchedulePass`, `CppKernelBuilder`), and compiles
it together with the C++17 SoC driver (`cpp_soc/soc_main.cc`) into a
high-speed native Linux-booting binary (`pymtl3_core_sim`).

Supports both PyMTL3 `sim_cpp` ABI v1 (`yo-experimental-sim`, PR #298)
and ABI v2 flat-arena (`feat/large-design-opt-isca-paper`, PR #299).

Adapted from Moyang Wang's `SimCppExporter` (PyMTL3 BSD-3-Clause).

Author : Moyang Wang (moyangwang@gmail.com)
"""

import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from pymtl3.datatypes import is_bitstruct_inst
from pymtl3.passes.BasePass import PassMetadata
from pymtl3.passes.sim.PrepareSimPass import PrepareSimPass
from pymtl3.passes.sim.WrapGreenletPass import WrapGreenletPass
from pymtl3.passes.tracing.CLLineTracePass import CLLineTracePass
from pymtl3.passes.tracing.LineTraceParamPass import LineTraceParamPass

from ..cores import (
    DEFAULT_CORE,
    EXPORTED_SCALAR_SIGNALS,
    create_core,
    get_core_spec,
    validate_core_interface,
)


@dataclass
class ExportedCoreResult:
  """Metadata returned after translating a registered RV64GC core to C++17."""
  core: str
  header_path: str
  source_path: str
  ports_header_path: str
  num_signals: int
  compiled_blocks: int
  abi_version: str
  port_slots: Dict[str, int] = field(default_factory=dict)


def _standalone_bits_abi_header() -> str:
  """Self-contained zero-Python CppBits ABI header (compatible with v1 & v2)."""
  return r"""
// =========================================================================
// Standalone Zero-Python PyMTL3 CppBits ABI (v1 inline & v2 flat-arena)
// =========================================================================
#include <cstdint>
#include <cstring>
#include <vector>

namespace pymtl3_standalone {

struct CppBitsObject {
    uint32_t  nbits;
    uint32_t  nwords;
    uint64_t  val;
    uint64_t  next;
    uint64_t* big_val;
    uint64_t* big_next;
};

template <typename T>
struct AlignedArena {
    std::vector<uint8_t> raw;
    T* ptr = nullptr;
    size_t count = 0;

    void init(size_t n) {
        count = n;
        const size_t bytes = (n > 0 ? n : 1) * sizeof(T) + 64U;
        raw.assign(bytes, 0);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
        const uintptr_t aligned = (addr + 63ULL) & ~uintptr_t(63);
        ptr = reinterpret_cast<T*>(aligned);
    }
};

inline constexpr uint64_t bit_mask64(uint32_t nbits) noexcept {
    return (nbits >= 64) ? ~uint64_t(0) : ((uint64_t(1) << nbits) - 1ULL);
}

inline uint64_t bits_read_u64(const CppBitsObject* b) noexcept {
    if (__builtin_expect(b->big_val == nullptr, 1)) {
        return b->val;
    }
    if (b->nwords == 1) {
        if (b->nbits <= 32) {
            return static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(b->big_val));
        }
        return *b->big_val;
    }
    return b->big_val[0];
}

inline uint64_t bits_read_next_u64(const CppBitsObject* b) noexcept {
    if (__builtin_expect(b->big_next == nullptr, 1)) {
        return b->next;
    }
    if (b->nwords == 1) {
        if (b->nbits <= 32) {
            return static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(b->big_next));
        }
        return *b->big_next;
    }
    return b->big_next[0];
}

inline void bits_write_u64(CppBitsObject* b, uint64_t v) noexcept {
    const uint64_t masked = v & bit_mask64(b->nbits);
    if (__builtin_expect(b->big_val == nullptr, 1)) {
        b->val = masked;
        return;
    }
    if (b->nwords == 1) {
        if (b->nbits <= 32) {
            *reinterpret_cast<uint32_t*>(b->big_val) = static_cast<uint32_t>(masked);
        } else {
            *b->big_val = masked;
        }
        return;
    }
    b->big_val[0] = v;
    for (uint32_t i = 1; i < b->nwords; ++i) b->big_val[i] = 0;
}

inline void bits_write_next_u64(CppBitsObject* b, uint64_t v) noexcept {
    const uint64_t masked = v & bit_mask64(b->nbits);
    if (__builtin_expect(b->big_next == nullptr, 1)) {
        b->next = masked;
        return;
    }
    if (b->nwords == 1) {
        if (b->nbits <= 32) {
            *reinterpret_cast<uint32_t*>(b->big_next) = static_cast<uint32_t>(masked);
        } else {
            *b->big_next = masked;
        }
        return;
    }
    b->big_next[0] = v;
    for (uint32_t i = 1; i < b->nwords; ++i) b->big_next[i] = 0;
}

inline uint64_t bits_slice_u64(const CppBitsObject* b, uint32_t lo, uint32_t hi) noexcept {
    uint32_t width = hi - lo;
    uint64_t mask = bit_mask64(width);
    if (b->nwords == 1) {
        return (bits_read_u64(b) >> lo) & mask;
    }
    uint32_t widx = lo >> 6;
    uint32_t boff = lo & 63;
    uint64_t res = b->big_val[widx] >> boff;
    if (boff != 0 && (boff + width) > 64 && (widx + 1) < b->nwords) {
        res |= b->big_val[widx + 1] << (64 - boff);
    }
    return res & mask;
}

inline void bits_set_slice_u64(CppBitsObject* b, uint32_t lo, uint32_t hi, uint64_t v) noexcept {
    uint32_t width = hi - lo;
    uint64_t mask = bit_mask64(width);
    v &= mask;
    if (b->nwords == 1) {
        uint64_t shifted_mask = mask << lo;
        bits_write_u64(b, (bits_read_u64(b) & ~shifted_mask) | (v << lo));
        return;
    }
    uint32_t widx = lo >> 6;
    uint32_t boff = lo & 63;
    uint64_t lo_mask = mask << boff;
    b->big_val[widx] = (b->big_val[widx] & ~lo_mask) | (v << boff);
    if (boff != 0 && (boff + width) > 64 && (widx + 1) < b->nwords) {
        uint32_t hi_bits = (boff + width) - 64;
        uint64_t hi_mask = bit_mask64(hi_bits);
        b->big_val[widx + 1] = (b->big_val[widx + 1] & ~hi_mask) | (v >> (64 - boff));
    }
}

inline void bits_set_next_slice_u64(CppBitsObject* b, uint32_t lo, uint32_t hi, uint64_t v) noexcept {
    uint32_t width = hi - lo;
    uint64_t mask = bit_mask64(width);
    v &= mask;
    if (b->nwords == 1) {
        uint64_t shifted_mask = mask << lo;
        bits_write_next_u64(b, (bits_read_next_u64(b) & ~shifted_mask) | (v << lo));
        return;
    }
    uint32_t widx = lo >> 6;
    uint32_t boff = lo & 63;
    uint64_t lo_mask = mask << boff;
    b->big_next[widx] = (b->big_next[widx] & ~lo_mask) | (v << boff);
    if (boff != 0 && (boff + width) > 64 && (widx + 1) < b->nwords) {
        uint32_t hi_bits = (boff + width) - 64;
        uint64_t hi_mask = bit_mask64(hi_bits);
        b->big_next[widx + 1] = (b->big_next[widx + 1] & ~hi_mask) | (v >> (64 - boff));
    }
}

inline uint64_t sext_u64(uint64_t v, uint32_t from_bits, uint32_t to_bits) noexcept {
    uint64_t sign_bit = uint64_t(1) << (from_bits - 1);
    uint64_t res = v & bit_mask64(from_bits);
    if (res & sign_bit) res |= ~bit_mask64(from_bits);
    return res & bit_mask64(to_bits);
}

inline uint64_t lshift_u64(uint64_t v, uint64_t shamt, uint32_t nbits) noexcept {
    if (shamt >= nbits) return 0ULL;
    return (v << shamt) & bit_mask64(nbits);
}

inline uint64_t rshift_u64(uint64_t v, uint64_t shamt) noexcept {
    if (shamt >= 64) return 0ULL;
    return v >> shamt;
}

inline uint32_t lshift_u32(uint32_t v, uint32_t shamt, uint32_t nbits) noexcept {
    uint32_t m = (nbits >= 32) ? ~uint32_t(0) : ((uint32_t(1) << nbits) - 1U);
    return (shamt < nbits) ? ((v << (shamt & 31U)) & m) : 0U;
}

inline uint32_t rshift_u32(uint32_t v, uint32_t shamt) noexcept {
    return (shamt < 32U) ? (v >> (shamt & 31U)) : 0U;
}

inline uint64_t reduce_and_u64(uint64_t v, uint32_t nbits) noexcept {
    return ((v & bit_mask64(nbits)) == bit_mask64(nbits)) ? 1ULL : 0ULL;
}

inline uint64_t reduce_or_u64(uint64_t v, uint32_t nbits) noexcept {
    return ((v & bit_mask64(nbits)) != 0ULL) ? 1ULL : 0ULL;
}

inline uint64_t reduce_xor_u64(uint64_t v, uint32_t nbits) noexcept {
    return static_cast<uint64_t>(__builtin_parityll(v & bit_mask64(nbits)));
}

inline void bits_copy_val(CppBitsObject* dst, const CppBitsObject* src) noexcept {
    if (dst->nwords == 1) bits_write_u64(dst, bits_read_u64(src));
    else std::memcpy(dst->big_val, src->big_val, dst->nwords * sizeof(uint64_t));
}

inline void bits_copy_to_next(CppBitsObject* dst, const CppBitsObject* src) noexcept {
    if (dst->nwords == 1) bits_write_next_u64(dst, bits_read_u64(src));
    else std::memcpy(dst->big_next, src->big_val, dst->nwords * sizeof(uint64_t));
}

inline void bits_flip(CppBitsObject* b) noexcept {
    if (b->nwords == 1) bits_write_u64(b, bits_read_next_u64(b));
    else std::memcpy(b->big_val, b->big_next, b->nwords * sizeof(uint64_t));
}

inline void bits_copy_slice(
    CppBitsObject* dst, uint32_t dst_lo,
    const CppBitsObject* src, uint32_t src_lo,
    uint32_t width) noexcept
{
    if (width <= 64) {
        bits_set_slice_u64(dst, dst_lo, dst_lo + width, bits_slice_u64(src, src_lo, src_lo + width));
        return;
    }
    if (src_lo == 0 && dst_lo == 0 && width == src->nbits && width == dst->nbits) {
        bits_copy_val(dst, src);
        return;
    }
    uint32_t rem = width, slo = src_lo, dlo = dst_lo;
    while (rem > 0) {
        uint32_t chunk = (rem >= 64) ? 64 : rem;
        bits_set_slice_u64(dst, dlo, dlo + chunk, bits_slice_u64(src, slo, slo + chunk));
        slo += chunk; dlo += chunk; rem -= chunk;
    }
}

inline bool bits_equal_val(const CppBitsObject* a, const CppBitsObject* b) noexcept {
    if (a->nwords == 1) return bits_read_u64(a) == bits_read_u64(b);
    return std::memcmp(a->big_val, b->big_val, a->nwords * sizeof(uint64_t)) == 0;
}

inline void bits_zero_val(CppBitsObject* b) noexcept {
    if (b->nwords == 1) bits_write_u64(b, 0ULL);
    else std::memset(b->big_val, 0, b->nwords * sizeof(uint64_t));
}

inline void bits_zero_next(CppBitsObject* b) noexcept {
    if (b->nwords == 1) bits_write_next_u64(b, 0ULL);
    else std::memset(b->big_next, 0, b->nwords * sizeof(uint64_t));
}

} // namespace pymtl3_standalone
"""


def _register_core_ports(top, builder, CppBitsCls) -> Dict[str, int]:
  """Intern all standard top-level interface ports of a registered RV64GC core."""
  slots: Dict[str, int] = {}

  def intern_leaf(key: str, obj: Any) -> None:
    if isinstance(obj, CppBitsCls):
      slots[key] = builder.intern_signal(obj)
    elif is_bitstruct_inst(obj):
      for fname in obj.__bitstruct_fields__:
        intern_leaf(f"{key}__{fname}", getattr(obj, fname))

  for name in EXPORTED_SCALAR_SIGNALS:
    if hasattr(top, name):
      intern_leaf(name, getattr(top, name))

  for bus_name in ("imem", "dmem"):
    ifc = getattr(top, bus_name)
    intern_leaf(f"{bus_name}__req__val", ifc.req.val)
    intern_leaf(f"{bus_name}__req__rdy", ifc.req.rdy)
    intern_leaf(f"{bus_name}__req__msg", ifc.req.msg)
    intern_leaf(f"{bus_name}__resp__val", ifc.resp.val)
    intern_leaf(f"{bus_name}__resp__rdy", ifc.resp.rdy)
    intern_leaf(f"{bus_name}__resp__msg", ifc.resp.msg)

  for stream_name in ("mngr2proc", "proc2mngr"):
    if hasattr(top, stream_name):
      ifc = getattr(top, stream_name)
      intern_leaf(f"{stream_name}__val", ifc.val)
      intern_leaf(f"{stream_name}__rdy", ifc.rdy)
      intern_leaf(f"{stream_name}__msg", ifc.msg)

  return slots


def _emit_header(ns_name: str, model_cls: str) -> str:
  return f"""// Auto-generated standalone C++17 RTL model from PyMTL3 sim_cpp pass.
#ifndef __RV64GC_CORE_SIMCPP_HH__
#define __RV64GC_CORE_SIMCPP_HH__

#include <cstdint>
#include <memory>

namespace {ns_name} {{

class {model_cls} {{
  public:
    {model_cls}();
    ~{model_cls}();

    int evalComb();
    void tickFf();

    uint64_t readU64(size_t slot) const;
    void writeU64(size_t slot, uint64_t val);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
}};

}} // namespace {ns_name}

#endif // __RV64GC_CORE_SIMCPP_HH__
"""


def _emit_ports_header(port_slots: Dict[str, int]) -> str:
  lines = [
      "// Auto-generated port slot indices for exported RV64GC core.",
      "#ifndef __RV64GC_CORE_PORTS_HH__",
      "#define __RV64GC_CORE_PORTS_HH__",
      "#include <cstddef>",
      "",
      "namespace rv64gc_ports {",
  ]
  for key in sorted(port_slots):
    lines.append(f"static constexpr size_t SLOT_{key} = {port_slots[key]};")
  lines.append("} // namespace rv64gc_ports")
  lines.append("#endif // __RV64GC_CORE_PORTS_HH__")
  lines.append("")
  return "\n".join(lines)


def export_core_to_cpp(out_dir: str, core: str = DEFAULT_CORE) -> ExportedCoreResult:
  """Translate registered RV64GC *core* to standalone C++17 in *out_dir*.

  Requires `PYMTL_CPP_BITS=1` to be set before importing `pymtl3`.
  """
  if os.environ.get("PYMTL_CPP_BITS") != "1":
    raise RuntimeError(
        "PYMTL_CPP_BITS=1 must be set in the environment before importing "
        "pymtl3 to run sim_cpp standalone export."
    )

  spec = get_core_spec(core)

  from pymtl3.datatypes import Bits
  from pymtl3.datatypes._cpp_ext import load_cpp_ext
  from pymtl3.dsl.Connectable import Const
  from pymtl3.passes.sim_cpp.CppCodegen import (
      CppKernelBuilder,
      _flatten_bitstruct_leaves,
  )
  from pymtl3.passes.sim_cpp.CppPrepareSimPass import (
      _extract_native_net_copies,
      _resolve_live_signal,
  )
  from pymtl3.passes.sim_cpp.CppSchedulePass import CppGenDAGPass, CppSchedulePass

  os.makedirs(out_dir, exist_ok=True)
  cpp_ext = load_cpp_ext()
  CppBitsCls = cpp_ext.Bits

  top = create_core(spec.name)
  top.elaborate()
  validate_core_interface(top)

  LineTraceParamPass()(top)
  CppGenDAGPass()(top)
  WrapGreenletPass()(top)
  CLLineTracePass()(top)
  CppSchedulePass()(top)

  top._sim = PassMetadata()
  PrepareSimPass().create_lock_unlock_simulation(top)
  top.lock_in_simulation()

  try:
    signal_object_mapping = top._sim.signal_object_mapping

    flip_bits = []
    flip_seen = set()
    for sig in top._sched.cpp_double_buffer_signals:
      live_obj, lo, _hi = _resolve_live_signal(sig, signal_object_mapping)
      if lo is not None:
        continue
      if isinstance(live_obj, CppBitsCls):
        if id(live_obj) not in flip_seen:
          flip_seen.add(id(live_obj))
          flip_bits.append(live_obj)
      elif is_bitstruct_inst(live_obj):
        for lf in _flatten_bitstruct_leaves(live_obj, CppBitsCls):
          if id(lf) not in flip_seen:
            flip_seen.add(id(lf))
            flip_bits.append(lf)

    ns_name = "pymtl_rv64gc"
    model_cls = "RV64GCCoreSimCpp"
    header_path = os.path.join(out_dir, "rv64gc_core_simcpp.hh")
    source_path = os.path.join(out_dir, "rv64gc_core_simcpp.cc")
    ports_path  = os.path.join(out_dir, "rv64gc_core_ports.hh")

    if hasattr(CppKernelBuilder, "try_compile_block_ir"):
      # ----------------------------------------------------------------
      # sim_cpp ABI v2 (Split-Width Flat Arena)
      # ----------------------------------------------------------------
      from pymtl3.passes.sim_cpp.CppArenaOpt import (
          ArenaLayout,
          decycle_and_group_sccs,
          discover_rolled_batches,
          find_fusable_comb_ff_pairs,
      )
      from pymtl3.passes.sim_cpp.CppCodegen import ARENA_ARGS, ARENA_SIG

      builder = CppKernelBuilder(
          top, signal_object_mapping, flip_bits=flip_bits, const_sig_vals={}
      )

      def lower_ir_p1(ir_items):
        tokens = []
        for item in ir_items:
          kind = item[0]
          if kind == "blk":
            blk = item[1]
            ir = builder.try_compile_block_ir(blk, is_ff=False)
            if ir is None:
              raise RuntimeError(
                  f"sim_cpp export failed on @update '{blk.__name__}': "
                  f"{builder.failed_blks.get(blk)}"
              )
            tokens.append(("block_ir", ir))
          elif kind == "net":
            _, blk, writer, readers = item
            copies = _extract_native_net_copies(
                writer, readers, signal_object_mapping, CppBitsCls
            )
            if copies:
              for src, _slo, dst, _dlo, _w in copies:
                if src is not None:
                  builder.register_ref_bits(src)
                builder.register_ref_bits(dst)
              tokens.append(("net", copies))
          elif kind == "scc":
            _, sub_ir, watch_vars, err_msg = item
            sub_toks = lower_ir_p1(sub_ir)
            wbits, wseen = [], set()
            for var in watch_vars:
              lv, lo, _hi = _resolve_live_signal(var, signal_object_mapping)
              if isinstance(lv, CppBitsCls) and lo is None and id(lv) not in wseen:
                wseen.add(id(lv)); wbits.append(lv); builder.register_ref_bits(lv)
              elif is_bitstruct_inst(lv) and lo is None:
                for lf in _flatten_bitstruct_leaves(lv, CppBitsCls):
                  if id(lf) not in wseen:
                    wseen.add(id(lf)); wbits.append(lf); builder.register_ref_bits(lf)
            scc_reads = {id(b) for b in wbits}
            for st in sub_toks:
              if st[0] == "block_ir":
                scc_reads.update(st[1].read_ids)
              elif st[0] == "net":
                for src, _slo, _dst, _dlo, _w in st[1]:
                  if src is not None:
                    scc_reads.add(id(src))
            tokens.append(("scc_ir", sub_toks, wbits, err_msg, scc_reads))
        return tokens

      up_p1 = lower_ir_p1(top._sched.cpp_update_ir)
      ff_p1 = []
      for blk in top._sched.schedule_ff:
        ir = builder.try_compile_block_ir(blk, is_ff=True)
        if ir is None:
          raise RuntimeError(
              f"sim_cpp export failed on @update_ff '{blk.__name__}': "
              f"{builder.failed_blks.get(blk)}"
          )
        ff_p1.append(("block_ir", ir))

      port_slots = _register_core_ports(top, builder, CppBitsCls)
      external_reads = {id(b) for b in builder.signal_list}
      for b in builder.signal_list:
        builder.register_ref_bits(b)

      up_p1 = decycle_and_group_sccs(up_p1, top=top)
      up_p2, comb_batches, bid = discover_rolled_batches(
          up_p1, is_ff=False, batch_counter_start=0, top=top
      )
      ff_p2, ff_batches, _bid = discover_rolled_batches(
          ff_p1, is_ff=True, batch_counter_start=bid, top=top
      )
      fused_pairs = find_fusable_comb_ff_pairs(up_p2, ff_p2, external_reads)
      fused_comb_ids = {cb.batch_id for cb, _fb, _m in fused_pairs}
      ff_to_fused = {fb.batch_id: (cb, m) for cb, fb, m in fused_pairs}

      arena = ArenaLayout(flip_bits, CppBitsCls, align64=True)
      arena.plan_from_batches(
          ff_batches, comb_batches, fused_pairs, builder.all_referenced_bits, flip_bits
      )
      for b in builder.signal_list:
        arena.get_loc(b)

      if hasattr(builder, "emit_scalar_dyn_array_accessors"):
        builder.emit_scalar_dyn_array_accessors({})

      def emit_tokens(toks, fused_ff_mode=False, skip_comb_ids=None):
        calls = []
        for tok in toks:
          kind = tok[0]
          if kind == "block_ir":
            calls.append((builder.emit_block_fn(tok[1], arena), False))
          elif kind == "rolled":
            rb = tok[1]
            if skip_comb_ids and rb.batch_id in skip_comb_ids:
              continue
            fn = (
                builder.emit_rolled_batch_fn(
                    rb, arena, fused_comb=ff_to_fused[rb.batch_id][0],
                    comb_to_ff_map=ff_to_fused[rb.batch_id][1]
                )
                if (fused_ff_mode and rb.batch_id in ff_to_fused)
                else builder.emit_rolled_batch_fn(rb, arena)
            )
            if fn is not None:
              calls.append((fn, False))
            else:
              for bir in rb.blocks:
                calls.append((builder.emit_block_fn(bir, arena), False))
          elif kind == "net":
            calls.append((builder.emit_net_copy_fn(tok[1], arena), False))
          elif kind == "scc_ir":
            sub_calls = emit_tokens(tok[1])
            calls.append((builder.emit_scc_fn([fn for fn, _ in sub_calls], tok[2], arena), True))
        return calls

      up_calls = emit_tokens(up_p2, fused_ff_mode=False, skip_comb_ids=fused_comb_ids)
      ff_calls = emit_tokens(ff_p2, fused_ff_mode=True)
      if flip_bits:
        ff_calls.append((builder.emit_flip_all_fn(flip_bits, arena), False))

      up_body = "\n".join(
          f"    if ({fn}({ARENA_ARGS})) return 1;" if r else f"    {fn}({ARENA_ARGS});"
          for fn, r in up_calls
      )
      ff_body = "\n".join(f"    {fn}({ARENA_ARGS});" for fn, _ in ff_calls)

      num_signals = len(builder.signal_list)
      nbits_init_str = ", ".join(str(int(b.nbits)) for b in builder.signal_list)
      _reg_code = {"ff32": 0, "comb32": 1, "ff64": 2, "comb64": 3}
      slot_bind_rows = []
      for sidx, b in enumerate(builder.signal_list):
        if (int(b.nbits) + 63) // 64 == 1:
          loc = arena.loc.get(id(b))
          if loc is not None:
            reg, aidx, _ = loc
            rc = _reg_code.get(reg)
            if rc is not None:
              slot_bind_rows.append(f"{{{sidx}U,{aidx}U,{rc}U}}")
      slot_binds_init = ", ".join(slot_bind_rows) if slot_bind_rows else "{0U,0U,255U}"
      num_slot_binds = len(slot_bind_rows)

      init_stmts = []
      for aidx, b in enumerate(arena.ff32_objs):
        if b is None:
          continue
        iv = int(b)
        if iv != 0:
          init_stmts.append(f"        ff32In.ptr[{aidx}] = {iv}U; ff32Out.ptr[{aidx}] = {iv}U;")
      for aidx, b in enumerate(arena.comb32_objs):
        if b is None:
          continue
        iv = int(b)
        if iv != 0:
          init_stmts.append(f"        comb32.ptr[{aidx}] = {iv}U;")
      for aidx, b in enumerate(arena.ff64_objs):
        if b is None:
          continue
        iv = int(b)
        if iv != 0:
          init_stmts.append(f"        ff64In.ptr[{aidx}] = {iv}ULL; ff64Out.ptr[{aidx}] = {iv}ULL;")
      for aidx, b in enumerate(arena.comb64_objs):
        if b is None:
          continue
        iv = int(b)
        if iv != 0:
          init_stmts.append(f"        comb64.ptr[{aidx}] = {iv}ULL;")
      for sidx, b in enumerate(builder.signal_list):
        iv = int(b)
        if iv == 0:
          continue
        nw = (int(b.nbits) + 63) // 64
        if nw > 1:
          for w in range(nw):
            wv = (iv >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
            if wv != 0:
              init_stmts.append(
                  f"        storage[{sidx}].big_val[{w}] = {wv}ULL; "
                  f"storage[{sidx}].big_next[{w}] = {wv}ULL;"
              )
        elif arena.loc.get(id(b)) is None:
          init_stmts.append(
              f"        storage[{sidx}].val = {iv}ULL; storage[{sidx}].next = {iv}ULL;"
          )

      cc_lines = [
          "// Auto-generated standalone C++17 RTL model (sim_cpp v2 arena).",
          '#include "rv64gc_core_simcpp.hh"',
          _standalone_bits_abi_header(),
          f"namespace {ns_name} {{",
          "using namespace pymtl3_standalone;",
          "\n".join(builder.static_decls),
          "\n\n".join(builder.func_defs),
          f"static int _eval_comb_all({ARENA_SIG}) {{",
          "    (void)F32I;(void)F32O;(void)C32;(void)F64I;(void)F64O;(void)C64;(void)S;",
          up_body,
          "    return 0;",
          "}",
          f"static void _tick_ff_all({ARENA_SIG}) {{",
          "    (void)F32I;(void)F32O;(void)C32;(void)F64I;(void)F64O;(void)C64;(void)S;",
          ff_body,
          "}",
          f"static const uint32_t kSignalNbits[{max(1, num_signals)}] = {{ {nbits_init_str or '1'} }};",
          "struct _SlotBind { uint32_t sidx; uint32_t aidx; uint8_t reg; };",
          f"static const _SlotBind kSlotBinds[{max(1, num_slot_binds)}] = {{ {slot_binds_init} }};",
          f"struct {model_cls}::Impl {{",
          "    AlignedArena<uint32_t> ff32In, ff32Out, comb32;",
          "    AlignedArena<uint64_t> ff64In, ff64Out, comb64;",
          "    std::vector<CppBitsObject> storage;",
          "    std::vector<CppBitsObject*> slots;",
          "    std::vector<std::vector<uint64_t>> widePool;",
          "    Impl() {",
          f"        ff32In.init({len(arena.ff32_objs)}); ff32Out.init({len(arena.ff32_objs)}); comb32.init({len(arena.comb32_objs)});",
          f"        ff64In.init({len(arena.ff64_objs)}); ff64Out.init({len(arena.ff64_objs)}); comb64.init({len(arena.comb64_objs)});",
          f"        constexpr size_t N = {num_signals};",
          "        storage.resize(N); slots.resize(N); widePool.reserve(N);",
          "        for (size_t i = 0; i < N; ++i) {",
          "            uint32_t nb = kSignalNbits[i], nw = (nb + 63U) / 64U;",
          "            storage[i] = {nb, nw, 0, 0, nullptr, nullptr};",
          "            if (nw > 1) {",
          "                widePool.emplace_back(2 * nw, 0ULL);",
          "                storage[i].big_val = widePool.back().data();",
          "                storage[i].big_next = widePool.back().data() + nw;",
          "            }",
          "            slots[i] = &storage[i];",
          "        }",
          f"        for (size_t i = 0; i < {num_slot_binds}U; ++i) {{",
          "            const auto& sb = kSlotBinds[i];",
          "            switch (sb.reg) {",
          "                case 0: storage[sb.sidx].big_val = reinterpret_cast<uint64_t*>(&ff32In.ptr[sb.aidx]); storage[sb.sidx].big_next = reinterpret_cast<uint64_t*>(&ff32Out.ptr[sb.aidx]); break;",
          "                case 1: storage[sb.sidx].big_val = reinterpret_cast<uint64_t*>(&comb32.ptr[sb.aidx]); storage[sb.sidx].big_next = reinterpret_cast<uint64_t*>(&comb32.ptr[sb.aidx]); break;",
          "                case 2: storage[sb.sidx].big_val = &ff64In.ptr[sb.aidx]; storage[sb.sidx].big_next = &ff64Out.ptr[sb.aidx]; break;",
          "                case 3: storage[sb.sidx].big_val = &comb64.ptr[sb.aidx]; storage[sb.sidx].big_next = &comb64.ptr[sb.aidx]; break;",
          "                default: break;",
          "            }",
          "        }",
          "\n".join(init_stmts),
          "    }",
          "};",
          f"{model_cls}::{model_cls}() : impl_(std::make_unique<Impl>()) {{}}",
          f"{model_cls}::~{model_cls}() = default;",
          f"int {model_cls}::evalComb() {{ return _eval_comb_all(impl_->ff32In.ptr, impl_->ff32Out.ptr, impl_->comb32.ptr, impl_->ff64In.ptr, impl_->ff64Out.ptr, impl_->comb64.ptr, impl_->slots.data()); }}",
          f"void {model_cls}::tickFf() {{ _tick_ff_all(impl_->ff32In.ptr, impl_->ff32Out.ptr, impl_->comb32.ptr, impl_->ff64In.ptr, impl_->ff64Out.ptr, impl_->comb64.ptr, impl_->slots.data()); }}",
          f"uint64_t {model_cls}::readU64(size_t slot) const {{ return bits_read_u64(impl_->slots[slot]); }}",
          f"void {model_cls}::writeU64(size_t slot, uint64_t val) {{ bits_write_u64(impl_->slots[slot], val); }}",
          f"}} // namespace {ns_name}",
          "",
      ]
      abi_ver = "v2-arena"
    else:
      # ----------------------------------------------------------------
      # sim_cpp ABI v1 (yo-experimental-sim, PR #298)
      # ----------------------------------------------------------------
      builder = CppKernelBuilder(top, signal_object_mapping)

      def lower_ir_v1(ir_items):
        calls = []
        for item in ir_items:
          kind = item[0]
          if kind == "blk":
            blk = item[1]
            c_fn = builder.try_compile_block(blk, is_ff=False)
            if c_fn is None:
              raise RuntimeError(
                  f"sim_cpp v1 export failed on @update '{blk.__name__}': "
                  f"{builder.failed_blks.get(blk)}"
              )
            calls.append((c_fn, False))
          elif kind == "net":
            _, blk, writer, readers = item
            copies = _extract_native_net_copies(
                writer, readers, signal_object_mapping, CppBitsCls
            )
            if copies:
              calls.append((builder.emit_net_copy_fn(copies), False))
          elif kind == "scc":
            _, sub_ir, watch_vars, _err = item
            sub_calls = lower_ir_v1(sub_ir)
            wbits, wseen = [], set()
            for var in watch_vars:
              lv, lo, _hi = _resolve_live_signal(var, signal_object_mapping)
              if isinstance(lv, CppBitsCls) and lo is None and id(lv) not in wseen:
                wseen.add(id(lv)); wbits.append(lv)
              elif is_bitstruct_inst(lv) and lo is None:
                for lf in _flatten_bitstruct_leaves(lv, CppBitsCls):
                  if id(lf) not in wseen:
                    wseen.add(id(lf)); wbits.append(lf)
            calls.append((builder.emit_scc_fn([fn for fn, _ in sub_calls], wbits), True))
        return calls

      up_calls = lower_ir_v1(top._sched.cpp_update_ir)
      ff_calls = []
      for blk in top._sched.schedule_ff:
        c_fn = builder.try_compile_block(blk, is_ff=True)
        if c_fn is None:
          raise RuntimeError(
              f"sim_cpp v1 export failed on @update_ff '{blk.__name__}': "
              f"{builder.failed_blks.get(blk)}"
          )
        ff_calls.append((c_fn, False))
      if flip_bits:
        ff_calls.append((builder.emit_flip_all_fn(flip_bits), False))

      port_slots = _register_core_ports(top, builder, CppBitsCls)
      num_signals = len(builder.signal_list)
      nbits_init_str = ", ".join(str(int(b.nbits)) for b in builder.signal_list)
      up_body = "\n".join(
          f"    if ({fn}(S)) return 1;" if r else f"    {fn}(S);"
          for fn, r in up_calls
      )
      ff_body = "\n".join(f"    {fn}(S);" for fn, _ in ff_calls)

      v1_init_stmts = []
      for sidx, b in enumerate(builder.signal_list):
        iv = int(b)
        if iv == 0:
          continue
        nw = (int(b.nbits) + 63) // 64
        if nw == 1:
          v1_init_stmts.append(
              f"        storage[{sidx}].val = {iv}ULL; storage[{sidx}].next = {iv}ULL;"
          )
        else:
          for w in range(nw):
            wv = (iv >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
            if wv != 0:
              v1_init_stmts.append(
                  f"        storage[{sidx}].big_val[{w}] = {wv}ULL; "
                  f"storage[{sidx}].big_next[{w}] = {wv}ULL;"
              )

      cc_lines = [
          "// Auto-generated standalone C++17 RTL model (sim_cpp v1).",
          '#include "rv64gc_core_simcpp.hh"',
          _standalone_bits_abi_header(),
          f"namespace {ns_name} {{",
          "using namespace pymtl3_standalone;",
          "\n".join(builder.static_decls),
          "\n\n".join(builder.func_defs),
          "static int _eval_comb_all(CppBitsObject** __restrict S) {",
          up_body or "    (void)S;",
          "    return 0;",
          "}",
          "static void _tick_ff_all(CppBitsObject** __restrict S) {",
          ff_body or "    (void)S;",
          "}",
          f"static constexpr uint32_t kSignalNbits[{max(1, num_signals)}] = {{ {nbits_init_str or '1'} }};",
          f"struct {model_cls}::Impl {{",
          "    std::vector<CppBitsObject> storage;",
          "    std::vector<CppBitsObject*> slots;",
          "    std::vector<std::vector<uint64_t>> widePool;",
          "    Impl() {",
          f"        constexpr size_t N = {num_signals};",
          "        storage.resize(N); slots.resize(N); widePool.reserve(N);",
          "        for (size_t i = 0; i < N; ++i) {",
          "            uint32_t nb = kSignalNbits[i], nw = (nb + 63U) / 64U;",
          "            storage[i] = {nb, nw, 0, 0, nullptr, nullptr};",
          "            if (nw > 1) {",
          "                widePool.emplace_back(2 * nw, 0ULL);",
          "                storage[i].big_val = widePool.back().data();",
          "                storage[i].big_next = widePool.back().data() + nw;",
          "            }",
          "            slots[i] = &storage[i];",
          "        }",
          "\n".join(v1_init_stmts),
          "    }",
          "};",
          f"{model_cls}::{model_cls}() : impl_(std::make_unique<Impl>()) {{}}",
          f"{model_cls}::~{model_cls}() = default;",
          f"int {model_cls}::evalComb() {{ return _eval_comb_all(impl_->slots.data()); }}",
          f"void {model_cls}::tickFf() {{ _tick_ff_all(impl_->slots.data()); }}",
          f"uint64_t {model_cls}::readU64(size_t slot) const {{ return bits_read_u64(impl_->slots[slot]); }}",
          f"void {model_cls}::writeU64(size_t slot, uint64_t val) {{ bits_write_u64(impl_->slots[slot], val); }}",
          f"}} // namespace {ns_name}",
          "",
      ]
      abi_ver = "v1-inline"

    with open(header_path, "w", encoding="utf-8") as f:
      f.write(_emit_header(ns_name, model_cls))
    with open(source_path, "w", encoding="utf-8") as f:
      f.write("\n".join(cc_lines))
    with open(ports_path, "w", encoding="utf-8") as f:
      f.write(_emit_ports_header(port_slots))

    return ExportedCoreResult(
        core=spec.name,
        header_path=header_path,
        source_path=source_path,
        ports_header_path=ports_path,
        num_signals=num_signals,
        compiled_blocks=len(builder.compiled_blks),
        abi_version=abi_ver,
        port_slots=port_slots,
    )
  finally:
    top.unlock_simulation()


def _source_fingerprint(core: str = DEFAULT_CORE) -> str:
  """Compute a SHA-256 fingerprint of shared RTL, *core* sources, and C++ SoC."""
  spec = get_core_spec(core)
  pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
  files: List[str] = []

  # All shared RTL subunit sources under pymtl3_core/
  for sub in ( "isa", "units", "structures" ):
    sub_dir = os.path.join( pkg_root, sub )
    if not os.path.isdir( sub_dir ):
      continue
    for root, _dirs, fnames in os.walk( sub_dir ):
      for fn in sorted( fnames ):
        if fn.endswith( ".py" ):
          files.append( os.path.join( root, fn ) )

  # Selected core implementation sources + core interface/registry
  files.extend(spec.source_files())
  files.extend([
      os.path.join(pkg_root, "cores", "interface.py"),
      os.path.join(pkg_root, "cores", "registry.py"),
      os.path.join(pkg_root, "sim", "cpp_exporter.py"),
      os.path.join(pkg_root, "sim", "cpp_soc", "soc_main.cc"),
  ])

  h = hashlib.sha256()
  h.update(f"core={spec.name}\n".encode("utf-8"))
  for path in sorted(set(files)):
    h.update(path.encode("utf-8"))
    with open(path, "rb") as f:
      h.update(f.read())
  # Include installed PyMTL3 sim_cpp pass files so switching PyMTL3 branches
  # (e.g. v1 vs v2 arena ABI) automatically invalidates the cache.
  try:
    import pymtl3.passes.sim_cpp.CppCodegen as _cg
    cg_path = os.path.abspath(_cg.__file__)
    h.update(cg_path.encode("utf-8"))
    with open(cg_path, "rb") as f:
      h.update(f.read())
  except Exception:
    pass
  return h.hexdigest()[:16]


def build_standalone_cpp_binary(
    core: str = DEFAULT_CORE,
    build_dir: Optional[str] = None,
    force_rebuild: bool = False,
) -> str:
  """Translate registered *core* via `sim_cpp` and build `pymtl3_core_sim`.

  Automatically spawns a subprocess with `PYMTL_CPP_BITS=1` if the current
  Python process did not import `pymtl3` with `PYMTL_CPP_BITS=1`.
  Each core caches its exported C++17 model and binary under
  `build/cpp_standalone/<core>/` by default.
  Returns the absolute path to the compiled native binary.
  """
  spec = get_core_spec(core)
  repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
  if build_dir is None:
    cache_override = os.environ.get("PYMTL3_CORE_CACHE_DIR")
    if cache_override:
      build_dir = os.path.join(cache_override, "cpp_standalone", spec.name)
    elif os.path.isdir(os.path.join(repo_root, ".git")):
      build_dir = os.path.join(repo_root, "build", "cpp_standalone", spec.name)
    else:
      build_dir = os.path.join(
        os.path.expanduser("~"), ".cache", "pymtl3-core", "cpp_standalone", spec.name
      )
  os.makedirs(build_dir, exist_ok=True)

  fp = _source_fingerprint(core=spec.name)
  stamp_path = os.path.join(build_dir, "build.stamp")
  bin_path = os.path.join(build_dir, "pymtl3_core_sim")

  if not force_rebuild and os.path.isfile(bin_path) and os.path.isfile(stamp_path):
    with open(stamp_path, "r", encoding="utf-8") as f:
      if f.read().strip() == fp:
        return bin_path

  # Step 1: Export C++17 RTL model (always verify live CppBits is active,
  # spawning a clean PYMTL_CPP_BITS=1 subprocess otherwise).
  can_inproc = False
  if os.environ.get("PYMTL_CPP_BITS") == "1":
    try:
      from pymtl3.datatypes import Bits1 as _LiveBits1
      from pymtl3.datatypes._cpp_ext import load_cpp_ext
      can_inproc = issubclass(_LiveBits1, load_cpp_ext().Bits)
    except Exception:
      can_inproc = False
  if can_inproc:
    export_core_to_cpp(build_dir, core=spec.name)
  else:
    env = dict(os.environ)
    env["PYMTL_CPP_BITS"] = "1"
    py_path = env.get("PYTHONPATH", "")
    if repo_root not in py_path.split(os.pathsep):
      env["PYTHONPATH"] = repo_root + (os.pathsep + py_path if py_path else "")
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"from pymtl3_core.sim.cpp_exporter import export_core_to_cpp; "
            f"export_core_to_cpp({build_dir!r}, core={spec.name!r})",
        ],
        env=env,
        check=True,
    )

  # Step 2: Compile exported RTL + C++17 SoC driver with -O3
  cxx = shutil.which("clang++") or shutil.which("g++")
  if cxx is None:
    raise RuntimeError("No C++17 compiler (clang++ or g++) found in PATH")

  soc_main = os.path.join(
      os.path.dirname(os.path.abspath(__file__)), "cpp_soc", "soc_main.cc"
  )
  core_cc = os.path.join(build_dir, "rv64gc_core_simcpp.cc")

  cmd = [
      cxx,
      "-std=c++17",
      "-O3",
      "-I",
      build_dir,
      core_cc,
      soc_main,
      "-o",
      bin_path,
  ]
  subprocess.run(cmd, check=True)

  with open(stamp_path, "w", encoding="utf-8") as f:
    f.write(fp + "\n")

  return bin_path
