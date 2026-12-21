# User Guide & New Core Plug-In Handbook

This guide provides step-by-step instructions to set up your environment, run
the multi-core verification suites, boot an unmodified upstream RISC-V 64-bit
General-Purpose plus Compressed (RV64GC) Linux kernel on any built-in Central
Processing Unit (CPU) core (`fsm`, `in-order`, configurable 5-wide out-of-order
(OOO) `ooo`, or flagship 10-wide RV64GCV super-core `hp_ooo`), run the
performance, 512-bit RISC-V Vector 1.0 (RVV 1.0), and simulation-speed
benchmarks, and **plug in your own custom PyMTL3 Register-Transfer Level (RTL)
processor core** while reusing 100% of the shared verification and Linux boot
infrastructure.

---

## 1. Prerequisites

### Required Software
- **Python 3.9+** (tested with Python 3.10)
- **PyMTL3** with experimental `sim_cpp` and `sim_rust` passes (from branch
  `yo-experimental-sim` / Pull Request #298 or newer, e.g.,
  `https://github.com/pymtl/pymtl3/tree/yo-experimental-sim`)
- **C++17 compiler** (`clang++` on macOS or `g++` on Linux) for `sim_cpp` and
  the standalone C++17 Linux simulator binary
- **Rust toolchain (`rustc` and `cargo`)** if building or using PyMTL3's
  `sim_rust` Rust/Cranelift Just-In-Time (JIT) extension (`pymtl3._rust`)
- **pytest** (`pip install pytest`)

### Optional Software (for bare-metal RISC-V assembly/C tests & benchmarks)
- **LLVM `clang`, `ld.lld`, and `llvm-objcopy`** with the `riscv64` backend
  (standard in Homebrew `llvm` + `lld` on macOS or distribution `clang` +
  `lld` on Linux). Subunit tests that do not compile bare-metal Executable and
  Linkable Format (ELF) binaries—along with
  `test_zero_python_fallback_compilation` and Linux boot tests—run without
  LLVM. Bare-metal assembly/C tests and `scripts/run_benchmarks.py` require
  `clang`, `ld.lld`, and `llvm-objcopy` on `PATH`.

---

## 2. Environment Setup

Clone this repository alongside your PyMTL3 checkout (or install PyMTL3 into
your virtual environment):

```bash
git clone https://github.com/pymtl/pymtl3-core.git
cd pymtl3-core

# Point PYTHONPATH to PyMTL3 (with sim_cpp and sim_rust built) and this repo:
export PYMTL3_DIR=/path/to/pymtl3
export PYTHONPATH="$PYMTL3_DIR:$(pwd)"

# On macOS with Homebrew LLVM 22 (for RISC-V bare-metal tests & benchmarks):
export PATH="/opt/homebrew/opt/llvm@22/bin:/opt/homebrew/opt/lld@22/bin:$PATH"
```

If you have not yet built PyMTL3's native simulation extensions inside
`$PYMTL3_DIR`:

```bash
# Build PyMTL3's C++17 simulation extension (sim_cpp)
python "$PYMTL3_DIR/pymtl3/passes/sim_cpp/build.py"

# Build/install PyMTL3's Rust + Cranelift JIT extension (sim_rust, requires cargo)
pip install -e "$PYMTL3_DIR"
```

Verify that both `sim_cpp` and `sim_rust` compile all four built-in cores with
**zero Python fallback blocks**:

```bash
PYMTL_CPP_BITS=1 python -c "
from pymtl3.passes.sim_cpp import CppCompiledPassGroup
from pymtl3_core.cores import list_cores, create_core
for name in list_cores():
    dut = create_core(name)
    dut.elaborate()
    dut.apply(CppCompiledPassGroup())
    print(name, 'sim_cpp:', dut._sim.cpp_stats)
    assert dut._sim.cpp_stats['python_blocks'] == 0
"

python -c "
from pymtl3.passes.sim_rust import RustCompiledPassGroup
from pymtl3_core.cores import list_cores, create_core
for name in list_cores():
    dut = create_core(name)
    dut.elaborate()
    dut.apply(RustCompiledPassGroup())
    print(name, 'sim_rust:', dut._sim.rust_stats)
    assert dut._sim.rust_stats['python_blocks'] == 0
"
```

---

## 3. Fetching Upstream Linux Boot Images

Upstream third-party binaries are **not** committed to Git. Download official
OpenSBI v1.9, unmodified Alpine Linux 7.3.9 Long-Term Support (LTS) (`Image`),
and assemble an uncompressed BusyBox 1.38.0 `initramfs.cpio` into `./images/`
(gitignored, verified with pinned Secure Hash Algorithm 256-bit (SHA-256)
checksums):

```bash
python scripts/fetch_linux_images.py
```

---

## 4. Running the Verification Test Suite

Run all **431 tests** (427 default active with `./images/`, 4 opt-in full Linux
userspace poweroff tests) across all four built-in cores (`fsm`, `in-order`,
`ooo`, `hp_ooo`):

```bash
# Full verification suite across all registered cores
pytest -v

# Target a single core (plus shared subunit/SoC tests)
pytest -v --core fsm
pytest -v --core in-order
pytest -v --core ooo
pytest -v --core hp_ooo

# Run core-specific microarchitecture & RVV 1.0 verification suites directly
pytest -v tests/test_inorder_microarch.py
pytest -v tests/test_ooo_microarch.py
pytest -v tests/test_hp_ooo_microarch.py

# Include the opt-in full BusyBox userspace + poweroff tests
RUN_FULL_LINUX_BOOT=1 pytest -v tests/test_linux_boot.py

# Inspect ECE 4750 / Batten-style cycle-by-cycle line traces on any core
pytest pymtl3_core/cores/rv64/hp_ooo/test/HpOooProc_test.py -k "test_csr and basic" -s
```

See [Verification Report](verification.md) for the complete module-by-module
test matrix and [Line Tracing Guide](line_tracing.md) for ECE 4750 line-trace
examples across `fsm`, `in-order`, and `ooo`.

---

## 5. Booting Linux on Any Core & Backend

List all registered cores:

```bash
python scripts/boot_linux.py --list-cores
```

### 5.1 Fast Full Linux Boot via Standalone `sim_cpp` C++17 Binary (Recommended)

`boot_linux.py` translates the selected core (`--core fsm`, `--core in-order`,
`--core ooo`, or `--core hp_ooo`) via PyMTL3's `sim_cpp` pass into a SHA-256
cached zero-Python C++17 binary under `build/cpp_standalone/<core>/` and boots
OpenSBI + Linux + BusyBox to clean `poweroff -f`:

```bash
# Fastest wall-clock boot: in-order (740M cycles, ~2m 32s at 4.86 Mcycles/s)
python scripts/boot_linux.py \
  --core in-order \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 1000000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"

# Fewest simulated cycles: 5-wide ooo (466M cycles, ~4m 49s at 1.62 Mcycles/s)
python scripts/boot_linux.py \
  --core ooo \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 700000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"

# Highest raw cycle rate: fsm (1.87B cycles, ~3m 43s at 8.39 Mcycles/s)
python scripts/boot_linux.py \
  --core fsm \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 2200000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"
```

To boot into an interactive/scripted BusyBox shell prompt, remove
`pymtl_autotest` from `--bootargs` and pass `--stdin-after` and `--stdin-text`:

```bash
python scripts/boot_linux.py \
  --core in-order \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 1000000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000" \
  --stdin-after "/ #" \
  --stdin-text $'uname -a\ncat /proc/cpuinfo\npoweroff -f\n'
```

### 5.2 Booting Directly Inside PyMTL3 (`sim_rust`, `sim_cpp`, and Pure Python)

```bash
# PyMTL3 Rust / Cranelift JIT (sim_rust)
python scripts/boot_linux.py --core ooo --backend rust_compiled \
  --dram-mb 128 --max-cycles 1000000 --stop-on "Boot HART MEDELEG"

# PyMTL3 In-Process C++17 (sim_cpp; requires PYMTL_CPP_BITS=1)
PYMTL_CPP_BITS=1 python scripts/boot_linux.py --core in-order --backend cpp_compiled \
  --dram-mb 128 --max-cycles 1000000 --stop-on "Boot HART MEDELEG"

# Native Pure-Python PyMTL3 (DefaultPassGroup; supports --linetrace)
PYMTL_BITS=1 python scripts/boot_linux.py --core fsm --backend python \
  --dram-mb 128 --max-cycles 200000 --stop-on "OpenSBI"
```

---

## 6. Running Core Performance & Simulation-Speed Benchmarks

Run the complete bare-metal RV64GC benchmark suite (`dhrystone`, `coremark`,
`matmul`, `qsort`, `daxpy`, `ilp_alu`) and 6-backend simulation throughput
comparison across all registered cores:

```bash
# Benchmark all four cores and write JavaScript Object Notation (JSON) results
python scripts/run_benchmarks.py --json-out build/benchmark_results.json

# Run the 8-kernel Super-Core & 512-bit RVV 1.0 PassMark-proxy benchmark suite
python scripts/run_supercore_benchmarks.py --json-out build/supercore_benchmarks.json

# Benchmark a subset of cores (or only core performance, skipping sim speed)
python scripts/run_benchmarks.py --cores fsm in-order ooo hp_ooo --skip-sim-speed
```

See [Benchmark Report](benchmarks.md) for complete methodology and measured
results.

---

## 7. Using Cores & Configurable `ooo` Width Programmatically

```python
from pymtl3_core.sim import run_simulation
from pymtl3_core.cores import OooProc

# Run any registered core by name ("fsm", "in-order", "ooo", "hp_ooo")
res = run_simulation(
    core="ooo",
    backend="rust_compiled",
    bios_path="images/fw_jump.bin",
    kernel_path="images/Image",
    initrd_path="images/initramfs.cpio",
    dram_size=128 * 1024 * 1024,
    max_cycles=500_000,
    stop_on_text="OpenSBI v1.9",
)
print(res.uart_output)

# Instantiate a custom-width OOO core directly (valid range: 1 <= width <= 8, default 5)
class Ooo4Wide(OooProc):
    def construct(s, default_reset_pc=0x00001000):
        super().construct(default_reset_pc=default_reset_pc, width=4)
```

To inspect the standalone C++17 translation generated by `sim_cpp` for any core:

```bash
PYMTL_CPP_BITS=1 python -c "
from pymtl3_core.sim import export_core_to_cpp
print(export_core_to_cpp('build/exported_core', core='ooo'))
"
```

---

## 8. Plugging In a New CPU Core Implementation

`pymtl3-core` is designed from the ground up so that **adding a new RV64GC
processor core requires zero changes to the System-on-Chip (SoC), simulation
backends, C++17 exporter, Linux boot runner, benchmark harness, or shared
verification suites**, and never breaks existing registered cores (`fsm`,
`in-order`, `ooo`, `hp_ooo`).

Follow these six steps to plug in a new core (for example, registry name
`my-core` implemented in Python package `pymtl3_core/cores/rv64/my_core/`, just
as `in-order` maps to `pymtl3_core/cores/rv64/inorder/`):

### Step 1 — Create Your Core Subpackage Under `pymtl3_core/cores/<xlen>/<name>/`

```text
pymtl3_core/cores/rv64/my_core/
├── __init__.py       # Exports MyCoreProc
├── MyCoreProc.py     # Top-level structural Component
├── MyCoreProcCtrl.py # Control logic
├── MyCoreProcDpath.py# Datapath composing pymtl3_core.units / structures
├── test/
│   └── MyCoreProc_test.py # Subclasses BaseProcTests
└── README.md         # Dedicated microarchitecture & feature documentation
```

Reuse the verified shared units from `pymtl3_core.units` and microarchitectural
structures from `pymtl3_core.structures`:
- `pymtl3_core.isa` (`pymtl3_core.isa.defs`) — Opcodes, Arithmetic Logic Unit
  (ALU) / Floating-Point Unit (FPU) ops, Control and Status Registers (CSRs),
  trap causes, Sv39 constants, `assemble()`, `disassemble_inst_tiny()`
- `pymtl3_core.units` — `IntAluMulDiv`, `RvcDecomp`, `InstDecode`, `ImmGen`,
  `Fpu`, `AmoAlu`, `LoadAlign`/`StoreAlign`/`AddrAlignCheck`,
  `IntRegFile`/`FpRegFile`, `Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw`, `CsrFile`
- `pymtl3_core.structures` — `BranchPred`, `L1ICache`, `FetchQueue`,
  `RenameTable`, `ReorderBuffer`, `StoreQueue`, `IssueQueue`

### Step 2 — Conform to the Standard Top-Level Port Contract

Your `Component` must accept `default_reset_pc=0x00001000` in `construct(s, ...)`
and declare the exact acyclic `val`/`rdy` 20-port contract enforced by
`pymtl3_core/cores/interface.py`:

```python
from pymtl3 import *
from pymtl3.stdlib.mem import mk_mem_msg
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

class MyCoreProc( Component ):
  def construct( s, default_reset_pc=0x00001000 ):
    req_t, resp_t = mk_mem_msg( 8, 64, 64 )

    # Acyclic val/rdy memory and Batten manager streams
    s.imem      = MasterIfcRTL( req_t, resp_t )
    s.dmem      = MasterIfcRTL( req_t, resp_t )
    s.mngr2proc = RecvIfcRTL( Bits64 )
    s.proc2mngr = SendIfcRTL( Bits64 )

    # Configuration and SoC interrupt / timer inputs
    s.core_id  = InPort( Bits64 )
    s.reset_pc = InPort( Bits64 )
    s.mtime    = InPort( Bits64 )
    s.meip     = InPort( Bits1 )
    s.seip     = InPort( Bits1 )
    s.mtip     = InPort( Bits1 )
    s.msip     = InPort( Bits1 )

    # Commit & architectural observability outputs
    s.commit_inst      = OutPort( Bits1 )
    s.commit_pc        = OutPort( Bits64 )
    s.commit_inst_bits = OutPort( Bits32 )
    s.pc_out           = OutPort( Bits64 )
    s.priv_out         = OutPort( Bits2 )
    s.minstret_out     = OutPort( Bits64 )
    s.mcycle_out       = OutPort( Bits64 )
    s.stats_en         = OutPort( Bits1 )
    s.halted           = OutPort( Bits1 )
```

To guarantee **zero Python fallback blocks** (`python_blocks == 0`) under both
`CppCompiledPassGroup` and `RustCompiledPassGroup`, follow the RTL rules in
[AGENTS.md](../AGENTS.md):
- Explicit bitwidths (`<= 64` bits) and sized literals (`b1(0)`, `b64(0)`)
  everywhere inside `@update` and `@update_ff` blocks.
- Assign default values to every wire written inside an `@update` block at the
  top of the block.
- Keep combinational paths across submodules acyclic (for example, isolate
  `imem.req.val` / `dmem.req.val` from `req.rdy` and `resp.val`).

### Step 3 — Register the Core in `pymtl3_core/cores/registry.py` (or via `entry_points`)

Add one `register_core(...)` entry in `pymtl3_core/cores/registry.py` (and export
the class in `pymtl3_core/cores/rv64/__init__.py` and `pymtl3_core/cores/__init__.py`),
or publish it from an external pip package using
`[project.entry-points."pymtl3_core.cores"]`:

```python
from pymtl3_core.cores.rv64.my_core import MyCoreProc

register_core(
    CoreSpec(
        name="my-core",
        core_cls=MyCoreProc,
        microarch="custom RV64GC microarchitecture",
        description="Short description of my-core.",
        xlen=64,
        isa="rv64gc",
    )
)
```

Verify registration immediately:

```bash
pymtl3-core-boot --list-cores
```

### Step 4 — Pass the Entire Shared Verification Suite Automatically

Because `tests/conftest.py` dynamically discovers every core from `registry.py`,
your core is immediately wired into all shared tests—interface contract,
privileged modes, Sv39 Memory Management Unit (MMU), atomics, interrupts,
zero-fallback compilation, 6-backend bit-exact equivalence, and OpenSBI/Linux
boot:

```bash
# Verify your new core in isolation first
pytest -v --core my-core

# Then verify ALL cores together to guarantee zero regressions on existing cores
pytest -v
```

### Step 5 — Add Co-Located Processor Tests & Core README

Create `pymtl3_core/cores/rv64/my_core/test/MyCoreProc_test.py` subclassing
`BaseProcTests` plus any microarchitecture-specific tests, and document its
architecture and features in `pymtl3_core/cores/rv64/my_core/README.md`.

### Step 6 — Boot Unmodified Linux & Benchmark Against Existing Cores

With zero extra plumbing, your core automatically supports `boot_linux.py` and
`run_benchmarks.py`:

```bash
# Boot unmodified OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox on your new core
python scripts/boot_linux.py \
  --core my-core \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 2200000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"

# Compare bare-metal Instructions Per Cycle (IPC) & 6-backend simulation speed side-by-side
python scripts/run_benchmarks.py --cores fsm in-order ooo hp_ooo my-core
```
