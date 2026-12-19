# User Guide

This guide provides step-by-step instructions to set up your environment, run
the verification test suite, inspect and translate the PyMTL3
Register-Transfer Level (RTL) RISC-V 64-bit General-Purpose plus Compressed
(RV64GC) processor core to C++17 or Rust, and boot an unmodified upstream
RISC-V 64-bit Linux kernel.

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

### Optional Software (for compiling bare-metal RISC-V assembly/C unit tests)
- **LLVM `clang`, `ld.lld`, and `llvm-objcopy`** with the `riscv64` backend
  (standard in Homebrew `llvm` + `lld` on macOS or distribution `clang` +
  `lld` on Linux). Subunit tests that do not compile bare-metal Executable and
  Linkable Format (ELF) binaries—along with
  `test_zero_python_fallback_compilation` and Linux boot tests—run without
  LLVM. Bare-metal assembly/C tests (`tests/test_privileged_and_mmu.py` except
  zero-fallback compilation, and `tests/test_backends_equivalence.py`)
  automatically skip if `clang`, `ld.lld`, or `llvm-objcopy` is absent.

---

## 2. Environment Setup

Clone this repository alongside your PyMTL3 checkout (or install PyMTL3 into
your virtual environment):

```bash
git clone https://github.com/moyang/pymtl3-rv64gc-core-linux.git
cd pymtl3-rv64gc-core-linux

# Point PYTHONPATH to PyMTL3 (with sim_cpp and sim_rust built) and this repo:
export PYMTL3_DIR=/path/to/pymtl3
export PYTHONPATH="$PYMTL3_DIR:$(pwd)"
```

If you have not yet built PyMTL3's native simulation extensions inside
`$PYMTL3_DIR`:

```bash
# Build PyMTL3's C++17 simulation extension (sim_cpp)
python "$PYMTL3_DIR/pymtl3/passes/sim_cpp/build.py"

# Build/install PyMTL3's Rust + Cranelift JIT extension (sim_rust, requires cargo)
pip install -e "$PYMTL3_DIR"
```

Verify that both `sim_cpp` and `sim_rust` compile `RV64GCLinuxCoreRTL` with
**zero Python fallback blocks**:

```bash
PYMTL_CPP_BITS=1 python -c "
from pymtl3.passes.sim_cpp import CppCompiledPassGroup
from rv64gc_linux.rtl import RV64GCLinuxCoreRTL
dut = RV64GCLinuxCoreRTL()
dut.elaborate()
dut.apply(CppCompiledPassGroup())
print('sim_cpp stats:', dut._sim.cpp_stats)
assert dut._sim.cpp_stats['python_blocks'] == 0
"

python -c "
from pymtl3.passes.sim_rust import RustCompiledPassGroup
from rv64gc_linux.rtl import RV64GCLinuxCoreRTL
dut = RV64GCLinuxCoreRTL()
dut.elaborate()
dut.apply(RustCompiledPassGroup())
print('sim_rust stats:', dut._sim.rust_stats)
assert dut._sim.rust_stats['python_blocks'] == 0
"
```

---

## 3. Fetching Linux Images (Recommended Before Running `pytest`)

Upstream third-party binaries are **not** stored in Git. Download official
OpenSBI v1.9, an unmodified RISC-V 64-bit Linux kernel (`Image`), and assemble
an uncompressed BusyBox `initramfs.cpio` into `./images/` (gitignored, verified
against pinned Secure Hash Algorithm 256-bit (SHA-256) checksums):

```bash
python scripts/fetch_linux_images.py
```

This creates:
- `images/fw_jump.bin` — Official OpenSBI v1.9 (`generic` platform,
  `BSD-2-Clause` License)
- `images/Image` — Unmodified Alpine Linux 7.3.9 Long-Term Support (LTS)
  RISC-V 64-bit kernel (`GPL-2.0-only` License)
- `images/initramfs.cpio` — Uncompressed BusyBox 1.38.0 static root filesystem
  (`GPL-2.0-only` License; statically linked with `musl` libc under the MIT
  License)

---

## 4. Running the Verification Test Suite

Run all unit, Sv39 Memory Management Unit (MMU), privileged-architecture,
peripheral, six-backend differential equivalence, and Linux boot tests:

```bash
pytest -v
```

> **Note on Linux Boot Tests and `--core` Selection**: Running
> `python scripts/fetch_linux_images.py` first enables the two default Linux
> boot tests in `tests/test_linux_boot.py` (`32 passed, 1 skipped`). Without
> `./images/`, those tests skip cleanly (`30 passed, 3 skipped`). Set
> `RUN_FULL_LINUX_BOOT=1` to also run the ~4-minute full BusyBox userspace and
> `poweroff -f` test (`33 passed`). All core-level tests automatically
> parametrize over every registered CPU core in `rv64gc_linux/cores/registry.py`,
> or can target a single core via `pytest -v --core fsm`.

This executes:
- `tests/test_alu_mul_div.py` — RV64I + RV64M arithmetic, high-half multiply,
  and division/remainder edge cases
- `tests/test_rvc_decompressor.py` — RV64C Quadrant 0/1/2 expansion and
  illegal encoding detection
- `tests/test_fpu.py` — IEEE-754 binary32/binary64 Floating-Point Unit (FPU)
  arithmetic, NaN-boxing, conversions, iterative `FDIV`/`FSQRT`, fused
  multiply-add cancellation, and round-down zero sign
- `tests/test_tlb.py` — `Sv39TlbRTL` 4 KiB, 2 MiB, 1 GiB, Address Space
  Identifier (ASID), Global bit, in-place superpage overwrite, and single-cycle
  `SFENCE.VMA` flush tests
- `tests/test_peripherals.py` — Core-Local Interruptor (CLINT), SiFive
  Platform-Level Interrupt Controller (PLIC), NS16550A Universal Asynchronous
  Receiver-Transmitter (UART) (including loopback), BootROM, and Flattened
  Device Tree (FDT v17) Device Tree Blob (DTB) structural tests
- `tests/test_core_registry.py` — Pluggable core registry lookup, duplicate
  guards, and hardware interface contract validation (`validate_core_interface`)
- `tests/test_privileged_and_mmu.py` — Machine/Supervisor/User (`M`/`S`/`U`)
  transitions, Control and Status Register (CSR) privilege and
  Write-Any-Read-Legal (WARL) rules, Sv39 4K/2M/1G + `SUM`/`MXR`/`MPRV`/`A`/`D`
  faults, page-straddling 32-bit fetch, lazy FPU trapping, RV64A Load-Reserved
  (`LR`), Store-Conditional (`SC`), and Atomic Memory Operations (`AMO`),
  misaligned accesses, CLINT/PLIC interrupts + `WFI`, interrupt priority, and
  zero Python fallback compilation assertions
- `tests/test_backends_equivalence.py` — Runs a full M/S/U Sv39 Micro-Operating
  System (Micro-OS) across all **six backends** (`python`, `cpp_sim`,
  `cpp_compiled`, `rust_sim`, `rust_compiled`, `cpp_standalone`) and asserts
  identical cycle count, retired instruction count, final Program Counter (PC),
  final privilege mode, and UART output (plus `stop_on_text` and `stdin_after`
  parity)
- `tests/test_linux_boot.py` — Cross-checks real OpenSBI v1.9 early boot
  bit-for-bit across four backends (`python`, `rust_compiled`, `cpp_compiled`,
  `cpp_standalone`), boots OpenSBI v1.9 + Linux 7.3.9 LTS through Sv39 MMU
  setup, and provides the opt-in `RUN_FULL_LINUX_BOOT=1` full userspace
  poweroff test

---

## 5. Booting Linux on All Supported Backends

### 5.1 Fast Full Linux Boot via Standalone `sim_cpp` C++17 Binary (Recommended)

List all registered CPU core implementations with:

```bash
python scripts/boot_linux.py --list-cores
```

Translates the selected core (`--core fsm` by default) to standalone C++17
using PyMTL3's `sim_cpp` pass (cached per core by SHA-256 fingerprint under
`build/cpp_standalone/<core>/`), links with the zero-Python C++17
System-on-Chip (SoC) driver, and boots OpenSBI + Linux + BusyBox at
**8.39 Mcycles/s**:

```bash
python scripts/boot_linux.py \
  --core fsm \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 2200000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"
```

To boot into an interactive BusyBox shell prompt (or send scripted commands
after the prompt appears), remove `pymtl_autotest` from `--bootargs` and pass
`--max-cycles 2200000000` along with `--stdin-after` and `--stdin-text`:

```bash
python scripts/boot_linux.py \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 2200000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000" \
  --stdin-after "/ #" \
  --stdin-text $'uname -a\npoweroff -f\n'
```

### 5.2 Booting with PyMTL3 Rust / Cranelift JIT (`sim_rust`)

Runs `RV64GCLinuxCoreRTL` compiled in-process with `RustCompiledPassGroup`
inside `LinuxSoCSystem`:

```bash
# Verify OpenSBI banner and early Linux boot directly under sim_rust
python scripts/boot_linux.py \
  --backend rust_compiled \
  --dram-mb 128 \
  --max-cycles 2000000 \
  --stop-on "Boot HART MEDELEG"
```

### 5.3 Booting with PyMTL3 In-Python C++17 (`sim_cpp`)

Both `cpp_sim` and `cpp_compiled` require `PYMTL_CPP_BITS=1` in the
environment before importing `pymtl3`:

```bash
PYMTL_CPP_BITS=1 python scripts/boot_linux.py \
  --backend cpp_compiled \
  --dram-mb 128 \
  --max-cycles 2000000 \
  --stop-on "Boot HART MEDELEG"
```

### 5.4 Booting Natively in Pure Python PyMTL3 (`DefaultPassGroup`)

Uses the exact same `LinuxSoCSystem` and boot images (set `PYMTL_BITS=1` to
force 100% pure-Python `Bits` with zero native extensions even when
`pymtl3._rust` is installed; supports `--linetrace` for cycle-by-cycle RTL
debugging):

```bash
PYMTL_BITS=1 python scripts/boot_linux.py \
  --backend python \
  --dram-mb 128 \
  --max-cycles 200000 \
  --stop-on "OpenSBI"
```

> **Performance Note**: Because pure Python `DefaultPassGroup` executes at
> several thousand cycles per second, booting a full distribution Linux kernel
> to userspace (~1.87 billion cycles) is impractical in pure Python. The
> recommended verification workflow is to cross-check early OpenSBI/Linux boot
> and the full M/S/U Sv39 Micro-OS across `python`, `rust_compiled`,
> `cpp_compiled`, and `cpp_standalone` for cycle-exact parity, and execute the
> full end-to-end Linux + BusyBox userspace boot on `cpp_standalone`.

---

## 6. Using Registered Cores Programmatically

```python
from rv64gc_linux.sim import run_simulation

# Supported backends:
#   "python", "rust_sim", "rust_compiled", "cpp_standalone",
#   and (with PYMTL_CPP_BITS=1 set before importing pymtl3) "cpp_sim", "cpp_compiled"
res = run_simulation(
    core="fsm",
    backend="rust_compiled",
    bios_path="images/fw_jump.bin",
    kernel_path="images/Image",
    initrd_path="images/initramfs.cpio",
    dram_size=128 * 1024 * 1024,
    max_cycles=1_000_000,
    stop_on_text="OpenSBI v1.9",
)
print(res.uart_output)
```

---

## 7. Exporting Standalone C++17 RTL Files Only

To inspect the generated C++17 translation of any registered core produced by
PyMTL3's `sim_cpp` pass:

```bash
PYMTL_CPP_BITS=1 python -c "
from rv64gc_linux.sim import export_core_to_cpp
res = export_core_to_cpp('build/exported_core', core='fsm')
print(res)
"
```

This writes `rv64gc_core_simcpp.hh`, `rv64gc_core_simcpp.cc`, and
`rv64gc_core_ports.hh` into `build/exported_core/`.

---

## 8. Adding a New CPU Core Implementation

To add a new microarchitecture (for example, a 5-stage in-order pipeline
`pipeline5` or a superscalar out-of-order core `ooo`) while reusing 100% of
the shared RTL subunits, QEMU `virt` SoC, six simulation backends, and
verification suite:

1. **Create a subpackage `rv64gc_linux/cores/<name>/`**:
   - Reuse shared functional units from `rv64gc_linux.rtl` (`defs`,
     `AluMulDivRTL`, `RvcDecompressorRTL`, `FpuRTL`, `Sv39TlbRTL`).
   - Implement a PyMTL3 `Component` accepting `default_reset_pc=0x00001000`
     and exposing all required ports defined in
     `rv64gc_linux/cores/interface.py` (`imem`, `dmem`, `core_id`, `reset_pc`,
     `mtime`, `meip`, `seip`, `mtip`, `msip`, `commit_inst`, `commit_pc`,
     `commit_inst_bits`, `pc_out`, `priv_out`, `minstret_out`, `mcycle_out`,
     `halted`).
2. **Register the core in `rv64gc_linux/cores/registry.py`**:
   ```python
   register_core(
       CoreSpec(
           name="pipeline5",
           core_cls=Pipeline5RV64GCCoreRTL,
           microarch="5-stage in-order pipeline",
           description="5-stage in-order pipelined RV64GC + Sv39 core.",
       )
   )
   ```
3. **Verify and boot Linux immediately**:
   ```bash
   # Run the entire interface, privileged/MMU, zero-fallback, 6-backend, and OpenSBI/Linux suite
   pytest -v --core pipeline5

   # Boot full upstream Linux + BusyBox on the sim_cpp-translated core
   python scripts/boot_linux.py --core pipeline5 --backend cpp_standalone \
     --dram-mb 128 --max-cycles 2200000000
   ```
