# `pymtl3-core`

A **pluggable, 100% pure PyMTL3 Register-Transfer Level (RTL) RISC-V 64-bit
General-Purpose plus Compressed (RV64GC)** multi-core processor platform where
**three distinct hardware microarchitectures**—a multi-cycle Finite-State
Machine (FSM) (`fsm`), a 5-stage pipelined scalar in-order core (`in-order`),
and a **configurable 5-wide superscalar out-of-order (OOO) core (`ooo`)**—all
compile with **zero Python fallback blocks**, share a single QEMU
`virt`-compatible System-on-Chip (SoC) and verification suite, and **boot an
unmodified upstream Linux 7.3.9 Long-Term Support (LTS) kernel** to BusyBox
userspace and clean Supervisor Binary Interface (SBI) poweroff.

![Pluggable Core and System-on-Chip Architecture](docs/figures/core_soc_architecture.png)

---

## Project Highlights

- **Three Complete 100% Pure PyMTL3 RTL Linux-Booting RV64GC Cores**:
  - **[`fsm`](rv64gc_linux/cores/fsm/README.md)** (`FsmRV64GCCoreRTL`):
    Baseline 16-state multi-cycle FSM reference core (`14` native RTL blocks,
    `0` Python fallback, **8.59 Mcycles/s** in standalone C++17).
  - **[`in-order`](rv64gc_linux/cores/inorder/README.md)** (`InOrderRV64GCCoreRTL`):
    5-stage pipelined scalar in-order core (Instruction Fetch (`IF`),
    Instruction Decode (`ID`), Execute (`EX`), Memory (`MEM`), Writeback (`WB`))
    with full integer/floating-point bypassing, 512 B store-snooped Level-1
    Instruction Cache (L1 I-Cache), and a Branch Prediction Unit (BPU) with a
    64-entry Branch Target Buffer (BTB), 2-bit GShare Branch History Table
    (BHT), and 8-entry Return Address Stack (RAS) (architecturally inspired by
    UC Berkeley's Rocket core; `15` native RTL blocks, `0` Python fallback,
    **2.53×** fewer Linux boot cycles, **fastest wall-clock Linux boot at
    2m 32s / 4.05 Million Instructions Per Second (MIPS)**).
  - **[`ooo`](rv64gc_linux/cores/ooo/README.md)** (`OooRV64GCCoreRTL`):
    **Configurable `W`-wide (`1 <= width <= 8`, default `width = 5`)**
    superscalar out-of-order core with a 1 KiB multi-line L1 I-Cache (up to
    32 B/cycle), 5-wide decode/rename/retire, 32-entry Integer/Floating-Point
    Register Alias Tables (RAT/FRAT), 32-entry circular Reorder Buffer (ROB),
    16-entry age-ordered Issue Queue (IQ), 5 parallel `AluMulDivRTL` Arithmetic
    Logic Unit (ALU) pipes, out-of-order Load/Store Unit (LSU) with an 8-entry
    Store Queue (SQ), 1-cycle Store-to-Load Forwarding (STLF), non-speculative
    Memory-Mapped Input/Output (MMIO) guard, and eager branch misprediction
    recovery (architecturally inspired by UC Berkeley's Berkeley Out-of-Order
    Machine (BOOM); `22` native RTL blocks, `0` Python fallback, up to **4.23
    Instructions Per Cycle (IPC)**, **4.01×** fewer Linux boot cycles).
- **Truly Pluggable Core Architecture (`rv64gc_linux/cores/` + `rv64gc_linux/rtl/`)**:
  Every core implements the validated 17-port contract in
  [interface.py](rv64gc_linux/cores/interface.py) and registers via a single
  `CoreSpec` in [registry.py](rv64gc_linux/cores/registry.py). Plugging in a
  new core automatically grants access to the shared functional subunits
  (`AluMulDivRTL`, `RvcDecompressorRTL`, `FpuRTL`, `Sv39TlbRTL`), the QEMU
  `virt`-compatible SoC, all **six simulation backends**, `boot_linux.py`,
  `run_benchmarks.py`, and the parametrized verification suite—with zero
  modifications to existing cores.
- **Full RV64GC + RISC-V Privileged v1.12 + Hardware Sv39 Memory Management
  Unit (MMU)**:
  All three cores execute the genuine Instruction Set Architecture (ISA) in
  RTL (`RV64IMAFDC + Zicsr + Zifencei`), Machine (`M`), Supervisor (`S`), and
  User (`U`) modes, trap delegation, lazy IEEE-754 Floating-Point Unit (FPU)
  context tracking (`mstatus.FS`/`SD`), hardware misaligned load/store
  splitting, RV64A Load-Reserved (`LR`) / Store-Conditional (`SC`) / Atomic
  Memory Operations (`AMO`), and a 3-level hardware Sv39 Page Table Walker
  (PTW) with hardware Translation Lookaside Buffer (TLB) supporting 4 KiB,
  2 MiB, and 1 GiB pages—no software hacks.
- **Six Bit-Exact Simulation Backends**:
  Every core compiles with **zero Python fallback blocks**
  (`python_blocks == 0`) under both `CppCompiledPassGroup` (`sim_cpp`) and
  `RustCompiledPassGroup` (`sim_rust`) and is verified cycle-for-cycle,
  bit-for-bit identical across `python`, `rust_sim`, `cpp_sim`,
  `rust_compiled`, `cpp_compiled`, and `cpp_standalone`.

![Three Pluggable PyMTL3 RV64GC Core Microarchitectures](docs/figures/cores_microarch.png)

---

## Built-In Pluggable Cores

Each core has dedicated documentation detailing its internal microarchitecture,
configuration parameters, dedicated verification tests, and performance profile:

| Core Name | RTL Class | Microarchitecture | RTL Blocks (Fallback) | Suite IPC | Linux 7.3 Boot Cycles | Dedicated Docs |
|---|---|---|---:|---:|---:|---|
| **`fsm`** *(default)* | `FsmRV64GCCoreRTL` | 16-state non-pipelined multi-cycle FSM | `14` (`0`) | `0.315` | `1,871,702,139` (`1.00×`) | [cores/fsm/README.md](rv64gc_linux/cores/fsm/README.md) |
| **`in-order`** | `InOrderRV64GCCoreRTL` | 5-stage pipelined scalar + bypass + BPU + L1 I-Cache | `15` (`0`) | `0.784` | `739,579,105` (**2.53×**) | [cores/inorder/README.md](rv64gc_linux/cores/inorder/README.md) |
| **`ooo`** | `OooRV64GCCoreRTL` | Configurable `W`-wide superscalar OOO (`width=5`) | `22` (`0`) | **1.589** | **`466,295,812` (4.01×)** | [cores/ooo/README.md](rv64gc_linux/cores/ooo/README.md) |

---

## Benchmark & Linux Boot Highlights

![RV64GC Core Performance and Multi-Backend Simulation Throughput](docs/figures/benchmarks_comparison.png)

### Simulated Core Performance & Full Upstream Linux 7.3 Boot

All bare-metal workloads compile with `clang -march=rv64gc -mabi=lp64d -O2` and
assert bit-exact 64-bit Cyclic Redundancy Check (CRC) agreement across all
three cores. Full Linux boot runs unmodified **OpenSBI v1.9 + Alpine Linux
7.3.9 LTS + BusyBox 1.38.0** through `/init` userspace commands to clean
`poweroff -f` (`exit_code = 0`):

| Workload | `fsm` | `in-order` | `ooo` (`width=5`) | `ooo` vs. `fsm` |
|---|---:|---:|---:|---:|
| **Dhrystone** (200 iters; Dhrystone Million Instructions Per Second per Megahertz, DMIPS/MHz) | `0.290` IPC (`0.404` DMIPS/MHz) | `0.652` IPC (`0.910` DMIPS/MHz) | **1.192 IPC (`1.662` DMIPS/MHz)** | **4.12×** |
| **CoreMark-Algorithm** (20 iters) | `0.318` IPC (`28.1` Iter/MHz) | `0.795` IPC (`70.3` Iter/MHz) | **1.467 IPC (`129.7` Iter/MHz)** | **4.62×** |
| **MatMul** (24×24 int64) | `0.294` IPC | `0.811` IPC | **1.947 IPC** | **6.63×** |
| **Quicksort** (512 int64) | `0.344` IPC | `0.845` IPC | **1.789 IPC** | **5.21×** |
| **Double-Precision A·X + Y (DAXPY)** (512×8 f64 Fused Multiply-Add, FMA) | `0.238` IPC | `0.703` IPC | **1.266 IPC** | **5.32×** |
| **Instruction-Level Parallelism ALU (ILP-ALU)** (5-way parallel) | `0.436` IPC | `1.000` IPC | **4.235 IPC** | **9.71×** |
| **Bare-Metal Suite Overall** | `0.315` IPC | `0.784` IPC | **1.589 IPC** | **5.05×** |
| **Full Linux 7.3 Boot (`cpp_standalone`)** | `1.87B` cyc · `223.0 s` (`8.39 Mc/s`) | `740M` cyc · **152.0 s** (`4.86 Mc/s`) | **466M cyc** · `288.7 s` (`1.62 Mc/s`) | **4.01× fewer cycles** |

### Multi-Backend Simulation Throughput (`cycles/s` and Effective Guest thousand Instructions Per Second, `kIPS`)

| Backend | PyMTL3 Pass / Target | `fsm` | `in-order` | `ooo` (`width=5`) |
|---|---|---|---|---|
| `python` | `DefaultPassGroup` | `1.78 kc/s` (`0.55 kIPS`) | `1.12 kc/s` (**0.89 kIPS**) | `0.41 kc/s` (`0.79 kIPS`) |
| `rust_sim` | `RustSimPassGroup` | `5.35 kc/s` (`1.65 kIPS`) | `3.39 kc/s` (**2.69 kIPS**) | `1.29 kc/s` (`2.49 kIPS`) |
| `cpp_sim` | `CppSimPassGroup` | `8.66 kc/s` (`2.66 kIPS`) | `5.59 kc/s` (**4.45 kIPS**) | `2.06 kc/s` (`3.96 kIPS`) |
| `rust_compiled` | `RustCompiledPassGroup` | `333.11 kc/s` (`99.84 kIPS`) | `313.26 kc/s` (`232.37 kIPS`) | `196.50 kc/s` (**275.75 kIPS**) |
| `cpp_compiled` | `CppCompiledPassGroup` | `378.30 kc/s` (`113.38 kIPS`) | `348.17 kc/s` (`258.27 kIPS`) | `204.80 kc/s` (**287.39 kIPS**) |
| `cpp_standalone` | `sim_cpp` standalone `-O3` | **8,591.12 kc/s** (`2.72 MIPS`) | `5,129.16 kc/s` (**4.05 MIPS**) | `1,289.78 kc/s` (`2.05 MIPS`) |

*Full tables, methodology, and architectural analysis are in
[docs/benchmarks.md](docs/benchmarks.md).*

![Multi-Backend Simulation and Translation Flow](docs/figures/sim_translation_flow.png)

---

## Quick Start

### 1. Environment Setup

Clone this repository alongside a PyMTL3 checkout with the `sim_cpp` and
`sim_rust` passes (`pymtl/pymtl3` branch `yo-experimental-sim` / Pull Request
(PR) #298+):

```bash
git clone https://github.com/pymtl/pymtl3-core.git
cd pymtl3-core

export PYMTL3_DIR=/path/to/pymtl3
export PYTHONPATH="$PYMTL3_DIR:$(pwd)"
```

### 2. Fetch Upstream Linux Boot Images (Not Committed to Git)

```bash
python scripts/fetch_linux_images.py
```

### 3. Run the Verification Suite Across All Three Cores

Runs all **74 tests** (71 default active with `./images/`, including shared
subunit/SoC tests, interface validation, privileged/Sv39 MMU, 6-backend
equivalence, OpenSBI/Linux boot, plus dedicated `in-order` and `ooo`
microarchitecture suites):

```bash
# Test all registered cores (fsm, in-order, ooo)
pytest -v

# Or target a single core
pytest -v --core ooo
```

### 4. Boot Linux & Run Benchmarks

```bash
# List all registered pluggable cores
python scripts/boot_linux.py --list-cores

# Boot unmodified OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox (pick fsm, in-order, or ooo)
python scripts/boot_linux.py \
  --core in-order \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 1000000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"

# Run the bare-metal core performance & 6-backend simulation speed suite
python scripts/run_benchmarks.py --json-out build/benchmark_results.json
```

---

## Plugging In a New Core (3-Step Summary)

Because the SoC, six simulation backends, Linux boot runner, benchmark harness,
and verification suite depend exclusively on the port contract in
`rv64gc_linux/cores/interface.py`, plugging in a new RV64GC core requires **no
changes to existing cores or shared infrastructure**:

1. **Implement your PyMTL3 RTL `Component`** in
   `rv64gc_linux/cores/<name>/core.py` (reusing shared subunits in
   `rv64gc_linux/rtl/`), accepting `default_reset_pc=0x00001000` and exposing
   the 17 standard ports validated by `validate_core_interface()` (`imem`,
   `dmem`, `core_id`, `reset_pc`, `mtime`, `meip`, `seip`, `mtip`, `msip`,
   `commit_inst`, `commit_pc`, `commit_inst_bits`, `pc_out`, `priv_out`,
   `minstret_out`, `mcycle_out`, `halted`).
2. **Register it** with one `register_core(CoreSpec(...))` call in
   `rv64gc_linux/cores/registry.py`.
3. **Verify, boot Linux, and benchmark immediately**:
   ```bash
   pytest -v --core <name>
   python scripts/boot_linux.py --core <name> --backend cpp_standalone --dram-mb 128
   python scripts/run_benchmarks.py --cores fsm in-order ooo <name>
   ```

See the complete step-by-step walkthrough (with port boilerplate and zero-fallback
guidelines) in [User Guide §8: Plugging In a New CPU Core Implementation](docs/user_guide.md#8-plugging-in-a-new-cpu-core-implementation).

---

## Repository Layout

```text
pymtl3-core/
├── AGENTS.md                        # Mandatory PyMTL3 RTL & engineering rules
├── LICENSE                          # BSD 3-Clause License (Moyang Wang)
├── THIRD_PARTY_NOTICES.md           # Open-source copyright & architectural inspirations
├── pyproject.toml                   # Python package & pytest configuration
├── rv64gc_linux/
│   ├── rtl/                         # Shared reusable PyMTL3 RTL subunits
│   │   ├── defs.py                  # ISA opcodes, CSRs, traps, Sv39 constants
│   │   ├── alu_mul_div.py           # RV64IM ALU, multiply & divide
│   │   ├── rvc_decompressor.py      # RV64C 16-bit -> 32-bit decompressor
│   │   ├── fpu.py                   # IEEE-754 binary32/64 FPU
│   │   └── tlb.py                   # Sv39 4 KiB + 2 MiB/1 GiB hardware TLB
│   ├── cores/                       # Pluggable RV64GC CPU core implementations
│   │   ├── interface.py             # Standard 17-port contract & validator
│   │   ├── registry.py              # CoreSpec registry (list_cores / create_core)
│   │   ├── fsm/                     # Multi-cycle FSM reference core (+ README.md)
│   │   ├── inorder/                 # 5-stage pipelined in-order core (+ README.md)
│   │   └── ooo/                     # Configurable 5-wide superscalar OOO core (+ README.md)
│   ├── soc/                         # Shared QEMU virt-compatible SoC peripherals
│   │   ├── memory_map.py            # Physical memory map & Reset BootROM
│   │   ├── dtb.py                   # Pure-Python FDT v17 Device Tree compiler
│   │   ├── clint.py                 # Core-Local Interruptor (CLINT)
│   │   ├── plic.py                  # SiFive PLIC (31 sources, M/S contexts)
│   │   ├── uart.py                  # NS16550A UART (FIFO, DLAB, loopback)
│   │   └── soc_cl.py                # Core-agnostic PyMTL3 LinuxSoCCL & LinuxSoCSystem
│   └── sim/                         # Shared 6-backend runner & sim_cpp exporter
│       ├── cpp_exporter.py          # Core-agnostic PyMTL3 sim_cpp -> C++17 builder
│       ├── runner.py                # Unified 6-backend simulation API
│       └── cpp_soc/soc_main.cc      # Zero-Python C++17 SoC driver
├── benchmarks/                      # Bare-metal RV64GC benchmark suite (C + ASM)
├── scripts/
│   ├── fetch_linux_images.py        # SHA-256 verified upstream image fetcher
│   ├── boot_linux.py                # CLI Linux boot runner (--core / --backend)
│   └── run_benchmarks.py            # Core performance & 6-backend sim speed harness
├── tests/                           # 74-test shared + core-specific verification suite
└── docs/
    ├── architecture.md              # Multi-core architecture, contract, Sv39 MMU & SoC
    ├── benchmarks.md                # Detailed core performance & 6-backend speed report
    ├── user_guide.md                # Setup, usage, Linux boot & core plug-in handbook
    ├── verification.md              # 74-test matrix, zero-fallback & Linux boot results
    └── figures/                     # Publication-grade Batten-style SVG/PNG figures
```

---

## Documentation Index

- **Per-Core Documentation**:
  - [`fsm` Core README](pymtl3_core/cores/fsm/README.md) — 16-state multi-cycle FSM reference core
  - [`in-order` Core README](pymtl3_core/cores/inorder/README.md) — 5-stage pipelined in-order core (forwarding, BPU, store-snooped L1 I-Cache)
  - [`ooo` Core README](pymtl3_core/cores/ooo/README.md) — Configurable `W`-wide (default 5-wide) superscalar out-of-order core
- **Platform & Engineering Documentation**:
  - [Line Tracing Guide](docs/line_tracing.md) — ECE 4750 / Batten-style fixed-width line traces comparing `fsm`, `in-order`, and `ooo` (including out-of-order issue, ROB completion strips, partial misprediction squash, and 5-wide commit)
  - [Architecture Specification](docs/architecture.md) — ISA coverage, pluggable core contract, side-by-side core design, Sv39 MMU/TLB, QEMU `virt` SoC, and multi-backend translation
  - [Benchmark Report](docs/benchmarks.md) — Bare-metal RV64GC performance (Dhrystone, CoreMark-algorithm, MatMul, Quicksort, DAXPY, ILP-ALU), Linux 7.3 boot comparison, and 6-backend simulation speed analysis
  - [User Guide & Core Plug-In Handbook](docs/user_guide.md) — Prerequisites, setup, fetching images, testing, booting Linux on all 6 backends, benchmarking, and plugging in new Central Processing Unit (CPU) cores
  - [Verification Report](docs/verification.md) — 74-test breakdown, core-specific microarchitecture verification, zero-fallback compilation checks, and end-to-end Linux boot results
  - [Coding Rules (`AGENTS.md`)](AGENTS.md) — Mandatory PyMTL3 RTL coding standards, architectural rules, and Git workflow

---

## Author, License, and Third-Party Attributions

- **Author**: Moyang Wang (`moyangwang@gmail.com`)
- **License**: BSD 3-Clause License (see [LICENSE](LICENSE)).
- **Third-Party Attributions**: Unmodified upstream binaries (OpenSBI, Linux
  kernel, and BusyBox) are **not** committed to Git and are downloaded on
  demand solely for guest execution. Our `in-order` and `ooo` RTL cores are
  independent 100% pure PyMTL3 implementations architecturally inspired by
  UC Berkeley's Rocket and BOOM RISC-V processors. See
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full copyright and
  license attributions.
