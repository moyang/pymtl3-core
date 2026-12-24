# `pymtl3-core`

[![CI](https://github.com/pymtl/pymtl3-core/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pymtl/pymtl3-core/actions/workflows/ci.yml)

A **pluggable, 100% pure PyMTL3 Register-Transfer Level (RTL) RISC-V 64-bit
General-Purpose, Compressed, and Vector (RV64GC / RV64GCV)** multi-core
processor platform where **four distinct hardware microarchitectures**—a
multi-cycle Finite-State Machine (FSM) (`fsm`), a 5-stage pipelined scalar
in-order core (`in-order`), a **configurable 5-wide superscalar out-of-order
(OOO) core (`ooo`)**, and a **10-wide super-core out-of-order RV64GCV core with
a 512-entry Reorder Buffer (ROB), 4-table TAGE/Loop branch predictor, and
512-bit RISC-V Vector 1.0 (`Zve64d`) engine (`hp_ooo`)**—all compile with
**zero Python fallback blocks**, share a single QEMU `virt`-compatible
System-on-Chip (SoC) and verification suite, and **boot an unmodified upstream
Linux 7.3.9 Long-Term Support (LTS) kernel** (`fsm`, `in-order`, and `ooo`
through BusyBox userspace and clean Supervisor Binary Interface (SBI)
poweroff; `hp_ooo` verified in CI through 4-backend OpenSBI parity and early
Sv39 Linux kernel boot `Built 1 zonelists`, with opt-in full BusyBox boot via
`RUN_FULL_LINUX_BOOT=1`).

![Pluggable Core and System-on-Chip Architecture](docs/figures/core_soc_architecture.png)

---

## Project Highlights

- **Four Complete 100% Pure PyMTL3 RTL Linux-Booting RV64GC / RV64GCV Cores**:
  - **[`fsm`](pymtl3_core/cores/rv64/fsm/README.md)** (`FsmProc`):
    Baseline 16-state multi-cycle FSM reference core decomposed into Batten-style
    `FsmProcCtrl` / `FsmProcDpath` (`0` Python fallback, `0` Strongly Connected
    Components (SCCs), **8.39 Mcycles/s** during Linux boot / **2.76 Mcycles/s**
    bare-metal in standalone C++17).
  - **[`in-order`](pymtl3_core/cores/rv64/inorder/README.md)** (`InOrderProc`):
    5-stage pipelined scalar in-order core (`IF`, `ID`, `EX`, `MEM`, `WB`)
    decomposed into `InOrderProcCtrl` / `InOrderProcDpath` with full integer/FP
    bypassing, `L1ICache(64,1)` (512 B store-snooped), and `BranchPred(1,1)`
    (64-entry Branch Target Buffer (BTB), 2-bit GShare Branch History Table
    (BHT), 8-entry Return Address Stack (RAS)) (inspired by UC Berkeley's
    Rocket; `0` Python fallback, `0` SCCs, **2.53×** fewer Linux boot cycles,
    **fastest wall-clock Linux boot at 2m 32s / 4.86 Mcycles/s** and
    **2.22 MIPS** bare-metal).
  - **[`ooo`](pymtl3_core/cores/rv64/ooo/README.md)** (`OooProc`):
    **Configurable `W`-wide (`1 <= width <= 8`, default `width = 5`)**
    superscalar out-of-order core composed of `FetchFrontend`, `DecodeRenameUnit`,
    `ReorderBuffer`, `IssueQueue`, `ExecCluster`, `OooLsuUnit`, and `CommitUnit`
    with `L1ICache(128,4)` (1 KiB, up to 32 B/cycle), `BranchPred(W,W)`,
    `FetchQueue(W)`, `RenameTable(W,32)`, 32-entry circular `ReorderBuffer`,
    16-entry age-ordered `IssueQueue`, `W` parallel `IntAluMulDiv` pipes,
    `StoreQueue(W,8,32)` with 1-cycle Store-to-Load Forwarding (STLF),
    non-speculative Memory-Mapped Input/Output (MMIO) guard, and eager branch
    misprediction recovery (inspired by UC Berkeley's BOOM; `0` Python fallback,
    `0` SCCs, up to **4.23 Instructions Per Cycle (IPC)**, **4.01×** fewer Linux
    boot cycles).
  - **[`hp_ooo`](pymtl3_core/cores/rv64/hp_ooo/README.md)** (`HpOooProc`):
    **Flagship 10-wide super-core out-of-order RV64GCV processor** (`4 <= width <= 12`,
    default `width = 10`) targeting Apple M6 Super Core / ARM Neoverse V4 class sizing
    with a full **192 KiB 6-way Level-1 Instruction Cache (L1I, `64 B/cycle`),
    128 KiB 8-way 2-read-port Level-1 Data Cache (L1D), and 1.5 MiB 12-way Private
    Unified Level-2 (L2) Cache**, 4-table geometric Tagged Geometric History Length
    (TAGE, `24b` Global History Register (GHR)) + 16-entry Hardware Loop Predictor +
    128-entry 2-way BTB + 32-entry indirect BTB + 16-entry RAS, **512-entry
    O(1)-squash ROB**, **16-slot Hardware Branch Checkpoint Register Alias Table
    (RAT)**, **112-entry distributed scheduler** (`4 × 16` banked integer Issue
    Queue (`IntIQ`) + `32` `MemIQ` + `16` `FpIQ`, **12-wide peak scalar issue**
    across `8` Arithmetic Logic Unit (ALU) + `2` Address Generation Unit (AGU) +
    `2` Floating-Point Unit (FPU) pipes), **32-entry 2-port Store Queue (SQ)** with
    dual 1-cycle STLF, and a **512-bit RISC-V Vector 1.0 (RVV 1.0, `Zve64d`,
    `VLEN = 512`, `8 ×` parallel IEEE-754 `Fpu` lanes = `16` FP64 Floating-Point
    Operations (FLOPs)/cycle)** engine (`272 / 272` native blocks, `0` Python
    fallback under C++17 & Rust Just-In-Time (JIT), `0` SCCs, **2.595 Dhrystone
    Million Instructions Per Second per Megahertz (DMIPS/MHz)**, **2.450 IPC**
    suite overall, up to **5.59 IPC** scalar and **21.81×** RVV 1.0 FP64 General
    Matrix Multiply (GEMM) speedup).
- **Modular Batten-Style Central Processing Unit (CPU) Intellectual Property (IP) Library (`pymtl3_core/`)**:
  Every core implements the validated acyclic `val`/`rdy` 20-port contract in
  [interface.py](pymtl3_core/cores/interface.py) (including Cornell ECE 4750
  `mngr2proc`/`proc2mngr`/`stats_en` testing streams) and registers via a single
  `CoreSpec` in [registry.py](pymtl3_core/cores/registry.py) (or external
  `pymtl3_core.cores` `entry_points`). Cores structurally share 16 verified units
  in `pymtl3_core/units/` (`IntAluMulDiv`, `RvcDecomp`, `InstDecode`, `ImmGen`,
  `Fpu`, `AmoAlu`, `LoadAlign`/`StoreAlign`/`AddrAlignCheck`, `IntRegFile`/
  `FpRegFile`, `Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw`, `CsrFile`, `VecUnit`/
  `VecDecode`) and 11 reusable microarchitectural structures in
  `pymtl3_core/structures/` (`BranchPred`, `TageBranchPred`, `L1ICache`,
  `HpL1ICache`, `HpL1DCache`, `HpL2Cache`, `FetchQueue`, `RenameTable`,
  `ReorderBuffer`, `StoreQueue`, `IssueQueue`) — all 44 standalone-linted
  modules translate cleanly via `VerilogTranslationPass` and pass
  `verilator --lint-only`.
- **Full RV64GC + RISC-V Privileged v1.12 + Hardware Sv39 Memory Management
  Unit (MMU)**:
  All four cores execute the genuine Instruction Set Architecture (ISA) in
  RTL (`RV64IMAFDC + Zicsr + Zifencei`), Machine (`M`), Supervisor (`S`), and
  User (`U`) modes, trap delegation, IEEE-754 Floating-Point Unit (FPU) with
  commit-stage `fcsr.fflags` accumulation and lazy context tracking
  (`mstatus.FS`/`SD`), hardware misaligned load/store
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

![Baseline Three Pluggable PyMTL3 RV64GC Core Microarchitectures (fsm, in-order, ooo)](docs/figures/cores_microarch.png)

![HpOooProc 10-Wide Super-Core Out-of-Order RV64GCV Microarchitecture](docs/figures/hp_ooo_arch.png)

---

## Built-In Pluggable Cores

Each core has dedicated documentation detailing its internal microarchitecture,
configuration parameters, dedicated verification tests, and performance profile:

| Core Name | RTL Class | ISA | Microarchitecture | Fallback / SCCs | Suite IPC | Dedicated Docs |
|---|---|---|---|---:|---:|---|
| **`fsm`** *(default)* | `FsmProc` | RV64GC | 16-state multi-cycle FSM (`FsmProcCtrl` / `FsmProcDpath`) | `0` / `0` | `0.315` | [cores/rv64/fsm/README.md](pymtl3_core/cores/rv64/fsm/README.md) |
| **`in-order`** | `InOrderProc` | RV64GC | 5-stage scalar (`InOrderProcCtrl` / `InOrderProcDpath`) + Branch Prediction Unit (BPU) + L1 I-Cache | `0` / `0` | `0.784` | [cores/rv64/inorder/README.md](pymtl3_core/cores/rv64/inorder/README.md) |
| **`ooo`** | `OooProc` | RV64GC | Configurable `W`-wide superscalar OOO (`width=5`, 32-ROB, 16-IQ) | `0` / `0` | `1.590` | [cores/rv64/ooo/README.md](pymtl3_core/cores/rv64/ooo/README.md) |
| **`hp_ooo`** | `HpOooProc` | **RV64GCV** | **10-wide super-core OOO (`192 KiB` L1I / `128 KiB` L1D / `1.5 MiB` L2, `512`-ROB, `112`-IQ, TAGE/Loop/iBTB, `512b` RVV 1.0)** | `0` / `0` | **2.450** | [cores/rv64/hp_ooo/README.md](pymtl3_core/cores/rv64/hp_ooo/README.md) |

---

## Benchmark & Linux Boot Highlights

![Four-Core RV64GC IPC Scaling and 512-Bit RVV 1.0 Supercore Speedup](docs/figures/hp_ooo_benchmarks.png)

### Simulated Core Performance (Standard RV64GC Suite & 512-Bit RVV 1.0 Highlights)

All bare-metal workloads compile with `clang -march=rv64gc -mabi=lp64d -O2` and
assert bit-exact 64-bit Cyclic Redundancy Check (CRC) agreement across all
four cores (plus bit-exact scalar vs. 512-bit RVV 1.0 CRC agreement on
`hp_ooo`):

| Workload | `fsm` | `in-order` | `ooo` (`width=5`) | **`hp_ooo` (`width=10`)** | `hp_ooo` vs. `fsm` |
|---|---:|---:|---:|---:|---:|
| **Dhrystone** (200 iters; DMIPS/MHz) | `0.290` IPC (`0.404` DMIPS/MHz) | `0.652` IPC (`0.910` DMIPS/MHz) | `1.195` IPC (`1.667` DMIPS/MHz) | **1.860 IPC (`2.595` DMIPS/MHz)** | **6.42×** |
| **CoreMark-Algorithm** (20 iters) | `0.318` IPC (`28.1` Iter/MHz) | `0.795` IPC (`70.3` Iter/MHz) | `1.467` IPC (`129.7` Iter/MHz) | **2.482 IPC (`219.3` Iter/MHz)** | **7.81×** |
| **MatMul** (24×24 int64) | `0.294` IPC | `0.811` IPC | `1.947` IPC | **3.513 IPC** | **11.96×** |
| **Quicksort** (512 int64) | `0.344` IPC | `0.845` IPC | `1.789` IPC | **2.384 IPC** | **6.94×** |
| **DAXPY** (512×8 f64 Fused Multiply-Add (FMA)) | `0.238` IPC | `0.703` IPC | `1.266` IPC | **2.107 IPC** | **8.86×** |
| **Instruction-Level Parallelism (ILP)-ALU** (5-way parallel) | `0.436` IPC | `1.000` IPC | `4.235` IPC | **5.178 IPC** | **11.88×** |
| **Bare-Metal RV64GC Suite Overall** | `0.315` IPC | `0.784` IPC | `1.590` IPC | **2.450 IPC** | **7.79×** |
| **Super-Core 8-Kernel GeoMean (Scalar / +512b RVV 1.0)** | `1.00×` | `2.63×` | `5.44×` | **`8.11×` / `9.13×`** (**`21.81×` FP64 GEMM**) | **9.13×** |

### Multi-Backend Simulation Throughput (`cycles/s` and Effective Guest thousand Instructions Per Second, `kIPS`)

| Backend | PyMTL3 Pass / Target | `fsm` | `in-order` | `ooo` (`width=5`) | `hp_ooo` (`width=10`, 1.82 MiB Static Random-Access Memory (SRAM)) |
|---|---|---|---|---|---|
| `python` | `DefaultPassGroup` | `0.81 kc/s` (`0.25 kIPS`) | `0.57 kc/s` (**0.45 kIPS**) | `0.21 kc/s` (`0.40 kIPS`) | `0.03 kc/s` (`0.04 kIPS`) |
| `rust_sim` | `RustSimPassGroup` | `2.77 kc/s` (`0.85 kIPS`) | `1.91 kc/s` (**1.52 kIPS**) | `0.69 kc/s` (`1.33 kIPS`) | `0.19 kc/s` (`0.29 kIPS`) |
| `cpp_sim` | `CppSimPassGroup` | `4.28 kc/s` (`1.32 kIPS`) | `2.94 kc/s` (**2.34 kIPS**) | `0.99 kc/s` (`1.91 kIPS`) | `0.26 kc/s` (`0.39 kIPS`) |
| `rust_compiled` | `RustCompiledPassGroup` | `162.49 kc/s` (`48.66 kIPS`) | `151.76 kc/s` (`111.65 kIPS`) | `97.12 kc/s` (**136.27 kIPS**) | `15.94 kc/s` (`31.65 kIPS`) |
| `cpp_compiled` | `CppCompiledPassGroup` | `332.48 kc/s` (`99.56 kIPS`) | `283.84 kc/s` (**208.82 kIPS**) | `138.40 kc/s` (`194.20 kIPS`) | `19.97 kc/s` (`38.15 kIPS`) |
| `cpp_standalone` | `sim_cpp` standalone `-O3` | `2,759.48 kc/s` (`0.87 MIPS`) | **2,829.37 kc/s (`2.22 MIPS`)** | `464.09 kc/s` (`0.74 MIPS`) | `24.72 kc/s` (`58.60 kIPS`) |

*Full tables, published Apple M6 & ARM Neoverse V3/V4 comparisons, methodology,
and architectural analysis are in [docs/benchmarks.md](docs/benchmarks.md).*

![Multi-Backend Simulation and Translation Flow](docs/figures/sim_translation_flow.png)

---

## Quick Start

### 1. Environment Setup & Installation

Install `pymtl3-core` into a Python environment containing PyMTL3 (with `sim_cpp`
and `sim_rust` passes from `pymtl/pymtl3` branch `yo-experimental-sim`):

```bash
git clone https://github.com/pymtl/pymtl3-core.git
cd pymtl3-core
pip install -e .
```

### 2. Fetch Upstream Linux Boot Images (Not Committed to Git)

```bash
python scripts/fetch_linux_images.py
```

### 3. Run the Verification Suite Across All Four Cores

Runs the full verification suite (**448 tests** across co-located unit,
structure, ISA, and `BaseProcTests` processor suites, SystemVerilog translation
+ Verilator lint, interface validation, privileged/Sv39 MMU, 6-backend
equivalence, OpenSBI/Linux boot, plus dedicated `in-order`, `ooo`, and `hp_ooo`
microarchitecture, M6-class cache hierarchy, and 512-bit RVV 1.0 suites):

```bash
# Test all registered cores (fsm, in-order, ooo, hp_ooo)
pytest -v

# Or target a single core
pytest -v --core hp_ooo
```

### 4. Boot Linux & Run Benchmarks

```bash
# List all registered pluggable cores
python scripts/boot_linux.py --list-cores

# Boot unmodified OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox (pick fsm, in-order, ooo, or hp_ooo)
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
and verification suite depend exclusively on the acyclic `val`/`rdy` 20-port
contract in `pymtl3_core/cores/interface.py`, plugging in a new RV64GC core
requires **no changes to existing cores or shared infrastructure**:

1. **Implement your PyMTL3 RTL `Component`** in
   `pymtl3_core/cores/<xlen>/<name>/` (for example `pymtl3_core/cores/rv64/<name>/`,
   reusing shared units in `pymtl3_core/units/` and structures in
   `pymtl3_core/structures/`), accepting
   `default_reset_pc=0x00001000` and exposing the 20 standard ports validated by
   `validate_core_interface()` (`imem`, `dmem`, `mngr2proc`, `proc2mngr`,
   `core_id`, `reset_pc`, `mtime`, `meip`, `seip`, `mtip`, `msip`,
   `commit_inst`, `commit_pc`, `commit_inst_bits`, `pc_out`, `priv_out`,
   `minstret_out`, `mcycle_out`, `stats_en`, `halted`).
2. **Register it** via `register_core(CoreSpec(...))` in
   `pymtl3_core/cores/registry.py` — or expose it from an external pip package
   via the `pymtl3_core.cores` entry-point group in `pyproject.toml`.
3. **Verify, boot Linux, and benchmark immediately**:
   ```bash
   pytest -v --core <name>
   pymtl3-core-boot --core <name> --backend cpp_standalone --dram-mb 128
   pymtl3-core-bench --cores fsm in-order ooo <name>
   ```

See the complete step-by-step walkthrough (with port boilerplate and zero-fallback
guidelines) in [User Guide §8: Plugging In a New CPU Core Implementation](docs/user_guide.md#8-plugging-in-a-new-cpu-core-implementation).

---

## Representative Line Trace Example (`OooProc`, ECE 4750 Style)

All four cores implement fixed-width, label-free **Cornell ECE 4750 /
Batten-style `line_trace()`** (enabled automatically with `pytest ... -s`).
Below is a live `OooProc` (`W=5`) trace on a 6-cycle load followed by
independent ALU operations (`#` = stall/busy, `~` = mispredict squash, ROB
head→tail strip: `.` pending, `*` completed out-of-order):

```text
cyc  mngr2proc        > [F       |D (dispatch)            |X: ALU (5-wide)        |M   |F   |ROB (head->tail)|C (commit)              ] > proc2mngr
---- ----------------   ----------------------------------------------------------------------------------------------------------------   ----------------
 57: .                > [~       |~                       |bne                     |    |    |.               |                        ] >                 
 58: .                > [00000210|                        |                        |    |    |*               |bne                     ] >                 
 59: .                > [00000224|ld   add  addi addi mul |                        |    |    |                |                        ] >                 
 60: .                > [00000238|add  add  addi bne      |addi addi               |ld  |    |.....           |                        ] >                 
 61: .                > [#       |#                       |mul  addi               |#   |    |..**.....       |                        ] >                 
 62: .                > [#       |#                       |add  bne                |#   |    |..***..*.       |                        ] >                 
 63: .                > [#       |#                       |                        |#   |    |..****.**       |                        ] >                 
 ...                                 (6 younger ops complete OOO behind the 6-cycle load)
 66: .                > [#       |#                       |                        |ld* |    |..****.**       |                        ] >                 
 67: .                > [#       |#                       |add                     |    |    |*.****.**       |ld                      ] >                 
 68: .                > [#       |#                       |add                     |    |    |*****.**        |add  addi addi mul  add ] >                 
 69: .                > [#       |#                       |                        |    |    |***             |add  addi bne           ] >                 
 70: .                > [00000238|csrw                    |                        |    |    |                |csrw                    ] > 00000000000000c3
```

See the [Line Tracing Guide](docs/line_tracing.md) for side-by-side live traces
comparing `FsmProc`, `InOrderProc`, and `OooProc` (including a 56-cycle `fdiv.d`
overlap and eager partial branch misprediction recovery example).

---

## Documentation Index

- **Per-Core Documentation**:
  - [`fsm` Core README](pymtl3_core/cores/rv64/fsm/README.md) — 16-state multi-cycle FSM reference core
  - [`in-order` Core README](pymtl3_core/cores/rv64/inorder/README.md) — 5-stage pipelined in-order core (forwarding, BPU, store-snooped L1 I-Cache)
  - [`ooo` Core README](pymtl3_core/cores/rv64/ooo/README.md) — Configurable `W`-wide (default 5-wide) superscalar out-of-order core
  - [`hp_ooo` Core README](pymtl3_core/cores/rv64/hp_ooo/README.md) — Flagship 10-wide super-core out-of-order RV64GCV core (192 KiB L1I / 128 KiB L1D / 1.5 MiB Private L2, 512-ROB, 16-slot Branch Checkpoint RAT, 112-IQ, TAGE/Loop/iBTB, 512-bit RVV 1.0 `Zve64d`, Apple M6 / Neoverse V3–V4 comparisons)
- **Platform & Engineering Documentation**:
  - [Line Tracing Guide](docs/line_tracing.md) — ECE 4750 / Batten-style fixed-width line traces comparing `fsm`, `in-order`, and `ooo` (including out-of-order issue, ROB completion strips, partial misprediction squash, and 5-wide commit)
  - [Architecture Specification](docs/architecture.md) — ISA coverage, pluggable core contract, side-by-side core design, Sv39 MMU/TLB, QEMU `virt` SoC, and multi-backend translation
  - [Benchmark Report](docs/benchmarks.md) — Bare-metal RV64GC performance (Dhrystone, CoreMark-algorithm, MatMul, Quicksort, DAXPY, ILP-ALU), Super-Core & 512-bit RVV 1.0 PassMark-proxy suite, published Apple M6 & ARM Neoverse V3/V4 comparisons, Linux 7.3 boot comparison, and 6-backend simulation speed analysis
  - [User Guide & Core Plug-In Handbook](docs/user_guide.md) — Prerequisites, setup, fetching images, testing, booting Linux on all 6 backends, benchmarking, and plugging in new Central Processing Unit (CPU) cores
  - [Verification Report](docs/verification.md) — 448-test breakdown across all four cores, core-specific microarchitecture, cache hierarchy, and RVV 1.0 verification, zero-fallback compilation checks, and end-to-end Linux boot results
  - [Coding Rules (`AGENTS.md`)](AGENTS.md) — Mandatory PyMTL3 RTL coding standards, architectural rules, and Git workflow

---

## Authors, License, and Third-Party Attributions

- **Authors**: Moyang Wang (`moyangwang@gmail.com`), Yanghui Ou (`yo96@cornell.edu`)
- **License**: BSD 3-Clause License (see [LICENSE](LICENSE)).
- **Third-Party Attributions**: Unmodified upstream binaries (OpenSBI, Linux
  kernel, and BusyBox) are **not** committed to Git and are downloaded on
  demand solely for guest execution. Our `in-order` and `ooo` RTL cores are
  independent 100% pure PyMTL3 implementations architecturally inspired by
  UC Berkeley's Rocket and BOOM RISC-V processors. See
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full copyright and
  license attributions.
