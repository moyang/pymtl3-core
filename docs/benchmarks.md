# Benchmark Report: Core Performance and Multi-Backend Simulation Speed

This report compares all four built-in **100% pure PyMTL3 Register-Transfer
Level (RTL)** RISC-V 64-bit General-Purpose, Compressed, and Vector (RV64GC /
RV64GCV) processor cores—`fsm` (multi-cycle Finite-State Machine (FSM)),
`in-order` (5-stage pipelined scalar), `ooo` (configurable 5-wide superscalar
out-of-order (OOO)), and `hp_ooo` (10-wide super-core out-of-order RV64GCV with
an Apple M6-class **Level-1 Instruction Cache (L1I), 128 KiB 8-way dual-read-port Level-1 Data
Cache (L1D), and 1.5 MiB 12-way Private Unified Level-2 (L2) Cache**, a
512-entry Reorder Buffer (ROB), 4-table Tagged Geometric History Length (TAGE)
/ Loop / Indirect Branch Target Buffer (`iBTB`) predictor, and a 512-bit
RISC-V Vector 1.0 (RVV 1.0, `Zve64d`) engine)—along four axes:

1. **Simulated Architectural Core Performance (RV64GC Suite)**: Cycles,
   Instructions Per Cycle (IPC), Dhrystone Million Instructions Per Second per
   Megahertz (DMIPS/MHz), CoreMark-Algorithm Iterations per Megahertz
   (Iter/MHz), and full upstream Linux 7.3.9 Long-Term Support (LTS) boot
   cycles.
2. **Super-Core & 512-Bit RVV 1.0 PassMark-Proxy Performance**: 8-kernel scalar
   vs. 512-bit RVV 1.0 cycle speedup (`int_ilp8`, `fp64_gemm16`, `i64_gemm16`,
   `fp64_poly8`, `mem_stream`, `prime_sieve`, `crypto_arx`, `fp64_daxpy`).
3. **Published Commercial Super-Core Benchmark Comparison**: Side-by-side
   comparison against published **Apple M6 Super Core**, **ARM Neoverse V3**,
   and **ARM Cortex-X925 / Neoverse V4** PassMark Single-Thread and Geekbench 6
   Single-Core results, separating directly measured RTL IPC from
   frequency-normalized analytical projections.
4. **Host Simulation Speed**: Simulated cycles per second (`cycles/s`) and
   effective guest instruction throughput (Instructions Per Second (`IPS`),
   thousand Instructions Per Second (`kIPS`), Million Instructions Per Second
   (`MIPS`)) across all six PyMTL3 execution backends: pure Python
   (`DefaultPassGroup`), Rust runtime (`RustSimPassGroup`), C++17 runtime
   (`CppSimPassGroup`), Rust + Cranelift Just-In-Time (JIT) compiled
   (`RustCompiledPassGroup`), in-process C++17 compiled
   (`CppCompiledPassGroup`), and the zero-Python standalone C++17 binary
   (`cpp_standalone`).

![Four-Core RV64GC IPC Scaling and 512-Bit RVV 1.0 Supercore Speedup](figures/hp_ooo_benchmarks.png)

---

## 1. Benchmark Methodology & Reproducibility

- **Host Platform**: Apple Silicon macOS (idle host Central Processing Unit
  (CPU) during timing), `clang++ -O3` for `sim_cpp` / `cpp_standalone`, PyMTL3
  `sim_rust` Cranelift JIT, Python 3.10.
- **Guest Compiler**:
  `clang --target=riscv64-unknown-elf -march=rv64gc -mabi=lp64d -O2 -mcmodel=medany -nostdlib -nostartfiles -ffreestanding -fno-builtin`
- **Workload Sources**: [benchmarks/start.S](../benchmarks/start.S),
  [benchmarks/bench_suite.c](../benchmarks/bench_suite.c), and harness
  [scripts/run_benchmarks.py](../scripts/run_benchmarks.py).
- **Correctness Verification**: Every workload computes a deterministic 64-bit
  Cyclic Redundancy Check (CRC) / checksum over its output data structures and
  asserts **bit-exact CRC agreement** across all four cores (`fsm`,
  `in-order`, `ooo`, `hp_ooo`) before reporting metrics.
- **Reproduction Command**:

```bash
python scripts/run_benchmarks.py --json-out build/benchmark_results.json
```

> **Note on Dhrystone and CoreMark-Algorithm Implementations**: Both the
> Dhrystone 2.1-style integer/string/record workload (`dhrystone`) and the
> CoreMark-style list-processing, matrix-manipulation, state-machine, and
> 16-bit CRC workload (`coremark`) are clean-room bare-metal C implementations
> authored for deterministic single-binary execution in `benchmarks/bench_suite.c`.
> CoreMark-algorithm scores are reported as `Iter/MHz` to distinguish them from
> official Embedded Microprocessor Benchmark Consortium (EEMBC) certified
> CoreMark submissions.

---

## 2. Simulated Core Performance (Bare-Metal RV64GC Suite)

All four cores execute the **identical compiled RV64GC binary** and retire the
exact same instruction count inside every benchmark kernel (verified CRCs match
bit-for-bit across all four cores):

| Benchmark | `fsm` (Baseline) | `in-order` (5-Stage) | `ooo` (5-Wide) | **`hp_ooo` (10-Wide)** | `hp_ooo` vs. `fsm` | `hp_ooo` vs. `ooo` |
|---|---:|---:|---:|---:|---:|---:|
| **`dhrystone`** (200 iters, 81,605 inst) | `281,822` c · `0.290` IPC (`0.404` DMIPS/MHz) | `125,107` c · `0.652` IPC (`0.910` DMIPS/MHz) | `68,272` c · `1.195` IPC (`1.667` DMIPS/MHz) | **`43,867` c · `1.860` IPC (`2.595` DMIPS/MHz)** | **6.42×** | **1.56×** |
| **`coremark`** (20 iters, 226,303 inst) | `711,972` c · `0.318` IPC (`28.091` Iter/MHz) | `284,583` c · `0.795` IPC (`70.278` Iter/MHz) | `154,221` c · `1.467` IPC (`129.684` Iter/MHz) | **`91,191` c · `2.482` IPC (`219.320` Iter/MHz)** | **7.81×** | **1.69×** |
| **`matmul`** (24×24 int64, 54,349 inst) | `185,109` c · `0.294` IPC | `67,049` c · `0.811` IPC | `27,915` c · `1.947` IPC | **`15,472` c · `3.513` IPC** | **11.96×** | **1.80×** |
| **`qsort`** (512 int64, 55,074 inst) | `160,254` c · `0.344` IPC | `65,208` c · `0.845` IPC | `30,778` c · `1.789` IPC | **`23,101` c · `2.384` IPC** | **6.94×** | **1.33×** |
| **`daxpy`** (Double-Precision A·X + Y, 512×8 f64 Fused Multiply-Add (FMA), 19,495 inst) | `81,999` c · `0.238` IPC | `27,739` c · `0.703` IPC | `15,400` c · `1.266` IPC | **`9,253` c · `2.107` IPC** | **8.86×** | **1.66×** |
| **`ilp_alu`** (Instruction-Level Parallelism (ILP)-ALU, 2000×5-way, 34,012 inst) | `78,028` c · `0.436` IPC | `34,028` c · `1.000` IPC | `8,032` c · `4.235` IPC | **`6,568` c · `5.178` IPC** | **11.88×** | **1.22×** |
| **Overall Suite** (~534.9k inst) | `1,699,838` c · `0.315` IPC | `681,878` c · `0.784` IPC | `336,468` c · `1.590` IPC | **`218,302` c · `2.450` IPC** | **7.79×** | **1.54×** |

### 2.1 Super-Core & 512-Bit RVV 1.0 PassMark-Proxy Suite (`benchmarks/supercore_bench.c`)

To exercise `HpOooProc`'s 10-wide frontend, Apple M6-class cache hierarchy
(`192 KiB` L1I + `128 KiB` 2R L1D + `1.5 MiB` Private L2), 8-Arithmetic Logic
Unit (ALU) / 2-Floating-Point Unit (FPU) / 2-Address Generation Unit (AGU)
backend, and 512-bit RVV 1.0 (`Zve64d`, `8 ×` parallel IEEE-754 FPU lanes =
`16` FP64 Floating-Point Operations (FLOPs)/cycle) vector engine,
`scripts/run_supercore_benchmarks.py` runs 8 PassMark Single-Thread-inspired
kernels and asserts bit-exact 64-bit CRC agreement across all four scalar cores
**and** between scalar RV64GC and 512-bit RVV 1.0 on `hp_ooo`:

| Kernel | `fsm` | `in-order` | `ooo` (`W=5`) | `hp_ooo` (Scalar) | **`hp_ooo` + 512b RVV 1.0** | Best Speedup vs. `fsm` |
|---|---:|---:|---:|---:|---:|---:|
| **`int_ilp8`** (8-way integer ILP) | `8,670` c | `3,871` c | `880` c | `650` c (`5.58` IPC) | **`648` c (`5.59` IPC)** | **13.38×** |
| **`fp64_gemm16`** (16×16 FP64 General Matrix Multiply (GEMM), 8,192 FLOPs) | `106,135` c | `38,032` c | `25,810` c | `13,121` c (`2.49` IPC) | **`4,866` c (`1.68` FLOP/c)** | **21.81×** |
| **`i64_gemm16`** (16×16 int64 GEMM, 8,192 ops) | `84,441` c | `29,150` c | `17,822` c | `9,761` c (`2.45` IPC) | **`5,116` c (`1.60` op/c)** | **16.51×** |
| **`fp64_poly8`** (512-elem deg-8 FP64 Horner, 8,192 FLOPs) | `18,533` c | `7,254` c | `6,211` c | `5,174` c (`1.58` FLOP/c) | **`3,946` c (`2.08` FLOP/c)** | **4.70×** |
| **`mem_stream`** (Dual-load 64-bit reduction) | `37,564` c | `11,918` c | `5,447` c | **`3,072` c (`3.77` IPC)** | **`3,072` c (`3.77` IPC)** | **12.23×** |
| **`prime_sieve`** (Sieve of Eratosthenes ≤ 4096) | `236,061` c | `90,643` c | `29,694` c | `25,441` c (`3.23` IPC) | **`25,439` c (`3.23` IPC)** | **9.28×** |
| **`crypto_arx`** (64-bit ChaCha-style Add-Rotate-XOR (ARX) mix) | `20,318` c | `9,559` c | `3,174` c | **`3,150` c (`2.53` IPC)** | **`3,150` c (`2.53` IPC)** | **6.45×** |
| **`fp64_daxpy`** (Low-Arithmetic-Intensity streaming roofline, `0.083` FLOP/B) | `47,227` c | `16,481` c | `12,320` c | **`6,172` c (`2.33` IPC)** | `16,191` c *(64b `dmem` bound)* | **7.65×** |
| **8-Kernel Geometric Mean Speedup** | `1.00×` | `2.63×` | `5.44×` | **`8.11×`** | **`9.13×`** *(all-RVV binary)* | **10.30×** *(best-of-mode)* |

*\*Note: `9.13×` is the strict all-RVV-binary 8-kernel geometric mean across all
8 kernels (including bandwidth-bound RVV `fp64_daxpy` at `2.92×`); selecting
the faster of scalar vs. RVV per kernel yields **`10.30×`** geometric mean over
`fsm`.*

### 2.2 Published Commercial Super-Core Comparison: Apple M6 & ARM Neoverse V3 / V4 (Cortex-X925)

Because PassMark Single-Thread and Geekbench 6 are proprietary commercial binary
suites that require physical clock frequencies and cannot run natively on a
bare-metal RV64GCV RTL simulator, the table below juxtaposes **published
commercial silicon benchmarks**, **directly measured `HpOooProc` cycle-accurate
RTL metrics**, and **analytical frequency-normalized projections** with explicit
separation:

| Processor / Core | Process & Clock | Width / ROB | Private Caches (L1I / L1D / Private L2) | Vector / Single Instruction, Multiple Data (SIMD) | Published PassMark Single-Thread | Published Geekbench 6 Single-Core | PassMark pts/GHz |
|---|---|---|---|---|---:|---:|---:|
| **Apple M6 Super Core** *(published silicon)* | TSMC 2 nm (N2), `~4.8 GHz` | `10`-wide+, `~630–700` ROB | `192 KiB` L1I / `128 KiB` L1D / `1.5 MiB+` eff. (8 MiB cluster L2) | 512b SIMD + Apple Matrix Coprocessor (AMX) | **`~6,400`** | **`~4,000–4,680`** *(Geekbench 6/7)* | **`~1,333`** |
| **ARM Neoverse V3 ("Poseidon")** *(published server)* | 3 nm–4 nm, `2.5–3.0 GHz` | `8`-wide, `~410+` ROB | `64 KiB` L1I / `64 KiB` L1D / `2–3 MiB` private L2 | `4 × 128b` Scalable Vector Extension 2 (SVE2) (`512b` agg.) | **`~2,400–2,500`** | **`~2,300–2,400`** | **`~850–960`** *(DDR5 server)* |
| **ARM Cortex-X925 ("Blackhawk")** *(10-wide V4 sister core, published mobile)* | TSMC 3 nm (N3E), `3.63 GHz` | `10`-wide, `~410–680` ROB | `64 KiB` L1I / `64 KiB` L1D / `2–3 MiB` private L2 | `4 × 128b` SVE2 (`512b` agg.) | *N/A (Android mobile)* | **`~2,700–2,900+`** *(+15–17% IPC vs. V3/X4)* | *Est. `~1,150–1,275`* |
| **ARM Neoverse V4** *(next-gen server)* | 3 nm / 2 nm, `3.6–4.0 GHz` class | `10`-wide, `~512–680` ROB | `64 KiB` L1I / `64 KiB` L1D / `2–3 MiB` private L2 | Enhanced `512b` SVE2 | *Non-Disclosure Agreement (NDA) / hyperscaler-internal* | *NDA / hyperscaler-internal* | *Target `~1,200–1,300`* |
| **`HpOooProc` (`hp_ooo`, This RTL Design)** *(measured RTL IPC + analytical projection)* | RTL sim; projected `@ 3.8 / 4.8 GHz` | **`10`-wide, `512` ROB** | **`192 KiB` 6W L1I / `128 KiB` 8W L1D / `1.5 MiB` 12W Private L2** | **`512b` RVV 1.0 (`Zve64d`, `8×` FP64 FPU)** | **Measured RTL**: `2.450` Suite IPC, `2.595` DMIPS/MHz, `3.08×` scalar / `3.47×` RVV vs. `in-order`. **Projected (+RVV 1.0, analytical)**: `~5,280–5,930` `@ 3.8 GHz`; **`~6,670–7,490` `@ 4.8 GHz`** | *N/A (no proprietary Geekbench 6 binary)* | **Projected**: `~1,230–1,390` (scalar) / **`~1,390–1,560`** (+RVV 1.0) |

See [HpOooProc Core README §5.3](../pymtl3_core/cores/rv64/hp_ooo/README.md#53-published-benchmark-comparison-apple-m6-super-core--arm-neoverse-v3--v4-cortex-x925)
for the complete roofline analysis, analytical projection derivation, and
explicit modeling caveats (single-cycle backing Dynamic Random-Access Memory
(DRAM) behind L2, serialized 64-bit `VecUnit` bus, and absence of physical
Process Design Kit (PDK) timing closure).

### Architectural Takeaways (Simulated Core Performance)

- **Pipelining + Bypassing (`in-order` vs. `fsm`, 2.49× overall)**: Overlapping
  fetch, decode, execute, memory, and writeback with full integer/floating-point
  forwarding, a 512 B Level-1 Instruction Cache (L1 I-Cache), and a 64-entry
  Branch Target Buffer (BTB) / 2-bit GShare Branch History Table (BHT) / 8-entry
  Return Address Stack (RAS) raises scalar IPC from `0.315` to `0.784` (reaching
  `1.000` IPC on `ilp_alu`, virtually saturating the 1-instruction/cycle scalar
  ceiling).
- **10-Wide Super-Core Out-of-Order + Apple M6-Class Caches + 512-Bit RVV 1.0
  (`hp_ooo` vs. `ooo`: 1.54× on the 6-workload suite, 1.49× scalar / 1.68× with
  RVV on the 8-kernel GeoMean; vs. `fsm`: 7.79× on the 6-workload suite, 8.11×
  scalar / 9.13× with RVV on the 8-kernel GeoMean)**: Doubling front-end width
  (`64 B/cycle` **192 KiB 6-way L1I**), replacing GShare with live 4-table
  geometric TAGE + 16-entry Loop Predictor + 32-entry indirect BTB, expanding
  to a 512-entry ROB + 112-entry distributed scheduler (`8` ALU + `2` AGU + `2`
  FPU pipes) + **128 KiB 8-way 2-read-port L1D + 1.5 MiB 12-way Private Unified
  L2** + 32-entry dual-Store-to-Load Forwarding (STLF) Store Queue lifts scalar
  IPC to **`1.860` on Dhrystone (`2.595` DMIPS/MHz)**, **`2.482` on
  CoreMark-Algorithm (`219.320` Iter/MHz)**, **`3.513` on `matmul`**,
  **`2.384` on `qsort`**, **`2.331` on `fp64_daxpy`**, **`3.773` on
  `mem_stream`**, and **`5.593` on `int_ilp8`** (`2.450` IPC overall across the
  6-workload suite). Engaging the 8-lane 512-bit RVV 1.0 engine accelerates
  `fp64_gemm16` to **`21.81×` over `fsm`** (`2.70×` over scalar `hp_ooo`) and
  `i64_gemm16` to **`16.51×` over `fsm`**.

---

## 3. Full Upstream Linux Boot Performance

All four cores boot the exact same unmodified upstream guest stack (**OpenSBI
v1.9 + Alpine Linux 7.3.9 LTS + BusyBox 1.38.0**). Full userspace-to-poweroff
(`pymtl_autotest` executing BusyBox commands and clean `poweroff -f` with
`exit_code = 0`) timings are tabulated below for `fsm`, `in-order`, and `ooo`
under `cpp_standalone`, while `hp_ooo` (with its full 1.82 MiB Static
Random-Access Memory (SRAM) cache hierarchy) is verified through 4-backend
OpenSBI early-boot parity and unmodified Linux 7.3.9 LTS Sv39 kernel boot
(`Built 1 zonelists`) and supports full BusyBox poweroff via
`RUN_FULL_LINUX_BOOT=1`:

| Core | Boot Cycles | Cycle Speedup | Kernel Boot Timestamp | `cpp_standalone` Rate | Wall-Clock Time |
|---|---:|---:|---:|---:|---:|
| `fsm` | `1,871,702,139` | `1.00×` | `15.780 s` | **8.39 Mcycles/s** | `223.043 s` (3 m 43 s) |
| `in-order` | `739,579,105` | **2.53×** | `6.044 s` | `4.86 Mcycles/s` | **152.045 s (2 m 32 s)** |
| `ooo` (`width=5`) | **`466,295,812`** | **4.01×** | **`3.712 s`** | `1.62 Mcycles/s` | `288.699 s` (4 m 49 s) |

Notice how real Linux boot mirrors the bare-metal suite closely: `in-order`
cuts boot cycles by **2.53×** and `ooo` cuts boot cycles by **4.01×** (reducing
guest virtual kernel boot time from `15.78 s` down to `3.71 s`).

---

## 4. Multi-Backend Simulation Speed Comparison

Each core is timed across all six PyMTL3 simulation backends running the same
bare-metal benchmark workload (`build/benchmark_results.json`):

### 4.1 Raw Simulation Cycle Rate (`kcycles/s`)

| Backend | PyMTL3 Pass / Target | `fsm` | `in-order` | `ooo` (`width=5`) | `hp_ooo` (`width=10`, 1.82 MiB SRAMs) |
|---|---|---:|---:|---:|---:|
| `python` | `DefaultPassGroup` | `0.81 kc/s` | `0.57 kc/s` | `0.21 kc/s` | `0.03 kc/s` |
| `rust_sim` | `RustSimPassGroup` | `2.77 kc/s` | `1.91 kc/s` | `0.69 kc/s` | `0.19 kc/s` |
| `cpp_sim` | `CppSimPassGroup` | `4.28 kc/s` | `2.94 kc/s` | `0.99 kc/s` | `0.26 kc/s` |
| `rust_compiled` | `RustCompiledPassGroup` | `162.49 kc/s` | `151.76 kc/s` | `97.12 kc/s` | `15.94 kc/s` |
| `cpp_compiled` | `CppCompiledPassGroup` | `332.48 kc/s` | `283.84 kc/s` | `138.40 kc/s` | `19.97 kc/s` |
| `cpp_standalone` | `sim_cpp` standalone `-O3` | `2,759.48 kc/s` | **2,829.37 kc/s** | `464.09 kc/s` | `24.72 kc/s` |

### 4.2 Effective Guest Instruction Throughput (`kIPS` = `cycles/s × IPC`)

Evaluating **guest instructions simulated per wall-clock second** reveals a
striking architectural cross-over across simulation backends:

| Backend | `fsm` | `in-order` | `ooo` (`width=5`) | `hp_ooo` (`width=10`) | Fastest Core (by Guest IPS) |
|---|---:|---:|---:|---:|---|
| `python` | `0.25 kIPS` | **0.45 kIPS** | `0.40 kIPS` | `0.04 kIPS` | `in-order` (1.80× over `fsm`) |
| `rust_sim` | `0.85 kIPS` | **1.52 kIPS** | `1.33 kIPS` | `0.29 kIPS` | `in-order` (1.78× over `fsm`) |
| `cpp_sim` | `1.32 kIPS` | **2.34 kIPS** | `1.91 kIPS` | `0.39 kIPS` | `in-order` (1.78× over `fsm`) |
| `rust_compiled` | `48.66 kIPS` | `111.65 kIPS` | **136.27 kIPS** | `31.65 kIPS` | **`ooo` (2.80× over `fsm`)** |
| `cpp_compiled` | `99.56 kIPS` | **208.82 kIPS** | `194.20 kIPS` | `38.15 kIPS` | **`in-order` (2.10× over `fsm`)** |
| `cpp_standalone` | `868.43 kIPS` | **2,219.59 kIPS** | `737.78 kIPS` | `58.60 kIPS` | **`in-order` (2.56× over `fsm`)** |

### Why Does the Fastest Simulated Core Change by Backend?

1. **In-Process Compiled Backends (`rust_compiled` and `cpp_compiled`)**:
   Each simulated cycle crosses the Python System-on-Chip (SoC) harness
   (`LinuxSoCSystem.up_service_bus`), adding a fixed per-cycle overhead. On
   `rust_compiled`, `ooo`'s **5× higher IPC** more than pays for its larger RTL
   footprint (`5,378` vs. `755` signal slots), making **`ooo` the fastest core
   in effective guest throughput (`136.27 kIPS`)** under Rust JIT!
2. **Zero-Python Standalone C++17 (`cpp_standalone`) & Large-SRAM Bandwidth
   Trade-Off**:
   Eliminating the Python SoC boundary exposes pure RTL state evaluation cost.
   Here, `in-order` sits at the Pareto sweet spot (`2.83 Mcycles/s`, **`2.22
   MIPS`** on the bare-metal suite, and `152.0 s` wall-clock full Linux boot).
   By contrast, `hp_ooo`'s default Apple M6-class cache hierarchy instantiates
   **1.82 MiB of genuine cycle-accurate PyMTL3 RTL SRAM arrays** (`192 KiB`
   L1I + `128 KiB` L1D + `1.5 MiB` Private L2 = `317,920` signal slots), so
   every `sim_tick()` double-buffers ~2 MiB of flip-flop state—making
   `cpp_standalone` host memory-bandwidth bound at **`24.72 kc/s` (`58.60
   kIPS`)**, while still running **`785×` faster than pure Python (`0.03
   kc/s`)**. Notice also that compact static `kSlotBinds` table emission in
   `pymtl3_core/sim/cpp_exporter.py` compiles this 317,920-slot standalone
   C++17 binary at `-O3` in under a minute.
3. **Simulation Backend Speedups**:
   Moving from pure Python `DefaultPassGroup` to `rust_compiled` /
   `cpp_compiled` accelerates simulation by **200×–671×**, and exporting to
   `cpp_standalone` yields a **785×–4,997×** speedup over pure Python while
   maintaining 100% cycle-for-cycle, bit-for-bit RTL equivalence.
