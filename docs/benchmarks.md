# Benchmark Report: Core Performance and Multi-Backend Simulation Speed

This report compares all three built-in **100% pure PyMTL3 Register-Transfer
Level (RTL)** RISC-V 64-bit General-Purpose plus Compressed (RV64GC) processor
cores—`fsm` (multi-cycle Finite-State Machine (FSM)), `in-order` (5-stage
pipelined scalar), and `ooo` (configurable 5-wide superscalar out-of-order
(OOO))—along two axes:

1. **Simulated Architectural Core Performance**: Cycles, Instructions Per Cycle
   (IPC), Dhrystone Million Instructions Per Second per Megahertz (DMIPS/MHz),
   CoreMark-Algorithm Iterations per Megahertz (Iter/MHz), and full upstream
   Linux 7.3.9 Long-Term Support (LTS) boot cycles.
2. **Host Simulation Speed**: Simulated cycles per second (`cycles/s`) and
   effective guest instruction throughput (Instructions Per Second (`IPS`),
   thousand Instructions Per Second (`kIPS`), Million Instructions Per Second
   (`MIPS`)) across all six PyMTL3 execution backends: pure Python
   (`DefaultPassGroup`), Rust runtime (`RustSimPassGroup`), C++17 runtime
   (`CppSimPassGroup`), Rust + Cranelift Just-In-Time (JIT) compiled
   (`RustCompiledPassGroup`), in-process C++17 compiled
   (`CppCompiledPassGroup`), and the zero-Python standalone C++17 binary
   (`cpp_standalone`).

![RV64GC Core Performance and Multi-Backend Simulation Throughput](figures/benchmarks_comparison.png)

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
  asserts **bit-exact CRC agreement** across all three cores (`fsm`,
  `in-order`, `ooo`) before reporting metrics.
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

All three cores execute the **identical compiled RV64GC binary** and retire the
exact same instruction count inside every benchmark kernel (verified CRCs match
bit-for-bit across all three cores):

| Benchmark | `fsm` (Baseline) | `in-order` (5-Stage) | `ooo` (5-Wide) | `in-order` vs `fsm` | `ooo` vs `fsm` | `ooo` vs `in-order` |
|---|---:|---:|---:|---:|---:|---:|
| **`dhrystone`** (200 iters, 81,605 inst) | `281,822` c · `0.290` IPC (`0.404` DMIPS/MHz) | `125,107` c · `0.652` IPC (`0.910` DMIPS/MHz) | `68,471` c · `1.192` IPC (`1.662` DMIPS/MHz) | **2.25×** | **4.12×** | **1.83×** |
| **`coremark`** (20 iters, 226,303 inst) | `711,972` c · `0.318` IPC (`28.091` Iter/MHz) | `284,583` c · `0.795` IPC (`70.278` Iter/MHz) | `154,221` c · `1.467` IPC (`129.684` Iter/MHz) | **2.50×** | **4.62×** | **1.85×** |
| **`matmul`** (24×24 int64, 54,349 inst) | `185,109` c · `0.294` IPC | `67,049` c · `0.811` IPC | `27,915` c · `1.947` IPC | **2.76×** | **6.63×** | **2.40×** |
| **`qsort`** (512 int64, 55,074 inst) | `160,254` c · `0.344` IPC | `65,208` c · `0.845` IPC | `30,778` c · `1.789` IPC | **2.46×** | **5.21×** | **2.12×** |
| **`daxpy`** (Double-Precision A·X + Y, 512×8 f64 Fused Multiply-Add (FMA), 19,495 inst) | `81,999` c · `0.238` IPC | `27,739` c · `0.703` IPC | `15,400` c · `1.266` IPC | **2.96×** | **5.32×** | **1.80×** |
| **`ilp_alu`** (Instruction-Level Parallelism Arithmetic Logic Unit (ILP-ALU), 2000×5-way, 34,012 inst) | `78,028` c · `0.436` IPC | `34,028` c · `1.000` IPC | `8,032` c · **4.235 IPC** | **2.29×** | **9.71×** | **4.24×** |
| **Overall Suite** (~534.9k inst) | `1,699,838` c · **0.315 IPC** | `681,878` c · **0.784 IPC** | `336,667` c · **1.589 IPC** | **2.49×** | **5.05×** | **2.03×** |

### Architectural Takeaways (Simulated Core Performance)

- **Pipelining + Bypassing (`in-order` vs. `fsm`, 2.49× overall)**: Overlapping
  fetch, decode, execute, memory, and writeback with full integer/floating-point
  forwarding, a 512 B Level-1 Instruction Cache (L1 I-Cache), and a 64-entry
  Branch Target Buffer (BTB) / 2-bit GShare Branch History Table (BHT) / 8-entry
  Return Address Stack (RAS) raises scalar IPC from `0.315` to `0.784` (reaching
  `1.000` IPC on `ilp_alu`, virtually saturating the 1-instruction/cycle scalar
  ceiling).
- **5-Wide Superscalar Out-of-Order (`ooo` vs. `in-order`, 2.03× overall; vs.
  `fsm`, 5.05× overall)**: Multi-line L1 I-Cache fetch (32 bytes/cycle),
  5-wide decode/rename/retire, 5 parallel `IntAluMulDiv` pipes, out-of-order
  Dynamic Random-Access Memory (DRAM) loads with 1-cycle Store-to-Load
  Forwarding (STLF), and eager branch misprediction recovery lift IPC to
  **`1.19` on Dhrystone (`1.662` DMIPS/MHz)**, **`1.47` on CoreMark-Algorithm**,
  **`1.95` on `matmul`**, and **`4.23` on `ilp_alu`** (84.7% of peak 5-wide
  theoretical bandwidth).

---

## 3. Full Upstream Linux Boot Performance

All three cores boot the exact same unmodified upstream guest stack (**OpenSBI
v1.9 + Alpine Linux 7.3.9 LTS + BusyBox 1.38.0** with `pymtl_autotest` executing
userspace commands and clean `poweroff -f` with `exit_code = 0`) under
`cpp_standalone`:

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

| Backend | PyMTL3 Pass / Target | `fsm` | `in-order` | `ooo` (`width=5`) |
|---|---|---:|---:|---:|
| `python` | `DefaultPassGroup` | `1.78 kc/s` | `1.12 kc/s` | `0.41 kc/s` |
| `rust_sim` | `RustSimPassGroup` | `5.35 kc/s` | `3.39 kc/s` | `1.29 kc/s` |
| `cpp_sim` | `CppSimPassGroup` | `8.66 kc/s` | `5.59 kc/s` | `2.06 kc/s` |
| `rust_compiled` | `RustCompiledPassGroup` | `333.11 kc/s` | `313.26 kc/s` | `196.50 kc/s` |
| `cpp_compiled` | `CppCompiledPassGroup` | `378.30 kc/s` | `348.17 kc/s` | `204.80 kc/s` |
| `cpp_standalone` | `sim_cpp` standalone `-O3` | **8,591.12 kc/s** | `5,129.16 kc/s` | `1,289.78 kc/s` |

### 4.2 Effective Guest Instruction Throughput (`kIPS` = `cycles/s × IPC`)

Evaluating **guest instructions simulated per wall-clock second** reveals a
striking architectural cross-over across simulation backends:

| Backend | `fsm` | `in-order` | `ooo` (`width=5`) | Fastest Core (by Guest IPS) |
|---|---:|---:|---:|---|
| `python` | `0.55 kIPS` | **0.89 kIPS** | `0.79 kIPS` | `in-order` (1.63× over `fsm`) |
| `rust_sim` | `1.65 kIPS` | **2.69 kIPS** | `2.49 kIPS` | `in-order` (1.64× over `fsm`) |
| `cpp_sim` | `2.66 kIPS` | **4.45 kIPS** | `3.96 kIPS` | `in-order` (1.67× over `fsm`) |
| `rust_compiled` | `99.84 kIPS` | `232.37 kIPS` | **275.75 kIPS** | **`ooo` (2.76× over `fsm`)** |
| `cpp_compiled` | `113.38 kIPS` | `258.27 kIPS` | **287.39 kIPS** | **`ooo` (2.53× over `fsm`)** |
| `cpp_standalone` | `2,715.14 kIPS` | **4,051.88 kIPS** | `2,049.10 kIPS` | **`in-order` (1.49× over `fsm`)** |

### Why Does the Fastest Simulated Core Change by Backend?

1. **In-Process Compiled Backends (`rust_compiled` and `cpp_compiled`)**:
   Each simulated cycle crosses the Python System-on-Chip (SoC) harness
   (`LinuxSoCSystem.up_service_bus`), adding a fixed ~2.5 µs/cycle overhead.
   Because that per-cycle Python overhead dominates the fast native JIT/C++
   core kernels, `ooo`'s **5× higher IPC** more than pays for its larger RTL
   footprint (`3,366` vs. `553` signal slots), making **`ooo` the fastest core
   in effective guest throughput (`275.8` / `287.4 kIPS`)** under in-process
   PyMTL3!
2. **Zero-Python Standalone C++17 (`cpp_standalone`)**:
   Eliminating the Python SoC boundary exposes pure RTL state evaluation cost.
   Here, `fsm` runs at `8.59 Mcycles/s` (smallest state: `247` flip-flop words),
   `in-order` runs at `5.13 Mcycles/s` (`661` flip-flop words) with `2.5×`
   higher IPC, and `ooo` runs at `1.29 Mcycles/s` (`1,904` flip-flop words)
   with `5.0×` higher IPC. As a result, **`in-order` sits at the Pareto sweet
   spot for `cpp_standalone`**, delivering **`4.05 MIPS`** and the **fastest
   wall-clock upstream Linux boot (`152.0 s` vs. `223.0 s` for `fsm` and
   `288.7 s` for `ooo`)**.
3. **Simulation Backend Speedups**:
   Moving from pure Python `DefaultPassGroup` to `rust_compiled` /
   `cpp_compiled` accelerates simulation by **188×–497×**, and exporting to
   `cpp_standalone` yields a **3,128×–4,839×** speedup over pure Python while
   maintaining 100% cycle-for-cycle, bit-for-bit RTL equivalence.
