# Verification Report

This document summarizes the verification methodology, automated test suite
coverage, microarchitecture-specific and RISC-V Vector 1.0 (RVV 1.0) test
suites, zero-fallback native compilation checks, multi-backend bit-exact
equivalence, and end-to-end unmodified upstream Linux boot validation across
all four built-in cores (`fsm`, `in-order`, configurable 5-wide `ooo`, and
flagship 10-wide RV64GCV super-core `hp_ooo`) in `pymtl3-core`.

---

## 1. Verification Strategy

Verification is organized into five escalating layers:

1. **Shared Subunit Register-Transfer Level (RTL) and Peripheral Unit Tests**:
   Verify arithmetic/multiply/divide (`IntAluMulDiv`), compressed instruction
   expansion (`RvcDecomp`), IEEE-754 floating-point arithmetic
   (`Fpu`), Sv39 Translation Lookaside Buffer (TLB) (`Sv39Tlb`), and
   System-on-Chip (SoC) peripherals (Core-Local Interruptor (CLINT), SiFive
   Platform-Level Interrupt Controller (PLIC), NS16550A Universal Asynchronous
   Receiver-Transmitter (UART), BootROM, and Flattened Device Tree (FDT v17)
   Device Tree Blob (DTB)) in isolation.
2. **Core Interface Contract & Privileged / Sv39 Memory Management Unit (MMU)
   Tests (Shared Across Every Core)**:
   Validate every registered core against `validate_core_interface()` and
   execute bare-metal RISC-V 64-bit assembly and C suites covering Machine
   (`M`), Supervisor (`S`), and User (`U`) modes, Control and Status Register
   (CSR) privilege and Write-Any-Read-Legal (WARL) rules, Sv39 4 KiB / 2 MiB /
   1 GiB translation, traps, interrupts, RV64A atomics, lazy Floating-Point
   Unit (FPU) context tracking, misaligned accesses, and zero Python fallback
   compilation.
3. **Core-Specific Microarchitecture & RVV 1.0 Verification Suites**:
   Dedicated white-box and stress suites targeting each pipeline's specific
   hazards, predictors, caches, renaming tables, store queues, speculative
   recovery paths, and 512-bit vector instructions
   (`tests/test_inorder_microarch.py` for `in-order`;
   `tests/test_ooo_microarch.py` for `ooo` across configurable `width = 1, 2,
   4, 5, 8`; `tests/test_hp_ooo_microarch.py` for `hp_ooo` covering 10-wide
   width scaling, 16-slot Branch Checkpoint Table recovery, live 4-table Tagged
   Geometric History Length (TAGE) + 16-entry Loop + indirect Branch Target
   Buffer (BTB) allocation, 192 KiB Level-1 Instruction Cache (L1I) / 128 KiB
   2-read-port Level-1 Data Cache (L1D) / 1.5 MiB Private Level-2 (L2) cache
   hierarchy + 32-entry dual-Store-to-Load Forwarding (STLF) Store Queue (SQ),
   and 512-bit RVV 1.0 `Zve64d` Int/FP64/masking/reductions/edge cases/Sv39
   `vstart` page-fault resume + 3-backend parity).
4. **Six-Backend Bit-Exact Differential Equivalence (All Four Cores)**:
   Run both a full M/S/U-mode Sv39 Micro-Operating System (Micro-OS) workload
   and early unmodified OpenSBI v1.9 boot across pure Python
   (`DefaultPassGroup`), C++17 runtime (`CppSimPassGroup`), C++17 compiled
   (`CppCompiledPassGroup`), Rust runtime (`RustSimPassGroup`), Rust Cranelift
   Just-In-Time (JIT) compiled (`RustCompiledPassGroup`), and the standalone
   zero-Python C++17 binary (`cpp_standalone`)—asserting identical cycle count,
   retired instruction count (`minstret`), final Program Counter (`PC`), final
   privilege mode, exit code, and UART output.
5. **End-to-End Unmodified Upstream Linux Boot (All Four Cores)**:
   Boot official upstream OpenSBI v1.9, unmodified Alpine Linux 7.3.9
   Long-Term Support (LTS) (`Image`), and BusyBox 1.38.0 (`initramfs.cpio`) on
   all four cores (`fsm`, `in-order`, `ooo`, and `hp_ooo`), verifying OpenSBI
   4-backend early boot parity and Sv39 kernel boot across every core, plus
   full User-mode `/init` to clean Supervisor Binary Interface (SBI) System
   Reset (`SRST`) poweroff (`exit_code = 0`).

---

## 2. Automated Test Suite Summary (448 Total Tests)

All automated tests run via `pytest -v` (core-level suites automatically
parametrize over every registered Central Processing Unit (CPU) core in
`pymtl3_core/cores/registry.py`, or target a single core via
`pytest -v --core <name>`). Co-located `test/*_test.py` suites cover every
shared unit, structure, ISA helper, and Batten-style processor test without
requiring external toolchains or Linux images; installing `clang`/`lld`/`llvm`
and running `python scripts/fetch_linux_images.py` enables the full bare-metal,
RVV 1.0, and OpenSBI/Linux suites (plus 4 opt-in full BusyBox userspace
poweroff tests via `RUN_FULL_LINUX_BOOT=1`):

| Test Suite | Tests | Scope | What Is Verified |
|---|---:|---|---|
| `pymtl3_core/units/**/test/*_test.py` | 47 | Shared Units | `IntAluMulDiv`, `RvcDecomp`, `InstDecode`, `ImmGen`, `Fpu` (including IEEE-754 `NV`/`DZ`/`OF`/`UF`/`NX` `fflags` & after-rounding tininess), `AmoAlu`, `MemAlign`, `RegFile`, `CsrFile` (including optional `has_vector=True` RVV CSRs), `Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw`, `VecUnit` (`VecDecode` + 512-bit RVV 1.0), plus zero-fallback compilation |
| `pymtl3_core/structures/test/*_test.py` | 25 | Shared Structures | `BranchPred`, `TageBranchPred`, `L1ICache`, `HpL1ICache`, `HpL1DCache`, `HpL2Cache`, `FetchQueue`, `RenameTable`, `ReorderBuffer`, `StoreQueue`, `IssueQueue`, plus zero-fallback compilation |
| `pymtl3_core/isa/test/disasm_test.py` | 2 | Instruction Set Architecture (ISA) Helpers | RV64GC / RISC-V Compressed (RVC) disassembly, tiny 4-char trace formatting, and assembler roundtrips |
| `pymtl3_core/cores/rv64/{fsm,inorder,ooo,hp_ooo}/test/*_test.py` | 206 | All 4 Cores (`BaseProcTests`) | Co-located Batten `mngr2proc`/`proc2mngr` suites per core (CSR, RV64I Arithmetic Logic Unit (ALU)/imm/mem/branch, RV64M, RV64A, RV64FD + `fcsr.fflags` + wrong-path isolation, RV64C, Privileged/Sv39 MMU, random delays, standalone C++17 cycle parity, and zero-fallback compilation) |
| `tests/test_verilog_translation.py` | 48 | All 44 RTL Modules | `VerilogTranslationPass` + `verilator --lint-only` across all 22 units (including `VecDecode`/`VecUnit`), 13 structure configs (including `TageBranchPred`, `HpL1ICache`, `HpL1DCache`, `HpL2Cache`), 5 `hp_ooo` subunits, and all 4 cores, plus `0` combinational Strongly Connected Components (SCCs) verification across all 4 cores |
| `tests/test_packaging_and_compat.py` + `tests/test_batten_proc_suite.py` | 21 | Packaging & Harness | Pip package layout, Command-Line Interface (CLI) entry points, `SparseMemoryImage` / `ProcTestHarness` integration |
| `tests/test_peripherals.py` | 5 | Shared SoC | CLINT `mtime`/`mtimecmp`/`msip`, SiFive PLIC priority/claim/complete, NS16550A UART Transmit (`TX`), Receive (`RX`), Divisor Latch Access Bit (`DLAB`), loopback, and Interrupt Request (`IRQ`) behavior, plus FDT v17 DTB (including parameterized ISA / optional RVV advertisement) & BootROM |
| `tests/test_core_registry.py` | 7 | Pluggability | Incomplete-core validator rejection & registry lookup/duplicate/entry-point guards + metadata, source discovery, and `validate_core_interface()` contract compliance across all 4 cores |
| `tests/test_privileged_and_mmu.py` | 44 | Shared (11 × 4 cores) | M/S/U transitions & trap delegation; CSR privilege/WARL & `satp` Sv48/Sv57 rejection; Sv39 4K/2M/1G + `SUM`/`MXR`/`A=0`/`D=0`/non-canonical faults & page-straddling 32-bit fetch (`stval = pc+2`); `mstatus.MPRV`; lazy FPU trapping & `mstatus.SD`; RV64A Load-Reserved (`LR`), Store-Conditional (`SC`), and Atomic Memory Operations (`AMO`); misaligned page-crossing loads/stores; CLINT + PLIC + `WFI` interrupts; `CSR_MIP` non-latching of PLIC `seip`; `FCVT.S.D`/`D.S` invalid `rs2` trap; M-mode vs. S-mode IRQ priority; zero Python fallback compilation (`sim_cpp` & `sim_rust`) |
| `tests/test_backends_equivalence.py` | 8 | Shared (2 × 4 cores) | Bit-exact, cycle-exact 6-backend equivalence on a full M/S/U + Sv39 + IRQ Micro-OS; cycle-exact `stop_on_text` and `stdin_after` parity between pure Python and `cpp_standalone` |
| `tests/test_linux_boot.py` | 12 | Shared (3 × 4 cores) | 4-backend bit-exact parity on real OpenSBI v1.9 early boot (`python`, `rust_compiled`, `cpp_compiled`, `cpp_standalone`); OpenSBI v1.9 + Linux 7.3.9 LTS Sv39 kernel boot; opt-in full Linux + BusyBox userspace + `poweroff -f` (`RUN_FULL_LINUX_BOOT=1`) |
| `tests/test_inorder_microarch.py` | 3 | `in-order` specific | Execute-to-Execute (`EX-to-EX`), Memory-to-Execute (`MEM-to-EX`), and Writeback-to-Decode (`WB-to-ID`) Int+FP forwarding chains & load-use stall; Branch Target Buffer (BTB) / 2-bit GShare / Return Address Stack (RAS) loop & call/return Instructions Per Cycle (IPC); L1 I-Cache store-snoop invalidation & `FENCE.I` self-modifying code coherence |
| `tests/test_ooo_microarch.py` | 4 | `ooo` specific | Configurable superscalar width scaling (`width = 1, 2, 4, 5, 8`, zero Python fallback across all widths, `> 2.0` IPC on the unit loop at `width=5`); Write-After-Read (WAR) / Write-After-Write (WAW) Register Alias Table (RAT) renaming & 56-cycle `FDIV.D` overlap; 1-cycle STLF & partial-overlap memory disambiguation; eager branch misprediction RAT / Floating-Point RAT (FRAT) recovery, wrong-path fault squash, & non-speculative Memory-Mapped Input/Output (MMIO) load guard |
| `tests/test_hp_ooo_microarch.py` | 16 | `hp_ooo`, M6 Caches & RVV 1.0 | 10-wide IPC (`> 4.0`) & monotonic width scaling (`width = 4, 6, 10`); 16-slot Hardware Branch Checkpoint Table 1-cycle RAT recovery; 4-table geometric TAGE + 16-entry Loop + 32-entry indirect BTB (`is_indirect` gating, multi-commit loop accumulation, & live white-box allocation check); 192 KiB L1I / 128 KiB 2R L1D / 1.5 MiB L2 hierarchy eviction/coherence/`SFENCE.VMA`/`FENCE.I`/refill-race guard + 32-entry dual-STLF SQ + L1D bus-error invalidation + MMIO guard; real `clang -march=rv64gcv` 512-bit RVV 1.0 Int/FP64/masking/reductions/memory (`vlenb == 64`, `mstatus.VS` trap & partial-fault `VS=Dirty`), unaligned masked/strided sub-byte memory, strict illegal-encoding & `EMUL > 8` trapping, undisturbed mask-compare `v0` overlap, Sv39 page-crossing `vstart` demand-map resume, & 3-backend bit-exact RVV parity |
| **Total** | **448** | **All Units, Structures & 4 Cores** | **444 default active (with RV64GCV toolchain + `./images/`) + 4 opt-in full Linux boot tests** |

---

## 3. Zero-Fallback Native Compilation Verification

`tests/test_privileged_and_mmu.py::test_zero_python_fallback_compilation`
verifies that **every `@update` and `@update_ff` block** inside every
registered core compiles natively with **zero Python fallback blocks** under
both `CppCompiledPassGroup` and `RustCompiledPassGroup`:

| Core | `CppCompiledPassGroup` Native / Fallback | `RustCompiledPassGroup` Native / Fallback | Signal Slots (`CppCompiledPassGroup`) |
|---|---:|---:|---:|
| `fsm` (`FsmProc`) | **48 / 48** (`0` fallback) | **48 / 48** (`0` fallback) | `755` |
| `in-order` (`InOrderProc`) | **61 / 61** (`0` fallback) | **61 / 61** (`0` fallback) | `1,628` |
| `ooo` (`OooProc`, `width=5`) | **112 / 112** (`0` fallback) | **112 / 112** (`0` fallback) | `5,378` |
| `hp_ooo` (`HpOooProc`, `width=10`) | **272 / 272** (`0` fallback) | **272 / 272** (`0` fallback) | `323,283` *(1.82 MiB Static Random-Access Memory (SRAM))* |

`tests/test_ooo_microarch.py` additionally verifies `python_blocks == 0` for
`OooProc(width=w)` across `w ∈ {1, 2, 4, 5, 8}`.

---

## 4. End-to-End Upstream Linux Boot Verification (All Four Cores)

### Guest Software Stack (Unmodified Upstream Binaries)
- **Firmware**: OpenSBI v1.9 (`fw_jump.bin`, `generic` platform, 277,840 bytes)
- **Kernel**: Alpine Linux `7.3.9-0-lts` RISC-V 64-bit uncompressed `Image`
  (31,775,232 bytes, `#1-Alpine SMP PREEMPT_DYNAMIC`)
- **Userspace**: Static BusyBox 1.38.0 inside uncompressed `initramfs.cpio`
  (1,036,792 bytes)

### Verified Results Across All Four Cores (`cpp_standalone`, `clang++ -O3`)

| Core | Boot Cycles | Cycle Speedup | `csr_minstret` at Poweroff* | Kernel Timestamp | `cpp_standalone` Rate | Wall-Clock Time | Final State |
|---|---:|---:|---:|---:|---:|---:|---|
| `fsm` | `1,871,702,139` | `1.00×` | `387,012,378` | `15.780 s` | **8.39 Mcycles/s** | `223.043 s` | `PYMTL3_LINUX_USERSPACE_OK`, `Poweroff: True (exit_code=0)`, `PC=0xffffffff80736788 (priv=1)` |
| `in-order` | `739,579,105` | **2.53×** | `365,787,787` | `6.044 s` | `4.86 Mcycles/s` | **152.045 s** | `PYMTL3_LINUX_USERSPACE_OK`, `Poweroff: True (exit_code=0)`, `PC=0xffffffff80736788 (priv=1)` |
| `ooo` (`width=5`) | **`466,295,812`** | **4.01×** | `406,851,940` | **`3.712 s`** | `1.62 Mcycles/s` | `288.699 s` | `PYMTL3_LINUX_USERSPACE_OK`, `Poweroff: True (exit_code=0)`, `PC=0xffffffff80736788 (priv=1)` |
| `hp_ooo` (`width=10`, 1.82 MiB SRAMs) | OpenSBI + Sv39 kernel boot verified (`Built 1 zonelists`) | — | — | — | `24.72 kc/s` *(1.82 MiB SRAM BW bound)* | `~6.5 min` *(to `Built 1 zonelists`)* | 4-backend OpenSBI parity PASSED + Linux 7.3.9 LTS Sv39 boot PASSED (opt-in full BusyBox via `RUN_FULL_LINUX_BOOT=1` or compact cache config) |

*\*Note: Linux's `riscv-pmu-sbi` driver writes `mcountinhibit = 0x5` mid-boot,
legitimately pausing `mcycle`/`minstret` counter increments while execution
continues normally.*

### Reproduction Commands

```bash
# Boot any registered core end-to-end to BusyBox userspace and clean poweroff:
for CORE in fsm in-order ooo hp_ooo; do
  python scripts/boot_linux.py \
    --core "$CORE" \
    --backend cpp_standalone \
    --dram-mb 128 \
    --max-cycles 2200000000 \
    --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"
done
```

### Multi-Backend Early Boot Cross-Check

`tests/test_linux_boot.py::test_opensbi_early_boot_multi_backend_parity`
executes real OpenSBI v1.9 cold boot (BootROM handoff, Physical Memory
Protection probing, Flattened Device Tree scanning, and early platform
initialization) across `python`, `rust_compiled`, `cpp_compiled`, and
`cpp_standalone` for **all four cores** (`fsm`, `in-order`, `ooo`, `hp_ooo`)
and asserts bit-for-bit identical `cycles`, `instret`, `final_pc`,
`final_priv`, and `uart_output`. Additionally,
`test_opensbi_and_linux_sv39_kernel_boot` verifies unmodified OpenSBI v1.9 ->
Linux 7.3.9 LTS Sv39 kernel boot through `Built 1 zonelists` across all four
cores (including `hp_ooo` with its default 192 KiB L1I, 128 KiB L1D, and
1.5 MiB Private L2).

### Bare-Metal Benchmark Cyclic Redundancy Check (CRC) Verification

In addition to `pytest`, `scripts/run_benchmarks.py` executes all six
bare-metal RISC-V 64-bit General-Purpose plus Compressed (RV64GC) workloads
(`dhrystone`, `coremark`, `matmul`, `qsort`, `daxpy`, `ilp_alu`) on `fsm`,
`in-order`, `ooo`, and `hp_ooo` and asserts bit-exact 64-bit CRC agreement on
every kernel (`0x0000000000d2050d`, `0x00000000000022de`, `0x8abd95403c323f20`,
`0xed96b3dc031c9730`, `0x0000000000080400`, `0x1d19db3b38b1c7df`), while
`scripts/run_supercore_benchmarks.py` asserts bit-exact 64-bit CRC agreement
across all four scalar cores and 512-bit RVV 1.0 on all 8 super-core kernels.
See [Benchmark Report](benchmarks.md).
