# Verification Report

This document summarizes the verification methodology, automated test suite
coverage, microarchitecture-specific test suites, zero-fallback native
compilation checks, multi-backend bit-exact equivalence, and end-to-end
unmodified upstream Linux boot validation across all three built-in cores
(`fsm`, `in-order`, and configurable 5-wide `ooo`) in `pymtl3-core`.

---

## 1. Verification Strategy

Verification is organized into five escalating layers:

1. **Shared Subunit Register-Transfer Level (RTL) and Peripheral Unit Tests**:
   Verify arithmetic/multiply/divide (`AluMulDivRTL`), compressed instruction
   expansion (`RvcDecompressorRTL`), IEEE-754 floating-point arithmetic
   (`FpuRTL`), Sv39 Translation Lookaside Buffer (TLB) (`Sv39TlbRTL`), and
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
3. **Core-Specific Microarchitecture Verification Suites**:
   Dedicated white-box and stress suites targeting each pipeline's specific
   hazards, predictors, caches, renaming tables, store queues, and speculative
   recovery paths (`tests/test_inorder_microarch.py` for `in-order`;
   `tests/test_ooo_microarch.py` for `ooo` across configurable `width = 1, 2,
   4, 5`).
4. **Six-Backend Bit-Exact Differential Equivalence (All Three Cores)**:
   Run both a full M/S/U-mode Sv39 Micro-Operating System (Micro-OS) workload
   and early unmodified OpenSBI v1.9 boot across pure Python
   (`DefaultPassGroup`), C++17 runtime (`CppSimPassGroup`), C++17 compiled
   (`CppCompiledPassGroup`), Rust runtime (`RustSimPassGroup`), Rust Cranelift
   Just-In-Time (JIT) compiled (`RustCompiledPassGroup`), and the standalone
   zero-Python C++17 binary (`cpp_standalone`)—asserting identical cycle count,
   retired instruction count (`minstret`), final Program Counter (`PC`), final
   privilege mode, exit code, and UART output.
5. **End-to-End Unmodified Upstream Linux Boot (All Three Cores)**:
   Boot official upstream OpenSBI v1.9, unmodified Alpine Linux 7.3.9
   Long-Term Support (LTS) (`Image`), and BusyBox 1.38.0 (`initramfs.cpio`) on
   every core (`fsm`, `in-order`, and `ooo`) from reset vector through User-mode
   `/init` commands to clean Supervisor Binary Interface (SBI) System Reset
   (`SRST`) poweroff (`exit_code = 0`).

---

## 2. Automated Test Suite Summary (74 Total Tests)

All automated tests run via `pytest -v` (core-level suites automatically
parametrize over every registered Central Processing Unit (CPU) core in
`rv64gc_linux/cores/registry.py`, or target a single core via
`pytest -v --core <name>`). After fetching upstream guest images via `python scripts/fetch_linux_images.py`, **71 active tests pass
by default** and **3 opt-in full Linux userspace poweroff tests** (one per core)
enable via `RUN_FULL_LINUX_BOOT=1` (without `./images/`, the 9 Linux boot tests
skip cleanly, yielding 65 passed and 9 skipped):

| Test Module | Tests | Scope | What Is Verified |
|---|---:|---|---|
| `tests/test_alu_mul_div.py` | 2 | Shared RTL | RV64I arithmetic/logic/shifts (`*W` sign extension); RV64M `MUL`, `MULH`, `MULHSU`, `MULHU`, `MULW`, `DIV*`, `REM*` including divide-by-zero and `INT64_MIN / -1` overflow |
| `tests/test_rvc_decompressor.py` | 2 | Shared RTL | RV64C Quadrants 0, 1, and 2 decompression, 32-bit pass-through, and illegal/reserved compressed encodings (`C.LWSP rd=0`, `C.ADDI16SP imm=0`, `C.LUI rd=0/2`) |
| `tests/test_fpu.py` | 3 | Shared RTL | IEEE-754 binary64/binary32 arithmetic, NaN-boxing, conversions (`FCVT.*`), iterative restoring `FDIV`/`FSQRT`, Fused Multiply-Add (FMA) cancellation, and Round-Down (`RDN`) zero sign |
| `tests/test_tlb.py` | 3 | Shared RTL | `Sv39TlbRTL` 4 KiB direct-mapped lookup, 2 MiB & 1 GiB superpages, Address Space Identifier (ASID) isolation, Global (`PTE.G=1`) cross-ASID overwrite, and 1-cycle `SFENCE.VMA` flush |
| `tests/test_peripherals.py` | 4 | Shared SoC | CLINT `mtime`/`mtimecmp`/`msip`, SiFive PLIC priority/claim/complete, NS16550A UART Transmit (`TX`), Receive (`RX`), Divisor Latch Access Bit (`DLAB`), loopback, and Interrupt Request (`IRQ`) behavior, plus FDT v17 DTB & BootROM |
| `tests/test_core_registry.py` | 5 | Pluggability | Incomplete-core validator rejection & registry lookup/duplicate guard (2 tests) + metadata, source discovery, and `validate_core_interface()` contract compliance across all 3 cores (3 tests) |
| `tests/test_privileged_and_mmu.py` | 33 | Shared (11 × 3 cores) | M/S/U transitions & trap delegation; CSR privilege/WARL & `satp` Sv48/Sv57 rejection; Sv39 4K/2M/1G + `SUM`/`MXR`/`A=0`/`D=0`/non-canonical faults & page-straddling 32-bit fetch (`stval = pc+2`); `mstatus.MPRV`; lazy FPU trapping & `mstatus.SD`; RV64A Load-Reserved (`LR`), Store-Conditional (`SC`), and Atomic Memory Operations (`AMO`); misaligned page-crossing loads/stores; CLINT + PLIC + `WFI` interrupts; `CSR_MIP` non-latching of PLIC `seip`; `FCVT.S.D`/`D.S` invalid `rs2` trap; M-mode vs. S-mode IRQ priority; zero Python fallback compilation (`sim_cpp` & `sim_rust`) |
| `tests/test_backends_equivalence.py` | 6 | Shared (2 × 3 cores) | Bit-exact, cycle-exact 6-backend equivalence on a full M/S/U + Sv39 + IRQ Micro-OS; cycle-exact `stop_on_text` and `stdin_after` parity between pure Python and `cpp_standalone` |
| `tests/test_linux_boot.py` | 9 | Shared (3 × 3 cores) | 4-backend bit-exact parity on real OpenSBI v1.9 early boot (`python`, `rust_compiled`, `cpp_compiled`, `cpp_standalone`); OpenSBI v1.9 + Linux 7.3.9 LTS Sv39 kernel boot; opt-in full Linux + BusyBox userspace + `poweroff -f` (`RUN_FULL_LINUX_BOOT=1`) |
| `tests/test_inorder_microarch.py` | 3 | `in-order` specific | Execute-to-Execute (`EX-to-EX`), Memory-to-Execute (`MEM-to-EX`), and Writeback-to-Decode (`WB-to-ID`) Int+FP forwarding chains & load-use stall; Branch Target Buffer (BTB) / 2-bit GShare / Return Address Stack (RAS) loop & call/return Instructions Per Cycle (IPC); Level-1 (L1) Instruction Cache (I-Cache) store-snoop invalidation & `FENCE.I` self-modifying code coherence |
| `tests/test_ooo_microarch.py` | 4 | `ooo` specific | Configurable superscalar width scaling (`width = 1, 2, 4, 5, 8`, zero Python fallback across all widths, `> 2.0` IPC on the unit loop at `width=5`); Write-After-Read (WAR) / Write-After-Write (WAW) Register Alias Table (RAT) renaming & 56-cycle `FDIV.D` overlap; 1-cycle Store-to-Load Forwarding (STLF) & partial-overlap memory disambiguation; eager branch misprediction RAT/FRAT recovery, wrong-path fault squash, & non-speculative Memory-Mapped Input/Output (MMIO) load guard |
| **Total** | **74** | **All 3 Cores** | **71 default passed + 3 opt-in full Linux boot tests** |

---

## 3. Zero-Fallback Native Compilation Verification

`tests/test_privileged_and_mmu.py::test_zero_python_fallback_compilation`
verifies that **every `@update` and `@update_ff` block** inside every
registered core compiles natively with **zero Python fallback blocks** under
both `CppCompiledPassGroup` and `RustCompiledPassGroup`:

| Core | `CppCompiledPassGroup` Native / Fallback | `RustCompiledPassGroup` Native / Fallback | Signal Slots (C++ / Rust) |
|---|---:|---:|---:|
| `fsm` (`FsmRV64GCCoreRTL`) | **14 / 14** (`0` fallback) | **14 / 14** (`0` fallback) | `553` / `553` |
| `in-order` (`InOrderRV64GCCoreRTL`) | **15 / 15** (`0` fallback) | **15 / 15** (`0` fallback) | `1,399` / `1,399` |
| `ooo` (`OooRV64GCCoreRTL`, `width=5`) | **22 / 22** (`0` fallback) | **22 / 22** (`0` fallback) | `3,367` / `3,345` |

`tests/test_ooo_microarch.py` additionally verifies `python_blocks == 0` for
`OooRV64GCCoreRTL(width=w)` across `w ∈ {1, 2, 4, 5, 8}`.

---

## 4. End-to-End Upstream Linux Boot Verification (All Three Cores)

### Guest Software Stack (Unmodified Upstream Binaries)
- **Firmware**: OpenSBI v1.9 (`fw_jump.bin`, `generic` platform, 277,840 bytes)
- **Kernel**: Alpine Linux `7.3.9-0-lts` RISC-V 64-bit uncompressed `Image`
  (31,775,232 bytes, `#1-Alpine SMP PREEMPT_DYNAMIC`)
- **Userspace**: Static BusyBox 1.38.0 inside uncompressed `initramfs.cpio`
  (1,036,792 bytes)

### Verified Results Across All Three Cores (`cpp_standalone`, `clang++ -O3`)

| Core | Boot Cycles | Cycle Speedup | `csr_minstret` at Poweroff* | Kernel Timestamp | `cpp_standalone` Rate | Wall-Clock Time | Final State |
|---|---:|---:|---:|---:|---:|---:|---|
| `fsm` | `1,871,702,139` | `1.00×` | `387,012,378` | `15.780 s` | **8.39 Mcycles/s** | `223.043 s` | `PYMTL3_LINUX_USERSPACE_OK`, `Poweroff: True (exit_code=0)`, `PC=0xffffffff80736788 (priv=1)` |
| `in-order` | `739,579,105` | **2.53×** | `365,787,787` | `6.044 s` | `4.86 Mcycles/s` | **152.045 s** | `PYMTL3_LINUX_USERSPACE_OK`, `Poweroff: True (exit_code=0)`, `PC=0xffffffff80736788 (priv=1)` |
| `ooo` (`width=5`) | **`466,295,812`** | **4.01×** | `406,851,940` | **`3.712 s`** | `1.62 Mcycles/s` | `288.699 s` | `PYMTL3_LINUX_USERSPACE_OK`, `Poweroff: True (exit_code=0)`, `PC=0xffffffff80736788 (priv=1)` |

*\*Note: Linux's `riscv-pmu-sbi` driver writes `mcountinhibit = 0x5` mid-boot,
legitimately pausing `mcycle`/`minstret` counter increments while execution
continues normally.*

### Reproduction Commands

```bash
# Boot any of the three cores end-to-end to BusyBox userspace and clean poweroff:
for CORE in fsm in-order ooo; do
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
`cpp_standalone` for **all three cores** (`fsm`, `in-order`, `ooo`) and asserts
bit-for-bit identical `cycles`, `instret`, `final_pc`, `final_priv`, and
`uart_output`.

### Bare-Metal Benchmark Cyclic Redundancy Check (CRC) Verification

In addition to `pytest`, `scripts/run_benchmarks.py` executes all six
bare-metal RISC-V 64-bit General-Purpose plus Compressed (RV64GC) workloads
(`dhrystone`, `coremark`, `matmul`, `qsort`, `daxpy`, `ilp_alu`) on `fsm`,
`in-order`, and `ooo` and asserts bit-exact 64-bit CRC agreement on every
kernel (`0x0000000000d2050d`, `0x00000000000022de`, `0x8abd95403c323f20`,
`0xed96b3dc031c9730`, `0x0000000000080400`, `0x1d19db3b38b1c7df`). See
[Benchmark Report](benchmarks.md).
