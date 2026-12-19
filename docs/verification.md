# Verification Report

This document summarizes the verification methodology, test suite coverage,
multi-backend differential equivalence checks, and full end-to-end upstream
Linux boot validation for `pymtl3-rv64gc-core-linux`.

---

## 1. Verification Strategy

Verification is organized into four escalating layers:

1. **Subunit Register-Transfer Level (RTL) and Peripheral Unit Tests**:
   Verify arithmetic, floating-point, compressed instruction expansion, Sv39
   Translation Lookaside Buffer (TLB) matching, and System-on-Chip (SoC)
   peripheral register semantics in isolation.
2. **Privileged Architecture and Sv39 Memory Management Unit (MMU) Tests**:
   Execute bare-metal RISC-V 64-bit assembly and C programs on
   `RV64GCLinuxCoreRTL` + `LinuxSoCSystem` covering Machine (`M`), Supervisor
   (`S`), and User (`U`) modes, Control and Status Register (CSR) enforcement,
   Sv39 4 KiB / 2 MiB / 1 GiB translation, traps, interrupts, atomics, lazy
   Floating-Point Unit (FPU) context tracking, and misaligned accesses.
3. **Six-Backend Bit-Exact Differential Equivalence**:
   Run both a full M/S/U-mode Sv39 Micro-Operating System (Micro-OS) workload
   and early unmodified OpenSBI v1.9 boot across every supported simulation
   backend—pure Python (`DefaultPassGroup`), C++17 runtime (`CppSimPassGroup`),
   C++17 compiled (`CppCompiledPassGroup`), Rust runtime (`RustSimPassGroup`),
   Rust Cranelift Just-In-Time (JIT) compiled (`RustCompiledPassGroup`), and
   the standalone zero-Python C++17 binary (`cpp_standalone`)—asserting
   identical cycle count, retired instruction count (`minstret`), final Program
   Counter (`PC`), final privilege mode, exit code, and Universal Asynchronous
   Receiver-Transmitter (UART) output.
4. **End-to-End Unmodified Upstream Linux Boot**:
   Boot official upstream OpenSBI v1.9, an unmodified Alpine Linux 7.3.9
   Long-Term Support (LTS) RISC-V 64-bit kernel (`Image`), and an uncompressed
   BusyBox 1.38.0 static `initramfs.cpio` root filesystem from reset vector
   through U-mode `/init` shell commands to clean Supervisor Binary Interface
   (SBI) System Reset (`SRST`) poweroff (`exit_code = 0`).

---

## 2. Automated Test Suite Summary

All automated tests run via `pytest -v` (core-level suites automatically
parametrize over every registered CPU core, or target a single core via
`pytest -v --core <name>`). After fetching upstream guest images via
`python scripts/fetch_linux_images.py`, **32 active tests pass by default**
and **1 long-running ~4-minute full Linux userspace poweroff test** is opt-in
via `RUN_FULL_LINUX_BOOT=1` (if `./images/` has not been fetched yet, the 2
default Linux boot tests skip cleanly, yielding 30 passed and 3 skipped):

| Test Module | Tests | What Is Verified |
|---|---|---|
| `tests/test_alu_mul_div.py` | 2 | RV64I arithmetic/logic/shifts (`*W` sign extension); RV64M `MUL`, `MULH`, `MULHSU`, `MULHU`, `MULW`, `DIV*`, `REM*` including divide-by-zero and `INT64_MIN / -1` overflow |
| `tests/test_rvc_decompressor.py` | 2 | RV64C Quadrants 0, 1, and 2 decompression, 32-bit pass-through, and illegal/reserved compressed encodings (including `C.LWSP rd=0`, `C.ADDI16SP imm=0`, `C.LUI rd=0/2`) |
| `tests/test_fpu.py` | 3 | IEEE-754 binary64/binary32 arithmetic, NaN-boxing enforcement, conversions (`FCVT.*`), iterative restoring `FDIV`/`FSQRT`, Fused Multiply-Add (FMA) catastrophic cancellation normalization, and Round-Down (`RDN`) sign-of-zero semantics |
| `tests/test_tlb.py` | 3 | `Sv39TlbRTL` 4 KiB direct-mapped lookup, 2 MiB megapage & 1 GiB gigapage superpages, Address Space Identifier (ASID) isolation, Global Page Table Entry (`PTE.G=1`) matching, in-place Global superpage overwrite across ASIDs, and 1-cycle `SFENCE.VMA` flush |
| `tests/test_peripherals.py` | 4 | Core-Local Interruptor (CLINT) `mtime`/`mtimecmp`/`msip`, SiFive Platform-Level Interrupt Controller (PLIC) priority/claim/complete, NS16550A UART Transmit (`TX`), Receive (`RX`), Divisor Latch Access Bit (`DLAB`), loopback (`MCR[4]`), and Interrupt Request (`IRQ`) behavior, plus Flattened Device Tree (FDT v17) Device Tree Blob (DTB) & BootROM structure |
| `tests/test_core_registry.py` | 3 | Registered core lookup, duplicate registration guard, source discovery, and `validate_core_interface()` contract compliance (pass on registered cores and rejection on incomplete mock cores) |
| `tests/test_privileged_and_mmu.py` | 11 | M/S/U transitions & trap delegation; CSR privilege/Write-Any-Read-Legal (WARL) & `satp` Sv48/Sv57 rejection; Sv39 4K/2M/1G + `SUM`/`MXR`/`A=0`/`D=0`/non-canonical faults & page-straddling 32-bit fetch (`stval = pc+2`); `mstatus.MPRV` M-mode translated loads; lazy FPU trapping & `mstatus.SD`; RV64A Load-Reserved (`LR`), Store-Conditional (`SC`), and Atomic Memory Operations (`AMO`); misaligned page-crossing loads/stores; CLINT + PLIC + `WFI` interrupts; `CSR_MIP` Read-Modify-Write non-latching of PLIC `seip`; `FCVT.S.D`/`D.S` invalid `rs2` trap; M-mode vs. S-mode interrupt priority; zero Python fallback compilation (`python_blocks == 0`) for both `sim_cpp` and `sim_rust` |
| `tests/test_backends_equivalence.py` | 2 | Bit-exact, cycle-exact 6-backend equivalence on a full M/S/U + Sv39 + IRQ Micro-OS; cycle-exact `stop_on_text` and `stdin_after` parity between pure Python and `cpp_standalone` |
| `tests/test_linux_boot.py` | 3 | 4-backend bit-exact parity on real OpenSBI v1.9 early boot (`python`, `rust_compiled`, `cpp_compiled`, `cpp_standalone`); OpenSBI v1.9 + Linux 7.3.9 LTS Sv39 kernel boot; opt-in full Linux + BusyBox userspace + `poweroff -f` test (`RUN_FULL_LINUX_BOOT=1`) |

---

## 3. Zero-Fallback Native Compilation Verification

`tests/test_privileged_and_mmu.py::test_zero_python_fallback_compilation`
verifies that every `@update` and `@update_ff` block inside
`RV64GCLinuxCoreRTL` and its four RTL submodules compiles natively with **zero
Python fallback blocks**:

| PyMTL3 Pass Group | Native Compiled Blocks | Python Fallback Blocks |
|---|---|---|
| `CppCompiledPassGroup` (`pymtl3.passes.sim_cpp`) | 14 / 14 (100%) | **0** |
| `RustCompiledPassGroup` (`pymtl3.passes.sim_rust`) | 14 / 14 (100%) | **0** |

---

## 4. End-to-End Upstream Linux Boot Verification

### Guest Software Stack (Unmodified Upstream Binaries)
- **Firmware**: OpenSBI v1.9 (`fw_jump.bin`, `generic` platform, 277,840 bytes)
- **Kernel**: Alpine Linux `7.3.9-0-lts` RISC-V 64-bit uncompressed `Image`
  (31,775,232 bytes, `#1-Alpine SMP PREEMPT_DYNAMIC`)
- **Userspace**: Static BusyBox 1.38.0 inside uncompressed `initramfs.cpio`
  (1,036,792 bytes)

### Reproduction Command

```bash
python scripts/boot_linux.py \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 2200000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"
```

### Measured Results (Apple Silicon macOS, `clang++ -O3`)

| Metric | Verified Value |
|---|---|
| Simulation Backend | `cpp_standalone` (`sim_cpp` translated `RV64GCLinuxCoreRTL`) |
| Total Simulated Cycles | `1,871,702,139` |
| Wall-Clock Boot Time (Reset to `poweroff -f`) | `223.043 s` (3 min 43 s) |
| Sustained Simulation Throughput | `8.39 Mcycles/s` |
| Final Architectural State | `Poweroff: True (exit_code=0)`, `reboot: Power down` |
| `csr_minstret` at Poweroff | `387,012,378` (Note: Linux's `riscv-pmu-sbi` driver writes `mcountinhibit = 0x5` at kernel timestamp `9.64 s`, legitimately pausing `mcycle`/`minstret` counter increments while execution continues normally) |

### Key Verified Boot Milestones (Verbatim Console Excerpt)

```text
OpenSBI v1.9
Platform Name               : PyMTL3 RV64GC Linux SoC
Boot HART Priv Version      : v1.12
Boot HART Base ISA          : rv64imafdc
Boot HART ISA Extensions    : zicntr,f,d
Runtime SBI Version         : 3.0
...
[    0.000000] Booting Linux on hartid 0
[    0.000000] Linux version 7.3.9-0-lts (buildozer@build-3-25-riscv64) ...
[    0.000000] Machine model: PyMTL3 RV64GC Linux SoC
[    0.000000] riscv: base ISA extensions acdfim
...
[    5.171933] cpu0: scalar unaligned word access speed is 2.29x byte access speed (fast)
[    5.203667] Unpacking initramfs...
[    7.855051] riscv-plic: plic@c000000: mapped 32 interrupts with 1 handlers for 2 contexts.
[    8.862334] 10000000.serial: ttyS0 MMIO:0x0000000010000000 (irq = 12, base_baud = 230400) is a 16550A
[    9.639201] riscv-pmu-sbi: SBI PMU extension is available
[   11.903555] random: crng init done
[   15.432709] Run /init as init process

========================================================
  Linux booted on PyMTL3 RTL RV64GC Processor Core!
========================================================
Linux (none) 7.3.9-0-lts #1-Alpine SMP PREEMPT_DYNAMIC 2026-12-15 07:12:22 riscv64 Linux
processor	: 0
hart		: 0
isa		: rv64imafdc_zicntr_zicsr_zifencei_zaamo_zalrsc_zca_zcd
mmu		: sv39
...
PYMTL3_LINUX_USERSPACE_OK
[   15.779609] reboot: Power down
```

### Multi-Backend Early Boot Cross-Check

`tests/test_linux_boot.py::test_opensbi_early_boot_multi_backend_parity`
executes the first `15,000` cycles of real OpenSBI v1.9 cold boot (BootROM
handoff, Physical Memory Protection probing, Flattened Device Tree scanning,
and early platform initialization) across `python`, `rust_compiled`,
`cpp_compiled`, and `cpp_standalone` and asserts bit-for-bit identical
`cycles`, `instret`, `final_pc`, `final_priv`, and `uart_output`.
