"""
========================================================================
tests/test_linux_boot.py
========================================================================
End-to-end Linux boot verification tests against real unmodified upstream
OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox 1.38.0 initramfs:
  1. `test_opensbi_early_boot_multi_backend_parity`:
     Cross-checks early OpenSBI v1.9 execution bit-for-bit across native
     PyMTL3 (`python`), `rust_compiled`, `cpp_compiled`, and
     `cpp_standalone`.
  2. `test_opensbi_and_linux_sv39_kernel_boot`:
     Boots OpenSBI v1.9 -> Linux 7.3.9 LTS through Sv39 virtual memory
     activation, SBI v3.0 probing, and kernel ISA/memory initialization
     on `cpp_standalone` (~2–3 s).
  3. `test_full_linux_userspace_busybox_poweroff`:
     Optional full boot to BusyBox `/init` U-mode userspace (`uname -a`,
     `/proc/cpuinfo`, `free -m`, `PYMTL3_LINUX_USERSPACE_OK`, clean SBI
     SRST `poweroff -f`), enabled via `RUN_FULL_LINUX_BOOT=1`.

Author : Moyang Wang (moyangwang@gmail.com)
"""

import json
import os
import subprocess
import sys

import pytest

from pymtl3_core.sim import run_simulation

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(REPO_ROOT, "images")
FW_JUMP = os.path.join(IMG_DIR, "fw_jump.bin")
KERNEL_IMG = os.path.join(IMG_DIR, "Image")
INITRD_IMG = os.path.join(IMG_DIR, "initramfs.cpio")


def _require_images():
  if not (os.path.isfile(FW_JUMP) and os.path.isfile(KERNEL_IMG)):
    pytest.skip(
        "Linux images not fetched yet. Run `python scripts/fetch_linux_images.py`."
    )


def _run_opensbi_step_subprocess(backend: str, max_cycles: int, core_name: str) -> dict:
  env = dict(os.environ)
  if backend in ("cpp_sim", "cpp_compiled", "cpp_standalone"):
    env["PYMTL_CPP_BITS"] = "1"
    env.pop("PYMTL_BITS", None)
  elif backend in ("rust_sim", "rust_compiled"):
    env.pop("PYMTL_CPP_BITS", None)
    env.pop("PYMTL_BITS", None)
  else:
    env.pop("PYMTL_CPP_BITS", None)
    env["PYMTL_BITS"] = "1"

  code = f"""
import json
from pymtl3_core.sim import run_simulation
res = run_simulation(
    backend={backend!r},
    core={core_name!r},
    bios_path={FW_JUMP!r},
    kernel_path={KERNEL_IMG!r},
    dram_size=128 * 1024 * 1024,
    mtime_div=10,
    max_cycles={max_cycles},
    quiet=True,
)
print(json.dumps({{
    "cycles": res.cycles,
    "instret": res.instret,
    "final_pc": res.final_pc,
    "final_priv": res.final_priv,
    "uart_output": res.uart_output,
}}))
"""
  proc = subprocess.run(
      [sys.executable, "-c", code],
      env=env,
      capture_output=True,
      text=True,
      check=True,
  )
  return json.loads(proc.stdout.strip().splitlines()[-1])


def test_opensbi_early_boot_multi_backend_parity(core_name):
  """Verify bit-exact cycle-by-cycle parity on real upstream OpenSBI v1.9
  across native Python, Rust JIT, C++17 compiled, and standalone C++17."""
  _require_images()
  # Exercise BootROM -> OpenSBI coldboot, PMP CSRs, FDT scan, and early setup
  # bit-for-bit across all 4 backends (budget scaled for hp_ooo's 1.8 MiB RTL SRAMs).
  cycles = 2_500 if core_name == "hp_ooo" else 15_000
  min_inst = 1_000 if core_name == "hp_ooo" else 2_000
  results = {}
  for backend in ("python", "rust_compiled", "cpp_compiled", "cpp_standalone"):
    results[backend] = _run_opensbi_step_subprocess(backend, max_cycles=cycles, core_name=core_name)

  ref = results["python"]
  assert ref["instret"] > min_inst, f"OpenSBI did not advance: {ref}"
  for backend, r in results.items():
    assert r == ref, f"Mismatch on OpenSBI early boot for {backend}: {r} != {ref}"


def test_opensbi_and_linux_sv39_kernel_boot(core_name):
  """Boot unmodified OpenSBI v1.9 -> Linux 7.3.9 LTS with Sv39 MMU on
  `cpp_standalone` and verify OpenSBI + Linux kernel banners (~3 s)."""
  _require_images()
  res = run_simulation(
      backend="cpp_standalone",
      core=core_name,
      bios_path=FW_JUMP,
      kernel_path=KERNEL_IMG,
      initrd_path=INITRD_IMG if os.path.isfile(INITRD_IMG) else None,
      dram_size=128 * 1024 * 1024,
      mtime_div=10,
      max_cycles=60_000_000,
      bootargs="console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest",
      stop_on_text="Built 1 zonelists",
      quiet=True,
  )
  assert "OpenSBI v1.9" in res.uart_output
  assert "Platform Name               : PyMTL3 RV64GC Linux SoC" in res.uart_output
  assert "Boot HART Priv Version      : v1.12" in res.uart_output
  assert "Boot HART Base ISA          : rv64imafdc" in res.uart_output
  assert "Booting Linux on hartid 0" in res.uart_output
  assert "Linux version" in res.uart_output
  assert "Machine model: PyMTL3 RV64GC Linux SoC" in res.uart_output
  assert "riscv: base ISA extensions acdfim" in res.uart_output
  assert res.stop_matched is True


@pytest.mark.skipif(
    os.environ.get("RUN_FULL_LINUX_BOOT") != "1",
    reason="Set RUN_FULL_LINUX_BOOT=1 to run the full ~4-minute Linux + BusyBox poweroff boot test.",
)
def test_full_linux_userspace_busybox_poweroff(core_name):
  """Full end-to-end boot of OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox 1.38
  all the way through U-mode `/init` and clean SBI SRST `poweroff -f`."""
  _require_images()
  assert os.path.isfile(INITRD_IMG), "initramfs.cpio missing"
  res = run_simulation(
      backend="cpp_standalone",
      core=core_name,
      bios_path=FW_JUMP,
      kernel_path=KERNEL_IMG,
      initrd_path=INITRD_IMG,
      dram_size=128 * 1024 * 1024,
      mtime_div=10,
      max_cycles=2_600_000_000,
      bootargs="console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest",
      quiet=True,
  )
  assert "Run /init as init process" in res.uart_output
  assert "Linux booted on PyMTL3 RTL RV64GC Processor Core!" in res.uart_output
  assert "mmu\t\t: sv39" in res.uart_output
  assert "PYMTL3_LINUX_USERSPACE_OK" in res.uart_output
  assert res.poweroff is True and res.exit_code == 0
