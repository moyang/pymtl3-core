#!/usr/bin/env python3
"""
========================================================================
scripts/fetch_linux_images.py
========================================================================
Reproducibly downloads upstream OpenSBI, an unmodified RISC-V 64-bit
Linux kernel image, and a static RISC-V 64-bit BusyBox binary, and
assembles an uncompressed `initramfs.cpio` into `./images/` (gitignored).

All downloaded artifacts remain subject to their upstream open-source
licenses (see `THIRD_PARTY_NOTICES.md`):
  - OpenSBI  : BSD 2-Clause License
  - Linux    : GNU General Public License v2.0 (GPL-2.0-only)
  - BusyBox  : GNU General Public License v2.0 (GPL-2.0-only)

Author : Moyang Wang (moyangwang@gmail.com)
"""

import argparse
import gzip
import hashlib
import io
import lzma
import os
import stat
import struct
import tarfile
import urllib.request
import zlib
from typing import List, Optional, Tuple

OPENSBI_URL = (
    "https://github.com/riscv-software-src/opensbi/releases/download/"
    "v1.9/opensbi-1.9-rv-bin.tar.xz"
)
OPENSBI_SHA256 = "7deb9e0ca589aa365b8588cae310f615dea68ba18b63917dd059b39577a59e9b"

ALPINE_LINUX_URL = (
    "https://dl-cdn.alpinelinux.org/alpine/v3.25/main/riscv64/"
    "linux-lts-7.3.9-r0.apk"
)
ALPINE_LINUX_SHA256 = "2255bf0bee2a98350ae97b00b5bba35a4572d140d6c82ef1bdd88f069cfd79ee"

ALPINE_BUSYBOX_URL = (
    "https://dl-cdn.alpinelinux.org/alpine/v3.25/main/riscv64/"
    "busybox-static-1.38.0-r13.apk"
)
ALPINE_BUSYBOX_SHA256 = "4a1f67a536c4dc40809c55b707d542efb52385d937d70d00556047634bbc0e24"

INIT_SCRIPT = """#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs devtmpfs /dev 2>/dev/null || true

echo ""
echo "========================================================"
echo "  Linux booted on PyMTL3 RTL RV64GC Processor Core!"
echo "========================================================"
uname -a
cat /proc/cpuinfo
echo "---- Memory ----"
free -m 2>/dev/null || cat /proc/meminfo | head -n 5
echo "---- Root FS ----"
ls -la /

if grep -q pymtl_autotest /proc/cmdline; then
  echo "PYMTL3_LINUX_USERSPACE_OK"
  sync
  poweroff -f
fi

exec /bin/sh
"""


def _sha256_file(path: str) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def _write_atomic(dst: str, data: bytes) -> None:
  part = dst + ".part"
  with open(part, "wb") as f:
    f.write(data)
  os.replace(part, dst)


def _download(url: str, dst: str, expected_sha256: Optional[str] = None) -> None:
  if os.path.isfile(dst) and os.path.getsize(dst) > 0:
    if expected_sha256 is None or _sha256_file(dst) == expected_sha256:
      print(f"[cached] {dst}")
      return
    print(f"[warn  ] SHA-256 mismatch on cached {dst}; re-downloading")
    os.remove(dst)
  print(f"[fetch ] {url} -> {dst}")
  os.makedirs(os.path.dirname(dst), exist_ok=True)
  req = urllib.request.Request(url, headers={"User-Agent": "pymtl3-core/0.1"})
  part = dst + ".part"
  h = hashlib.sha256()
  with urllib.request.urlopen(req, timeout=120) as resp, open(part, "wb") as out:
    while True:
      chunk = resp.read(1024 * 1024)
      if not chunk:
        break
      out.write(chunk)
      h.update(chunk)
  if expected_sha256 is not None and h.hexdigest() != expected_sha256:
    os.remove(part)
    raise RuntimeError(
        f"SHA-256 verification failed for {url}: got {h.hexdigest()}, expected {expected_sha256}"
    )
  os.replace(part, dst)


def _extract_raw_riscv_image(blob: bytes) -> bytes:
  """Unwrap gzip or Linux EFI zboot container if needed to obtain raw `Image`."""
  if len(blob) > 0x40 and (blob[0x30:0x36] == b"RISCV\x00" or blob[0x38:0x3C] == b"RSC\x05"):
    return blob
  if blob[:2] == b"\x1f\x8b":
    return gzip.decompress(blob)
  if len(blob) > 0x30 and blob[4:8] == b"zimg":
    pay_off, pay_sz = struct.unpack_from("<II", blob, 8)
    if pay_off + pay_sz > len(blob):
      raise RuntimeError(
          f"Corrupt EFI zboot header: payload [{pay_off}, {pay_off + pay_sz}) > {len(blob)}"
      )
    comp_type = blob[0x18:0x20].split(b"\x00")[0].decode("ascii", errors="ignore")
    payload = blob[pay_off : pay_off + pay_sz]
    print(f"[zboot ] unwrapping EFI zboot payload (comp={comp_type!r}, {len(payload)} bytes)")
    if comp_type == "gzip" or payload[:2] == b"\x1f\x8b":
      return gzip.decompress(payload)
    if comp_type in ("xz", "lzma"):
      return lzma.decompress(payload)
    raise RuntimeError(f"Unsupported zboot compression: {comp_type!r}")
  return blob


def _cpio_entry(path: str, mode: int, data: bytes = b"", ino: int = 1, rdev_maj: int = 0, rdev_min: int = 0) -> bytes:
  """Encode a single SVR4 `newc` cpio entry (no external cpio tool needed)."""
  name_bytes = path.encode("ascii") + b"\x00"
  hdr = (
      f"070701"
      f"{ino:08x}{mode:08x}{0:08x}{0:08x}"
      f"{1:08x}{0:08x}{len(data):08x}"
      f"{0:08x}{0:08x}{rdev_maj:08x}{rdev_min:08x}"
      f"{len(name_bytes):08x}{0:08x}"
  ).encode("ascii")
  out = bytearray(hdr)
  out.extend(name_bytes)
  while len(out) & 3:
    out.append(0)
  out.extend(data)
  while len(out) & 3:
    out.append(0)
  return bytes(out)


def build_busybox_initramfs(busybox_elf: bytes, dst_cpio: str) -> None:
  """Build an uncompressed BusyBox SVR4 `newc` initramfs cpio archive."""
  entries: List[bytes] = []
  ino = 1

  def add_dir(p: str) -> None:
    nonlocal ino
    entries.append(_cpio_entry(p, stat.S_IFDIR | 0o755, b"", ino=ino))
    ino += 1

  def add_file(p: str, data: bytes, perm: int = 0o755) -> None:
    nonlocal ino
    entries.append(_cpio_entry(p, stat.S_IFREG | perm, data, ino=ino))
    ino += 1

  def add_symlink(p: str, target: str) -> None:
    nonlocal ino
    entries.append(_cpio_entry(p, stat.S_IFLNK | 0o777, target.encode("ascii"), ino=ino))
    ino += 1

  def add_chrdev(p: str, maj: int, min_: int) -> None:
    nonlocal ino
    entries.append(_cpio_entry(p, stat.S_IFCHR | 0o600, b"", ino=ino, rdev_maj=maj, rdev_min=min_))
    ino += 1

  for d in ("bin", "sbin", "usr", "usr/bin", "usr/sbin", "proc", "sys", "dev", "etc", "tmp"):
    add_dir(d)

  add_chrdev("dev/console", 5, 1)
  add_chrdev("dev/null", 1, 3)
  add_chrdev("dev/ttyS0", 4, 64)

  add_file("bin/busybox", busybox_elf, 0o755)
  for applet in (
      "sh", "ash", "echo", "cat", "ls", "uname", "mount", "umount", "free",
      "head", "tail", "grep", "ps", "dmesg", "sync", "sleep", "pwd", "mkdir",
      "rm", "cp", "mv", "wc", "true", "false", "test", "[",
  ):
    add_symlink(f"bin/{applet}", "busybox")
  for applet in ("poweroff", "reboot", "halt", "init"):
    add_symlink(f"sbin/{applet}", "../bin/busybox")

  add_file("init", INIT_SCRIPT.encode("ascii"), 0o755)
  entries.append(_cpio_entry("TRAILER!!!", 0, b"", ino=0))

  _write_atomic(dst_cpio, b"".join(entries))
  print(f"[initrd] built {dst_cpio} ({os.path.getsize(dst_cpio):,} bytes)")


def _extract_tar_member_bytes(archive_path: str, predicate) -> Tuple[str, bytes]:
  """Read the first tar member matching *predicate(name)* (supports multi-stream .apk)."""
  if archive_path.endswith(".apk") or archive_path.endswith(".tar.gz"):
    # Cleanly iterate over concatenated gzip streams using zlib's unused_data
    with open(archive_path, "rb") as rawf:
      remaining = rawf.read()
    while remaining:
      decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
      tar_bytes = decomp.decompress(remaining) + decomp.flush()
      remaining = decomp.unused_data
      try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
          for m in tf.getmembers():
            if predicate(m.name):
              fobj = tf.extractfile(m)
              if fobj is not None:
                return m.name, fobj.read()
      except tarfile.TarError:
        continue
    raise RuntimeError(f"Matching member not found in {archive_path}")

  with tarfile.open(archive_path, mode="r:*") as tf:
    for m in tf.getmembers():
      if predicate(m.name):
        fobj = tf.extractfile(m)
        if fobj is not None:
          return m.name, fobj.read()
  raise RuntimeError(f"Matching member not found in {archive_path}")


def main() -> None:
  parser = argparse.ArgumentParser(description="Fetch OpenSBI v1.9, Linux 7.3.9 LTS, and BusyBox 1.38 initramfs.")
  parser.add_argument(
      "--out-dir",
      default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "images"),
      help="Destination directory for prepared images (default: ./images)",
  )
  args = parser.parse_args()

  out_dir = os.path.abspath(args.out_dir)
  dl_dir = os.path.join(out_dir, "downloads")
  os.makedirs(dl_dir, exist_ok=True)

  # 1. OpenSBI v1.9 (fw_jump.bin)
  opensbi_tar = os.path.join(dl_dir, "opensbi-1.9-rv-bin.tar.xz")
  _download(OPENSBI_URL, opensbi_tar, OPENSBI_SHA256)
  fw_jump_path = os.path.join(out_dir, "fw_jump.bin")
  if not os.path.isfile(fw_jump_path):
    name, fw_bytes = _extract_tar_member_bytes(
        opensbi_tar,
        lambda n: n.endswith("share/opensbi/lp64/generic/firmware/fw_jump.bin"),
    )
    _write_atomic(fw_jump_path, fw_bytes)
    print(f"[opensbi] extracted {name} -> {fw_jump_path} ({len(fw_bytes):,} bytes)")

  # 2. BusyBox static (riscv64) -> uncompressed initramfs.cpio
  bb_apk = os.path.join(dl_dir, "busybox-static-riscv64.apk")
  _download(ALPINE_BUSYBOX_URL, bb_apk, ALPINE_BUSYBOX_SHA256)
  initrd_path = os.path.join(out_dir, "initramfs.cpio")
  if not os.path.isfile(initrd_path):
    name, bb_bytes = _extract_tar_member_bytes(
        bb_apk,
        lambda n: n.endswith("busybox.static") or n.endswith("bin/busybox"),
    )
    print(f"[busybox] extracted {name} ({len(bb_bytes):,} bytes)")
    build_busybox_initramfs(bb_bytes, initrd_path)

  # 3. Linux Kernel Image (Alpine Linux 7.3.9 LTS)
  image_path = os.path.join(out_dir, "Image")
  linux_apk = os.path.join(dl_dir, "alpine-linux-lts-riscv64.apk")
  _download(ALPINE_LINUX_URL, linux_apk, ALPINE_LINUX_SHA256)
  if not os.path.isfile(image_path):
    name, vmlinuz = _extract_tar_member_bytes(
        linux_apk, lambda n: "boot/vmlinuz" in n
    )
    raw_img = _extract_raw_riscv_image(vmlinuz)
    _write_atomic(image_path, raw_img)
    print(f"[linux ] extracted {name} -> {image_path} ({len(raw_img):,} bytes)")

  print("\nPrepared images in:", out_dir)
  for fn in ("fw_jump.bin", "Image", "initramfs.cpio"):
    p = os.path.join(out_dir, fn)
    print(f"  - {fn:16s}: {os.path.getsize(p):12,} bytes")


if __name__ == "__main__":
  main()
