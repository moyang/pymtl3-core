"""
==========================================================================
__init__.py
==========================================================================
ISA definitions, encodings, and assembly/disassembly helpers for
pymtl3-core.

During the incremental refactoring, RV64GC constants are re-exported from
`pymtl3_core.rtl.defs` and will be migrated directly into this package
alongside Batten-style CSR constants and a disassembler.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from ..rtl.defs import *  # noqa: F401, F403
