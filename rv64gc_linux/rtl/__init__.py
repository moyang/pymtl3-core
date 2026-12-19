"""
==========================================================================
__init__.py
==========================================================================
Backward-compatibility shim for `pymtl3_core.rtl`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.rtl import *  # noqa: F401, F403
from pymtl3_core.rtl import __getattr__
