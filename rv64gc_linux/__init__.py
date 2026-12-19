"""
==========================================================================
__init__.py
==========================================================================
Backward-compatibility shim re-exporting `pymtl3_core`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core import *  # noqa: F401, F403
from pymtl3_core import __version__
