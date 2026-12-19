"""
==========================================================================
conftest.py
==========================================================================
Root pytest configuration for `pymtl3-core`, enabling `--core`,
`--linetrace`, and automatic ECE 4750 line tracing on `-s` across both
co-located `pymtl3_core/**/test/*_test.py` suites and `tests/`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

import pytest

from pymtl3_core.cores import get_core_spec, list_cores

#-------------------------------------------------------------------------
# pytest CLI hooks
#-------------------------------------------------------------------------

def pytest_addoption( parser ):
  parser.addoption(
    "--core",
    action  = "store",
    default = "all",
    help    = "Registered CPU core to test ('all' or a core name).",
  )
  parser.addoption(
    "--linetrace",
    action  = "store_true",
    default = False,
    help    = "Enable ECE 4750 cycle-by-cycle line tracing.",
  )

def pytest_generate_tests( metafunc ):
  if "core_name" in metafunc.fixturenames:
    opt = metafunc.config.getoption( "--core" )
    if opt == "all":
      cores = list( list_cores() )
    else:
      get_core_spec( opt )
      cores = [ opt ]
    metafunc.parametrize( "core_name", cores )

#-------------------------------------------------------------------------
# cmdline_opts fixture override
#-------------------------------------------------------------------------
# Extends PyMTL3's built-in `cmdline_opts` fixture with `linetrace=True`
# whenever `-s` (`--capture=no`) or `--linetrace` is active.

@pytest.fixture
def cmdline_opts( cmdline_opts, request ):
  opts = dict( cmdline_opts )
  opts[ "linetrace" ] = bool(
    request.config.getoption( "--linetrace" )
    or request.config.option.capture == "no"
  )
  return opts
