"""
==========================================================================
inst_apps.py
==========================================================================
Classic Batten-style (ECE 4750) streaming assembly micro-kernels driven
end-to-end through `mngr2proc` (`<`) and `proc2mngr` (`>`) with `stats_en`:
  - `gen_vvadd_test`          : 64-bit vector-vector add
  - `gen_bsearch_test`        : signed 64-bit binary search
  - `gen_insertion_sort_test` : in-place signed 64-bit insertion sort
  - `gen_fp_dot_product_test` : RV64D FMA dot product (`fld` + `fmadd.d`)

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

import random
import struct

from ..inst_utils import gen_mngr_in, gen_mngr_out

def _f64_bits( val: float ) -> int:
  return struct.unpack( "<Q", struct.pack( "<d", val ) )[ 0 ]

#-------------------------------------------------------------------------
# gen_vvadd_test
#-------------------------------------------------------------------------
# Streams length N and two N-element 64-bit integer arrays from
# `mngr2proc` into memory, computes `C[i] = A[i] + B[i]` inside a
# `stats_en`-bracketed loop, and streams `C` out via `proc2mngr`.

def gen_vvadd_test():
  rng = random.Random( 0x4750a001 )
  m64 = 0xFFFFFFFFFFFFFFFF
  n   = 16
  a   = [ rng.getrandbits( 64 ) for _ in range( n ) ]
  b   = [ rng.getrandbits( 64 ) for _ in range( n ) ]
  c   = [ ( x + y ) & m64 for x, y in zip( a, b ) ]

  return f"""
    csrr s0, mngr2proc < {n}
    la   s1, vec_a
    la   s2, vec_b
    la   s3, vec_c

    # Stream vector A into memory
    mv   t0, s1
    mv   t1, s0
  load_a:
    csrr t2, mngr2proc
    sd   t2, 0(t0)
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, load_a
{gen_mngr_in( a )}

    # Stream vector B into memory
    mv   t0, s2
    mv   t1, s0
  load_b:
    csrr t2, mngr2proc
    sd   t2, 0(t0)
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, load_b
{gen_mngr_in( b )}

    # Compute C[i] = A[i] + B[i] with stats_en active
    addi t6, x0, 1
    csrw stats_en, t6
    mv   t0, s1
    mv   t1, s2
    mv   t2, s3
    mv   t3, s0
  vvadd_loop:
    ld   t4, 0(t0)
    ld   t5, 0(t1)
    add  t4, t4, t5
    sd   t4, 0(t2)
    addi t0, t0, 8
    addi t1, t1, 8
    addi t2, t2, 8
    addi t3, t3, -1
    bnez t3, vvadd_loop
    csrw stats_en, x0

    # Stream result vector C to proc2mngr
    mv   t0, s3
    mv   t1, s0
  emit_c:
    ld   t2, 0(t0)
    csrw proc2mngr, t2
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, emit_c
{gen_mngr_out( c )}

    .data
    .align 3
  vec_a:
    .dword 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  vec_b:
    .dword 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  vec_c:
    .dword 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  """

#-------------------------------------------------------------------------
# gen_bsearch_test
#-------------------------------------------------------------------------
# Streams a sorted 16-element signed 64-bit array and 10 query keys via
# `mngr2proc`, performs binary search, and streams the matching index (or
# `-1` on miss) back to `proc2mngr`.

def gen_bsearch_test():
  m64    = 0xFFFFFFFFFFFFFFFF
  arr    = [ -100, -40, -15, -1, 0, 3, 7, 12, 19, 25, 31, 44, 58, 73, 91, 128 ]
  keys   = [ -100, 128, 12, -1, 0, 58, -101, 129, 13, 45 ]
  expect = [
    arr.index( k ) if k in arr else ( -1 & m64 ) for k in keys
  ]

  return f"""
    la   s0, bs_arr
    csrr s1, mngr2proc < {len( arr )}

    # Stream sorted array into memory
    mv   t0, s0
    mv   t1, s1
  bs_load:
    csrr t2, mngr2proc
    sd   t2, 0(t0)
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, bs_load
{gen_mngr_in( [ x & m64 for x in arr ] )}

    # Stream queries and emit result index (or -1) per query
    csrr s2, mngr2proc < {len( keys )}
    addi t6, x0, 1
    csrw stats_en, t6

  bs_query:
    csrr a0, mngr2proc
    addi t0, x0, 0           # lo = 0
    addi t1, s1, -1          # hi = n - 1
    addi a1, x0, -1          # ans = -1

  bs_loop:
    blt  t1, t0, bs_done     # while lo <= hi
    add  t2, t0, t1
    srai t2, t2, 1           # mid = (lo + hi) >> 1
    slli t3, t2, 3
    add  t3, s0, t3
    ld   t4, 0(t3)           # val = arr[mid]
    beq  t4, a0, bs_found
    blt  t4, a0, bs_go_hi
    addi t1, t2, -1          # hi = mid - 1
    j    bs_loop
  bs_go_hi:
    addi t0, t2, 1           # lo = mid + 1
    j    bs_loop
  bs_found:
    mv   a1, t2
  bs_done:
    csrw proc2mngr, a1
    addi s2, s2, -1
    bnez s2, bs_query

    csrw stats_en, x0
{gen_mngr_in( [ x & m64 for x in keys ] )}
{gen_mngr_out( expect )}

    .data
    .align 3
  bs_arr:
    .dword 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  """

#-------------------------------------------------------------------------
# gen_insertion_sort_test
#-------------------------------------------------------------------------
# Streams 12 unsorted signed 64-bit integers via `mngr2proc`, sorts them
# in-place using insertion sort (heavy STLF and data-dependent branches),
# and streams the sorted array out via `proc2mngr`.

def gen_insertion_sort_test():
  m64    = 0xFFFFFFFFFFFFFFFF
  unsort = [ 42, -7, 19, 0, -100, 19, 5, 88, -1, 3, -7, 1000 ]
  expect = [ x & m64 for x in sorted( unsort ) ]

  return f"""
    la   s0, sort_buf
    csrr s1, mngr2proc < {len( unsort )}

    mv   t0, s0
    mv   t1, s1
  sort_load:
    csrr t2, mngr2proc
    sd   t2, 0(t0)
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, sort_load
{gen_mngr_in( [ x & m64 for x in unsort ] )}

    # In-place insertion sort: for i in 1..n-1
    addi t6, x0, 1
    csrw stats_en, t6
    addi t0, x0, 1           # i = 1
  sort_outer:
    bge  t0, s1, sort_done
    slli t1, t0, 3
    add  t1, s0, t1
    ld   t2, 0(t1)           # key = a[i]
    addi t3, t0, -1          # j = i - 1
  sort_inner:
    blt  t3, x0, sort_place
    slli t4, t3, 3
    add  t4, s0, t4
    ld   t5, 0(t4)           # a[j]
    ble  t5, t2, sort_place
    sd   t5, 8(t4)           # a[j+1] = a[j]
    addi t3, t3, -1
    j    sort_inner
  sort_place:
    addi t4, t3, 1
    slli t4, t4, 3
    add  t4, s0, t4
    sd   t2, 0(t4)           # a[j+1] = key
    addi t0, t0, 1
    j    sort_outer

  sort_done:
    csrw stats_en, x0

    # Stream sorted array out via proc2mngr
    mv   t0, s0
    mv   t1, s1
  sort_emit:
    ld   t2, 0(t0)
    csrw proc2mngr, t2
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, sort_emit
{gen_mngr_out( expect )}

    .data
    .align 3
  sort_buf:
    .dword 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
  """

#-------------------------------------------------------------------------
# gen_fp_dot_product_test
#-------------------------------------------------------------------------
# Streams two 8-element IEEE-754 double-precision vectors from `mngr2proc`
# into memory, computes their dot product using `fld` + `fmadd.d`, and
# streams both the partial accumulators and final sum via `proc2mngr`.

def gen_fp_dot_product_test():
  # Exact dyadic rationals guarantee bit-exact IEEE-754 FMA accumulation
  vec_a = [ 1.5, -2.0, 0.25, 4.0, -0.5, 3.5, 8.0, -1.25 ]
  vec_b = [ 2.0,  3.5, 8.0, -1.5,  6.0, 2.0, 0.5, -4.0  ]

  a_bits   = [ _f64_bits( x ) for x in vec_a ]
  b_bits   = [ _f64_bits( x ) for x in vec_b ]
  acc      = 0.0
  partials = []
  for x, y in zip( vec_a, vec_b ):
    acc = x * y + acc
    partials.append( _f64_bits( acc ) )

  return f"""
    # Enable FPU (mstatus.FS = Initial = 1 << 13)
    lui  t0, 2
    csrs mstatus, t0

    la   s0, fp_a
    la   s1, fp_b
    csrr s2, mngr2proc < {len( vec_a )}

    mv   t0, s0
    mv   t1, s2
  fp_load_a:
    csrr t2, mngr2proc
    sd   t2, 0(t0)
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, fp_load_a
{gen_mngr_in( a_bits )}

    mv   t0, s1
    mv   t1, s2
  fp_load_b:
    csrr t2, mngr2proc
    sd   t2, 0(t0)
    addi t0, t0, 8
    addi t1, t1, -1
    bnez t1, fp_load_b
{gen_mngr_in( b_bits )}

    # Compute dot product with fld + fmadd.d and emit each partial sum
    addi    t6, x0, 1
    csrw    stats_en, t6
    fmv.d.x f0, x0           # acc = +0.0
    mv      t0, s0
    mv      t1, s1
    mv      t2, s2
  fp_dot_loop:
    fld     f1, 0(t0)
    fld     f2, 0(t1)
    fmadd.d f0, f1, f2, f0
    fmv.x.d t3, f0
    csrw    proc2mngr, t3
    addi    t0, t0, 8
    addi    t1, t1, 8
    addi    t2, t2, -1
    bnez    t2, fp_dot_loop
    csrw    stats_en, x0
{gen_mngr_out( partials )}

    .data
    .align 3
  fp_a:
    .dword 0, 0, 0, 0, 0, 0, 0, 0
  fp_b:
    .dword 0, 0, 0, 0, 0, 0, 0, 0
  """
