/*
 * ========================================================================
 * benchmarks/supercore_bench.c
 * ========================================================================
 * Supercore & PassMark Single-Thread Proxy Benchmark Suite for comparing
 * `fsm`, `in-order`, `ooo`, and `hp_ooo` (both scalar `-march=rv64gc` and
 * 512-bit RVV 1.0 `-march=rv64gcv -DUSE_RVV=1`) on cycle-accurate RTL:
 *
 *   1. int_ilp8      : 8-way independent 64-bit integer ALU/XOR/ADD mix
 *                      (PassMark Integer Math proxy)
 *   2. fp64_daxpy    : 512-element IEEE-754 FP64 Y[i] = a*X[i] + Y[i]
 *                      (Memory-bandwidth roofline kernel; RVV vfmacc.vf)
 *   3. fp64_poly8    : 512-element degree-8 IEEE-754 FP64 Horner polynomial
 *                      (PassMark FP Math + Extended SIMD proxy; RVV vfmacc.vv)
 *   4. fp64_gemm16   : 16x16 IEEE-754 FP64 matrix multiply (4-row blocked)
 *                      (PassMark FP Math + Matrix SIMD proxy; RVV vfmacc.vf)
 *   5. i64_gemm16    : 16x16 64-bit integer matrix multiply (4-row blocked)
 *                      (PassMark Physics/Matrix + SIMD proxy; RVV vmacc.vx)
 *   6. prime_sieve   : Sieve of Eratosthenes up to 4096
 *                      (PassMark Prime Numbers proxy — TAGE + L1D + ALU)
 *   7. crypto_arx    : 64-bit ChaCha/ARX block cipher mix
 *                      (PassMark Encryption proxy — wide ALU ILP)
 *   8. mem_stream    : Dual-load 64-bit array reduction & transform
 *                      (L1D 2-read-port + dual Load-AGU proxy)
 *
 * Emits identical CRCs between scalar RV64GC and vectorized RVV 1.0 runs
 * so hardware correctness is verified alongside performance.
 *
 * Author : Moyang Wang (moyangwang@gmail.com)
 *   Date : Dec 20, 2026
 */

#include <stdint.h>
#include <stddef.h>

#define UART_THR (*(volatile uint8_t *)0x10000000ULL)

static inline uint64_t rdcycle(void) {
  uint64_t v;
  asm volatile("rdcycle %0" : "=r"(v));
  return v;
}

static inline uint64_t rdinstret(void) {
  uint64_t v;
  asm volatile("rdinstret %0" : "=r"(v));
  return v;
}

static void uart_putc(char c) { UART_THR = (uint8_t)c; }

static void uart_puts(const char *s) {
  while (*s) uart_putc(*s++);
}

static void uart_put_u64(uint64_t v) {
  char buf[24];
  int i = 0;
  if (v == 0) {
    uart_putc('0');
    return;
  }
  while (v > 0) {
    buf[i++] = (char)('0' + (v % 10ULL));
    v /= 10ULL;
  }
  while (i > 0) uart_putc(buf[--i]);
}

static void uart_put_hex(uint64_t v) {
  static const char hex[] = "0123456789abcdef";
  uart_puts("0x");
  for (int sh = 60; sh >= 0; sh -= 4) {
    uart_putc(hex[(v >> sh) & 0xFULL]);
  }
}

static void report_bench(const char *name, uint64_t cycles, uint64_t instret,
                         uint64_t work_ops, uint64_t crc) {
  uart_puts("SBENCH ");
  uart_puts(name);
  uart_puts(" cycles=");
  uart_put_u64(cycles);
  uart_puts(" instret=");
  uart_put_u64(instret);
  uart_puts(" ops=");
  uart_put_u64(work_ops);
  uart_puts(" crc=");
  uart_put_hex(crc);
  uart_putc('\n');
}

/* ========================================================================
 * 1. int_ilp8: 8-Way Independent 64-Bit Integer ALU / Shift / XOR Mix
 * ======================================================================== */
static uint64_t __attribute__((noinline)) bench_int_ilp8(uint64_t iters) {
  uint64_t a0 = 0x101, a1 = 0x202, a2 = 0x303, a3 = 0x404;
  uint64_t a4 = 0x505, a5 = 0x606, a6 = 0x707, a7 = 0x808;
  asm volatile(
      "mv   t0, %[n]\n"
      ".align 4\n"
      "1:\n"
      "addi %[a0], %[a0], 3\n"
      "addi %[a1], %[a1], 5\n"
      "addi %[a2], %[a2], 7\n"
      "addi %[a3], %[a3], 11\n"
      "addi %[a4], %[a4], 13\n"
      "addi %[a5], %[a5], 17\n"
      "addi %[a6], %[a6], 19\n"
      "addi %[a7], %[a7], 23\n"
      "xor  %[a0], %[a0], %[a1]\n"
      "xor  %[a2], %[a2], %[a3]\n"
      "xor  %[a4], %[a4], %[a5]\n"
      "xor  %[a6], %[a6], %[a7]\n"
      "add  %[a1], %[a1], %[a2]\n"
      "add  %[a3], %[a3], %[a4]\n"
      "add  %[a5], %[a5], %[a6]\n"
      "add  %[a7], %[a7], %[a0]\n"
      "addi t0, t0, -1\n"
      "bnez t0, 1b\n"
      : [a0] "+r"(a0), [a1] "+r"(a1), [a2] "+r"(a2), [a3] "+r"(a3),
        [a4] "+r"(a4), [a5] "+r"(a5), [a6] "+r"(a6), [a7] "+r"(a7)
      : [n] "r"(iters)
      : "t0");
  return a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
}

/* ========================================================================
 * 2. fp64_daxpy: 512-Element IEEE-754 FP64 DAXPY (Scalar vs. 512b RVV)
 * ======================================================================== */
#define VEC_N 512
static double __attribute__((aligned(64))) vec_x[VEC_N];
static double __attribute__((aligned(64))) vec_y[VEC_N];

static void init_fp_arrays(void) {
  for (int i = 0; i < VEC_N; i++) {
    vec_x[i] = (double)((i & 31) + 1) * 0.25;
    vec_y[i] = (double)(((i * 3) & 31) + 2) * 0.5;
  }
}

static uint64_t hash_fp_array(const double *p, int n) {
  uint64_t h = 0;
  for (int i = 0; i < n; i++) {
    uint64_t bits;
    asm volatile("fmv.x.d %0, %1" : "=r"(bits) : "f"(p[i]));
    h = (h * 1315423911ULL) ^ bits;
  }
  return h;
}

static inline double fma_d(double a, double b, double c) {
  double r;
  asm("fmadd.d %0, %1, %2, %3" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

static void __attribute__((noinline)) kernel_daxpy(double alpha,
                                                   const double *x,
                                                   double *y, int n) {
#ifdef USE_RVV
  const double *px = x;
  double *py = y;
  int rem = n;
  while (rem > 0) {
    uint64_t vl;
    asm volatile(
        "vsetvli %[vl], %[rem], e64, m1, ta, ma\n"
        "vle64.v v1, (%[px])\n"
        "vle64.v v2, (%[py])\n"
        "vfmacc.vf v2, %[a], v1\n"
        "vse64.v v2, (%[py])\n"
        : [vl] "=r"(vl)
        : [rem] "r"((uint64_t)rem), [px] "r"(px), [py] "r"(py), [a] "f"(alpha)
        : "memory");
    px += vl;
    py += vl;
    rem -= (int)vl;
  }
#else
  for (int i = 0; i < n; i++) {
    y[i] = fma_d(alpha, x[i], y[i]);
  }
#endif
}

/* ========================================================================
 * 3. fp64_poly8: 512-Element Degree-8 IEEE-754 FP64 Horner Polynomial
 *    (PassMark FP Math + Extended SIMD Compute-Bound Roofline Kernel)
 * ======================================================================== */
static void __attribute__((noinline)) kernel_fp64_poly8(const double *x,
                                                        double *y, int n) {
  const double c0 = 1.0, c1 = 0.5, c2 = 0.25, c3 = 0.125;
  const double c4 = 0.0625, c5 = 0.03125, c6 = 0.015625, c7 = 0.0078125;
  const double c8 = 0.00390625;
#ifdef USE_RVV
  const double *px = x;
  double *py = y;
  int rem = n;
  while (rem > 0) {
    uint64_t vl;
    asm volatile(
        "vsetvli %[vl], %[rem], e64, m4, ta, ma\n"
        "vle64.v v4, (%[px])\n"
        "vfmv.v.f v8, %[c8]\n"
        "vfmv.v.f v12, %[c7]\n"
        "vfmacc.vv v12, v4, v8\n"
        "vfmv.v.f v8, %[c6]\n"
        "vfmacc.vv v8, v4, v12\n"
        "vfmv.v.f v12, %[c5]\n"
        "vfmacc.vv v12, v4, v8\n"
        "vfmv.v.f v8, %[c4]\n"
        "vfmacc.vv v8, v4, v12\n"
        "vfmv.v.f v12, %[c3]\n"
        "vfmacc.vv v12, v4, v8\n"
        "vfmv.v.f v8, %[c2]\n"
        "vfmacc.vv v8, v4, v12\n"
        "vfmv.v.f v12, %[c1]\n"
        "vfmacc.vv v12, v4, v8\n"
        "vfmv.v.f v8, %[c0]\n"
        "vfmacc.vv v8, v4, v12\n"
        "vse64.v v8, (%[py])\n"
        : [vl] "=r"(vl)
        : [rem] "r"((uint64_t)rem), [px] "r"(px), [py] "r"(py),
          [c0] "f"(c0), [c1] "f"(c1), [c2] "f"(c2), [c3] "f"(c3),
          [c4] "f"(c4), [c5] "f"(c5), [c6] "f"(c6), [c7] "f"(c7), [c8] "f"(c8)
        : "memory");
    px += vl;
    py += vl;
    rem -= (int)vl;
  }
#else
  for (int i = 0; i < n; i++) {
    double xv = x[i];
    double r = fma_d(xv, c8, c7);
    r = fma_d(xv, r, c6);
    r = fma_d(xv, r, c5);
    r = fma_d(xv, r, c4);
    r = fma_d(xv, r, c3);
    r = fma_d(xv, r, c2);
    r = fma_d(xv, r, c1);
    r = fma_d(xv, r, c0);
    y[i] = r;
  }
#endif
}

/* ========================================================================
 * 4. fp64_gemm16: 16x16 IEEE-754 FP64 Matrix Multiply (4-Row Blocked RVV)
 * ======================================================================== */
#define GM 16
static double __attribute__((aligned(64))) fmat_a[GM * GM];
static double __attribute__((aligned(64))) fmat_b[GM * GM];
static double __attribute__((aligned(64))) fmat_c[GM * GM];

static void init_fgemm(void) {
  for (int i = 0; i < GM * GM; i++) {
    fmat_a[i] = (double)(((i * 7 + 3) & 15) - 7) * 0.25;
    fmat_b[i] = (double)(((i * 11 + 5) & 15) - 7) * 0.25;
    fmat_c[i] = 0.0;
  }
}

static uint64_t __attribute__((noinline)) kernel_fp64_gemm16(void) {
#ifdef USE_RVV
  double zero_d = 0.0;
  for (int i = 0; i < GM; i += 4) {
    asm volatile(
        "vsetvli t0, %[vl], e64, m2, ta, ma\n"
        "vfmv.v.f v8,  %[z]\n"
        "vfmv.v.f v10, %[z]\n"
        "vfmv.v.f v12, %[z]\n"
        "vfmv.v.f v14, %[z]\n"
        :
        : [vl] "r"((uint64_t)GM), [z] "f"(zero_d)
        : "t0");
    for (int k = 0; k < GM; k++) {
      double a0 = fmat_a[(i + 0) * GM + k];
      double a1 = fmat_a[(i + 1) * GM + k];
      double a2 = fmat_a[(i + 2) * GM + k];
      double a3 = fmat_a[(i + 3) * GM + k];
      const double *row_b = &fmat_b[k * GM];
      asm volatile(
          "vle64.v v2, (%[rb])\n"
          "vfmacc.vf v8,  %[a0], v2\n"
          "vfmacc.vf v10, %[a1], v2\n"
          "vfmacc.vf v12, %[a2], v2\n"
          "vfmacc.vf v14, %[a3], v2\n"
          :
          : [rb] "r"(row_b), [a0] "f"(a0), [a1] "f"(a1), [a2] "f"(a2), [a3] "f"(a3)
          : "memory");
    }
    asm volatile(
        "vse64.v v8,  (%[c0])\n"
        "vse64.v v10, (%[c1])\n"
        "vse64.v v12, (%[c2])\n"
        "vse64.v v14, (%[c3])\n"
        :
        : [c0] "r"(&fmat_c[(i + 0) * GM]), [c1] "r"(&fmat_c[(i + 1) * GM]),
          [c2] "r"(&fmat_c[(i + 2) * GM]), [c3] "r"(&fmat_c[(i + 3) * GM])
        : "memory");
  }
#else
  for (int i = 0; i < GM; i++) {
    for (int j = 0; j < GM; j++) fmat_c[i * GM + j] = 0.0;
    for (int k = 0; k < GM; k++) {
      double aik = fmat_a[i * GM + k];
      for (int j = 0; j < GM; j++) {
        fmat_c[i * GM + j] = fma_d(aik, fmat_b[k * GM + j], fmat_c[i * GM + j]);
      }
    }
  }
#endif
  return hash_fp_array(fmat_c, GM * GM);
}

/* ========================================================================
 * 5. i64_gemm16: 16x16 64-Bit Integer Matrix Multiply (4-Row Blocked RVV)
 * ======================================================================== */
static int64_t __attribute__((aligned(64))) mat_a[GM * GM];
static int64_t __attribute__((aligned(64))) mat_b[GM * GM];
static int64_t __attribute__((aligned(64))) mat_c[GM * GM];

static void init_gemm(void) {
  for (int i = 0; i < GM * GM; i++) {
    mat_a[i] = (int64_t)((i * 7 + 3) & 31) - 15;
    mat_b[i] = (int64_t)((i * 11 + 5) & 31) - 15;
    mat_c[i] = 0;
  }
}

static uint64_t __attribute__((noinline)) kernel_i64_gemm16(void) {
#ifdef USE_RVV
  for (int i = 0; i < GM; i += 4) {
    asm volatile(
        "vsetvli t0, %[vl], e64, m2, ta, ma\n"
        "vmv.v.x v8,  zero\n"
        "vmv.v.x v10, zero\n"
        "vmv.v.x v12, zero\n"
        "vmv.v.x v14, zero\n"
        :
        : [vl] "r"((uint64_t)GM)
        : "t0");
    for (int k = 0; k < GM; k++) {
      int64_t a0 = mat_a[(i + 0) * GM + k];
      int64_t a1 = mat_a[(i + 1) * GM + k];
      int64_t a2 = mat_a[(i + 2) * GM + k];
      int64_t a3 = mat_a[(i + 3) * GM + k];
      const int64_t *row_b = &mat_b[k * GM];
      asm volatile(
          "vle64.v v2, (%[rb])\n"
          "vmacc.vx v8,  %[a0], v2\n"
          "vmacc.vx v10, %[a1], v2\n"
          "vmacc.vx v12, %[a2], v2\n"
          "vmacc.vx v14, %[a3], v2\n"
          :
          : [rb] "r"(row_b), [a0] "r"(a0), [a1] "r"(a1), [a2] "r"(a2), [a3] "r"(a3)
          : "memory");
    }
    asm volatile(
        "vse64.v v8,  (%[c0])\n"
        "vse64.v v10, (%[c1])\n"
        "vse64.v v12, (%[c2])\n"
        "vse64.v v14, (%[c3])\n"
        :
        : [c0] "r"(&mat_c[(i + 0) * GM]), [c1] "r"(&mat_c[(i + 1) * GM]),
          [c2] "r"(&mat_c[(i + 2) * GM]), [c3] "r"(&mat_c[(i + 3) * GM])
        : "memory");
  }
#else
  for (int i = 0; i < GM; i++) {
    for (int j = 0; j < GM; j++) mat_c[i * GM + j] = 0;
    for (int k = 0; k < GM; k++) {
      int64_t aik = mat_a[i * GM + k];
      for (int j = 0; j < GM; j++) {
        mat_c[i * GM + j] += aik * mat_b[k * GM + j];
      }
    }
  }
#endif
  uint64_t h = 0;
  for (int i = 0; i < GM * GM; i++) {
    h = (h * 33ULL) ^ (uint64_t)mat_c[i];
  }
  return h;
}

/* ========================================================================
 * 6. prime_sieve: Sieve of Eratosthenes up to 4096 (PassMark Primes)
 * ======================================================================== */
#define SIEVE_N 4096
static uint8_t sieve_buf[SIEVE_N];

static uint64_t __attribute__((noinline)) kernel_prime_sieve(void) {
  for (int i = 0; i < SIEVE_N; i++) sieve_buf[i] = 1;
  sieve_buf[0] = 0;
  sieve_buf[1] = 0;
  for (int p = 2; p * p < SIEVE_N; p++) {
    if (sieve_buf[p]) {
      for (int m = p * p; m < SIEVE_N; m += p) {
        sieve_buf[m] = 0;
      }
    }
  }
  uint64_t cnt = 0, sum = 0;
  for (int i = 2; i < SIEVE_N; i++) {
    if (sieve_buf[i]) {
      cnt++;
      sum += (uint64_t)i;
    }
  }
  return (cnt << 32) | (sum & 0xFFFFFFFFULL);
}

/* ========================================================================
 * 7. crypto_arx: 64-Bit ChaCha-Style ARX Cipher Mix (PassMark Encryption)
 * ======================================================================== */
static inline uint64_t rotl64(uint64_t x, int r) {
  return (x << r) | (x >> (64 - r));
}

static uint64_t __attribute__((noinline)) kernel_crypto_arx(int rounds) {
  uint64_t s0 = 0x617078653320646eULL, s1 = 0x79622d326b206574ULL;
  uint64_t s2 = 0x0302010007060504ULL, s3 = 0x0b0a09080f0e0d0cULL;
  uint64_t s4 = 0x1312111017161514ULL, s5 = 0x1b1a19181f1e1d1cULL;
  uint64_t s6 = 0xdeadbeefcafebabeULL, s7 = 0x0123456789abcdefULL;
  for (int r = 0; r < rounds; r++) {
    s0 += s2; s6 ^= s0; s6 = rotl64(s6, 16);
    s1 += s3; s7 ^= s1; s7 = rotl64(s7, 16);
    s4 += s6; s2 ^= s4; s2 = rotl64(s2, 12);
    s5 += s7; s3 ^= s5; s3 = rotl64(s3, 12);
    s0 += s2; s6 ^= s0; s6 = rotl64(s6, 8);
    s1 += s3; s7 ^= s1; s7 = rotl64(s7, 8);
    s4 += s6; s2 ^= s4; s2 = rotl64(s2, 7);
    s5 += s7; s3 ^= s5; s3 = rotl64(s3, 7);
    /* Cross-column mix */
    s0 += s3; s7 ^= s0; s7 = rotl64(s7, 13);
    s1 += s2; s6 ^= s1; s6 = rotl64(s6, 13);
    s4 += s7; s3 ^= s4; s3 = rotl64(s3, 9);
    s5 += s6; s2 ^= s5; s2 = rotl64(s2, 9);
  }
  return s0 ^ s1 ^ s2 ^ s3 ^ s4 ^ s5 ^ s6 ^ s7;
}

/* ========================================================================
 * 8. mem_stream: Dual-Load 64-Bit L1D Streaming Reduction
 * ======================================================================== */
#define STREAM_N 256
static uint64_t __attribute__((aligned(64))) stream_a[STREAM_N];
static uint64_t __attribute__((aligned(64))) stream_b[STREAM_N];

static uint64_t __attribute__((noinline)) kernel_mem_stream(int reps) {
  for (int i = 0; i < STREAM_N; i++) {
    stream_a[i] = (uint64_t)(i * 17 + 1);
    stream_b[i] = (uint64_t)(i * 31 + 7);
  }
  uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
  for (int r = 0; r < reps; r++) {
    for (int i = 0; i < STREAM_N; i += 4) {
      acc0 += stream_a[i]     ^ stream_b[i];
      acc1 += stream_a[i + 1] ^ stream_b[i + 1];
      acc2 += stream_a[i + 2] ^ stream_b[i + 2];
      acc3 += stream_a[i + 3] ^ stream_b[i + 3];
    }
  }
  return acc0 + acc1 + acc2 + acc3;
}

/* ========================================================================
 * Main Entry
 * ======================================================================== */
int bench_main(void) {
#ifdef USE_RVV
  /* Enable Vector Extension (mstatus.VS = Initial = 1 << 9) */
  asm volatile("li t0, (1 << 9)\ncsrs mstatus, t0\n" ::: "t0");
#endif

  uint64_t c0, c1, i0, i1, crc;

  /* 1. int_ilp8 */
  c0 = rdcycle(); i0 = rdinstret();
  crc = bench_int_ilp8(200);
  c1 = rdcycle(); i1 = rdinstret();
  report_bench("int_ilp8", c1 - c0, i1 - i0, 200ULL * 16ULL, crc);

  /* 2. fp64_daxpy (512 elems x 4 reps = 4096 FP64 FLOPs) */
  init_fp_arrays();
  c0 = rdcycle(); i0 = rdinstret();
  for (int r = 0; r < 4; r++) kernel_daxpy(1.5, vec_x, vec_y, VEC_N);
  c1 = rdcycle(); i1 = rdinstret();
  crc = hash_fp_array(vec_y, VEC_N);
  report_bench("fp64_daxpy", c1 - c0, i1 - i0, 4ULL * VEC_N * 2ULL, crc);

  /* 3. fp64_poly8 (512 elems x 8 FMAs x 2 FLOPs = 8192 FP64 FLOPs) */
  init_fp_arrays();
  c0 = rdcycle(); i0 = rdinstret();
  kernel_fp64_poly8(vec_x, vec_y, VEC_N);
  c1 = rdcycle(); i1 = rdinstret();
  crc = hash_fp_array(vec_y, VEC_N);
  report_bench("fp64_poly8", c1 - c0, i1 - i0, (uint64_t)VEC_N * 16ULL, crc);

  /* 4. fp64_gemm16 (16^3 * 2 = 8192 FP64 FLOPs) */
  init_fgemm();
  c0 = rdcycle(); i0 = rdinstret();
  crc = kernel_fp64_gemm16();
  c1 = rdcycle(); i1 = rdinstret();
  report_bench("fp64_gemm16", c1 - c0, i1 - i0, 16ULL * 16ULL * 16ULL * 2ULL, crc);

  /* 5. i64_gemm16 (16^3 * 2 = 8192 int64 ops) */
  init_gemm();
  c0 = rdcycle(); i0 = rdinstret();
  crc = kernel_i64_gemm16();
  c1 = rdcycle(); i1 = rdinstret();
  report_bench("i64_gemm16", c1 - c0, i1 - i0, 16ULL * 16ULL * 16ULL * 2ULL, crc);

  /* 6. prime_sieve */
  c0 = rdcycle(); i0 = rdinstret();
  crc = kernel_prime_sieve();
  c1 = rdcycle(); i1 = rdinstret();
  report_bench("prime_sieve", c1 - c0, i1 - i0, SIEVE_N, crc);

  /* 7. crypto_arx */
  c0 = rdcycle(); i0 = rdinstret();
  crc = kernel_crypto_arx(128);
  c1 = rdcycle(); i1 = rdinstret();
  report_bench("crypto_arx", c1 - c0, i1 - i0, 128ULL * 36ULL, crc);

  /* 8. mem_stream */
  c0 = rdcycle(); i0 = rdinstret();
  crc = kernel_mem_stream(8);
  c1 = rdcycle(); i1 = rdinstret();
  report_bench("mem_stream", c1 - c0, i1 - i0, 8ULL * STREAM_N * 2ULL, crc);

  uart_puts("SBENCH_ALL_OK\n");
  return 0;
}
