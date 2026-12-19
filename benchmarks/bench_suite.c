/*
 * ========================================================================
 * benchmarks/bench_suite.c
 * ========================================================================
 * Self-checking bare-metal RV64GC processor performance benchmark suite
 * for comparing `fsm`, `in-order`, and `ooo` cores on identical binaries:
 *   1. dhrystone  : Dhrystone 2.1 synthetic integer benchmark (DMIPS/MHz)
 *   2. coremark   : CoreMark-algorithm 4-kernel suite (list find/sort,
 *                   16-bit matrix ops, state-machine parser, CRC-16)
 *   3. matmul     : 24x24 64-bit integer matrix multiplication (C = A*B)
 *   4. qsort      : Iterative/recursive quicksort on 512 64-bit integers
 *   5. daxpy      : IEEE-754 double-precision Y[i] = a*X[i] + Y[i] (RV64D)
 *   6. ilp_alu    : 5-way unrolled ALU/shift/XOR peak-ILP microbenchmark
 *
 * Uses hardware `rdcycle` and `rdinstret` CSRs around each kernel and
 * emits machine-parseable `BENCH <name> cycles=<C> instret=<I> iters=<N> crc=<H>`
 * lines over the NS16550A UART console.
 *
 * Author : Moyang Wang (moyangwang@gmail.com)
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
                         uint64_t iters, uint64_t crc) {
  uart_puts("BENCH ");
  uart_puts(name);
  uart_puts(" cycles=");
  uart_put_u64(cycles);
  uart_puts(" instret=");
  uart_put_u64(instret);
  uart_puts(" iters=");
  uart_put_u64(iters);
  uart_puts(" crc=");
  uart_put_hex(crc);
  uart_putc('\n');
}

/* Freestanding string/mem helpers */
static void my_strcpy(char *dst, const char *src) {
  while ((*dst++ = *src++) != '\0') {}
}

static int my_strcmp(const char *a, const char *b) {
  while (*a && (*a == *b)) { a++; b++; }
  return (int)(unsigned char)(*a) - (int)(unsigned char)(*b);
}

/* ========================================================================
 * 1. Dhrystone 2.1 (classic integer benchmark; DMIPS/MHz = iters*1e6/(1757*cyc))
 * ======================================================================== */
typedef enum { Ident_1, Ident_2, Ident_3, Ident_4, Ident_5 } Enumeration;
typedef int One_Thirty;
typedef int One_Fifty;
typedef char Capital_Letter;
typedef int Boolean;
typedef char Str_30[31];
typedef int Arr_1_Dim[50];
typedef int Arr_2_Dim[50][50];

typedef struct record {
  struct record *Ptr_Comp;
  Enumeration Discr;
  union {
    struct {
      Enumeration Enum_Comp;
      int Int_Comp;
      char Str_Comp[31];
    } var_1;
    struct {
      Enumeration E_Comp_2;
      char Str_2_Comp[31];
    } var_2;
    struct {
      char Ch_1_Comp;
      char Ch_2_Comp;
    } var_3;
  } variant;
} Rec_Type, *Rec_Pointer;

static Rec_Type dhry_rec1, dhry_rec2;
static Rec_Pointer Ptr_Glob, Next_Ptr_Glob;
static int Int_Glob;
static Boolean Bool_Glob;
static char Ch_1_Glob, Ch_2_Glob;
static int Arr_1_Glob[50];
static int Arr_2_Glob[50][50];

static Boolean __attribute__((noinline)) Func_3(Enumeration Enum_Par_Val) {
  Enumeration Enum_Loc = Enum_Par_Val;
  return (Enum_Loc == Ident_3) ? 1 : 0;
}

static void __attribute__((noinline)) Proc_7(One_Fifty Int_1, One_Fifty Int_2,
                                             One_Fifty *Int_Out) {
  One_Fifty Int_Loc = Int_1 + 2;
  *Int_Out = Int_2 + Int_Loc;
}

static void __attribute__((noinline)) Proc_6(Enumeration Enum_Val_Par,
                                             Enumeration *Enum_Ref_Par) {
  *Enum_Ref_Par = Enum_Val_Par;
  if (!Func_3(Enum_Val_Par)) *Enum_Ref_Par = Ident_4;
  switch (Enum_Val_Par) {
    case Ident_1: *Enum_Ref_Par = Ident_1; break;
    case Ident_2: *Enum_Ref_Par = (Int_Glob > 100) ? Ident_1 : Ident_4; break;
    case Ident_3: *Enum_Ref_Par = Ident_2; break;
    case Ident_4: break;
    case Ident_5: *Enum_Ref_Par = Ident_3; break;
  }
}

static void __attribute__((noinline)) Proc_8(Arr_1_Dim Arr_1, Arr_2_Dim Arr_2,
                                             int Int_1, int Int_2) {
  One_Fifty Int_Index;
  One_Fifty Int_Loc = Int_1 + 5;
  Arr_1[Int_Loc] = Int_2;
  Arr_1[Int_Loc + 1] = Arr_1[Int_Loc];
  Arr_1[Int_Loc + 30] = Int_Loc;
  for (Int_Index = Int_Loc; Int_Index <= Int_Loc + 1; ++Int_Index)
    Arr_2[Int_Loc][Int_Index] = Int_Loc;
  Arr_2[Int_Loc][Int_Loc - 1] += 1;
  Arr_2[Int_Loc + 20][Int_Loc] = Arr_1[Int_Loc];
  Int_Glob = 5;
}

static Enumeration __attribute__((noinline)) Func_1(Capital_Letter Ch_1,
                                                    Capital_Letter Ch_2) {
  Capital_Letter Ch_1_Loc = Ch_1;
  Capital_Letter Ch_2_Loc = Ch_1_Loc;
  if (Ch_2_Loc != Ch_2) return Ident_1;
  Ch_1_Glob = Ch_1_Loc;
  return Ident_2;
}

static Boolean __attribute__((noinline)) Func_2(Str_30 Str_1, Str_30 Str_2) {
  One_Thirty Int_Loc = 2;
  Capital_Letter Ch_Loc = 'A';
  while (Int_Loc <= 2) {
    if (Func_1(Str_1[Int_Loc], Str_2[Int_Loc + 1]) == Ident_1) {
      Ch_Loc = 'A';
      Int_Loc += 1;
    }
  }
  if (Ch_Loc >= 'W' && Ch_Loc < 'Z') Int_Loc = 7;
  if (Ch_Loc == 'R') return 1;
  if (my_strcmp(Str_1, Str_2) > 0) {
    Int_Loc += 7;
    Int_Glob = Int_Loc;
    return 1;
  }
  return 0;
}

static void __attribute__((noinline)) Proc_3(Rec_Pointer *Ptr_Ref_Par) {
  if (Ptr_Glob != NULL) *Ptr_Ref_Par = Ptr_Glob->Ptr_Comp;
  Proc_7(10, Int_Glob, &Ptr_Glob->variant.var_1.Int_Comp);
}

static void __attribute__((noinline)) Proc_1(Rec_Pointer Ptr_Val_Par) {
  Rec_Pointer Next_Record = Ptr_Val_Par->Ptr_Comp;
  *Next_Record = *Ptr_Glob;
  Ptr_Val_Par->variant.var_1.Int_Comp = 5;
  Next_Record->variant.var_1.Int_Comp = Ptr_Val_Par->variant.var_1.Int_Comp;
  Next_Record->Ptr_Comp = Ptr_Val_Par->Ptr_Comp;
  Proc_3(&Next_Record->Ptr_Comp);
  if (Next_Record->Discr == Ident_1) {
    Next_Record->variant.var_1.Int_Comp = 6;
    Proc_6(Ptr_Val_Par->variant.var_1.Enum_Comp, &Next_Record->variant.var_1.Enum_Comp);
    Next_Record->Ptr_Comp = Ptr_Glob->Ptr_Comp;
    Proc_7(Next_Record->variant.var_1.Int_Comp, 10, &Next_Record->variant.var_1.Int_Comp);
  } else {
    *Ptr_Val_Par = *Ptr_Val_Par->Ptr_Comp;
  }
}

static void __attribute__((noinline)) Proc_2(One_Fifty *Int_Par_Ref) {
  One_Fifty Int_Loc = *Int_Par_Ref + 10;
  Enumeration Enum_Loc = Ident_1;
  do {
    if (Ch_1_Glob == 'A') {
      Int_Loc -= 1;
      *Int_Par_Ref = Int_Loc - Int_Glob;
      Enum_Loc = Ident_1;
    }
  } while (Enum_Loc != Ident_1);
}

static void __attribute__((noinline)) Proc_4(void) {
  Boolean Bool_Loc = (Ch_1_Glob == 'A');
  Bool_Glob = Bool_Loc | Bool_Glob;
  Ch_2_Glob = 'B';
}

static void __attribute__((noinline)) Proc_5(void) {
  Ch_1_Glob = 'A';
  Bool_Glob = 0;
}

static int run_dhrystone(int iters) {
  Next_Ptr_Glob = &dhry_rec2;
  Ptr_Glob = &dhry_rec1;
  Ptr_Glob->Ptr_Comp = Next_Ptr_Glob;
  Ptr_Glob->Discr = Ident_1;
  Ptr_Glob->variant.var_1.Enum_Comp = Ident_3;
  Ptr_Glob->variant.var_1.Int_Comp = 40;
  my_strcpy(Ptr_Glob->variant.var_1.Str_Comp, "DHRYSTONE PROGRAM, SOME STRING");
  Str_30 Str_1_Loc, Str_2_Loc;
  my_strcpy(Str_1_Loc, "DHRYSTONE PROGRAM, 1'ST STRING");
  Arr_2_Glob[8][7] = 10;

  One_Fifty Int_1_Loc = 0, Int_2_Loc = 0, Int_3_Loc = 0;
  Enumeration Enum_Loc = Ident_1;

  uint64_t c0 = rdcycle(), i0 = rdinstret();
  for (int run = 1; run <= iters; ++run) {
    Proc_5();
    Proc_4();
    Int_1_Loc = 2;
    Int_2_Loc = 3;
    my_strcpy(Str_2_Loc, "DHRYSTONE PROGRAM, 2'ND STRING");
    Enum_Loc = Ident_2;
    Bool_Glob = !Func_2(Str_1_Loc, Str_2_Loc);
    while (Int_1_Loc < Int_2_Loc) {
      Int_3_Loc = 5 * Int_1_Loc - Int_2_Loc;
      Proc_7(Int_1_Loc, Int_2_Loc, &Int_3_Loc);
      Int_1_Loc += 1;
    }
    Proc_8(Arr_1_Glob, Arr_2_Glob, Int_1_Loc, Int_3_Loc);
    Proc_1(Ptr_Glob);
    for (char Ch_Index = 'A'; Ch_Index <= Ch_2_Glob; ++Ch_Index) {
      if (Enum_Loc == Func_1(Ch_Index, 'C')) {
        Proc_6(Ident_1, &Enum_Loc);
        my_strcpy(Str_2_Loc, "DHRYSTONE PROGRAM, 3'RD STRING");
        Int_2_Loc = run;
        Int_Glob = run;
      }
    }
    Int_2_Loc = Int_2_Loc * Int_1_Loc;
    Int_1_Loc = Int_2_Loc / Int_3_Loc;
    Int_2_Loc = 7 * (Int_2_Loc - Int_3_Loc) - Int_1_Loc;
    Proc_2(&Int_1_Loc);
  }
  uint64_t c1 = rdcycle(), i1 = rdinstret();

  /* Self-check canonical Dhrystone final invariants */
  if (Int_Glob != 5 || Bool_Glob != 1 || Ch_1_Glob != 'A' || Ch_2_Glob != 'B')
    return 1;
  if (Arr_1_Glob[8] != 7 || Arr_2_Glob[8][7] != iters + 10)
    return 2;
  if (Int_1_Loc != 5 || Int_2_Loc != 13 || Int_3_Loc != 7 || Enum_Loc != Ident_2)
    return 3;

  uint64_t crc = ((uint64_t)Arr_2_Glob[8][7] << 16) ^ (uint64_t)Int_2_Loc ^ ((uint64_t)Int_1_Loc << 8);
  report_bench("dhrystone", c1 - c0, i1 - i0, (uint64_t)iters, crc);
  return 0;
}

/* ========================================================================
 * 2. CoreMark-Algorithm 4-Kernel Suite (List + Matrix + State Machine + CRC16)
 * ======================================================================== */
static uint16_t crcu8(uint8_t data, uint16_t crc) {
  for (int i = 0; i < 8; i++) {
    uint8_t x16 = (uint8_t)((data & 1U) ^ (crc & 1U));
    data >>= 1;
    if (x16) {
      crc ^= 0x4002U;
      crc = (uint16_t)((crc >> 1) | 0x8000U);
    } else {
      crc >>= 1;
    }
  }
  return crc;
}

static uint16_t crcu16(uint16_t v, uint16_t crc) {
  crc = crcu8((uint8_t)(v & 0xFFU), crc);
  crc = crcu8((uint8_t)((v >> 8) & 0xFFU), crc);
  return crc;
}

static uint16_t crcu32(uint32_t v, uint16_t crc) {
  crc = crcu16((uint16_t)(v & 0xFFFFU), crc);
  crc = crcu16((uint16_t)((v >> 16) & 0xFFFFU), crc);
  return crc;
}

/* CoreMark Kernel A: Linked-list find, reverse, and merge-sort */
#define CM_LIST_N 32
typedef struct cm_node {
  struct cm_node *next;
  int16_t data16;
  int16_t idx;
} cm_node_t;

static cm_node_t cm_pool[CM_LIST_N];

static cm_node_t *cm_list_reverse(cm_node_t *head) {
  cm_node_t *prev = NULL;
  while (head) {
    cm_node_t *nxt = head->next;
    head->next = prev;
    prev = head;
    head = nxt;
  }
  return prev;
}

static cm_node_t *cm_list_mergesort(cm_node_t *list, int by_data) {
  if (!list || !list->next) return list;
  cm_node_t *slow = list, *fast = list->next;
  while (fast && fast->next) {
    slow = slow->next;
    fast = fast->next->next;
  }
  cm_node_t *mid = slow->next;
  slow->next = NULL;
  cm_node_t *a = cm_list_mergesort(list, by_data);
  cm_node_t *b = cm_list_mergesort(mid, by_data);
  cm_node_t dummy;
  cm_node_t *tail = &dummy;
  while (a && b) {
    int cmp = by_data ? (a->data16 - b->data16) : (a->idx - b->idx);
    if (cmp <= 0) { tail->next = a; a = a->next; }
    else          { tail->next = b; b = b->next; }
    tail = tail->next;
  }
  tail->next = a ? a : b;
  return dummy.next;
}

/* CoreMark Kernel B: 16-bit integer matrix operations */
#define CM_MAT_N 8
static int16_t cm_mat_a[CM_MAT_N * CM_MAT_N];
static int16_t cm_mat_b[CM_MAT_N * CM_MAT_N];
static int32_t cm_mat_c[CM_MAT_N * CM_MAT_N];

static uint16_t cm_bench_matrix(int16_t val, uint16_t crc) {
  for (int i = 0; i < CM_MAT_N * CM_MAT_N; i++)
    cm_mat_a[i] = (int16_t)(cm_mat_a[i] + val);

  /* Matrix x constant + bit-extract sum */
  int32_t sum = 0;
  for (int i = 0; i < CM_MAT_N; i++) {
    for (int j = 0; j < CM_MAT_N; j++) {
      int32_t acc = 0;
      for (int k = 0; k < CM_MAT_N; k++) {
        acc += (int32_t)cm_mat_a[i * CM_MAT_N + k] * (int32_t)cm_mat_b[k * CM_MAT_N + j];
      }
      cm_mat_c[i * CM_MAT_N + j] = acc;
      if (acc > 0) sum += (acc & 0xFF);
    }
  }
  for (int i = 0; i < CM_MAT_N * CM_MAT_N; i++)
    cm_mat_a[i] = (int16_t)(cm_mat_a[i] - val);
  return crcu32((uint32_t)sum, crc);
}

/* CoreMark Kernel C: Finite State Machine numeric token parser */
static uint16_t cm_bench_state(const char *buf, uint16_t crc) {
  enum { ST_START, ST_INVALID, ST_S1, ST_S2, ST_INT, ST_FLOAT, ST_EXPONENT, ST_SCIENTIFIC };
  uint32_t counts[8];
  for (int i = 0; i < 8; i++) counts[i] = 0;
  const char *p = buf;
  while (*p) {
    int state = ST_START;
    while (*p && *p != ',') {
      char c = *p++;
      switch (state) {
        case ST_START:
          if (c >= '0' && c <= '9') state = ST_INT;
          else if (c == '+' || c == '-') state = ST_S1;
          else if (c == '.') state = ST_FLOAT;
          else state = ST_INVALID;
          break;
        case ST_S1:
          if (c >= '0' && c <= '9') state = ST_INT;
          else if (c == '.') state = ST_FLOAT;
          else state = ST_INVALID;
          break;
        case ST_INT:
          if (c >= '0' && c <= '9') state = ST_INT;
          else if (c == '.') state = ST_FLOAT;
          else if (c == 'e' || c == 'E') state = ST_EXPONENT;
          else state = ST_INVALID;
          break;
        case ST_FLOAT:
          if (c >= '0' && c <= '9') state = ST_FLOAT;
          else if (c == 'e' || c == 'E') state = ST_EXPONENT;
          else state = ST_INVALID;
          break;
        case ST_EXPONENT:
          if (c == '+' || c == '-') state = ST_S2;
          else if (c >= '0' && c <= '9') state = ST_SCIENTIFIC;
          else state = ST_INVALID;
          break;
        case ST_S2:
          if (c >= '0' && c <= '9') state = ST_SCIENTIFIC;
          else state = ST_INVALID;
          break;
        case ST_SCIENTIFIC:
          if (c >= '0' && c <= '9') state = ST_SCIENTIFIC;
          else state = ST_INVALID;
          break;
        default:
          state = ST_INVALID;
          break;
      }
    }
    counts[state & 7]++;
    if (*p == ',') p++;
  }
  for (int i = 0; i < 8; i++) crc = crcu32(counts[i], crc);
  return crc;
}

static int run_coremark(int iters) {
  static const char fsm_input[] =
      "5012,+3500,-874,12.345,-0.987,1.23e+4,5e-2,foo,+.,12345,9.87E-3,bar,42,0.001,7E+2,-99.5,";

  for (int i = 0; i < CM_MAT_N * CM_MAT_N; i++) {
    cm_mat_a[i] = (int16_t)(((i * 7 + 3) & 0x3F) - 32);
    cm_mat_b[i] = (int16_t)(((i * 11 + 5) & 0x3F) - 32);
  }
  for (int i = 0; i < CM_LIST_N; i++) {
    cm_pool[i].idx = (int16_t)i;
    cm_pool[i].data16 = (int16_t)(((i * 37 + 13) & 0xFF) - 128);
    cm_pool[i].next = (i + 1 < CM_LIST_N) ? &cm_pool[i + 1] : NULL;
  }
  cm_node_t *head = &cm_pool[0];

  uint16_t total_crc = 0;
  uint64_t c0 = rdcycle(), i0 = rdinstret();
  for (int it = 0; it < iters; it++) {
    uint16_t crc = 0;
    /* 1. List sort by data, find & verify, reverse, re-sort by idx */
    head = cm_list_mergesort(head, 1);
    int16_t target = (int16_t)((it * 13) & 0x3F);
    int found = 0;
    for (cm_node_t *p = head; p; p = p->next) {
      if (p->data16 == target) found++;
      crc = crcu16((uint16_t)p->data16, crc);
    }
    crc = crcu16((uint16_t)found, crc);
    head = cm_list_reverse(head);
    head = cm_list_mergesort(head, 0);

    /* 2. Matrix kernel */
    crc = cm_bench_matrix((int16_t)(it & 7), crc);

    /* 3. State machine parser */
    crc = cm_bench_state(fsm_input, crc);
    total_crc ^= crc;
  }
  uint64_t c1 = rdcycle(), i1 = rdinstret();

  /* Verify list is properly sorted back by idx 0..CM_LIST_N-1 */
  int k = 0;
  for (cm_node_t *p = head; p; p = p->next, k++) {
    if (p->idx != k) return 10;
  }
  if (k != CM_LIST_N) return 11;

  report_bench("coremark", c1 - c0, i1 - i0, (uint64_t)iters, (uint64_t)total_crc);
  return 0;
}

/* ========================================================================
 * 3. 24x24 64-bit Integer Matrix Multiply (matmul)
 * ======================================================================== */
#define MM_N 24
static int64_t mm_a[MM_N][MM_N];
static int64_t mm_b[MM_N][MM_N];
static int64_t mm_c[MM_N][MM_N];

static int run_matmul(void) {
  for (int i = 0; i < MM_N; i++) {
    for (int j = 0; j < MM_N; j++) {
      mm_a[i][j] = (int64_t)((i * 3 + j) & 15) - 7;
      mm_b[i][j] = (int64_t)((i + j * 5) & 15) - 7;
    }
  }
  uint64_t c0 = rdcycle(), i0 = rdinstret();
  for (int i = 0; i < MM_N; i++) {
    for (int j = 0; j < MM_N; j++) {
      int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      for (int k = 0; k < MM_N; k += 4) {
        s0 += mm_a[i][k + 0] * mm_b[k + 0][j];
        s1 += mm_a[i][k + 1] * mm_b[k + 1][j];
        s2 += mm_a[i][k + 2] * mm_b[k + 2][j];
        s3 += mm_a[i][k + 3] * mm_b[k + 3][j];
      }
      mm_c[i][j] = (s0 + s1) + (s2 + s3);
    }
  }
  uint64_t c1 = rdcycle(), i1 = rdinstret();

  uint64_t hash = 0;
  for (int i = 0; i < MM_N; i++)
    for (int j = 0; j < MM_N; j++)
      hash = (hash * 131ULL) ^ (uint64_t)mm_c[i][j];
  report_bench("matmul", c1 - c0, i1 - i0, 1, hash);
  return 0;
}

/* ========================================================================
 * 4. Quicksort on 512 Pseudorandom 64-bit Integers (qsort)
 * ======================================================================== */
#define QS_N 512
static int64_t qs_arr[QS_N];

static void qs_rec(int64_t *a, int lo, int hi) {
  if (lo >= hi) return;
  int64_t pivot = a[(lo + hi) >> 1];
  int i = lo, j = hi;
  while (i <= j) {
    while (a[i] < pivot) i++;
    while (a[j] > pivot) j--;
    if (i <= j) {
      int64_t tmp = a[i]; a[i] = a[j]; a[j] = tmp;
      i++; j--;
    }
  }
  if (lo < j) qs_rec(a, lo, j);
  if (i < hi) qs_rec(a, i, hi);
}

static int run_qsort(void) {
  uint64_t rng = 0x123456789ABCDEF0ULL;
  for (int i = 0; i < QS_N; i++) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    qs_arr[i] = (int64_t)(rng >> 16);
  }
  uint64_t c0 = rdcycle(), i0 = rdinstret();
  qs_rec(qs_arr, 0, QS_N - 1);
  uint64_t c1 = rdcycle(), i1 = rdinstret();

  uint64_t hash = 0;
  for (int i = 0; i < QS_N; i++) {
    if (i > 0 && qs_arr[i - 1] > qs_arr[i]) return 20;
    hash = (hash * 31ULL) ^ (uint64_t)qs_arr[i];
  }
  report_bench("qsort", c1 - c0, i1 - i0, QS_N, hash);
  return 0;
}

/* ========================================================================
 * 5. Double-Precision Floating-Point DAXPY (RV64D FMADD.D)
 * ======================================================================== */
#define FP_N 512
static double fp_x[FP_N];
static double fp_y[FP_N];

static int run_daxpy(void) {
  for (int i = 0; i < FP_N; i++) {
    fp_x[i] = (double)(i + 1) * 0.25;
    fp_y[i] = (double)(FP_N - i) * 0.5;
  }
  volatile double alpha = 1.75;
  double a = alpha;
  uint64_t c0 = rdcycle(), i0 = rdinstret();
  for (int rep = 0; rep < 8; rep++) {
    for (int i = 0; i < FP_N; i += 4) {
      fp_y[i + 0] = a * fp_x[i + 0] + fp_y[i + 0];
      fp_y[i + 1] = a * fp_x[i + 1] + fp_y[i + 1];
      fp_y[i + 2] = a * fp_x[i + 2] + fp_y[i + 2];
      fp_y[i + 3] = a * fp_x[i + 3] + fp_y[i + 3];
    }
  }
  uint64_t c1 = rdcycle(), i1 = rdinstret();

  double sum = 0.0;
  for (int i = 0; i < FP_N; i++) sum += fp_y[i];
  uint64_t sum_i = (uint64_t)(int64_t)sum;
  /* Exact analytical check:
   * sum_i(fp_y_init) = 0.5 * 512 * 513 / 2 = 65664
   * 8 * 1.75 * 0.25 * (512 * 513 / 2) = 3.5 * 131328 = 459648
   * total = 525312 */
  if (sum_i != 525312ULL) return 30;
  report_bench("daxpy", c1 - c0, i1 - i0, 8 * FP_N, sum_i);
  return 0;
}

/* ========================================================================
 * 6. Peak-ILP 5-Way Unrolled Integer Compute Kernel (ilp_alu)
 * ======================================================================== */
static int run_ilp_alu(void) {
  uint64_t a0 = 1, a1 = 2, a2 = 3, a3 = 4, a4 = 5;
  uint64_t c0 = rdcycle(), i0 = rdinstret();
  asm volatile(
    "li t0, 2000\n"
    ".align 3\n"
    "1:\n"
    "addi %0, %0, 3\n"
    "addi %1, %1, 5\n"
    "addi %2, %2, 7\n"
    "addi %3, %3, 11\n"
    "addi %4, %4, 13\n"
    "xor  %0, %0, %1\n"
    "add  %1, %1, %2\n"
    "sub  %2, %2, %3\n"
    "xor  %3, %3, %4\n"
    "add  %4, %4, %0\n"
    "addi %0, %0, 1\n"
    "addi %1, %1, 2\n"
    "addi %2, %2, 3\n"
    "addi %3, %3, 4\n"
    "addi %4, %4, 5\n"
    "addi t0, t0, -1\n"
    "bnez t0, 1b\n"
    : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+r"(a4)
    :
    : "t0"
  );
  uint64_t c1 = rdcycle(), i1 = rdinstret();
  uint64_t hash = a0 ^ a1 ^ a2 ^ a3 ^ a4;
  report_bench("ilp_alu", c1 - c0, i1 - i0, 2000, hash);
  return 0;
}

int bench_main(void) {
  int rc;
  if ((rc = run_dhrystone(200)) != 0) return rc;
  if ((rc = run_coremark(20)) != 0)   return rc;
  if ((rc = run_matmul()) != 0)       return rc;
  if ((rc = run_qsort()) != 0)        return rc;
  if ((rc = run_daxpy()) != 0)        return rc;
  if ((rc = run_ilp_alu()) != 0)      return rc;
  uart_puts("BENCH_ALL_OK\n");
  return 0;
}
