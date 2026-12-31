/* Lean LCNF Path B runtime: owns Lean value semantics (see leanrt.h).
 * A value is one word: a scalar (odd) holds a 63-bit Nat, Bool or Unit; an even pointer is a heap object
 * with a {rc, kind} header. Anything wider than 63 bits, and any negative Int, is on the heap: a number of
 * GMP when it is available (LEANRT_HAVE_GMP, like BIGNUM=gmp in docs/notes/astro.md), else of the small stand-in below.
 * Either way the arithmetic is exact. */
#define _POSIX_C_SOURCE 200809L
/* Portability. Built with -DLEANRT_PORTABLE the runtime uses standard C only, plus threads unless
 * -DLEANRT_NO_THREADS is given too: no tier, no dlopen, no fork. That is the build for macOS, Windows and WebAssembly
 * (scripts/lean-pathb-run.sh -c). Integers the lowered code shares with the runtime are lrt_word, 64 bits everywhere:
 * a C long is 32 bits on Windows and on wasm32. */
#include <errno.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
/* The thread a library call runs on: none (LEANRT_NO_THREADS), a Win32 thread, or a POSIX one. */
#if defined(LEANRT_NO_THREADS)
#define LEANRT_THREADS_NONE 1
#elif defined(_WIN32)
#define LEANRT_THREADS_WIN32 1
#include <process.h>
#include <windows.h>
#else
#define LEANRT_THREADS_POSIX 1
#include <pthread.h>
#endif
#ifndef LEANRT_PORTABLE
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include "leanrt.h"
#include "../../../tools/common/nfc_rc.h"

#ifdef LEANRT_HAVE_GMP
#include <gmp.h>
#else
/* Without GMP: the part of its mpz interface that is used here, on limbs of 32 bits, least first, with no zero limb at
 * the top. Four limbs live in the number itself. The schoolbook methods are quadratic; numbers of a few hundred digits
 * are what they are for. A number that is initialized stays where it is in memory. */
#define MPZ_INLINE_LIMBS 4
typedef struct {
  int32_t sign; /* -1, 0 or 1 */
  uint32_t n, cap;
  uint32_t *heap; /* NULL while the limbs fit `own` */
  uint32_t own[MPZ_INLINE_LIMBS];
} __mpz_struct;
typedef __mpz_struct mpz_t[1];

static uint32_t *mpz_limbs(__mpz_struct *z) { return z->heap ? z->heap : z->own; }
static const uint32_t *mpz_digits(const __mpz_struct *z) { return z->heap ? z->heap : z->own; }

static uint32_t *mpz_alloc(size_t n) {
  uint32_t *p = n > (size_t)UINT32_MAX / 2 ? NULL : malloc((n ? n : 1) * sizeof *p);
  if (!p) leanrt_panic("out of memory");
  return p;
}

static void mpz_init(mpz_t z) {
  z->sign = 0;
  z->n = 0;
  z->cap = MPZ_INLINE_LIMBS;
  z->heap = NULL;
}
static void mpz_clear(mpz_t z) { free(z->heap); }

/* Gives z the magnitude d[0..n), which z does not hold already. */
static void mpz_store(__mpz_struct *z, const uint32_t *d, size_t n, int sign) {
  while (n > 0 && d[n - 1] == 0) n--;
  if (n > z->cap) {
    uint32_t *p = mpz_alloc(n);
    free(z->heap);
    z->heap = p;
    z->cap = (uint32_t)n;
  }
  if (n) memmove(mpz_limbs(z), d, n * sizeof *d);
  z->n = (uint32_t)n;
  z->sign = n ? sign : 0;
}

static void mpz_set(mpz_t r, const mpz_t a) {
  if (r != a) mpz_store(r, mpz_digits(a), a->n, a->sign);
}
static void mpz_set_u64(mpz_t z, uint64_t v, int sign) {
  uint32_t d[2] = { (uint32_t)v, (uint32_t)(v >> 32) };
  mpz_store(z, d, 2, sign);
}
static void mpz_set_ui(mpz_t z, uint64_t v) { mpz_set_u64(z, v, 1); }
static void mpz_set_si(mpz_t z, int64_t v) { mpz_set_u64(z, v < 0 ? 0 - (uint64_t)v : (uint64_t)v, v < 0 ? -1 : 1); }
static void mpz_init_set(mpz_t z, const mpz_t a) {
  mpz_init(z);
  mpz_set(z, a);
}

static int mpz_sgn(const mpz_t a) { return a->sign; }
static int mpz_fits_ulong_p(const mpz_t a) { return a->sign >= 0 && a->n <= 2; }
/* The low 64 bits of the magnitude. */
static uint64_t mpz_get_ui(const mpz_t a) {
  const uint32_t *d = mpz_digits(a);
  return (a->n > 0 ? d[0] : 0) | (a->n > 1 ? (uint64_t)d[1] << 32 : 0);
}
static int mpz_fits_slong_p(const mpz_t a) {
  return a->n <= 2 && mpz_get_ui(a) <= (uint64_t)INT64_MAX + (a->sign < 0);
}
static int64_t mpz_get_si(const mpz_t a) {
  uint64_t v = mpz_get_ui(a);
  return a->sign >= 0 ? (int64_t)v : v ? -(int64_t)(v - 1) - 1 : 0;
}

static int mag_cmp(const uint32_t *a, size_t an, const uint32_t *b, size_t bn) {
  if (an != bn) return an < bn ? -1 : 1;
  while (an-- > 0)
    if (a[an] != b[an]) return a[an] < b[an] ? -1 : 1;
  return 0;
}
static int mpz_cmp(const mpz_t a, const mpz_t b) {
  if (a->sign != b->sign) return a->sign < b->sign ? -1 : 1;
  int c = mag_cmp(mpz_digits(a), a->n, mpz_digits(b), b->n);
  return a->sign < 0 ? -c : c;
}
static void mpz_abs(mpz_t r, const mpz_t a) {
  mpz_set(r, a);
  if (r->sign < 0) r->sign = 1;
}

/* Room for n limbs: on the stack while they are few. */
#define MPZ_TEMP_LIMBS 16
#define MPZ_TEMP(name, count) \
  uint32_t name##_own[MPZ_TEMP_LIMBS] = {0}; \
  uint32_t *name = (count) <= MPZ_TEMP_LIMBS ? name##_own : mpz_alloc(count)
#define MPZ_DONE(name) do { if (name != name##_own) free(name); } while (0)

static void mpz_add_signed(__mpz_struct *r, const __mpz_struct *a, const __mpz_struct *b, int bsign) {
  const uint32_t *x = mpz_digits(a), *y = mpz_digits(b);
  size_t xn = a->n, yn = b->n;
  int sign = a->sign;
  if (bsign == 0) { mpz_set(r, a); return; }
  int c = mag_cmp(x, xn, y, yn);
  if (c < 0) {
    const uint32_t *t = x; x = y; y = t;
    size_t tn = xn; xn = yn; yn = tn;
    sign = bsign;
  }
  MPZ_TEMP(t, xn + 1);
  if (a->sign == 0 || a->sign == bsign) {
    uint64_t carry = 0;
    for (size_t i = 0; i < xn; i++) {
      carry += (uint64_t)x[i] + (i < yn ? y[i] : 0);
      t[i] = (uint32_t)carry;
      carry >>= 32;
    }
    t[xn] = (uint32_t)carry;
  } else {
    uint64_t borrow = 0;
    for (size_t i = 0; i < xn; i++) {
      uint64_t d = (uint64_t)x[i] - (i < yn ? y[i] : 0) - borrow;
      t[i] = (uint32_t)d;
      borrow = d >> 63;
    }
    t[xn] = 0;
  }
  mpz_store(r, t, xn + 1, sign);
  MPZ_DONE(t);
}
static void mpz_add(mpz_t r, const mpz_t a, const mpz_t b) { mpz_add_signed(r, a, b, b->sign); }
static void mpz_sub(mpz_t r, const mpz_t a, const mpz_t b) { mpz_add_signed(r, a, b, -b->sign); }
static void mpz_add_si(mpz_t r, const mpz_t a, int64_t v) {
  mpz_t t;
  mpz_init(t);
  mpz_set_si(t, v);
  mpz_add(r, a, t);
  mpz_clear(t);
}
static void mpz_add_ui(mpz_t r, const mpz_t a, uint32_t v) { mpz_add_si(r, a, (int64_t)v); }
static void mpz_sub_ui(mpz_t r, const mpz_t a, uint32_t v) { mpz_add_si(r, a, -(int64_t)v); }

static void mpz_mul(mpz_t r, const mpz_t a, const mpz_t b) {
  const uint32_t *x = mpz_digits(a), *y = mpz_digits(b);
  size_t xn = a->n, yn = b->n;
  int sign = a->sign * b->sign;
  MPZ_TEMP(t, xn + yn);
  memset(t, 0, (xn + yn) * sizeof *t);
  for (size_t i = 0; i < xn; i++) {
    uint64_t carry = 0;
    for (size_t j = 0; j < yn; j++) {
      carry += (uint64_t)x[i] * y[j] + t[i + j];
      t[i + j] = (uint32_t)carry;
      carry >>= 32;
    }
    t[i + yn] = (uint32_t)carry;
  }
  mpz_store(r, t, xn + yn, sign);
  MPZ_DONE(t);
}

/* Division that rounds toward zero (Knuth's algorithm D). The divisor is not zero. */
static void mpz_tdiv_qr(mpz_t q, mpz_t r, const mpz_t a, const mpz_t b) {
  size_t an = a->n, bn = b->n;
  int qsign = a->sign * b->sign, rsign = a->sign;
  if (bn == 0) leanrt_panic("division by zero");
  if (mag_cmp(mpz_digits(a), an, mpz_digits(b), bn) < 0) {
    mpz_set(r, a);
    mpz_set_ui(q, 0);
    return;
  }
  MPZ_TEMP(u, an + 1);
  MPZ_TEMP(v, bn);
  MPZ_TEMP(w, an - bn + 1);
  int shift = __builtin_clz(mpz_digits(b)[bn - 1]);
  uint64_t carry = 0;
  for (size_t i = 0; i < bn; i++) {
    carry |= (uint64_t)mpz_digits(b)[i] << shift;
    v[i] = (uint32_t)carry;
    carry >>= 32;
  }
  carry = 0;
  for (size_t i = 0; i < an; i++) {
    carry |= (uint64_t)mpz_digits(a)[i] << shift;
    u[i] = (uint32_t)carry;
    carry >>= 32;
  }
  u[an] = (uint32_t)carry;
  for (size_t j = an - bn + 1; j-- > 0;) {
    uint64_t top = (uint64_t)u[j + bn] << 32 | u[j + bn - 1];
    uint64_t guess = top / v[bn - 1], rest = top % v[bn - 1];
    while (guess >> 32 || (bn > 1 && guess * v[bn - 2] > (rest << 32 | u[j + bn - 2]))) {
      guess--;
      rest += v[bn - 1];
      if (rest >> 32) break;
    }
    uint64_t borrow = 0;
    carry = 0;
    for (size_t i = 0; i < bn; i++) {
      carry += guess * v[i];
      uint64_t d = (uint64_t)u[i + j] - (uint32_t)carry - borrow;
      u[i + j] = (uint32_t)d;
      borrow = d >> 63;
      carry >>= 32;
    }
    uint64_t d = (uint64_t)u[j + bn] - carry - borrow;
    u[j + bn] = (uint32_t)d;
    if (d >> 63) { /* one too many */
      guess--;
      carry = 0;
      for (size_t i = 0; i < bn; i++) {
        carry += (uint64_t)u[i + j] + v[i];
        u[i + j] = (uint32_t)carry;
        carry >>= 32;
      }
      u[j + bn] += (uint32_t)carry;
    }
    w[j] = (uint32_t)guess;
  }
  for (size_t i = 0; i < bn; i++) /* undo the shift; u[bn] is 0 */
    u[i] = (uint32_t)(((uint64_t)u[i + 1] << 32 | u[i]) >> shift);
  mpz_store(q, w, an - bn + 1, qsign);
  mpz_store(r, u, bn, rsign);
  MPZ_DONE(u);
  MPZ_DONE(v);
  MPZ_DONE(w);
}
static void mpz_tdiv_q(mpz_t q, const mpz_t a, const mpz_t b) {
  mpz_t r;
  mpz_init(r);
  mpz_tdiv_qr(q, r, a, b);
  mpz_clear(r);
}
static void mpz_tdiv_r(mpz_t r, const mpz_t a, const mpz_t b) {
  mpz_t q;
  mpz_init(q);
  mpz_tdiv_qr(q, r, a, b);
  mpz_clear(q);
}

static void mpz_mul_2exp(mpz_t r, const mpz_t a, uint64_t s) {
  size_t an = a->n, up = (size_t)(s / 32);
  int bits = (int)(s % 32), sign = a->sign;
  if (sign == 0) { mpz_set_ui(r, 0); return; }
  if (s / 32 > UINT32_MAX / 4) leanrt_panic("out of memory");
  MPZ_TEMP(t, an + up + 1);
  memset(t, 0, up * sizeof *t);
  uint64_t carry = 0;
  for (size_t i = 0; i < an; i++) {
    carry |= (uint64_t)mpz_digits(a)[i] << bits;
    t[up + i] = (uint32_t)carry;
    carry >>= 32;
  }
  t[up + an] = (uint32_t)carry;
  mpz_store(r, t, an + up + 1, sign);
  MPZ_DONE(t);
}
/* Used on numbers that are not negative. */
static void mpz_fdiv_q_2exp(mpz_t r, const mpz_t a, uint64_t s) {
  size_t an = a->n;
  if (s / 32 >= an) { mpz_set_ui(r, 0); return; }
  size_t down = (size_t)(s / 32), n = an - down;
  int bits = (int)(s % 32), sign = a->sign;
  MPZ_TEMP(t, n);
  for (size_t i = 0; i < n; i++) {
    uint64_t two = mpz_digits(a)[down + i] | (down + i + 1 < an ? (uint64_t)mpz_digits(a)[down + i + 1] << 32 : 0);
    t[i] = (uint32_t)(two >> bits);
  }
  mpz_store(r, t, n, sign);
  MPZ_DONE(t);
}

/* Bit by bit, on numbers that are not negative. */
static void mpz_bitwise(__mpz_struct *r, const __mpz_struct *a, const __mpz_struct *b, char op) {
  size_t n = a->n > b->n ? a->n : b->n;
  MPZ_TEMP(t, n);
  for (size_t i = 0; i < n; i++) {
    uint32_t x = i < a->n ? mpz_digits(a)[i] : 0, y = i < b->n ? mpz_digits(b)[i] : 0;
    t[i] = op == '&' ? x & y : op == '|' ? x | y : x ^ y;
  }
  mpz_store(r, t, n, 1);
  MPZ_DONE(t);
}
static void mpz_and(mpz_t r, const mpz_t a, const mpz_t b) { mpz_bitwise(r, a, b, '&'); }
static void mpz_ior(mpz_t r, const mpz_t a, const mpz_t b) { mpz_bitwise(r, a, b, '|'); }
static void mpz_xor(mpz_t r, const mpz_t a, const mpz_t b) { mpz_bitwise(r, a, b, '^'); }

static void mpz_gcd(mpz_t g, const mpz_t a, const mpz_t b) {
  mpz_t x, y, t;
  mpz_init(x);
  mpz_init(y);
  mpz_init(t);
  mpz_abs(x, a);
  mpz_abs(y, b);
  while (mpz_sgn(y)) {
    mpz_tdiv_r(t, x, y);
    mpz_set(x, y);
    mpz_set(y, t);
  }
  mpz_set(g, x);
  mpz_clear(x);
  mpz_clear(y);
  mpz_clear(t);
}

static void mpz_pow_ui(mpz_t r, const mpz_t a, uint64_t e) {
  mpz_t base, p;
  mpz_init_set(base, a);
  mpz_init(p);
  mpz_set_ui(p, 1);
  while (e) {
    if (e & 1) mpz_mul(p, p, base);
    e >>= 1;
    if (e) mpz_mul(base, base, base);
  }
  mpz_set(r, p);
  mpz_clear(base);
  mpz_clear(p);
}

/* Decimal digits; `text` holds nothing but them, `base` is 10. */
static void mpz_init_set_str(mpz_t z, const char *text, int base) {
  size_t len = strlen(text), n = 0;
  MPZ_TEMP(t, len / 9 + 2);
  (void)base;
  for (size_t i = 0; i < len;) {
    uint32_t scale = 1, chunk = 0;
    for (int k = 0; k < 9 && i < len; k++, i++) {
      scale *= 10;
      chunk = chunk * 10 + (uint32_t)(text[i] - '0');
    }
    uint64_t carry = chunk;
    for (size_t j = 0; j < n; j++) {
      carry += (uint64_t)t[j] * scale;
      t[j] = (uint32_t)carry;
      carry >>= 32;
    }
    if (carry) t[n++] = (uint32_t)carry;
  }
  mpz_init(z);
  mpz_store(z, t, n, 1);
  MPZ_DONE(t);
}
/* The digits in memory of their own; `out` is NULL and `base` 10. */
static char *mpz_get_str(char *out, int base, const __mpz_struct *z) {
  size_t n = z->n, end = n * 10 + 12, p = end;
  MPZ_TEMP(t, n);
  (void)base;
  out = calloc(end, 1);
  if (!out) leanrt_panic("out of memory");
  if (n) memcpy(t, mpz_digits(z), n * sizeof *t);
  out[--p] = '\0';
  do { /* nine digits at a time, then without the zeros in front */
    uint64_t rest = 0;
    for (size_t i = n; i-- > 0;) {
      rest = rest << 32 | t[i];
      t[i] = (uint32_t)(rest / 1000000000);
      rest %= 1000000000;
    }
    while (n > 0 && t[n - 1] == 0) n--;
    for (int k = 0; k < 9; k++, rest /= 10) out[--p] = (char)('0' + rest % 10);
  } while (n > 0);
  while (out[p] == '0' && out[p + 1]) p++;
  if (z->sign < 0) out[--p] = '-';
  memmove(out, out + p, end - p);
  MPZ_DONE(t);
  return out;
}
static size_t mpz_sizeinbase(const mpz_t a, int base) {
  (void)base; /* 2 */
  return a->n ? (size_t)a->n * 32 - (size_t)__builtin_clz(mpz_digits(a)[a->n - 1]) : 1;
}

/* mpz_inits and mpz_clears of GMP take a list that ends in NULL. */
static void mpz_list(void (*f)(mpz_t), __mpz_struct *first, ...) {
  va_list rest;
  va_start(rest, first);
  for (__mpz_struct *z = first; z; z = va_arg(rest, __mpz_struct *)) f(z);
  va_end(rest);
}
#define mpz_inits(...) mpz_list(mpz_init, __VA_ARGS__)
#define mpz_clears(...) mpz_list(mpz_clear, __VA_ARGS__)
#endif

/* Heap layouts: every object starts with {rc, kind}, so a pointer value can be counted without a type. */
/* Every heap object starts with the count and the kind. A constructor keeps its field count and tag in the rest of
 * the kind's word (the lowered code writes and reads that word whole: kind | nfields << 16 | tag << 32), so its
 * fields start at 16 bytes, as Lean's 8-byte header plus a word would; other kinds leave those bits unused. */
/* The lowered code reads kind, nfields and tag out of the 64-bit word at byte 8 (kind in its low 16 bits, the tag in
 * its high 32): the fields are laid out so that word is the same on a big-endian machine. */
typedef struct Hdr {
  int64_t rc;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
  uint32_t tag;
  uint16_t nfields;
  uint16_t kind;
#else
  uint16_t kind;
  uint16_t nfields;
  uint32_t tag;
#endif
} Hdr;

typedef struct Ctor {
  Hdr h;
  LO fields[];
} Ctor;

typedef struct Clo {
  Hdr h;
  int64_t fn;
  int64_t arity;
  int64_t ncaps;
  LO caps[];
} Clo;

/* Strings: header, length, capacity (bytes for chars, the NUL included), then NUL-terminated chars. Shared via inc,
 * freed at zero; String.push and String.append update an exclusive string in place (the lowering hands them their
 * arguments, like the Array helpers), so building a string a character at a time is linear. */
typedef struct Str {
  Hdr h;
  int64_t len;
  int64_t cap;
  char chars[];
} Str;

/* An Array: the elements follow the size and capacity (see the array helpers). */
typedef struct Arr {
  Hdr h;
  lrt_word size;
  lrt_word cap;
  LO data[];
} Arr;

/* Bignums carry their rc in the header before the mpz. */
typedef struct BigNum {
  Hdr h;
  mpz_t v;
} BigNum;

typedef struct Flt {
  Hdr h;
  double v;
} Flt;

static Hdr *hdr_of(LO w) { return (Hdr *)(uintptr_t)w; }

static int is_kind(LO w, int64_t kind) { return LEANRT_IS_HEAP(w) && hdr_of(w)->kind == kind; }

static const char *str_chars(LO w) { return ((Str *)(uintptr_t)w)->chars; }

static int64_t str_len(LO w) { return ((Str *)(uintptr_t)w)->len; }

/* Cell pools: constructor and closure cells with up to CELL_MAX_SLOTS LO slots come from per-size free lists
 * instead of malloc/free. The module runs on one thread (driver.c), so the lists need no locking. Freed cells keep
 * their memory for reuse.
 *
 * The cells of one size class live in pages of CELL_PAGE_BYTES (aligned, so a cell finds its page by masking its
 * address), and each page keeps its own free list, as Lean's small-object allocator does. The class's current page
 * lends its list to the exported head (leanrt_pool_ctor[n], which the lowered code pops inline): a cell freed into
 * the current page goes back on that head, one freed into another page goes on that page's list, and the page joins
 * the class's queue of pages with free cells once a quarter of its cells are free (a page with only a cell or two
 * free would make the inline pop miss again at once). When the head runs dry, allocation takes the next queued page,
 * or a fresh one. Reuse therefore stays within a page at a time. CELL_HOT_FREES cells of other pages may still go
 * on the head between two refills (a cell freed and allocated again at once then comes back while it is in the
 * cache, as with one list); it is 0 by default, since the lowered code now frees most cells right where they die and
 * the self-hosted checker ran 4-5% faster, on one large file and on four, with every foreign cell sent home. One global list per size (the earlier scheme) handed out
 * the cells of a large structure freed in one sweep in that sweep's order, scattered over the whole heap, and every
 * later pass over new data missed the cache: the self-hosted nfcxx_ir checked six large IR files in 1.6x the time
 * the six took one by one. */
#define CELL_MAX_SLOTS 4
#define CELL_PAGE_BYTES ((size_t)8192)
#define CELL_CHUNK_PAGES 128
typedef struct FreeCell {
  struct FreeCell *next;
} FreeCell;
FreeCell *leanrt_pool_ctor[CELL_MAX_SLOTS + 1];  /* exported: the lowered code pops cells from it inline */
static FreeCell *g_free_clo[CELL_MAX_SLOTS + 1];
/* Small and medium strings (a 32-byte header and up to STR_POOL_CAP bytes) come from cell classes of their own,
 * of 32, 128 and 480 bytes: the lexer builds one per token and the printer grows its lines by doubling, and malloc,
 * realloc and free cost several times a pool push and pop. A pooled string has h.nfields == its class + 1, a
 * malloc'd one 0 (every string allocation goes through str_alloc, which sets it). */
#define STR_NCLASS 3
#define STR_POOL_CAP 480
static const lrt_word g_str_class_cap[STR_NCLASS] = {32, 128, 480};
static FreeCell *g_free_str[STR_NCLASS];

typedef struct CellPage {
  FreeCell *free;              /* this page's free cells (not used while the page is its class's current page) */
  struct CellPage *next_avail; /* the class's queue of pages with free cells */
  int32_t queued;              /* on that queue */
  int32_t nfree;               /* cells on `free` */
  int32_t reuse_at;            /* queued once this many cells are free: a quarter of the page */
  int32_t pad;
} CellPage;
typedef struct CellClass {
  CellPage *cur;               /* the page whose free list is the exported head */
  CellPage *avail;             /* pages with free cells, other than cur */
  int64_t head_frees;          /* cells of other pages pushed on the head since it was last empty */
} CellClass;
#ifndef CELL_HOT_FREES
#define CELL_HOT_FREES 0
#endif
static CellClass g_class_ctor[CELL_MAX_SLOTS + 1], g_class_clo[CELL_MAX_SLOTS + 1], g_class_str[STR_NCLASS];

typedef struct CellChunk {     /* keeps every chunk reachable (valgrind counts the pages as still reachable) */
  struct CellChunk *next;
  char *mem;
} CellChunk;
static CellChunk *g_cell_chunks = NULL;
static char *g_page_next = NULL;
static size_t g_pages_left = 0;

static CellPage *page_of(const void *p) { return (CellPage *)((uintptr_t)p & ~(uintptr_t)(CELL_PAGE_BYTES - 1)); }

static CellPage *fresh_page(size_t bytes) {
  if (g_pages_left == 0) {
    void *mem = NULL;
    CellChunk *ch = malloc(sizeof *ch);
#ifdef LEANRT_PORTABLE
    /* Standard C has no aligned allocation before C11 (and Windows has none of its own name): one page more, and
     * the first page boundary inside. The chunk is kept for the life of the process either way. */
    char *raw = malloc(CELL_PAGE_BYTES * (CELL_CHUNK_PAGES + 1));
    if (raw) mem = (void *)(((uintptr_t)raw + CELL_PAGE_BYTES - 1) & ~(uintptr_t)(CELL_PAGE_BYTES - 1));
    if (!ch || !raw) leanrt_panic("out of memory");
#else
    if (!ch || posix_memalign(&mem, CELL_PAGE_BYTES, CELL_PAGE_BYTES * CELL_CHUNK_PAGES) != 0) leanrt_panic("out of memory");
#endif
    ch->mem = mem;
    ch->next = g_cell_chunks;
    g_cell_chunks = ch;
    g_page_next = mem;
    g_pages_left = CELL_CHUNK_PAGES;
  }
  CellPage *pg = (CellPage *)g_page_next;
  g_page_next += CELL_PAGE_BYTES;
  g_pages_left--;
  pg->next_avail = NULL;
  pg->queued = 0;
  /* Link the cells in address order. */
  char *first = (char *)pg + sizeof(CellPage), *end = (char *)pg + CELL_PAGE_BYTES;
  FreeCell *head = NULL, **link = &head;
  int32_t n = 0;
  for (char *c = first; c + bytes <= end; c += bytes) {
    *link = (FreeCell *)c;
    link = &((FreeCell *)c)->next;
    n++;
  }
  *link = NULL;
  pg->free = head;
  pg->nfree = 0;  /* its cells go to the head at once */
  pg->reuse_at = n / 4 > 0 ? n / 4 : 1;
  return pg;
}

/* The class's list ran dry: hand it the next page with free cells, or a fresh one, and take a cell. */
static __attribute__((noinline)) void *cell_refill(FreeCell **lists, size_t bytes, size_t slots) {
  FreeCell *c;
  {
    CellClass *k = &(lists == leanrt_pool_ctor ? g_class_ctor : lists == g_free_str ? g_class_str : g_class_clo)[slots];
    if (k->cur) k->cur->free = NULL;  /* drained */
    CellPage *pg = k->avail;
    if (pg) {
      k->avail = pg->next_avail;
      pg->queued = 0;
      pg->nfree = 0;
    } else {
      pg = fresh_page((bytes + 7u) & ~(size_t)7u);
    }
    k->cur = pg;
    k->head_frees = 0;
    c = pg->free;
    pg->free = NULL;
  }
  lists[slots] = c->next;
  return c;
}

static inline __attribute__((always_inline)) void *cell_alloc(FreeCell **lists, size_t bytes, size_t slots) {
  if (slots > CELL_MAX_SLOTS) return malloc(bytes);
  FreeCell *c = lists[slots];
  if (!c) return cell_refill(lists, bytes, slots);
  lists[slots] = c->next;
  return c;
}

/* Give a cell back to its class (head: the class's exported list, k: the class). Inlined into free_obj. */
static inline __attribute__((always_inline)) void cell_free_in(FreeCell **head, CellClass *k, void *p) {
  FreeCell *c = p;
  CellPage *pg = page_of(p);
#if CELL_HOT_FREES > 0
  if (pg == k->cur || k->head_frees < CELL_HOT_FREES) {
    k->head_frees += pg != k->cur;
#else
  if (pg == k->cur) {
#endif
    c->next = *head;
    *head = c;
    return;
  }
  c->next = pg->free;
  pg->free = c;
  if (!pg->queued && ++pg->nfree >= pg->reuse_at) {
    pg->queued = 1;
    pg->next_avail = k->avail;
    k->avail = pg;
  }
}

static void cell_free(FreeCell **lists, void *p, size_t slots) {
  if (slots > CELL_MAX_SLOTS) {
    free(p);
    return;
  }
  cell_free_in(&lists[slots], &(lists == leanrt_pool_ctor ? g_class_ctor : lists == g_free_str ? g_class_str : g_class_clo)[slots], p);
}

/* A constructor cell with room for n fields, from the pool free_obj gives it back to (every constructor cell must
 * come from here or the inline pop: the pool finds a cell's page by its address). */
static Ctor *ctor_cell(lrt_word n) {
  size_t slots = n > 0 ? (size_t)n : 1;
  return cell_alloc(leanrt_pool_ctor, sizeof(Ctor) + slots * sizeof(LO), slots);
}

/* A string with room for cap bytes (the NUL included), rc 1, len 0. */
static Str *str_alloc(lrt_word cap) {
  Str *s;
  int pooled = 0;
  if (cap <= STR_POOL_CAP) {
    int k = cap <= g_str_class_cap[0] ? 0 : cap <= g_str_class_cap[1] ? 1 : 2;
    cap = g_str_class_cap[k];
    s = cell_alloc(g_free_str, sizeof(Str) + (size_t)cap, (size_t)k);
    pooled = k + 1;
  } else {
    s = malloc(sizeof(Str) + (size_t)cap);
    if (!s) leanrt_panic("out of memory");
  }
  s->h.rc = 1;
  s->h.kind = LEANRT_STRING;
  s->h.nfields = (uint16_t)pooled;
  s->h.tag = 0;
  s->len = 0;
  s->cap = cap;
  return s;
}

static void str_free(Str *s) {
  lrt_word k = (lrt_word)s->h.nfields - 1;
  if (k >= 0) cell_free_in(&g_free_str[k], &g_class_str[k], s);
  else free(s);
}

/* RC. inc shares; dec releases and frees at zero, clearing the slot it released. The lowering tests for a
 * heap value inline (a non-zero word with a clear low bit) and calls leanrt_inc_heap/leanrt_dec_heap only then. */
void leanrt_inc(LO *o) {
  LO w = *o;
  if (LEANRT_IS_HEAP(w)) nfc_rc_retain(&hdr_of(w)->rc);
}

void leanrt_inc_heap(LO *o) { nfc_rc_retain(&hdr_of(*o)->rc); }

static void free_obj(LO w);

void leanrt_dec_heap(LO *o) {
  Hdr *h = hdr_of(*o);
  if (nfc_rc_release(&h->rc)) {
    free_obj(*o);
    *o = 0;
  }
}

/* Free an object whose count the lowering has already taken to zero (inline decrement): no second decrement. */
void leanrt_free_heap(LO *o) {
  free_obj(*o);
  *o = 0;
}

void leanrt_dec(LO *o) {
  if (LEANRT_IS_HEAP(*o)) leanrt_dec_heap(o);
}

static void free_obj(LO w) {
tail_free:;
  Hdr *h = hdr_of(w);
  if (h->kind == LEANRT_CTOR) {
    Ctor *c = (Ctor *)h;
    lrt_word nf = c->h.nfields;
    LO tail = 0;
    for (lrt_word i = 0; i < nf; i++) {
      LO f = c->fields[i];
      if (LEANRT_IS_HEAP(f) && nfc_rc_release(&hdr_of(f)->rc)) {
        if (tail) free_obj(tail);
        tail = f;
      }
    }
    {
      size_t sl = nf > 0 ? (size_t)nf : 1;
      if (sl <= CELL_MAX_SLOTS) cell_free_in(&leanrt_pool_ctor[sl], &g_class_ctor[sl], c);
      else free(c);
    }
    if (tail) {
      w = tail;
      goto tail_free;
    }
  } else if (h->kind == LEANRT_CLOSURE) {
    Clo *c = (Clo *)h;
    lrt_word nc = c->ncaps;
    LO tail = 0;
    for (lrt_word i = 0; i < nc; i++) {
      LO f = c->caps[i];
      if (LEANRT_IS_HEAP(f) && nfc_rc_release(&hdr_of(f)->rc)) {
        if (tail) free_obj(tail);
        tail = f;
      }
    }
    {
      size_t sl = nc > 0 ? (size_t)nc : 1;
      if (sl <= CELL_MAX_SLOTS) cell_free_in(&g_free_clo[sl], &g_class_clo[sl], c);
      else free(c);
    }
    if (tail) {
      w = tail;
      goto tail_free;
    }
  } else if (h->kind == LEANRT_BIGNUM) {
    BigNum *b = (BigNum *)h;
    mpz_clear(b->v);
    free(b);
  } else if (h->kind == LEANRT_ARRAY) {
    Arr *a = (Arr *)h;
    for (lrt_word i = 0; i < a->size; i++) {
      LO f = a->data[i];
      if (LEANRT_IS_HEAP(f) && nfc_rc_release(&hdr_of(f)->rc)) free_obj(f);
    }
    free(a);
  } else if (h->kind == LEANRT_STRING) {
    str_free((Str *)h);
  } else if (h->kind == LEANRT_FLOAT) {
    free(h);
  }
}

int leanrt_is_exclusive(LO *o) { return !LEANRT_IS_HEAP(*o) || !nfc_rc_shared(&hdr_of(*o)->rc); }

/* Strings: copy bytes into a fresh heap object (immutable, shared). `len` excludes the NUL. */
static LO new_str(const char *a, lrt_word la, const char *b, lrt_word lb) {
  Str *s = str_alloc(la + lb + 1);
  s->len = la + lb;
  if (la) memcpy(s->chars, a, (size_t)la);
  if (lb) memcpy(s->chars + la, b, (size_t)lb);
  s->chars[la + lb] = 0;
  return (LO)(uintptr_t)s;
}

void leanrt_string_lit(LO *dst, const char *bytes, lrt_word len) {
  if (!bytes || len < 0) leanrt_panic("bad string literal");
  *dst = new_str(bytes, len, "", 0);
}

/* A literal's shared object (the lowered code keeps it in a static slot and makes it on first use): its count
 * starts so high that the references dropped over a run never take it to zero, so it is never freed, and never
 * exclusive, so String.push and the rest copy it instead of writing to it. */
void leanrt_string_lit_shared(LO *slot, const char *bytes, lrt_word len) {
  leanrt_string_lit(slot, bytes, len);
  hdr_of(*slot)->rc = (int64_t)1 << 60;
}

/* String.push s c: append the UTF-8 encoding of the codepoint c (a scalar holding a Char's UInt32 value).
 * Invalid codepoints (surrogates, > 0x10FFFF) are not reachable from a Char and panic. */
/* An owned string with n more bytes at its end: in place when it is exclusive (growing the capacity by doubling),
 * else a copy, and the caller's reference to the shared original is given up. */
static LO str_append_owned(LO a, const char *b, lrt_word n) {
  Str *s = (Str *)(uintptr_t)a;
  lrt_word need = s->len + n + 1;
  if (s->h.rc != 1) {
    /* Shared: a copy with room to grow, since the caller is building a string. */
    lrt_word cap = need < 32 ? 32 : need;
    Str *r = str_alloc(cap);
    r->len = s->len + n;
    memcpy(r->chars, s->chars, (size_t)s->len);
    if (n) memcpy(r->chars + s->len, b, (size_t)n);
    r->chars[r->len] = 0;
    s->h.rc--;  /* shared, so the count stays positive */
    return (LO)(uintptr_t)r;
  }
  if (need > s->cap) {
    /* Doubling, and at least 32 bytes: a string built by pushes from a short literal grows a few times, not at
     * every power of two from 1. */
    lrt_word cap = need > 2 * s->cap ? need : 2 * s->cap;
    if (cap < 32) cap = 32;
    if (s->h.nfields) {  /* pooled: move to a larger class, or to a malloc'd string */
      Str *r = str_alloc(cap);
      r->len = s->len;
      memcpy(r->chars, s->chars, (size_t)s->len);
      str_free(s);
      s = r;
    } else {
      s = realloc(s, sizeof(Str) + (size_t)cap);
      if (!s) leanrt_panic("out of memory");
      s->cap = cap;
    }
  }
  if (n) memcpy(s->chars + s->len, b, (size_t)n);
  s->len += n;
  s->chars[s->len] = 0;
  return (LO)(uintptr_t)s;
}

/* String.push s c: owns s (in place when exclusive); c is a Char (a scalar). */
void leanrt_string_push(LO *dst, LO *argv) {
  LO a = argv[0], c = argv[1];
  if (!is_kind(a, LEANRT_STRING)) leanrt_panic("push onto a non-String value");
  if (!LEANRT_IS_SCALAR(c)) leanrt_panic("push of a non-Char value");
  int64_t cv = LEANRT_UNBOX(c);
  if (cv < 0 || cv > 0x10FFFF || (cv >= 0xD800 && cv <= 0xDFFF)) leanrt_panic("push of a non-Char value");
  unsigned long cp = (unsigned long)cv;
  char enc[4];
  int n;
  if (cp < 0x80) { enc[0] = (char)cp; n = 1; }
  else if (cp < 0x800) { enc[0] = (char)(0xC0 | (cp >> 6)); enc[1] = (char)(0x80 | (cp & 0x3F)); n = 2; }
  else if (cp < 0x10000) {
    enc[0] = (char)(0xE0 | (cp >> 12)); enc[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    enc[2] = (char)(0x80 | (cp & 0x3F)); n = 3;
  } else {
    enc[0] = (char)(0xF0 | (cp >> 18)); enc[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    enc[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); enc[3] = (char)(0x80 | (cp & 0x3F)); n = 4;
  }
  *dst = str_append_owned(a, enc, n);
}

/* Char.ofNat n: n when it is a valid code point (below 0xD800, or above 0xDFFF and below 0x110000), else '\0'. */
void leanrt_char_of_nat(LO *dst, LO *argv) {
  LO a = argv[0];
  lrt_word v = LEANRT_IS_SCALAR(a) ? (lrt_word)LEANRT_UNBOX(a) : -1;
  int ok = v >= 0 && (v < 0xD800 || (v > 0xDFFF && v < 0x110000));
  *dst = LEANRT_BOX(ok ? v : 0);
}

/* USize.repr n (what `toString` on a Nat reaches): the decimal digits of the word, as a String. */
void leanrt_usize_repr(LO *dst, LO *argv) {
  LO a = argv[0];
  if (LEANRT_IS_SCALAR(a)) {
    char buf[32];
    int n = snprintf(buf, sizeof buf, "%llu", (unsigned long long)((uint64_t)a >> 1));
    *dst = new_str(buf, n, "", 0);
    return;
  }
  const void *z = leanrt_bignum_mpz(&a);
  if (!z) leanrt_panic("USize.repr of a non-Nat value");
  char *digits = mpz_get_str(NULL, 10, (const __mpz_struct *)z);
  *dst = new_str(digits, (lrt_word)strlen(digits), "", 0);
  free(digits);
}

static int small_nat(const LO *o, int64_t *v);

/* A UTF-8 character starts at byte i (the end of the string counts as one). */
static int utf8_boundary(const char *c, int64_t n, int64_t i) {
  return i == n || (i < n && (((unsigned char)c[i]) & 0xC0) != 0x80);
}

/* String.extract s b e: the bytes from b to e. Positions are byte offsets, clamped to the string; a begin that is
 * not a character boundary, or an empty range, gives "". */
void leanrt_string_extract(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.extract of a non-String value");
  int64_t n = str_len(argv[0]), b = 0, e = 0;
  if (!small_nat(&argv[1], &b)) b = n;
  if (!small_nat(&argv[2], &e)) e = n;
  if (e > n) e = n;
  const char *c = str_chars(argv[0]);
  if (b >= e || !utf8_boundary(c, n, b)) {
    *dst = new_str("", 0, "", 0);
    return;
  }
  *dst = new_str(c + b, (lrt_word)(e - b), "", 0);
}

static void set_small(LO *dst, int64_t v);

/* The codepoint at byte position p (UTF-8 decoded; 'A', the default Char, when p is not a character start in
 * range) and the position after it. Both take the extern convention (dst, argv). */
static int utf8_len_at(const char *c, int64_t n, int64_t p, uint32_t *cp) {
  if (p >= n || !utf8_boundary(c, n, p)) {
    *cp = 'A';
    return 1;
  }
  unsigned char b0 = (unsigned char)c[p];
  int len = b0 < 0x80 ? 1 : (b0 >> 5) == 0x6 ? 2 : (b0 >> 4) == 0xE ? 3 : 4;
  if (p + len > n) len = (int)(n - p);
  uint32_t v = len == 1 ? b0 : len == 2 ? (b0 & 0x1F) : len == 3 ? (b0 & 0x0F) : (b0 & 0x07);
  for (int i = 1; i < len; i++) v = (v << 6) | ((unsigned char)c[p + i] & 0x3F);
  *cp = v;
  return len;
}

void leanrt_string_get(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.get of a non-String value");
  int64_t p = 0;
  uint32_t cp = 'A';
  if (small_nat(&argv[1], &p)) {
    const char *c = str_chars(argv[0]);
    int64_t n = str_len(argv[0]);
    if (p < n && (unsigned char)c[p] < 0x80) cp = (unsigned char)c[p];  /* ASCII: its own character, and a boundary */
    else utf8_len_at(c, n, p, &cp);
  }
  set_small(dst, (int64_t)cp);
}

void leanrt_string_next(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.next of a non-String value");
  int64_t p = 0;
  uint32_t cp;
  if (!small_nat(&argv[1], &p)) leanrt_panic("String.next at a non-Nat position");
  const char *c = str_chars(argv[0]);
  int64_t n = str_len(argv[0]);
  if (p < n && (unsigned char)c[p] < 0x80) { set_small(dst, p + 1); return; }  /* ASCII: one byte */
  set_small(dst, p + utf8_len_at(c, n, p, &cp));
}

void leanrt_string_prev(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.prev of a non-String value");
  int64_t p = 0;
  if (!small_nat(&argv[1], &p)) leanrt_panic("String.prev at a non-Nat position");
  const unsigned char *s = (const unsigned char *)str_chars(argv[0]);
  if (p > str_len(argv[0])) p = str_len(argv[0]);
  if (p > 0) {
    p--;
    while (p > 0 && (s[p] & 0xC0) == 0x80) p--;
  }
  set_small(dst, p);
}

/* String.atEnd s p: the position p is at or past the end of the string (as a Bool). */
void leanrt_string_atend(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.atEnd of a non-String value");
  int64_t p = 0;
  int atend = !small_nat(&argv[1], &p) || p >= str_len(argv[0]);
  set_small(dst, atend);
}

static inline __attribute__((always_inline)) Ctor *fresh_ctor(lrt_word tag, lrt_word n);
static inline __attribute__((always_inline)) void fresh_set(Ctor *c, lrt_word i, LO v);

void leanrt_string_data(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.data of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  LO head = LEANRT_BOX(0);
  LO *tail = &head;
  lrt_word i = 0;
  while (i < n) {
    uint32_t cp = (unsigned char)p[i];
    lrt_word adv = 1;
    if (cp >= 0x80) adv = utf8_len_at(p, n, i, &cp);  /* an ASCII byte is its own char and a boundary */
    Ctor *node = fresh_ctor(1, 2);
    node->fields[0] = LEANRT_BOX((int64_t)cp);
    node->fields[1] = LEANRT_BOX(0);
    *tail = (LO)(uintptr_t)node;
    tail = &node->fields[1];
    i += adv > 0 ? adv : 1;
  }
  *dst = head;
}

void leanrt_string_length(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.length of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  lrt_word i = 0, count = 0;
  while (i < n) {
    uint32_t cp = 0;
    lrt_word adv = utf8_len_at(p, n, i, &cp);
    i += adv > 0 ? adv : 1;
    count++;
  }
  set_small(dst, count);
}

void leanrt_string_bytesize(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.utf8ByteSize of a non-String value");
  set_small(dst, str_len(argv[0]));
}

void leanrt_string_startswith(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING) || !is_kind(argv[1], LEANRT_STRING))
    leanrt_panic("String.startsWith of a non-String value");
  lrt_word la = str_len(argv[0]), lb = str_len(argv[1]);
  int ok = la >= lb && (lb == 0 || memcmp(str_chars(argv[0]), str_chars(argv[1]), (size_t)lb) == 0);
  set_small(dst, ok);
}

void leanrt_char_tostring(LO *dst, LO *argv) {
  LO empty = new_str("", 0, "", 0);
  LO args[2] = { empty, argv[0] };
  leanrt_string_push(dst, args);  /* takes empty */
}

void leanrt_string_drop(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.drop of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  int64_t k = 0;
  if (!small_nat(&argv[1], &k)) {
    *dst = new_str("", 0, "", 0);
    return;
  }
  lrt_word i = 0;
  while (i < n && k > 0) {
    uint32_t cp = 0;
    lrt_word adv = utf8_len_at(p, n, i, &cp);
    i += adv > 0 ? adv : 1;
    k--;
  }
  *dst = new_str(p + i, n - i, "", 0);
}

/* The library's own string functions (String.Internal.*: `lean_string_isempty` and the others of Lean's runtime).
 * All borrow. A position is a byte offset; one past the end counts as the end. */
void leanrt_string_isempty(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.isEmpty of a non-String value");
  set_small(dst, str_len(argv[0]) == 0);
}

/* String.pushn s c n: s followed by n times c. */
void leanrt_string_pushn(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.pushn onto a non-String value");
  int64_t n = 0;
  if (!small_nat(&argv[2], &n)) leanrt_panic("String.pushn of a count that is no small Nat");
  LO acc = new_str(str_chars(argv[0]), str_len(argv[0]), "", 0);
  for (int64_t i = 0; i < n; i++) {
    LO args[2] = { acc, argv[1] };
    leanrt_string_push(&acc, args);  /* takes acc */
  }
  *dst = acc;
}

/* String.posOf s c: the position of the first c, or the end. */
void leanrt_string_posof(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.posOf of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  int64_t want = LEANRT_IS_SCALAR(argv[1]) ? LEANRT_UNBOX(argv[1]) : -1;
  lrt_word i = 0;
  while (i < n) {
    uint32_t cp = 0;
    lrt_word adv = utf8_len_at(p, n, i, &cp);
    if ((int64_t)cp == want) break;
    i += adv > 0 ? adv : 1;
  }
  set_small(dst, i < n ? i : n);
}

/* String.offsetOfPos s pos: the number of characters before the position. */
void leanrt_string_offsetofpos(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.offsetOfPos of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  int64_t pos = 0;
  if (!small_nat(&argv[1], &pos) || pos > n) pos = n;
  lrt_word i = 0, count = 0;
  while (i < pos) {
    uint32_t cp = 0;
    lrt_word adv = utf8_len_at(p, n, i, &cp);
    i += adv > 0 ? adv : 1;
    count++;
  }
  set_small(dst, count);
}

/* String.any s p: some character satisfies p. */
void leanrt_string_any(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.any of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  lrt_word i = 0;
  while (i < n) {
    uint32_t cp = 0;
    lrt_word adv = utf8_len_at(p, n, i, &cp);
    LO c = LEANRT_BOX((int64_t)cp), b = 0;
    leanrt_apply(&b, &argv[1], 1, &c);
    if (LEANRT_IS_SCALAR(b) && LEANRT_UNBOX(b) != 0) { *dst = LEANRT_BOX(1); return; }
    i += adv > 0 ? adv : 1;
  }
  *dst = LEANRT_BOX(0);
}

/* String.contains s c. */
void leanrt_string_contains(LO *dst, LO *argv) {
  LO pos = 0;
  leanrt_string_posof(&pos, argv);
  set_small(dst, LEANRT_UNBOX(pos) < str_len(argv[0]));
}

/* String.foldl f init s: f applied to the result so far and each character. */
void leanrt_string_foldl(LO *dst, LO *argv) {
  if (!is_kind(argv[2], LEANRT_STRING)) leanrt_panic("String.foldl of a non-String value");
  const char *p = str_chars(argv[2]);
  lrt_word n = str_len(argv[2]);
  LO acc = argv[1];
  leanrt_inc(&acc);
  lrt_word i = 0;
  while (i < n) {
    uint32_t cp = 0;
    lrt_word adv = utf8_len_at(p, n, i, &cp);
    LO args[2] = { acc, LEANRT_BOX((int64_t)cp) }, next = 0;
    leanrt_apply(&next, &argv[0], 2, args);
    leanrt_dec(&acc);
    acc = next;
    i += adv > 0 ? adv : 1;
  }
  *dst = acc;
}

/* String.ofList cs: the characters of the list. */
void leanrt_string_oflist(LO *dst, LO *argv) {
  LO acc = new_str("", 0, "", 0);
  LO xs = argv[0];
  while (is_kind(xs, LEANRT_CTOR)) {
    Ctor *node = (Ctor *)(uintptr_t)xs;
    if (node->h.tag != 1 || node->h.nfields != 2) break;
    LO args[2] = { acc, node->fields[0] };
    leanrt_string_push(&acc, args);  /* takes acc */
    xs = node->fields[1];
  }
  *dst = acc;
}

/* String.Slice.Pattern.Internal.memcmpStr lhs rhs lstart rstart len: the len bytes from each offset are the same
 * (`lean_string_memcmp`; the caller proved both ranges inside their strings, checked here all the same). */
void leanrt_string_memcmp(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING) || !is_kind(argv[1], LEANRT_STRING))
    leanrt_panic("String memcmp of a non-String value");
  int64_t l = 0, r = 0, len = 0;
  if (!small_nat(&argv[2], &l) || !small_nat(&argv[3], &r) || !small_nat(&argv[4], &len) ||
      l + len > (int64_t)str_len(argv[0]) || r + len > (int64_t)str_len(argv[1]))
    leanrt_panic("String memcmp outside its strings");
  set_small(dst, memcmp(str_chars(argv[0]) + l, str_chars(argv[1]) + r, (size_t)len) == 0);
}

/* String.getUTF8Byte s p: the byte at a byte offset inside the string (`lean_string_get_byte_fast`). */
void leanrt_string_getbyte(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.getUTF8Byte of a non-String value");
  int64_t i = 0;
  if (!small_nat(&argv[1], &i) || i >= (int64_t)str_len(argv[0])) leanrt_panic("String.getUTF8Byte outside its string");
  set_small(dst, (unsigned char)str_chars(argv[0])[i]);
}

void leanrt_u8_land(LO *dst, LO *argv) {
  set_small(dst, LEANRT_UNBOX(argv[0]) & LEANRT_UNBOX(argv[1]) & 0xff);
}

void leanrt_list_reverse(LO *dst, LO *argv) {
  LO xs = argv[0], cur = LEANRT_BOX(0);
  while (is_kind(xs, LEANRT_CTOR)) {
    Ctor *src = (Ctor *)(uintptr_t)xs;
    if (src->h.tag != 1 || src->h.nfields != 2) break;
    Ctor *node = fresh_ctor(1, 2);
    fresh_set(node, 0, src->fields[0]);
    node->fields[1] = cur;
    cur = (LO)(uintptr_t)node;
    xs = src->fields[1];
  }
  *dst = cur;
}

/* String.append a b: owns both (a is extended in place when exclusive; b is released). */
void leanrt_string_append(LO *dst, LO *argv) {
  LO a = argv[0], b = argv[1];
  if (!is_kind(a, LEANRT_STRING) || !is_kind(b, LEANRT_STRING)) leanrt_panic("append of a non-String value");
  if (a == b) {  /* the same string twice: at least two counts, so this copies; both are given up */
    *dst = new_str(str_chars(a), str_len(a), str_chars(a), str_len(a));
    leanrt_dec(&argv[0]);
    leanrt_dec(&argv[1]);
    return;
  }
  *dst = str_append_owned(a, str_chars(b), str_len(b));
  leanrt_dec(&argv[1]);
}

/* String.decEq / String.decLt (borrowed args, a Decidable result: 0/1 scalar). Equality is bytewise. The order is
 * Lean's lexicographic order on the characters, which is bytewise order on valid UTF-8 (a prefix is smaller). */
void leanrt_string_eq(LO *dst, LO *argv) {
  LO a = argv[0], b = argv[1];
  if (!is_kind(a, LEANRT_STRING) || !is_kind(b, LEANRT_STRING)) leanrt_panic("String equality on a non-String value");
  int eq = str_len(a) == str_len(b) && memcmp(str_chars(a), str_chars(b), (size_t)str_len(a)) == 0;
  *dst = LEANRT_BOX(eq ? 1 : 0);
}

void leanrt_string_lt(LO *dst, LO *argv) {
  LO a = argv[0], b = argv[1];
  if (!is_kind(a, LEANRT_STRING) || !is_kind(b, LEANRT_STRING)) leanrt_panic("String order on a non-String value");
  int64_t la = str_len(a), lb = str_len(b);
  int c = memcmp(str_chars(a), str_chars(b), (size_t)(la < lb ? la : lb));
  int lt = c < 0 || (c == 0 && la < lb);
  *dst = LEANRT_BOX(lt ? 1 : 0);
}

/* Arrays. An Array is one block: header, size, capacity, then the elements (each owned by the array). Every
 * helper below owns its arguments (argv): the lowering moves an argument that dies at the call and incs the
 * others. So an exclusive array (count 1) is updated in place; a shared one is copied, and the copy incs the
 * elements it shares. Indices are small Nats; a big or non-scalar index is out of range. */
static Arr *arr_new(lrt_word cap) {
  Arr *a = malloc(sizeof(Arr) + (size_t)cap * sizeof(LO));
  if (!a) leanrt_panic("out of memory");
  a->h.rc = 1;
  a->h.kind = LEANRT_ARRAY;
  a->size = 0;
  a->cap = cap;
  return a;
}

static Arr *arr_of(LO w) {
  if (!is_kind(w, LEANRT_ARRAY)) leanrt_panic("array operation on a non-Array value");
  return (Arr *)(uintptr_t)w;
}

/* The array's index argument as a lrt_word (-1 when it is not a small Nat). */
static lrt_word arr_index(LO w) {
  if (LEANRT_IS_HEAP(w) || (w & 1) == 0) return -1;
  return (lrt_word)(w >> 1);
}

/* An owned array that may be updated: itself when exclusive and large enough, else a copy with room for `need`.
 * The copy shares the elements (incs them) and gives up the caller's reference to the original. */
static Arr *arr_unshare(Arr *a, lrt_word need) {
  if (a->h.rc == 1) {
    if (need > a->cap) {
      lrt_word cap = need > 2 * a->cap ? need : 2 * a->cap;
      if (cap < 8) cap = 8;  /* an array built by pushes from #[] grows a few times, not at 1, 2, 4 */
      a = realloc(a, sizeof(Arr) + (size_t)cap * sizeof(LO));
      if (!a) leanrt_panic("out of memory");
      a->cap = cap;
    }
    return a;
  }
  lrt_word cap = need > a->size ? need : a->size;
  if (cap < 4) cap = 4;
  Arr *b = arr_new(cap);
  for (lrt_word i = 0; i < a->size; i++) {
    b->data[i] = a->data[i];
    leanrt_inc(&b->data[i]);
  }
  b->size = a->size;
  a->h.rc--;  /* shared, so the count stays positive */
  return b;
}

void leanrt_array_mk_empty(LO *dst, LO *argv) {
  lrt_word cap = arr_index(argv[0]);
  leanrt_dec(&argv[0]);
  /* Room for a few pushes from the start: an empty array is almost always pushed onto, and a realloc from glibc
   * costs a few hundred instructions (most arrays here stay short). */
  if (cap < 8) cap = 8;
  *dst = (LO)(uintptr_t)arr_new(cap);
}

/* mkArray n v: n slots that all hold v, in one allocation. v comes owned (one reference): the slots share it, so
 * it gets n - 1 more, or is released when n is 0. */
void leanrt_array_mk(LO *dst, LO *argv) {
  lrt_word n = arr_index(argv[0]);
  if (n < 0 || (uint64_t)n > (SIZE_MAX - sizeof(Arr)) / sizeof(LO)) leanrt_panic("mkArray: the size is too large");
  LO v = argv[1];
  Arr *a = arr_new(n < 8 ? 8 : n);
  for (lrt_word i = 0; i < n; i++) a->data[i] = v;
  a->size = n;
  if (n == 0) leanrt_dec(&v);
  else if (LEANRT_IS_HEAP(v)) hdr_of(v)->rc += n - 1;
  *dst = (LO)(uintptr_t)a;
}

/* Fin.instOfNat bound value (argv): the Nat value modulo the bound (a Fin is its value). */
void leanrt_fin_ofnat(LO *dst, LO *argv) { leanrt_nat_mod(dst, &argv[1], &argv[0]); }

/* Nat.decLt a b, Nat.decLe a b as calls with their two arguments (argv): the Bool results. a <= b is not (b < a). */
void leanrt_nat_declt(LO *dst, LO *argv) { leanrt_nat_lt(dst, &argv[0], &argv[1]); }
void leanrt_nat_decle(LO *dst, LO *argv) {
  LO r = 0;
  leanrt_nat_lt(&r, &argv[1], &argv[0]);
  *dst = LEANRT_BOX(1 - LEANRT_UNBOX(r));
}

/* DecidableEq Nat as a call with its two arguments (argv): the Bool of a = b. */
void leanrt_nat_deceq(LO *dst, LO *argv) { leanrt_nat_eq(dst, &argv[0], &argv[1]); }

void leanrt_array_push(LO *dst, LO *argv) {
  Arr *a = arr_unshare(arr_of(argv[0]), 0);
  if (a->size + 1 > a->cap) a = arr_unshare(a, a->size + 1);
  a->data[a->size++] = argv[1];  /* the element's reference moves into the array */
  *dst = (LO)(uintptr_t)a;
}

void leanrt_array_size(LO *dst, LO *argv) {
  lrt_word n = arr_of(argv[0])->size;
  leanrt_dec(&argv[0]);
  *dst = (LO)((uint64_t)n << 1 | 1);
}

void leanrt_array_get(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  lrt_word i = arr_index(argv[1]);
  if (i < 0 || i >= a->size) leanrt_panic("Array.get: index out of range");
  LO e = a->data[i];
  leanrt_inc(&e);
  leanrt_dec(&argv[0]);
  *dst = e;
}

/* Array.get! a i default: the element, or the default (and Lean's out-of-bounds message) when out of range. */
void leanrt_array_get_bang(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  lrt_word i = arr_index(argv[1]);
  LO e;
  if (i >= 0 && i < a->size) {
    e = a->data[i];
    leanrt_inc(&e);
    leanrt_dec(&argv[2]);
  } else {
    fprintf(stderr, "Error: index out of bounds\n");
    e = argv[2];
  }
  leanrt_dec(&argv[0]);
  *dst = e;
}

/* Array.pop: drops the last element (out of the array's size, so nothing is returned); an empty array is returned as is. */
void leanrt_array_pop(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  if (a->size == 0) {
    *dst = argv[0];
    return;
  }
  a = arr_unshare(a, a->size);
  a->size--;
  LO last = a->data[a->size];
  leanrt_dec(&last);
  *dst = (LO)(uintptr_t)a;
}

void leanrt_array_get_opt(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  lrt_word i = arr_index(argv[1]);
  if (i >= 0 && i < a->size) {
    LO e = a->data[i];
    leanrt_ctor1(dst, 1, &e);
  } else {
    *dst = LEANRT_BOX(0);
  }
  leanrt_dec(&argv[0]);
}

/* Array.get? taken apart (fuse_get_opt in lean_lower.cpp): whether the index is in bounds (a Bool word), and the
 * element at an index known to be in bounds (a fresh reference). Both borrow the array. */
LO leanrt_arr_inbounds_v(LO arr, LO idx) {
  Arr *a = arr_of(arr);
  lrt_word i = arr_index(idx);
  return LEANRT_BOX(i >= 0 && i < a->size);
}

LO leanrt_arr_fget_v(LO arr, LO idx) {
  Arr *a = arr_of(arr);
  lrt_word i = arr_index(idx);
  if (!(i >= 0 && i < a->size)) leanrt_panic("array index out of bounds");
  LO e = a->data[i];
  leanrt_inc(&e);
  return e;
}

void leanrt_array_getd(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  lrt_word i = arr_index(argv[1]);
  LO e;
  if (i >= 0 && i < a->size) {
    e = a->data[i];
    leanrt_inc(&e);
    leanrt_dec(&argv[2]);
  } else {
    e = argv[2];  /* the default moves out */
  }
  leanrt_dec(&argv[0]);
  *dst = e;
}

/* Array.set (a Fin index, always in range) and Array.set! (out of range: the array is returned unchanged). */
void leanrt_array_set(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  lrt_word i = arr_index(argv[1]);
  if (i < 0 || i >= a->size) {
    fprintf(stderr, "Error: index out of bounds\n");
    leanrt_dec(&argv[2]);
    *dst = argv[0];
    return;
  }
  a = arr_unshare(a, a->size);
  LO old = a->data[i];
  a->data[i] = argv[2];
  leanrt_dec(&old);
  *dst = (LO)(uintptr_t)a;
}

/* Array.swap: swaps elements at indices i and j (in-place when exclusive). */
void leanrt_array_swap(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  lrt_word i = arr_index(argv[1]);
  lrt_word j = arr_index(argv[2]);
  if (i < 0 || i >= a->size || j < 0 || j >= a->size) {
    fprintf(stderr, "Error: index out of bounds\n");
    *dst = argv[0];
    return;
  }
  a = arr_unshare(a, a->size);
  LO tmp = a->data[i];
  a->data[i] = a->data[j];
  a->data[j] = tmp;
  *dst = (LO)(uintptr_t)a;
}

void leanrt_array_tolist(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  LO cur = LEANRT_BOX(0);
  for (lrt_word i = a->size - 1; i >= 0; i--) {
    Ctor *node = fresh_ctor(1, 2);
    fresh_set(node, 0, a->data[i]);
    node->fields[1] = cur;
    cur = (LO)(uintptr_t)node;
  }
  leanrt_dec(&argv[0]);
  *dst = cur;
}

/* The element of a list at an index, borrowed; 0 when there is none. */
static LO list_at(LO xs, LO idx) {
  lrt_word i = arr_index(idx);
  if (i < 0) return 0;
  while (is_kind(xs, LEANRT_CTOR)) {
    Ctor *c = (Ctor *)(uintptr_t)xs;
    if (c->h.tag != 1 || c->h.nfields != 2) break;
    if (i-- == 0) return c->fields[0];
    xs = c->fields[1];
  }
  return 0;
}

/* `xs[i]?` and `xs[i]!` of a List: (list, index) and (list, index, default). Borrowed arguments, like the other list
 * helpers. */
void leanrt_list_get_opt(LO *dst, LO *argv) {
  LO e = list_at(argv[0], argv[1]);
  if (e) leanrt_ctor1(dst, 1, &e);
  else *dst = LEANRT_BOX(0);
}

void leanrt_list_get_bang(LO *dst, LO *argv) {
  LO e = list_at(argv[0], argv[1]);
  if (!e) {
    fprintf(stderr, "Error: index out of bounds\n");
    e = argv[2];
  }
  leanrt_inc(&e);
  *dst = e;
}

void leanrt_list_append(LO *dst, LO *argv) {
  LO xs = argv[0], ys = argv[1];
  leanrt_inc(&ys);
  LO head = ys;
  LO *tail = &head;
  while (is_kind(xs, LEANRT_CTOR)) {
    Ctor *src = (Ctor *)(uintptr_t)xs;
    if (src->h.tag != 1 || src->h.nfields != 2) break;
    Ctor *node = fresh_ctor(1, 2);
    fresh_set(node, 0, src->fields[0]);
    node->fields[1] = ys;
    *tail = (LO)(uintptr_t)node;
    tail = &node->fields[1];
    xs = src->fields[1];
  }
  *dst = head;
}

/* Build `EStateM.Result.ok (val, world)` (cidx 0, fields [value, world]). */
static void make_ok(LO *dst, LO *val, LO *world) {
  Ctor *c = ctor_cell(2);
  if (!c) leanrt_panic("out of memory");
  c->h.rc = 1;
  c->h.kind = LEANRT_CTOR;
  c->h.tag = 0;  // EStateM.Result.ok
  c->h.nfields = 2;
  c->fields[0] = *val;
  leanrt_inc(&c->fields[0]);
  c->fields[1] = *world;
  leanrt_inc(&c->fields[1]);
  *dst = (LO)(uintptr_t)c;
}

/* IO.print for String messages: prints (no newline), returns ok. */
void leanrt_io_print(LO *dst, LO *argv) {
  LO msg = argv[0], world = argv[1];
  if (!is_kind(msg, LEANRT_STRING)) leanrt_panic("print of a non-String value not lowered yet");
  fwrite(str_chars(msg), 1, (size_t)str_len(msg), stdout);
  LO unit = LEANRT_BOX(0);
  make_ok(dst, &unit, &world);
}

/* Print a value by its shape, for the driver's `result` line and for debugging only: numbers (small and big),
 * strings (unquoted), arrays as #[a, b, c], constructors as (tag field ...), and closures as <closure>. Scalars are
 * numbers: Bool and Unit print as 0 and 1, since the runtime does not know their type. This is NOT what Lean's
 * toString gives, so no IO action of a program goes through it (see io_write_line). */
void leanrt_print_value(LO v) {
  if (LEANRT_IS_SCALAR(v)) {
    printf("%lld", (long long)LEANRT_UNBOX(v));
    return;
  }
  if (!LEANRT_IS_HEAP(v)) {
    printf("<unbound>");
    return;
  }
  switch (hdr_of(v)->kind) {
    case LEANRT_STRING:
      fwrite(str_chars(v), 1, (size_t)str_len(v), stdout);
      break;
    case LEANRT_FLOAT:
      printf("%g", ((const Flt *)(uintptr_t)v)->v);
      break;
    case LEANRT_BIGNUM: {
      char *digits = mpz_get_str(NULL, 10, ((const BigNum *)(uintptr_t)v)->v);
      fputs(digits, stdout);
      free(digits);
      break;
    }
    case LEANRT_ARRAY: {
      Arr *a = (Arr *)(uintptr_t)v;
      printf("#[");
      for (lrt_word i = 0; i < a->size; i++) {
        if (i) printf(", ");
        leanrt_print_value(a->data[i]);
      }
      printf("]");
      break;
    }
    case LEANRT_CTOR: {
      Ctor *c = (Ctor *)(uintptr_t)v;
      printf("(%lld", (long long)c->h.tag);
      for (lrt_word i = 0; i < c->h.nfields; i++) {
        printf(" ");
        leanrt_print_value(c->fields[i]);
      }
      printf(")");
      break;
    }
    case LEANRT_CLOSURE:
      printf("<closure>");
      break;
    default:
      printf("<heap kind=%lld>", (long long)hdr_of(v)->kind);
  }
}

/* IO.println and IO.eprintln: the exporter applies the message's ToString instance, so the message is a String here.
 * Anything else is refused: the runtime cannot tell a Bool from a Nat, and printing a guess would be a wrong answer. */
static void io_write_line(LO *dst, LO *argv, FILE *to, const char *what) {
  LO msg = argv[0], world = argv[1];
  if (!is_kind(msg, LEANRT_STRING)) leanrt_panic(what);
  fwrite(str_chars(msg), 1, (size_t)str_len(msg), to);
  fputc('\n', to);
  LO unit = LEANRT_BOX(0);
  make_ok(dst, &unit, &world);
}

void leanrt_io_println(LO *dst, LO *argv) {
  io_write_line(dst, argv, stdout, "println of a non-String value (its ToString instance was not applied)");
}

void leanrt_io_eprintln(LO *dst, LO *argv) {
  io_write_line(dst, argv, stderr, "eprintln of a non-String value (its ToString instance was not applied)");
}

static int g_tier_enabled_cache = -1; /* tier_enabled(): -1 until LEANTIER is read */
static int g_cli_argc = 0;
static char **g_cli_argv = NULL;

void leanrt_set_cli_args(int argc, char **argv) {
  g_cli_argc = argc;
  g_cli_argv = argv;
}

/* The end of a command-line main (List String -> IO UInt32 or IO Unit): exit with its status, as a Lean executable
 * does. EStateM.Result.ok carries the UInt32 (a scalar; Unit is 0); an error is printed as an uncaught exception. */
void leanrt_io_main_exit(LO *dst, LO *argv) {
  LO r = argv[0];
  int code = 0;
  if (is_kind(r, LEANRT_CTOR) && ((Ctor *)(uintptr_t)r)->h.tag == 0) {
    LO v = ((Ctor *)(uintptr_t)r)->fields[0];
    code = LEANRT_IS_SCALAR(v) ? (int)(uint32_t)LEANRT_UNBOX(v) : 0;
  } else if (is_kind(r, LEANRT_CTOR) && ((Ctor *)(uintptr_t)r)->h.tag == 1) {
    LO e = ((Ctor *)(uintptr_t)r)->fields[0];
    fflush(stdout);
    fputs("uncaught exception: ", stderr);
    /* IO.Error.userError msg (the runtime's own errors, make_io_error) prints as its message. */
    if (is_kind(e, LEANRT_CTOR) && ((Ctor *)(uintptr_t)e)->h.tag == 18 && ((Ctor *)(uintptr_t)e)->h.nfields == 1)
      e = ((Ctor *)(uintptr_t)e)->fields[0];
    if (is_kind(e, LEANRT_STRING)) {
      fwrite(str_chars(e), 1, (size_t)str_len(e), stderr);
    } else {
      fflush(stderr);
      leanrt_print_value(e);
      fflush(stdout);
    }
    fputc('\n', stderr);
    code = 1;
  }
  fflush(stdout);
  fflush(stderr);
  *dst = LEANRT_BOX(0);
  exit(code);
}

void leanrt_cli_args(LO *dst, LO *argv) {
  (void)argv;
  LO head = LEANRT_BOX(0); /* List.nil */
  for (int i = g_cli_argc - 1; i >= 1; i--) {
    const char *s = g_cli_argv[i] ? g_cli_argv[i] : "";
    LO str = new_str(s, (lrt_word)strlen(s), "", 0);
    Ctor *node = ctor_cell(2);
    if (!node) leanrt_panic("out of memory");
    node->h.rc = 1;
    node->h.kind = LEANRT_CTOR;
    node->h.tag = 1; /* List.cons */
    node->h.nfields = 2;
    node->fields[0] = str;
    node->fields[1] = head;
    head = (LO)(uintptr_t)node;
  }
  *dst = head;
}

/* A failed file operation: EStateM.Result.error with an IO.Error. The error is a userError (tag 18) whose message is
 * the text IO.Error.toString gives for the error Lean's runtime decodes from errno (lean_decode_io_error), so
 * printing it, or an uncaught exception, reads the same as a Lean executable. */
static void make_io_error(LO *dst, LO world, const char *path) {
  const int e = errno;
  char details[256];
  snprintf(details, sizeof details, "%s", strerror(e));
  if (details[0] >= 'A' && details[0] <= 'Z') details[0] = (char)(details[0] - 'A' + 'a');  /* downCaseFirst */
  char text[4352];
  const char *fn = path ? path : "";
  switch (e) {
    case ENOENT:
      snprintf(text, sizeof text, "no such file or directory (error code: %d)\n  file: %s", e, fn);
      break;
    case EACCES: case EPERM: case EROFS:
      snprintf(text, sizeof text, "%s (error code: %d)\n  file: %s", details, e, fn);
      break;
    case EISDIR: case ENOTDIR: case ELOOP:
      snprintf(text, sizeof text, "inappropriate type (error code: %d, %s)\n  file: %s", e, details, fn);
      break;
    case EEXIST:
      snprintf(text, sizeof text, "already exists (error code: %d, %s)\n  file: %s", e, details, fn);
      break;
    case EINVAL:
      snprintf(text, sizeof text, "invalid argument (error code: %d, %s)\n  file: %s", e, details, fn);
      break;
    case EMFILE: case ENFILE: case ENOSPC: case ENOMEM:
      snprintf(text, sizeof text, "resource exhausted (error code: %d, %s)\n  file: %s", e, details, fn);
      break;
    default:
      snprintf(text, sizeof text, "%s (error code: %d)", details, e);
      break;
  }
  LO emsg = new_str(text, (lrt_word)strlen(text), "", 0);
  Ctor *err = ctor_cell(1);
  Ctor *res = ctor_cell(2);
  if (!err || !res) leanrt_panic("out of memory");
  err->h.rc = 1; err->h.kind = LEANRT_CTOR; err->h.tag = 18; err->h.nfields = 1; err->fields[0] = emsg;
  res->h.rc = 1; res->h.kind = LEANRT_CTOR; res->h.tag = 1; res->h.nfields = 2;
  res->fields[0] = (LO)(uintptr_t)err;
  res->fields[1] = world;
  leanrt_inc(&res->fields[1]);
  *dst = (LO)(uintptr_t)res;
}

static const char *path_str_of(LO path_obj, const char *what) {
  if (is_kind(path_obj, LEANRT_CTOR)) {
    Ctor *c = (Ctor *)(uintptr_t)path_obj;
    if (c->h.nfields >= 1) path_obj = c->fields[0];
  }
  if (!is_kind(path_obj, LEANRT_STRING)) leanrt_panic(what);
  return str_chars(path_obj);
}

void leanrt_io_read_file(LO *dst, LO *argv) {
  LO path_obj = argv[0], world = argv[1];
  const char *path = path_str_of(path_obj, "IO.FS.readFile on a non-String path");
  FILE *fp = fopen(path, "rb");
  if (!fp) {
    make_io_error(dst, world, path);
    return;
  }
  if (fseek(fp, 0, SEEK_END) != 0) leanrt_panic("IO.FS.readFile fseek failed");
  lrt_word sz = ftell(fp);
  if (sz < 0) leanrt_panic("IO.FS.readFile ftell failed");
  rewind(fp);
  Str *s = str_alloc(sz + 1);
  s->len = sz;
  size_t got = sz > 0 ? fread(s->chars, 1, (size_t)sz, fp) : 0;
  s->chars[got] = '\0';
  s->len = (lrt_word)got;
  fclose(fp);
  LO str = (LO)(uintptr_t)s;
  make_ok(dst, &str, &world);
  leanrt_dec(&str);
}

void leanrt_io_write_file(LO *dst, LO *argv) {
  LO path_obj = argv[0], content = argv[1], world = argv[2];
  const char *path = path_str_of(path_obj, "IO.FS.writeFile on a non-String path");
  if (!is_kind(content, LEANRT_STRING)) leanrt_panic("IO.FS.writeFile with non-String content");
  FILE *fp = fopen(path, "wb");
  if (!fp) {
    make_io_error(dst, world, path);
    return;
  }
  lrt_word len = str_len(content);
  if (len > 0) fwrite(str_chars(content), 1, (size_t)len, fp);
  fclose(fp);
  LO unit = LEANRT_BOX(0);
  make_ok(dst, &unit, &world);
}

/* Std.HashMap / Std.HashSet helpers backed by CoW Arrays. */
static int beq_match(LO beq, LO a, LO b) {
  if (beq == 0 || LEANRT_IS_SCALAR(beq)) {
    if (a == b) return 1;
    if (is_kind(a, LEANRT_STRING) && is_kind(b, LEANRT_STRING)) {
      return str_len(a) == str_len(b) && memcmp(str_chars(a), str_chars(b), (size_t)str_len(a)) == 0;
    }
    return 0;
  }
  LO eq = 0;
  LO args[2] = { a, b };
  leanrt_apply(&eq, &beq, 2, args);
  return LEANRT_IS_SCALAR(eq) && LEANRT_UNBOX(eq) != 0;
}

void leanrt_hashmap_empty(LO *dst, LO *argv) {
  (void)argv;
  LO z = LEANRT_BOX(0);
  leanrt_array_mk_empty(dst, &z);
}

void leanrt_hashmap_insert(LO *dst, LO *argv) {
  LO beq = argv[0], map = argv[1], key = argv[2], val = argv[3];
  Arr *a = arr_of(map);
  for (lrt_word i = 0; i < a->size; i++) {
    Ctor *pair = (Ctor *)(uintptr_t)a->data[i];
    if (beq_match(beq, pair->fields[0], key)) {
      leanrt_inc(&map);
      Arr *u = arr_unshare(a, 0);
      LO np = 0;
      leanrt_ctor2(&np, 0, &key, &val);
      leanrt_dec(&u->data[i]);
      u->data[i] = np;
      *dst = (LO)(uintptr_t)u;
      return;
    }
  }
  leanrt_inc(&map);
  Arr *u = arr_unshare(a, a->size + 1);
  LO np = 0;
  leanrt_ctor2(&np, 0, &key, &val);
  u->data[u->size++] = np;
  *dst = (LO)(uintptr_t)u;
}

void leanrt_hashmap_get_opt(LO *dst, LO *argv) {
  LO beq = argv[0], map = argv[1], key = argv[2];
  Arr *a = arr_of(map);
  for (lrt_word i = 0; i < a->size; i++) {
    Ctor *pair = (Ctor *)(uintptr_t)a->data[i];
    if (beq_match(beq, pair->fields[0], key)) {
      leanrt_ctor1(dst, 1, &pair->fields[1]);
      return;
    }
  }
  *dst = LEANRT_BOX(0);
}

void leanrt_hashmap_get_d(LO *dst, LO *argv) {
  LO beq = argv[0], map = argv[1], key = argv[2], dflt = argv[3];
  Arr *a = arr_of(map);
  for (lrt_word i = 0; i < a->size; i++) {
    Ctor *pair = (Ctor *)(uintptr_t)a->data[i];
    if (beq_match(beq, pair->fields[0], key)) {
      *dst = pair->fields[1];
      leanrt_inc(dst);
      return;
    }
  }
  *dst = dflt;
  leanrt_inc(dst);
}

void leanrt_hashmap_contains(LO *dst, LO *argv) {
  LO beq = argv[0], map = argv[1], key = argv[2];
  Arr *a = arr_of(map);
  for (lrt_word i = 0; i < a->size; i++) {
    Ctor *pair = (Ctor *)(uintptr_t)a->data[i];
    if (beq_match(beq, pair->fields[0], key)) {
      *dst = LEANRT_BOX(1);
      return;
    }
  }
  *dst = LEANRT_BOX(0);
}

void leanrt_hashmap_size(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  *dst = LEANRT_BOX(a->size);
}

void leanrt_hashmap_fold(LO *dst, LO *argv) {
  LO fn = argv[0], acc = argv[1], map = argv[2];
  Arr *a = arr_of(map);
  leanrt_inc(&acc);
  for (lrt_word i = 0; i < a->size; i++) {
    Ctor *pair = (Ctor *)(uintptr_t)a->data[i];
    LO args[3] = { acc, pair->fields[0], pair->fields[1] };
    LO next = 0;
    leanrt_apply(&next, &fn, 3, args);
    leanrt_dec(&acc);
    acc = next;
  }
  *dst = acc;
}

void leanrt_hashmap_tolist(LO *dst, LO *argv) {
  Arr *a = arr_of(argv[0]);
  LO head = LEANRT_BOX(0);
  for (lrt_word i = a->size - 1; i >= 0; i--) {
    LO node = 0;
    leanrt_ctor2(&node, 1, &a->data[i], &head);
    leanrt_dec(&head);
    head = node;
  }
  *dst = head;
}

void leanrt_array_filter(LO *dst, LO *argv) {
  LO arr = argv[0], pred = argv[1];
  Arr *a = arr_of(arr);
  lrt_word start = arr_index(argv[2]), stop = arr_index(argv[3]);
  if (start < 0) start = 0;
  if (stop < 0 || stop > a->size) stop = a->size;
  Arr *out = arr_new(stop > start ? stop - start : 0);
  for (lrt_word i = start; i < stop; i++) {
    LO b = 0;
    leanrt_apply(&b, &pred, 1, &a->data[i]);
    if (LEANRT_IS_SCALAR(b) && LEANRT_UNBOX(b) != 0) {
      out->data[out->size] = a->data[i];
      leanrt_inc(&out->data[out->size]);
      out->size++;
    }
  }
  *dst = (LO)(uintptr_t)out;
}

void leanrt_array_any(LO *dst, LO *argv) {
  LO arr = argv[0], pred = argv[1];
  Arr *a = arr_of(arr);
  lrt_word start = arr_index(argv[2]), stop = arr_index(argv[3]);
  if (start < 0) start = 0;
  if (stop < 0 || stop > a->size) stop = a->size;
  for (lrt_word i = start; i < stop; i++) {
    LO b = 0;
    leanrt_apply(&b, &pred, 1, &a->data[i]);
    if (LEANRT_IS_SCALAR(b) && LEANRT_UNBOX(b) != 0) {
      *dst = LEANRT_BOX(1);
      return;
    }
  }
  *dst = LEANRT_BOX(0);
}

void leanrt_array_find_idx(LO *dst, LO *argv) {
  LO arr = argv[0], pred = argv[1];
  Arr *a = arr_of(arr);
  for (lrt_word i = 0; i < a->size; i++) {
    LO b = 0;
    leanrt_apply(&b, &pred, 1, &a->data[i]);
    if (LEANRT_IS_SCALAR(b) && LEANRT_UNBOX(b) != 0) {
      LO idx = LEANRT_BOX(i);
      leanrt_ctor1(dst, 1, &idx);
      return;
    }
  }
  *dst = LEANRT_BOX(0);
}

void leanrt_string_intercalate(LO *dst, LO *argv) {
  LO sep = argv[0], xs = argv[1];
  if (!is_kind(sep, LEANRT_STRING)) leanrt_panic("String.intercalate with non-String separator");
  if (!LEANRT_IS_HEAP(xs)) {
    *dst = new_str("", 0, "", 0);
    return;
  }
  size_t sep_len = (size_t)str_len(sep);
  const char *sep_p = str_chars(sep);
  size_t total = 0, count = 0;
  LO cur = xs;
  while (LEANRT_IS_HEAP(cur)) {
    Ctor *c = (Ctor *)(uintptr_t)cur;
    if (!is_kind(c->fields[0], LEANRT_STRING)) leanrt_panic("String.intercalate with non-String element");
    if (count > 0) total += sep_len;
    total += (size_t)str_len(c->fields[0]);
    count++;
    cur = c->fields[1];
  }
  Str *s = str_alloc((lrt_word)total + 1);
  s->len = (lrt_word)total;
  size_t pos = 0, idx = 0;
  cur = xs;
  while (LEANRT_IS_HEAP(cur)) {
    Ctor *c = (Ctor *)(uintptr_t)cur;
    if (idx > 0 && sep_len > 0) { memcpy(s->chars + pos, sep_p, sep_len); pos += sep_len; }
    size_t el = (size_t)str_len(c->fields[0]);
    if (el > 0) { memcpy(s->chars + pos, str_chars(c->fields[0]), el); pos += el; }
    idx++;
    cur = c->fields[1];
  }
  s->chars[pos] = '\0';
  *dst = (LO)(uintptr_t)s;
}

void leanrt_hashset_insert(LO *dst, LO *argv) {
  LO beq = argv[0], set = argv[1], key = argv[2];
  Arr *a = arr_of(set);
  for (lrt_word i = 0; i < a->size; i++) {
    if (beq_match(beq, a->data[i], key)) {
      *dst = (LO)(uintptr_t)set;
      leanrt_inc(dst);
      return;
    }
  }
  leanrt_inc(&set);
  Arr *u = arr_unshare(a, a->size + 1);
  u->data[u->size++] = key;
  leanrt_inc(&u->data[u->size - 1]);
  *dst = (LO)(uintptr_t)u;
}

void leanrt_hashset_contains(LO *dst, LO *argv) {
  LO beq = argv[0], set = argv[1], key = argv[2];
  Arr *a = arr_of(set);
  for (lrt_word i = 0; i < a->size; i++) {
    if (beq_match(beq, a->data[i], key)) {
      *dst = LEANRT_BOX(1);
      return;
    }
  }
  *dst = LEANRT_BOX(0);
}

/* Lean.Name helpers: tag 0 = anonymous (scalar 0), tag 1 = str (pre, str), tag 2 = num (pre, nat). */
static int name_eq_impl(LO a, LO b) {
  while (1) {
    if (a == b) return 1;
    if (!LEANRT_IS_HEAP(a) || !LEANRT_IS_HEAP(b)) return 0;
    Ctor *ca = (Ctor *)(uintptr_t)a, *cb = (Ctor *)(uintptr_t)b;
    if (ca->h.kind != LEANRT_CTOR || cb->h.kind != LEANRT_CTOR) return 0;
    if (ca->h.tag != cb->h.tag || ca->h.nfields < 2 || cb->h.nfields < 2) return 0;
    if (ca->h.tag == 1) {
      if (!is_kind(ca->fields[1], LEANRT_STRING) || !is_kind(cb->fields[1], LEANRT_STRING)) return 0;
      if (str_len(ca->fields[1]) != str_len(cb->fields[1])) return 0;
      if (memcmp(str_chars(ca->fields[1]), str_chars(cb->fields[1]), (size_t)str_len(ca->fields[1])) != 0) return 0;
    } else if (ca->h.tag == 2) {
      LO eq = 0;
      leanrt_nat_eq(&eq, &ca->fields[1], &cb->fields[1]);
      if (!LEANRT_IS_SCALAR(eq) || LEANRT_UNBOX(eq) == 0) return 0;
    } else {
      return 0;
    }
    a = ca->fields[0];
    b = cb->fields[0];
  }
}

void leanrt_name_eq(LO *dst, LO *argv) {
  *dst = LEANRT_BOX(name_eq_impl(argv[0], argv[1]));
}

void leanrt_name_prefix(LO *dst, LO *argv) {
  LO n = argv[0];
  if (!LEANRT_IS_HEAP(n)) { *dst = LEANRT_BOX(0); return; }
  Ctor *c = (Ctor *)(uintptr_t)n;
  if (c->h.kind == LEANRT_CTOR && c->h.nfields >= 1) {
    *dst = c->fields[0];
    leanrt_inc(dst);
    return;
  }
  *dst = LEANRT_BOX(0);
}

static void name_render_buf(LO n, char **buf, size_t *len, size_t *cap) {
  if (!LEANRT_IS_HEAP(n)) return;
  Ctor *c = (Ctor *)(uintptr_t)n;
  if (c->h.kind != LEANRT_CTOR || c->h.nfields < 2) return;
  if (LEANRT_IS_HEAP(c->fields[0])) {
    name_render_buf(c->fields[0], buf, len, cap);
    if (*len + 1 >= *cap) { *cap *= 2; *buf = realloc(*buf, *cap); }
    (*buf)[(*len)++] = '.';
  }
  if (c->h.tag == 1 && is_kind(c->fields[1], LEANRT_STRING)) {
    size_t sl = (size_t)str_len(c->fields[1]);
    while (*len + sl >= *cap) { *cap *= 2; *buf = realloc(*buf, *cap); }
    memcpy(*buf + *len, str_chars(c->fields[1]), sl);
    *len += sl;
  } else if (c->h.tag == 2) {
    char tmp[32];
    int k = snprintf(tmp, sizeof tmp, "%lld", (long long)LEANRT_UNBOX(c->fields[1]));
    if (k > 0) {
      while (*len + (size_t)k >= *cap) { *cap *= 2; *buf = realloc(*buf, *cap); }
      memcpy(*buf + *len, tmp, (size_t)k);
      *len += (size_t)k;
    }
  }
}

void leanrt_name_tostring(LO *dst, LO *argv) {
  LO n = argv[0];
  if (!LEANRT_IS_HEAP(n)) {
    *dst = new_str("[anonymous]", 11, "", 0);
    return;
  }
  size_t cap = 64, len = 0;
  char *buf = malloc(cap);
  if (!buf) leanrt_panic("out of memory");
  name_render_buf(n, &buf, &len, &cap);
  *dst = new_str(buf, (lrt_word)len, "", 0);
  free(buf);
}

/* IO.sleep: sleep ms milliseconds (a scalar), then return `ok ((), world)`. EINTR retries. */
void leanrt_io_sleep(LO *dst, LO *argv) {
  LO ms = argv[0], world = argv[1];
  if (!LEANRT_IS_SCALAR(ms)) leanrt_panic("sleep of a non-Nat value not lowered yet");
  int64_t v = LEANRT_UNBOX(ms);
#ifdef LEANRT_PORTABLE
  /* Standard C has no sleep: wait on the processor clock. */
  clock_t until = clock() + (clock_t)((double)v * CLOCKS_PER_SEC / 1000.0);
  while (clock() < until) {
  }
#else
  struct timespec ts;
  ts.tv_sec = (time_t)(v / 1000);
  ts.tv_nsec = (long)((v % 1000) * 1000000L);
  while (nanosleep(&ts, &ts) < 0 && errno == EINTR) {
  }
#endif
  LO unit = LEANRT_BOX(0);
  make_ok(dst, &unit, &world);
}

/* IO.getEnv: `ok (some lit)` or `ok none` (scalar 0), threading the world. */
void leanrt_io_getenv(LO *dst, LO *argv) {
  LO name = argv[0], world = argv[1];
  if (!is_kind(name, LEANRT_STRING)) leanrt_panic("getEnv of a non-String value not lowered yet");
  const char *v = getenv(str_chars(name));
  LO opt;
  if (!v) {
    opt = LEANRT_BOX(0);  // Option.none (nullary cidx 0)
  } else {
    LO lit;
    leanrt_string_lit(&lit, v, (lrt_word)strlen(v));
    Ctor *c = ctor_cell(1);
    if (!c) leanrt_panic("out of memory");
    c->h.rc = 1;
    c->h.kind = LEANRT_CTOR;
    c->h.tag = 1;  // Option.some
    c->h.nfields = 1;
    c->fields[0] = lit;
    opt = (LO)(uintptr_t)c;
  }
  make_ok(dst, &opt, &world);
  leanrt_dec(&opt);  // make_ok inc'd; drop our reference
}

/* Closures: heap objects with a refcount. leanf_apply is defined by the compiled module (a switch on fn_id
 * emitted by tools/lean/lean_lower). */
void leanrt_closure(LO *dst, lrt_word fn_id, lrt_word arity, lrt_word ncap) {
  if (ncap < 0 || arity < ncap) leanrt_panic("bad closure arity");
  size_t slots = ncap > 0 ? (size_t)ncap : 1;
  Clo *c = cell_alloc(g_free_clo, sizeof(Clo) + slots * sizeof(LO), slots);
  if (!c) leanrt_panic("out of memory");
  c->h.rc = 1;
  c->h.kind = LEANRT_CLOSURE;
  c->fn = fn_id;
  c->arity = arity;
  c->ncaps = ncap;
  for (lrt_word i = 0; i < ncap; i++) c->caps[i] = 0;
  *dst = (LO)(uintptr_t)c;
}

void leanrt_capture(LO *dst, lrt_word i, LO *v) {
  if (!is_kind(*dst, LEANRT_CLOSURE)) leanrt_panic("capture into a non-closure");
  Clo *c = (Clo *)(uintptr_t)*dst;
  if (i < 0 || i >= c->ncaps) leanrt_panic("capture out of range");
  leanrt_dec(&c->caps[i]);  // release any previous value (UNBOUND is a no-op)
  c->caps[i] = *v;
  leanrt_inc(&c->caps[i]);  // the closure owns a reference now
}

static inline __attribute__((always_inline)) Clo *fresh_clo(lrt_word fn_id, lrt_word arity, lrt_word ncap) {
  Clo *c = cell_alloc(g_free_clo, sizeof(Clo) + (size_t)ncap * sizeof(LO), (size_t)ncap);
  if (!c) leanrt_panic("out of memory");
  c->h.rc = 1;
  c->h.kind = LEANRT_CLOSURE;
  c->fn = fn_id;
  c->arity = arity;
  c->ncaps = ncap;
  return c;
}

/* A capture-free closure shared by every evaluation of its pap (the lowered code keeps it in a static slot and makes
 * it on first use): its count never reaches zero, so it is never freed, and an apply of it takes the shared path. */
void leanrt_closure_shared(LO *slot, lrt_word fn_id, lrt_word arity) {
  Clo *c = calloc(1, sizeof(Clo));  /* kept for the whole run, outside the cell pools */
  if (!c) leanrt_panic("out of memory");
  c->h.rc = (int64_t)1 << 60;
  c->h.kind = LEANRT_CLOSURE;
  c->fn = fn_id;
  c->arity = arity;
  c->ncaps = 0;
  *slot = (LO)(uintptr_t)c;
}

LO leanrt_pap1_v(lrt_word fn_id, lrt_word arity, LO a) {
  Clo *c = fresh_clo(fn_id, arity, 1);
  c->caps[0] = a;
  if (LEANRT_IS_HEAP(a)) nfc_rc_retain(&hdr_of(a)->rc);
  return (LO)(uintptr_t)c;
}

LO leanrt_pap2_v(lrt_word fn_id, lrt_word arity, LO a, LO b) {
  Clo *c = fresh_clo(fn_id, arity, 2);
  c->caps[0] = a;
  if (LEANRT_IS_HEAP(a)) nfc_rc_retain(&hdr_of(a)->rc);
  c->caps[1] = b;
  if (LEANRT_IS_HEAP(b)) nfc_rc_retain(&hdr_of(b)->rc);
  return (LO)(uintptr_t)c;
}

LO leanrt_pap3_v(lrt_word fn_id, lrt_word arity, LO a, LO b, LO d) {
  Clo *c = fresh_clo(fn_id, arity, 3);
  c->caps[0] = a;
  if (LEANRT_IS_HEAP(a)) nfc_rc_retain(&hdr_of(a)->rc);
  c->caps[1] = b;
  if (LEANRT_IS_HEAP(b)) nfc_rc_retain(&hdr_of(b)->rc);
  c->caps[2] = d;
  if (LEANRT_IS_HEAP(d)) nfc_rc_retain(&hdr_of(d)->rc);
  return (LO)(uintptr_t)c;
}

void leanf_apply(lrt_word fn_id, LO *dst, LO *argv);
/* The module's dispatch table (entry k: leanf_k, or a wrapper releasing what leanf_k borrows). Weak: a module
 * without one goes through leanf_apply. */
extern void (*const leanf_apply_tab[])(LO *, LO *) __attribute__((weak));

static inline __attribute__((always_inline)) void apply_fid(lrt_word fid, LO *dst, LO *argv) {
  if (leanf_apply_tab) leanf_apply_tab[fid](dst, argv);
  else leanf_apply(fid, dst, argv);
}

/* Apply a closure to nargs arguments, taking ownership of the closure and of the arguments (Lean's lean_apply_n
 * convention; the lowered IR moves a value that dies at the apply and incs any other). The captures move out of an
 * exclusive closure, whose cell is then freed without touching them; a shared closure gives up the caller's count and
 * the captures are inc'd. leanf_apply takes ownership of every argument it is given (its arms release what a callee
 * only borrows). Fewer arguments than the closure still needs: a new closure holding the captures and the arguments.
 * More: call it with what it needs, then apply the result to the rest. */
void leanrt_apply_own(LO *dst, LO fn, lrt_word nargs, LO *args) {
  if (!is_kind(fn, LEANRT_CLOSURE)) leanrt_panic("apply of a non-closure value");
  Clo *c = (Clo *)(uintptr_t)fn;
  const lrt_word ncaps = c->ncaps, arity = c->arity, fid = c->fn;
  const lrt_word need = arity - ncaps;
  const int excl = c->h.rc == 1;
  if (nargs < need) {
    LO nc = 0;
    leanrt_closure(&nc, fid, arity, ncaps + nargs);
    Clo *d = (Clo *)(uintptr_t)nc;
    for (lrt_word i = 0; i < ncaps; i++) {
      d->caps[i] = c->caps[i];
      if (!excl) leanrt_inc(&d->caps[i]);
    }
    for (lrt_word i = 0; i < nargs; i++) d->caps[ncaps + i] = args[i];
    if (excl) cell_free(g_free_clo, c, ncaps > 0 ? (size_t)ncaps : 1);
    else c->h.rc--;  /* shared: the count stays positive */
    *dst = nc;
    return;
  }
  LO buf[16];
  if (nargs == need && arity <= 16) {
    /* The common case: exactly saturated. Copied word by word (a memcpy call costs more for a few captures). */
    for (lrt_word i = 0; i < ncaps; i++) {
      LO v = c->caps[i];
      if (!excl && LEANRT_IS_HEAP(v)) nfc_rc_retain(&hdr_of(v)->rc);
      buf[i] = v;
      __asm__("" ::: "memory");  /* keeps the loop a loop (no memcpy call) */
    }
    if (excl) cell_free(g_free_clo, c, ncaps > 0 ? (size_t)ncaps : 1);
    else c->h.rc--;
    for (lrt_word i = 0; i < need; i++) {
      buf[ncaps + i] = args[i];
      __asm__("" ::: "memory");
    }
    apply_fid(fid, dst, buf);
    return;
  }
  LO *full = arity <= 16 ? buf : malloc((size_t)arity * sizeof(LO));
  if (!full && arity > 0) leanrt_panic("out of memory");
  for (lrt_word i = 0; i < ncaps; i++) {
    full[i] = c->caps[i];
    if (!excl) leanrt_inc(&full[i]);
  }
  if (excl) cell_free(g_free_clo, c, ncaps > 0 ? (size_t)ncaps : 1);
  else c->h.rc--;
  for (lrt_word i = 0; i < need; i++) full[ncaps + i] = args[i];
  LO r = 0;
  apply_fid(fid, &r, full);
  if (arity > 16) free(full);
  if (nargs == need) {
    *dst = r;
    return;
  }
  leanrt_apply_own(dst, r, nargs - need, args + need);
}

/* The borrowing form, for the runtime's own helpers (folds, predicates): the closure and the arguments stay the
 * caller's, so each gets a count of its own before the owning apply consumes it. */
void leanrt_apply(LO *dst, LO *fn, lrt_word nargs, LO *args) {
  LO buf[16];
  LO *own = nargs <= 16 ? buf : malloc((size_t)nargs * sizeof(LO));
  if (!own && nargs > 0) leanrt_panic("out of memory");
  for (lrt_word i = 0; i < nargs; i++) {
    own[i] = args[i];
    leanrt_inc(&own[i]);
  }
  LO f = *fn;
  leanrt_inc(&f);
  leanrt_apply_own(dst, f, nargs, own);
  if (nargs > 16) free(own);
}

/* World token: unique per call (a counter). The IR boxes it as a scalar. */
static lrt_word g_world_next = 1;

lrt_word leanrt_world_token(void) { return g_world_next++; }

/* IO.monoMsNow: `Result.ok (ms, world)`. */
void leanrt_io_monomsnow(LO *dst, LO *world) {
#ifdef LEANRT_PORTABLE
  int64_t ms = (int64_t)((double)clock() * 1000.0 / CLOCKS_PER_SEC);
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  int64_t ms = (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#endif
  LO v = LEANRT_BOX(ms);
  make_ok(dst, &v, world);
}

/* Heap constructors for general inductives: a header plus a flexible field array. Field stores take
 * ownership (inc); freeing a constructor decs its fields (cascade in free_obj). */
void leanrt_ctor(LO *dst, lrt_word tag, lrt_word nfields) {
  if (nfields < 0 || nfields > 65535) leanrt_panic("bad constructor arity");
  if (tag < 0 || tag > 0x7fffffffL) leanrt_panic("constructor tag out of range");
  size_t slots = nfields > 0 ? (size_t)nfields : 1;
  Ctor *c = cell_alloc(leanrt_pool_ctor, sizeof(Ctor) + slots * sizeof(LO), slots);
  if (!c) leanrt_panic("out of memory");
  c->h.rc = 1;
  c->h.kind = LEANRT_CTOR;
  c->h.tag = tag;
  c->h.nfields = nfields;
  for (lrt_word i = 0; i < nfields; i++) c->fields[i] = 0;
  *dst = (LO)(uintptr_t)c;
}

/* Fixed-arity constructors (1-4 fields): one call allocates the cell, stores each field and takes its reference.
 * Replaces leanrt_ctor plus one leanrt_cinit per field. The field slots are only read, and they are read before
 * dst is written, so dst may be one of them. The cell is new, so no check is needed: the kind, the bounds and the
 * previous contents are all known here. */
static inline __attribute__((always_inline)) Ctor *fresh_ctor(lrt_word tag, lrt_word n) {
  Ctor *c = cell_alloc(leanrt_pool_ctor, sizeof(Ctor) + (size_t)n * sizeof(LO), (size_t)n);
  if (!c) leanrt_panic("out of memory");
  c->h.rc = 1;
  c->h.kind = LEANRT_CTOR;
  c->h.tag = tag;
  c->h.nfields = n;
  return c;
}

static inline __attribute__((always_inline)) void fresh_set(Ctor *c, lrt_word i, LO v) {
  c->fields[i] = v;
  leanrt_inc(&c->fields[i]);  // the constructor owns a reference now
}

void leanrt_ctor1(LO *dst, lrt_word tag, LO *a) {
  LO va = *a;
  Ctor *c = fresh_ctor(tag, 1);
  fresh_set(c, 0, va);
  *dst = (LO)(uintptr_t)c;
}

void leanrt_ctor2(LO *dst, lrt_word tag, LO *a, LO *b) {
  LO va = *a, vb = *b;
  Ctor *c = fresh_ctor(tag, 2);
  fresh_set(c, 0, va);
  fresh_set(c, 1, vb);
  *dst = (LO)(uintptr_t)c;
}

void leanrt_ctor3(LO *dst, lrt_word tag, LO *a, LO *b, LO *d) {
  LO va = *a, vb = *b, vd = *d;
  Ctor *c = fresh_ctor(tag, 3);
  fresh_set(c, 0, va);
  fresh_set(c, 1, vb);
  fresh_set(c, 2, vd);
  *dst = (LO)(uintptr_t)c;
}

void leanrt_ctor4(LO *dst, lrt_word tag, LO *a, LO *b, LO *d, LO *e) {
  LO va = *a, vb = *b, vd = *d, ve = *e;
  Ctor *c = fresh_ctor(tag, 4);
  fresh_set(c, 0, va);
  fresh_set(c, 1, vb);
  fresh_set(c, 2, vd);
  fresh_set(c, 3, ve);
  *dst = (LO)(uintptr_t)c;
}

static Ctor *as_ctor(LO w, const char *what) {
  if (!is_kind(w, LEANRT_CTOR)) leanrt_panic(what);
  return (Ctor *)(uintptr_t)w;
}

void leanrt_cstore(LO *dst, lrt_word i, LO *v) {
  Ctor *c = as_ctor(*dst, "store into a non-constructor");
  if (i < 0 || i >= c->h.nfields) leanrt_panic("constructor field out of range");
  leanrt_dec(&c->fields[i]);  // release any previous value (UNBOUND is a no-op)
  c->fields[i] = *v;
  leanrt_inc(&c->fields[i]);  // the constructor owns a reference now
}

/* Store into a field that is still UNBOUND: leanrt_ctor leaves every field UNBOUND, so the release of the
 * previous value that leanrt_cstore does is a no-op here. Only the lowering's constructor emission calls this,
 * right after leanrt_ctor. */
void leanrt_cinit(LO *dst, lrt_word i, LO *v) {
  Ctor *c = as_ctor(*dst, "store into a non-constructor");
  if (i < 0 || i >= c->h.nfields) leanrt_panic("constructor field out of range");
  c->fields[i] = *v;
  leanrt_inc(&c->fields[i]);  // the constructor owns a reference now
}

void leanrt_cfield(LO *dst, LO *src, lrt_word i) {
  Ctor *c = as_ctor(*src, "projection of a non-constructor");
  if (i < 0 || i >= c->h.nfields) leanrt_panic("constructor field out of range");
  *dst = c->fields[i];
  leanrt_inc(dst);  // the destination slot owns a reference now
}

void leanrt_ctag(LO *dst, LO *src) {
  /* Nullary constructors are scalars (their cidx); fieldful ones live on the heap. Either way the result
   * is the constructor index as a scalar Nat. */
  int64_t tag;
  if (is_kind(*src, LEANRT_CTOR)) {
    tag = ((Ctor *)(uintptr_t)*src)->h.tag;
  } else if (LEANRT_IS_SCALAR(*src)) {
    tag = LEANRT_UNBOX(*src);
  } else {
    leanrt_panic("tag of a non-constructor");
    tag = -1;
  }
  *dst = LEANRT_BOX(tag);
}

/* Scalar Nat: 63-bit payload, always non-negative. */
static int small_nat(const LO *o, int64_t *v) {
  if (LEANRT_IS_SCALAR(*o)) {
    *v = LEANRT_UNBOX(*o);
    return 1;
  }
  return 0;
}

static void set_small(LO *dst, int64_t v) { *dst = LEANRT_BOX(v); }

static int __attribute__((unused)) is_bignum(const LO *o) { return is_kind(*o, LEANRT_BIGNUM); }

/* Bignum payload: a BigNum (rc + mpz) freed by leanrt_dec at zero. */
static void to_mpz(mpz_t r, const LO *o) {
  if (is_bignum(o)) {
    mpz_set(r, ((BigNum *)(uintptr_t)*o)->v);
  } else {
    mpz_set_si(r, (lrt_word)LEANRT_UNBOX(*o));
  }
}

static void set_mpz(LO *dst, const mpz_t v) {
  if (mpz_fits_slong_p(v) && mpz_get_si(v) >= 0 && mpz_get_si(v) <= LEANRT_SMALL_MAX) {
    set_small(dst, mpz_get_si(v));
    return;
  }
  BigNum *b = malloc(sizeof(BigNum));
  if (!b) leanrt_panic("out of memory");
  b->h.rc = 1;
  b->h.kind = LEANRT_BIGNUM;
  mpz_init_set(b->v, v);
  *dst = (LO)(uintptr_t)b;
}

const void *leanrt_bignum_mpz(const LO *o) {
  if (!is_bignum(o)) return NULL;
  return ((const BigNum *)(uintptr_t)*o)->v;
}


/* String.toNat? and String.toInt?: a number that fits a small value is read without a bignum. */
void leanrt_string_tonat(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.toNat? of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  if (n <= 0) { *dst = LEANRT_BOX(0); return; }
  for (lrt_word i = 0; i < n; i++) {
    if (p[i] < '0' || p[i] > '9') { *dst = LEANRT_BOX(0); return; }
  }
  uint64_t v = 0;
  int overflow = 0;
  for (lrt_word i = 0; i < n; i++) {
    uint64_t d = (uint64_t)(p[i] - '0');
    if (v > ((uint64_t)LEANRT_SMALL_MAX - d) / 10) { overflow = 1; break; }
    v = v * 10 + d;
  }
  if (!overflow) {
    LO nv = LEANRT_BOX((int64_t)v);
    leanrt_ctor1(dst, 1, &nv);
    return;
  }
  char *buf = malloc((size_t)n + 1);
  if (!buf) leanrt_panic("out of memory");
  memcpy(buf, p, (size_t)n);
  buf[n] = '\0';
  mpz_t mz;
  mpz_init_set_str(mz, buf, 10);
  free(buf);
  LO nv = 0;
  set_mpz(&nv, mz);
  mpz_clear(mz);
  leanrt_ctor1(dst, 1, &nv);
  leanrt_dec(&nv);
}

void leanrt_string_toint(LO *dst, LO *argv) {
  if (!is_kind(argv[0], LEANRT_STRING)) leanrt_panic("String.toInt? of a non-String value");
  const char *p = str_chars(argv[0]);
  lrt_word n = str_len(argv[0]);
  if (n > 0 && p[0] == '-') {
    if (n == 1) { *dst = LEANRT_BOX(0); return; }
    LO rest = new_str(p + 1, n - 1, "", 0);
    LO opt = 0;
    leanrt_string_tonat(&opt, &rest);
    leanrt_dec(&rest);
    if (!is_kind(opt, LEANRT_CTOR)) { *dst = LEANRT_BOX(0); return; }
    Ctor *c = (Ctor *)(uintptr_t)opt;
    LO neg = 0;
    leanrt_int_neg(&neg, &c->fields[0]);
    leanrt_dec(&opt);
    leanrt_ctor1(dst, 1, &neg);
    leanrt_dec(&neg);
    return;
  }
  leanrt_string_tonat(dst, argv);
}

static void nat_binop_gmp(LO *dst, const LO *a, const LO *b, char op) {
  mpz_t x, y, r;
  mpz_inits(x, y, r, NULL);
  to_mpz(x, a);
  to_mpz(y, b);
  switch (op) {
    case '+': mpz_add(r, x, y); break;
    case '-': mpz_sub(r, x, y); break;
    case '*': mpz_mul(r, x, y); break;
    case '/': mpz_tdiv_q(r, x, y); break;
    case '%': mpz_tdiv_r(r, x, y); break;
    default: leanrt_panic("bad bignum op");
  }
  if (mpz_sgn(r) < 0) leanrt_panic("negative Nat result");
  set_mpz(dst, r);
  mpz_clears(x, y, r, NULL);
}

/* add/sub/mul with the GMP/div-zero contract of Lean's Nat: both scalar -> 128-bit checked fast path; else
 * a bignum; Nat subtraction saturates at 0; division/modulo by zero panics. */
__attribute__((noinline)) static void nat_binop(LO *dst, const LO *a, const LO *b, char op) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y)) {
    __int128 r = 0;
    switch (op) {
      case '+': r = (__int128)x + y; break;
      case '-':
        set_small(dst, x >= y ? x - y : 0);
        return;
      case '*': r = (__int128)x * y; break;
      case '/':
        if (y == 0) leanrt_panic("division by zero");
        set_small(dst, x / y);
        return;
      case '%':
        if (y == 0) leanrt_panic("division by zero");
        set_small(dst, x % y);
        return;
      default: leanrt_panic("bad Nat op");
    }
    if (r <= LEANRT_SMALL_MAX) {
      set_small(dst, (int64_t)r);
      return;
    }
  } else if (op == '/' || op == '%') {
    int64_t yv = 0;
    if (small_nat(b, &yv) && yv == 0) leanrt_panic("division by zero");
  } else if (op == '-') {
    /* bignum Nat subtraction: saturate at 0 (compare first). */
    {
      mpz_t x, y;
      mpz_inits(x, y, NULL);
      to_mpz(x, a);
      to_mpz(y, b);
      if (mpz_cmp(x, y) < 0) {
        set_small(dst, 0);
      } else {
        mpz_t r;
        mpz_init(r);
        mpz_sub(r, x, y);
        set_mpz(dst, r);
        mpz_clear(r);
      }
      mpz_clears(x, y, NULL);
      return;
    }
  }
  nat_binop_gmp(dst, a, b, op);
}

/* Exported entry points: both scalar operands take the inline path (operands are read before dst is written,
 * since dst may alias an argument); anything else goes to nat_binop, which keeps the overflow, bignum and
 * panic rules. */
void leanrt_nat_add(LO *dst, LO *a, LO *b) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y) && y <= LEANRT_SMALL_MAX - x) {
    set_small(dst, x + y);
    return;
  }
  nat_binop(dst, a, b, '+');
}

void leanrt_nat_sub(LO *dst, LO *a, LO *b) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y)) {
    set_small(dst, x >= y ? x - y : 0);
    return;
  }
  nat_binop(dst, a, b, '-');
}

void leanrt_nat_mul(LO *dst, LO *a, LO *b) {
  int64_t x, y, r;
  if (small_nat(a, &x) && small_nat(b, &y) && !__builtin_mul_overflow(x, y, &r) && r <= LEANRT_SMALL_MAX) {
    set_small(dst, r);
    return;
  }
  nat_binop(dst, a, b, '*');
}

void leanrt_nat_div(LO *dst, LO *a, LO *b) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y) && y != 0) {
    set_small(dst, x / y);
    return;
  }
  nat_binop(dst, a, b, '/');
}

void leanrt_nat_mod(LO *dst, LO *a, LO *b) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y) && y != 0) {
    set_small(dst, x % y);
    return;
  }
  nat_binop(dst, a, b, '%');
}

/* Set dst to the 0/1 scalar of (a OP b). Bignums compare by value; anything non-numeric panics. */
__attribute__((noinline)) static void nat_cmp(LO *dst, const LO *a, const LO *b, char op) {
  int64_t x, y;
  int r;
  if (small_nat(a, &x) && small_nat(b, &y)) {
    r = op == '=' ? (x == y) : (x < y);
  } else {
    mpz_t gx, gy;
    mpz_inits(gx, gy, NULL);
    if (LEANRT_IS_SCALAR(*a) || is_bignum(a)) to_mpz(gx, a);
    else leanrt_panic("comparison on a non-Nat value");
    if (LEANRT_IS_SCALAR(*b) || is_bignum(b)) to_mpz(gy, b);
    else leanrt_panic("comparison on a non-Nat value");
    int c = mpz_cmp(gx, gy);
    r = op == '=' ? (c == 0) : (c < 0);
    mpz_clears(gx, gy, NULL);
  }
  set_small(dst, r ? 1 : 0);
}

void leanrt_nat_eq(LO *dst, LO *a, LO *b) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y)) {
    set_small(dst, x == y);
    return;
  }
  nat_cmp(dst, a, b, '=');
}

void leanrt_nat_lt(LO *dst, LO *a, LO *b) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y)) {
    set_small(dst, x < y);
    return;
  }
  nat_cmp(dst, a, b, '<');
}

/* Int (representation in leanrt.h). A non-negative Int is a Nat word: a scalar up to 2^63-1, else a BIGNUM.
 * A negative Int is always a BIGNUM, so no scalar is ever negative and the Nat paths and leanrt_print_value
 * keep their unsigned reading. The BIGNUM holds the mpz with its sign (set_mpz already puts every negative
 * value on the heap). Operands that fit 64 bits, negative ones too, are worked on in 128 bits.
 * The helpers take the extern convention (dst, argv): the arguments are borrowed, dst is fresh. */
static void int_check(const LO *o) {
  if (!LEANRT_IS_SCALAR(*o) && !is_bignum(o)) leanrt_panic("Int operation on a non-Int value");
}

/* The value, when it fits 64 bits. */
static int small_int(const LO *o, int64_t *v) {
  int_check(o);
  if (LEANRT_IS_SCALAR(*o)) {
    *v = (int64_t)LEANRT_UNBOX(*o);
    return 1;
  }
  const __mpz_struct *z = ((const BigNum *)(uintptr_t)*o)->v;
  if (!mpz_fits_slong_p(z)) return 0;
  *v = mpz_get_si(z);
  return 1;
}

static void set_int(LO *dst, int64_t v) {
  if (v >= 0) {
    set_small(dst, v);
    return;
  }
  mpz_t z;
  mpz_init(z);
  mpz_set_si(z, v);
  set_mpz(dst, z);
  mpz_clear(z);
}

static void int_binop(LO *dst, const LO *a, const LO *b, char op) {
  int64_t x, y;
  if (small_int(a, &x) && small_int(b, &y)) {
    __int128 r = op == '+' ? (__int128)x + y : op == '-' ? (__int128)x - y : (__int128)x * y;
    if (r >= INT64_MIN && r <= INT64_MAX) {
      set_int(dst, (int64_t)r);
      return;
    }
  }
  int_check(b);
  mpz_t px, py, r;
  mpz_inits(px, py, r, NULL);
  to_mpz(px, a);
  to_mpz(py, b);
  switch (op) {
    case '+': mpz_add(r, px, py); break;
    case '-': mpz_sub(r, px, py); break;
    default: mpz_mul(r, px, py); break;
  }
  set_mpz(dst, r);
  mpz_clears(px, py, r, NULL);
}

static int int_cmp(const LO *a, const LO *b) {
  int64_t x, y;
  if (small_int(a, &x) && small_int(b, &y)) return x < y ? -1 : x > y;
  int_check(b);
  mpz_t px, py;
  mpz_inits(px, py, NULL);
  to_mpz(px, a);
  to_mpz(py, b);
  int c = mpz_cmp(px, py);
  mpz_clears(px, py, NULL);
  return c;
}
/* Euclidean division (Lean's Int `/` and `%`): the remainder is never negative. x / 0 = 0 and x % 0 = x. */
static void int_divmod(LO *dst, const LO *a, const LO *b, int want_mod) {
  int64_t x, y;
  if (small_int(a, &x) && small_int(b, &y) && y > 0) {
    int64_t m = x % y, d = x / y;
    set_int(dst, want_mod ? (m < 0 ? m + y : m) : m < 0 ? d - 1 : d);
    return;
  }
  int_check(b);
  mpz_t px, py, q, r;
  mpz_inits(px, py, q, r, NULL);
  to_mpz(px, a);
  to_mpz(py, b);
  if (mpz_sgn(py) == 0) {
    mpz_set(r, px);
    mpz_set_ui(q, 0);
  } else {
    mpz_tdiv_qr(q, r, px, py);
    if (mpz_sgn(r) < 0) {
      if (mpz_sgn(py) > 0) {
        mpz_add(r, r, py);
        mpz_sub_ui(q, q, 1);
      } else {
        mpz_sub(r, r, py);
        mpz_add_ui(q, q, 1);
      }
    }
  }
  set_mpz(dst, want_mod ? r : q);
  mpz_clears(px, py, q, r, NULL);
}

static int int_negative(const LO *a) {
  int_check(a);
  return is_bignum(a) && mpz_sgn(((const BigNum *)(uintptr_t)*a)->v) < 0;
}

/* Int.toNat: a negative value is 0; a non-negative one is the same Nat word (borrowed, so incremented). */
static void int_tonat(LO *dst, const LO *a) {
  if (int_negative(a)) {
    *dst = LEANRT_BOX(0);
    return;
  }
  *dst = *a;
  leanrt_inc(dst);
}

/* Int.natAbs: the magnitude, as a Nat. */
static void int_natabs(LO *dst, const LO *a) {
  if (!int_negative(a)) {
    int_tonat(dst, a);
    return;
  }
  mpz_t p;
  mpz_init(p);
  to_mpz(p, a);
  mpz_abs(p, p);
  set_mpz(dst, p);
  mpz_clear(p);
}

/* Two scalars are two non-negative values below 2^63 (a negative Int is never a scalar): their sum, difference
 * and product are taken directly when the result is such a value again, which is the word int_binop gives for it.
 * Everything else (a bignum operand, a negative or larger result, a non-Int) goes to int_binop. */
void leanrt_int_add(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1])) {
    uint64_t r = (uint64_t)LEANRT_UNBOX(argv[0]) + (uint64_t)LEANRT_UNBOX(argv[1]);
    if (r <= (uint64_t)INT64_MAX) { *dst = LEANRT_BOX(r); return; }
  }
  int_binop(dst, &argv[0], &argv[1], '+');
}
void leanrt_int_sub(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1]) && (LO)argv[0] >= (LO)argv[1]) {
    *dst = LEANRT_BOX((uint64_t)LEANRT_UNBOX(argv[0]) - (uint64_t)LEANRT_UNBOX(argv[1]));
    return;
  }
  int_binop(dst, &argv[0], &argv[1], '-');
}
void leanrt_int_mul(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1])) {
    int64_t r;
    if (!__builtin_mul_overflow(LEANRT_UNBOX(argv[0]), LEANRT_UNBOX(argv[1]), &r)) { *dst = LEANRT_BOX(r); return; }
  }
  int_binop(dst, &argv[0], &argv[1], '*');
}

void leanrt_int_neg(LO *dst, LO *argv) {
  LO zero = LEANRT_BOX(0);
  int_binop(dst, &zero, &argv[0], '-');
}

/* Two scalars compare as their words do (the tag bit is the same in both). */
void leanrt_int_lt(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1])) { set_small(dst, (LO)argv[0] < (LO)argv[1]); return; }
  set_small(dst, int_cmp(&argv[0], &argv[1]) < 0);
}
void leanrt_int_le(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1])) { set_small(dst, (LO)argv[0] <= (LO)argv[1]); return; }
  set_small(dst, int_cmp(&argv[0], &argv[1]) <= 0);
}
void leanrt_int_eq(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1])) { set_small(dst, argv[0] == argv[1]); return; }
  set_small(dst, int_cmp(&argv[0], &argv[1]) == 0);
}

/* Nat bitwise & gcd helpers: small-Nat fast path, else bignums. */
static void nat_bitop(LO *dst, const LO *a, const LO *b, char op) {
  int64_t x, y;
  if (small_nat(a, &x) && small_nat(b, &y)) {
    uint64_t ux = (uint64_t)x, uy = (uint64_t)y;
    switch (op) {
      case '&': set_small(dst, (int64_t)(ux & uy)); return;
      case '|': set_small(dst, (int64_t)(ux | uy)); return;
      case '^': set_small(dst, (int64_t)(ux ^ uy)); return;
      case '>': set_small(dst, uy >= 63 ? 0 : (int64_t)(ux >> uy)); return;
      case '<':
        if (ux == 0) { set_small(dst, 0); return; }
        if (uy < 63 && (ux << uy) <= (uint64_t)LEANRT_SMALL_MAX && ((ux << uy) >> uy) == ux) {
          set_small(dst, (int64_t)(ux << uy));
          return;
        }
        break;
      case 'g': {
        uint64_t ga = ux, gb = uy;
        while (gb) { uint64_t t = ga % gb; ga = gb; gb = t; }
        set_small(dst, (int64_t)ga);
        return;
      }
    }
  }
  mpz_t mx, my, mr;
  mpz_inits(mx, my, mr, NULL);
  to_mpz(mx, a);
  to_mpz(my, b);
  switch (op) {
    case '&': mpz_and(mr, mx, my); break;
    case '|': mpz_ior(mr, mx, my); break;
    case '^': mpz_xor(mr, mx, my); break;
    case '<': {
      if (mpz_sgn(mx) != 0 && !mpz_fits_ulong_p(my)) leanrt_panic("Nat.shiftLeft: the result is too large");
      if (mpz_sgn(mx) != 0) mpz_mul_2exp(mr, mx, mpz_get_ui(my));
      break;
    }
    case '>': {
      if (mpz_fits_ulong_p(my)) mpz_fdiv_q_2exp(mr, mx, mpz_get_ui(my));
      else mpz_set_ui(mr, 0);
      break;
    }
    case 'g': mpz_gcd(mr, mx, my); break;
  }
  set_mpz(dst, mr);
  mpz_clears(mx, my, mr, NULL);
}

void leanrt_nat_land(LO *dst, LO *argv) { nat_bitop(dst, &argv[0], &argv[1], '&'); }
void leanrt_nat_lor(LO *dst, LO *argv) { nat_bitop(dst, &argv[0], &argv[1], '|'); }
void leanrt_nat_xor(LO *dst, LO *argv) { nat_bitop(dst, &argv[0], &argv[1], '^'); }
void leanrt_nat_shl(LO *dst, LO *argv) { nat_bitop(dst, &argv[0], &argv[1], '<'); }
void leanrt_nat_shr(LO *dst, LO *argv) { nat_bitop(dst, &argv[0], &argv[1], '>'); }
void leanrt_nat_gcd(LO *dst, LO *argv) { nat_bitop(dst, &argv[0], &argv[1], 'g'); }

void leanrt_nat_pow(LO *dst, LO *argv) {
  int64_t a, b;
  if (small_nat(&argv[0], &a) && small_nat(&argv[1], &b)) {
    if (b == 0) { set_small(dst, 1); return; }
    if (a == 0) { set_small(dst, 0); return; }
    if (a == 1) { set_small(dst, 1); return; }
    /* 64 bits are enough: res stays at most LEANRT_SMALL_MAX, and base is only squared when the square is. */
    uint64_t res = 1, base = (uint64_t)a;
    int64_t exp = b;
    int ok = 1;
    while (exp > 0) {
      if (exp & 1) {
        if (res > (uint64_t)LEANRT_SMALL_MAX / base) { ok = 0; break; }
        res *= base;
      }
      exp >>= 1;
      if (exp > 0) {
        if (base > (uint64_t)LEANRT_SMALL_MAX / base) { ok = 0; break; }
        base *= base;
      }
    }
    if (ok) { set_small(dst, (int64_t)res); return; }
  }
  int64_t eb = 0;
  if (!small_nat(&argv[1], &eb)) leanrt_panic("Nat.pow exponent too large");
  mpz_t mx, mr;
  mpz_inits(mx, mr, NULL);
  to_mpz(mx, &argv[0]);
  mpz_pow_ui(mr, mx, (unsigned long)eb);
  set_mpz(dst, mr);
  mpz_clears(mx, mr, NULL);
}

void leanrt_int_pow(LO *dst, LO *argv) {
  int64_t eb = 0;
  if (!small_nat(&argv[1], &eb)) leanrt_panic("Int.pow exponent too large");
  if (eb == 0) { set_small(dst, 1); return; }
  if (!int_negative(&argv[0])) {
    leanrt_nat_pow(dst, argv);
    return;
  }
  LO abs_a = 0;
  int_natabs(&abs_a, &argv[0]);
  LO p = 0;
  LO args[2] = { abs_a, argv[1] };
  leanrt_nat_pow(&p, args);
  leanrt_dec(&abs_a);
  if (eb & 1) {
    leanrt_int_neg(dst, &p);
    leanrt_dec(&p);
  } else {
    *dst = p;
  }
}

/* Fixed-width unsigned integer helpers (UInt8/UInt16/UInt32: always fit in small Nat). */
static uint64_t uint_of_lo(const LO *o, uint64_t mask) {
  int64_t x;
  if (small_nat(o, &x)) return (uint64_t)x & mask;
  mpz_t mx;
  mpz_init(mx);
  to_mpz(mx, o);
  uint64_t r = (uint64_t)mpz_get_ui(mx) & mask;
  mpz_clear(mx);
  return r;
}

static void uint_binop(LO *dst, const LO *a, const LO *b, uint64_t mask, char op) {
  uint64_t x = uint_of_lo(a, mask), y = uint_of_lo(b, mask), r = 0;
  switch (op) {
    case '+': r = (x + y) & mask; break;
    case '-': r = (x + (mask + 1) - y) & mask; break;
    case '*': r = (x * y) & mask; break;
    case '/': r = y == 0 ? 0 : x / y; break;
    case '%': r = y == 0 ? x : x % y; break;
  }
  set_small(dst, (int64_t)r);
}

#define DEFINE_UINT_HELPERS(prefix, mask) \
  void leanrt_##prefix##_ofnat(LO *dst, LO *argv) { set_small(dst, (int64_t)uint_of_lo(&argv[0], (mask))); } \
  void leanrt_##prefix##_add(LO *dst, LO *argv) { uint_binop(dst, &argv[0], &argv[1], (mask), '+'); } \
  void leanrt_##prefix##_sub(LO *dst, LO *argv) { uint_binop(dst, &argv[0], &argv[1], (mask), '-'); } \
  void leanrt_##prefix##_mul(LO *dst, LO *argv) { uint_binop(dst, &argv[0], &argv[1], (mask), '*'); } \
  void leanrt_##prefix##_div(LO *dst, LO *argv) { uint_binop(dst, &argv[0], &argv[1], (mask), '/'); } \
  void leanrt_##prefix##_mod(LO *dst, LO *argv) { uint_binop(dst, &argv[0], &argv[1], (mask), '%'); }

DEFINE_UINT_HELPERS(u8, 0xffULL)
DEFINE_UINT_HELPERS(u16, 0xffffULL)
DEFINE_UINT_HELPERS(u32, 0xffffffffULL)
#undef DEFINE_UINT_HELPERS
void leanrt_int_isneg(LO *dst, LO *argv) { set_small(dst, int_negative(&argv[0])); }
/* Two scalars, the divisor not 0: both are non-negative, so the Euclidean quotient and remainder are C's. */
void leanrt_int_ediv(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1]) && argv[1] != LEANRT_BOX(0)) {
    *dst = LEANRT_BOX((uint64_t)LEANRT_UNBOX(argv[0]) / (uint64_t)LEANRT_UNBOX(argv[1]));
    return;
  }
  int_divmod(dst, &argv[0], &argv[1], 0);
}
void leanrt_int_emod(LO *dst, LO *argv) {
  if (LEANRT_IS_SCALAR(argv[0] & argv[1]) && argv[1] != LEANRT_BOX(0)) {
    *dst = LEANRT_BOX((uint64_t)LEANRT_UNBOX(argv[0]) % (uint64_t)LEANRT_UNBOX(argv[1]));
    return;
  }
  int_divmod(dst, &argv[0], &argv[1], 1);
}
void leanrt_int_tonat(LO *dst, LO *argv) { int_tonat(dst, &argv[0]); }
void leanrt_int_natabs(LO *dst, LO *argv) { int_natabs(dst, &argv[0]); }

/* Float helpers (IEEE 754 double boxed as LEANRT_FLOAT). */
static LO new_flt(double v) {
  Flt *f = (Flt *)malloc(sizeof(Flt));
  if (!f) leanrt_panic("out of memory");
  f->h.rc = 1;
  f->h.kind = LEANRT_FLOAT;
  f->v = v;
  return (LO)(uintptr_t)f;
}

static double flt_of_lo(LO w) {
  if (!is_kind(w, LEANRT_FLOAT)) leanrt_panic("float operation on a non-Float value");
  return ((const Flt *)(uintptr_t)w)->v;
}

/* The nearest double, ties to even: 64 bits of the number with the last one set for what is cut off. */
static double int_to_double(const LO *o) {
  int64_t x;
  if (small_int(o, &x)) return (double)x;
  mpz_t mx, top, back;
  mpz_inits(mx, top, back, NULL);
  to_mpz(mx, o);
  int negative = mpz_sgn(mx) < 0;
  mpz_abs(mx, mx);
  size_t bits = mpz_sizeinbase(mx, 2), cut = bits > 64 ? bits - 64 : 0;
  mpz_fdiv_q_2exp(top, mx, cut);
  mpz_mul_2exp(back, top, cut);
  uint64_t head = (uint64_t)mpz_get_ui(top) | (mpz_cmp(back, mx) != 0);
  mpz_clears(mx, top, back, NULL);
  double d = ldexp((double)head, cut > 100000 ? 100000 : (int)cut);
  return negative ? -d : d;
}

void leanrt_float_add(LO *dst, LO *argv) { *dst = new_flt(flt_of_lo(argv[0]) + flt_of_lo(argv[1])); }
void leanrt_float_sub(LO *dst, LO *argv) { *dst = new_flt(flt_of_lo(argv[0]) - flt_of_lo(argv[1])); }
void leanrt_float_mul(LO *dst, LO *argv) { *dst = new_flt(flt_of_lo(argv[0]) * flt_of_lo(argv[1])); }
void leanrt_float_div(LO *dst, LO *argv) { *dst = new_flt(flt_of_lo(argv[0]) / flt_of_lo(argv[1])); }
void leanrt_float_pow(LO *dst, LO *argv) { *dst = new_flt(pow(flt_of_lo(argv[0]), flt_of_lo(argv[1]))); }
void leanrt_float_fmod(LO *dst, LO *argv) { *dst = new_flt(fmod(flt_of_lo(argv[0]), flt_of_lo(argv[1]))); }
void leanrt_float_floor(LO *dst, LO *argv) { *dst = new_flt(floor(flt_of_lo(argv[0]))); }
void leanrt_float_neg(LO *dst, LO *argv) { *dst = new_flt(-flt_of_lo(argv[0])); }
void leanrt_float_ofint(LO *dst, LO *argv) { *dst = new_flt(int_to_double(&argv[0])); }
void leanrt_float_ofnat(LO *dst, LO *argv) { *dst = new_flt(int_to_double(&argv[0])); }
void leanrt_float_ofscientific(LO *dst, LO *argv) {
  double m = int_to_double(&argv[0]);
  int neg_exp = LEANRT_IS_SCALAR(argv[1]) && LEANRT_UNBOX(argv[1]) != 0;
  double e = int_to_double(&argv[2]);
  *dst = new_flt(neg_exp ? (m / pow(10.0, e)) : (m * pow(10.0, e)));
}
void leanrt_float_beq(LO *dst, LO *argv) { set_small(dst, flt_of_lo(argv[0]) == flt_of_lo(argv[1])); }
void leanrt_float_lt(LO *dst, LO *argv) { set_small(dst, flt_of_lo(argv[0]) < flt_of_lo(argv[1])); }
void leanrt_float_le(LO *dst, LO *argv) { set_small(dst, flt_of_lo(argv[0]) <= flt_of_lo(argv[1])); }
/* Float.toString, as Lean's runtime writes it (lean_float_to_string): "NaN" whatever the sign and payload, "inf" or
 * "-inf", and otherwise std::to_string, which is "%f": six digits after the point and every digit before it, so the
 * largest double takes 309 digits, a sign and ".000000". */
void leanrt_float_tostring(LO *dst, LO *argv) {
  char buf[352];
  double v = flt_of_lo(argv[0]);
  int n;
  if (v != v) n = snprintf(buf, sizeof buf, "NaN");
  else if (v - v != 0) n = snprintf(buf, sizeof buf, v > 0 ? "inf" : "-inf");
  else n = snprintf(buf, sizeof buf, "%f", v);
  *dst = new_str(buf, n < 0 ? 0 : (n >= (int)sizeof buf ? (int)sizeof buf - 1 : n), "", 0);
}

void leanrt_int_tostring(LO *dst, LO *argv) {
  if (!int_negative(&argv[0])) {
    leanrt_usize_repr(dst, argv);
    return;
  }
  LO pos = 0, s = 0;
  int_natabs(&pos, &argv[0]);
  leanrt_usize_repr(&s, &pos);
  leanrt_dec(&pos);
  LO minus = new_str("-", 1, "", 0);
  LO args[2] = { minus, s };
  leanrt_string_append(dst, args);  /* takes both */
}

/* Library entry (leanrt.h): the argument of the running leanrt_call_string, and how a panic ends it. With threads the
 * call runs on a thread of its own, which a panic exits; without them (LEANRT_NO_THREADS: WebAssembly) it runs on the
 * caller's stack, and a panic jumps back to leanrt_call_string. */
static const char *g_lib_arg = NULL;
static size_t g_lib_arg_len = 0;
static int g_lib_active = 0;
static char g_lib_panic[256];
/* Lowered frames live on the C stack (driver.c): the call's thread gets the same 512 MiB, committed as it is used. */
#define LEANRT_LIB_STACK ((size_t)512 << 20)
static jmp_buf g_lib_jmp;
static int g_lib_here = 0; /* the running call is on its caller's stack: a panic jumps to g_lib_jmp */
#if defined(LEANRT_THREADS_NONE)
#elif defined(LEANRT_THREADS_WIN32)
static DWORD g_lib_thread;
static SRWLOCK g_lib_lock = SRWLOCK_INIT;
#else
static pthread_t g_lib_thread;
static pthread_mutex_t g_lib_lock = PTHREAD_MUTEX_INITIALIZER;
#endif

void leanrt_panic(const char *msg) {
#if defined(LEANRT_THREADS_NONE)
  if (g_lib_active) {
    snprintf(g_lib_panic, sizeof g_lib_panic, "%s", msg);
    longjmp(g_lib_jmp, 1); /* the host survives; what the call had allocated is not freed */
  }
#elif defined(LEANRT_THREADS_WIN32)
  if (g_lib_active && GetCurrentThreadId() == g_lib_thread) {
    snprintf(g_lib_panic, sizeof g_lib_panic, "%s", msg);
    if (g_lib_here) longjmp(g_lib_jmp, 1);
    _endthreadex(1);
  }
#else
  if (g_lib_active && pthread_equal(pthread_self(), g_lib_thread)) {
    snprintf(g_lib_panic, sizeof g_lib_panic, "%s", msg);
    if (g_lib_here) longjmp(g_lib_jmp, 1);
    pthread_exit(NULL); /* the host survives; what the call had allocated is not freed */
  }
#endif
  fprintf(stderr, "panic: %s\n", msg);
  exit(1);
}

void leanrt_lib_arg(LO *dst, LO *argv) {
  (void)argv;
  if (g_lib_arg) {
    *dst = new_str(g_lib_arg, (lrt_word)g_lib_arg_len, "", 0);
  } else {
    /* Under the driver: the first command-line argument, or the empty string. */
    const char *s = (g_cli_argc > 1 && g_cli_argv[1]) ? g_cli_argv[1] : "";
    *dst = new_str(s, (lrt_word)strlen(s), "", 0);
  }
}

static volatile int g_lib_done = 0;

#if defined(LEANRT_THREADS_WIN32)
static unsigned __stdcall lib_run(void *p) {
  LO args = LEANRT_BOX(0);
  g_lib_thread = GetCurrentThreadId();
  g_lib_active = 1;
  leanf_0((LO *)p, &args);
  g_lib_done = 1;
  return 0;
}
#elif defined(LEANRT_THREADS_POSIX)
static void *lib_run(void *p) {
  LO args = LEANRT_BOX(0);
  g_lib_thread = pthread_self();
  g_lib_active = 1;
  leanf_0((LO *)p, &args);
  g_lib_done = 1;
  return p;
}
#endif

/* `here`: run on the caller's stack instead of a thread (always so without threads). */
static char *lib_call(const char *in, size_t n, size_t *out_len, int here) {
  static LO result; /* not a local: it would be indeterminate after the longjmp of a panic */
  char *out = NULL;
#if defined(LEANRT_THREADS_WIN32)
  AcquireSRWLockExclusive(&g_lib_lock);
#elif defined(LEANRT_THREADS_POSIX)
  pthread_mutex_lock(&g_lib_lock);
#endif
  g_tier_enabled_cache = 0; /* a host does not get a C compiler run behind its back */
  g_lib_arg = in ? in : "";
  g_lib_arg_len = in ? n : 0;
  g_lib_panic[0] = '\0';
  g_lib_done = 0;
  result = 0;
#if defined(LEANRT_THREADS_NONE)
  here = 1;
#endif
  g_lib_here = here;
  if (here) {
#if defined(LEANRT_THREADS_WIN32)
    g_lib_thread = GetCurrentThreadId();
#elif defined(LEANRT_THREADS_POSIX)
    g_lib_thread = pthread_self();
#endif
    if (setjmp(g_lib_jmp) == 0) {
      LO args = LEANRT_BOX(0);
      g_lib_active = 1;
      leanf_0(&result, &args);
      g_lib_done = 1;
    }
  }
#if defined(LEANRT_THREADS_WIN32)
  else {
    HANDLE th = (HANDLE)_beginthreadex(NULL, (unsigned)LEANRT_LIB_STACK, lib_run, &result,
                                       STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (th) {
      WaitForSingleObject(th, INFINITE);
      CloseHandle(th);
    } else {
      snprintf(g_lib_panic, sizeof g_lib_panic, "could not start the thread of the call");
    }
  }
#elif defined(LEANRT_THREADS_POSIX)
  else {
    pthread_attr_t attr;
    pthread_t th;
    if (pthread_attr_init(&attr) == 0) {
      if (pthread_attr_setstacksize(&attr, LEANRT_LIB_STACK) == 0 && pthread_create(&th, &attr, lib_run, &result) == 0) {
        pthread_join(th, NULL);
      } else {
        snprintf(g_lib_panic, sizeof g_lib_panic, "could not start the thread of the call");
      }
      pthread_attr_destroy(&attr);
    }
  }
#endif
  int done = g_lib_done;
  g_lib_active = 0;
  g_lib_arg = NULL;
  if (done && is_kind(result, LEANRT_STRING)) {
    lrt_word len = str_len(result);
    out = malloc((size_t)len + 1);
    if (out) {
      memcpy(out, str_chars(result), (size_t)len);
      out[len] = '\0';
      if (out_len) *out_len = (size_t)len;
    }
  } else if (done) {
    snprintf(g_lib_panic, sizeof g_lib_panic, "the entry did not return a String");
  }
  if (done) leanrt_dec(&result);
#if defined(LEANRT_THREADS_WIN32)
  ReleaseSRWLockExclusive(&g_lib_lock);
#elif defined(LEANRT_THREADS_POSIX)
  pthread_mutex_unlock(&g_lib_lock);
#endif
  return out;
}

char *leanrt_call_string(const char *in, size_t n, size_t *out_len) { return lib_call(in, n, out_len, 0); }

char *leanrt_call_string_here(const char *in, size_t n, size_t *out_len) { return lib_call(in, n, out_len, 1); }

/* Equality through an instance the lowering could not name (argv: the instance, then the two values). A derived
 * DecidableEq is a closure and is called. An instance that was a constant where it was bound -- Nat's, String's,
 * hoisted out of a lambda that was lifted afterwards -- has no value at run time, and what arrives in its place is
 * not a closure: then the values are compared as what they are. */
void leanrt_beq_via(LO *dst, LO *argv) {
  LO inst = argv[0];
  if (is_kind(inst, LEANRT_CLOSURE)) {
    leanrt_apply(dst, &inst, 2, &argv[1]);
    return;
  }
  if (is_kind(argv[1], LEANRT_STRING) && is_kind(argv[2], LEANRT_STRING)) {
    leanrt_string_eq(dst, &argv[1]);
    return;
  }
  leanrt_nat_eq(dst, &argv[1], &argv[2]);
}

void leanrt_free_string(char *s) { free(s); }

const char *leanrt_last_panic(void) { return g_lib_panic; }

void leanrt_panic_msg(LO *dst, LO *argv) {
  fflush(stdout);
  if (is_kind(argv[1], LEANRT_STRING)) fwrite(str_chars(argv[1]), 1, (size_t)str_len(argv[1]), stderr);
  fputc('\n', stderr);
  *dst = argv[0];
  leanrt_inc(dst);
}

void leanrt_check_unbound(LO *g, const char *name) {
  if (*g == 0) {
    fprintf(stderr, "panic: unbound definition '%s'\n", name);
    exit(1);
  }
}

/* UNBOUND is 0, so an all-zero frame is an unbound frame. */
void leanrt_init_frame(LO *loc, lrt_word n) {
  /* Small frames (the common case): unrolled stores, no libc call. */
  switch (n) {
    case 8: loc[7] = 0; /* fall through */
    case 7: loc[6] = 0; /* fall through */
    case 6: loc[5] = 0; /* fall through */
    case 5: loc[4] = 0; /* fall through */
    case 4: loc[3] = 0; /* fall through */
    case 3: loc[2] = 0; /* fall through */
    case 2: loc[1] = 0; /* fall through */
    case 1: loc[0] = 0; return;
    case 0: return;
    default:
      if (n > 0) memset(loc, 0, (size_t)n * sizeof(LO));
  }
}

#ifndef LEANRT_PORTABLE
/* Tier: specialize a hot fun to C with inlined small-Nat fast paths.
 * Mirrors lib/ast/nfcast_tier.cpp: count -> compile (hash/dlopen cache) ->
 * entry guards -> fallback. Guards: every param small-Nat; a miss returns 0
 * and the generic leanf_F runs. Overflow inside the body bails to the generic
 * leanrt_nat_* helpers (same GMP semantics), so the tier never miscompiles. */

#define LEAN_TIER_MAXFNS 256
#define LEAN_TIER_MAXVERS 4

typedef int (*tier_fn_t)(LO *dst, LO *argv);

/* Per-function call counts and the hot threshold, shared with the lowered code: a boxed call increments its count
 * inline and takes the cold path (a direct call) while it is below leanrt_tier_hot_at. */
long leanrt_tier_calls[LEAN_TIER_MAXFNS];
long leanrt_tier_hot_at[LEAN_TIER_MAXFNS];  /* per function; 0 until armed (every call is then hot), MAX when never hot */

static struct {
  const char *ops;     // "NPARAM NLOCAL\n" + dump S-expr lines (owned copy)
  tier_fn_t vers[LEAN_TIER_MAXVERS];
  void *handles[LEAN_TIER_MAXVERS];
  int nvers;
  long retry_at;       // backoff, mirrors nfcast retry_at
  int rejects;
} g_tier[LEAN_TIER_MAXFNS];

static long g_tier_compiled = 0, g_tier_cache_hits = 0, g_tier_guard_misses = 0, g_tier_aborts = 0;
static int g_tier_stats_done = 0;

static long g_tier_threshold_cache = -1;
/* defined before the library entry */

static long tier_threshold(void) {
  if (g_tier_threshold_cache < 0) {
    const char *e = getenv("LEANTIER_THRESHOLD");
    g_tier_threshold_cache = (e && *e) ? atol(e) : 2000;
  }
  return g_tier_threshold_cache;
}

static int tier_enabled(void) {
  if (g_tier_enabled_cache < 0) {
    const char *e = getenv("LEANTIER");
    g_tier_enabled_cache = (e && (*e == '0' || *e == 'n' || *e == 'N')) ? 0 : 1;
  }
  return g_tier_enabled_cache;
}

static void tier_stats(void) {
  if (g_tier_stats_done) return;
  g_tier_stats_done = 1;
  if (!getenv("LEANTIER_STATS")) return;
  fprintf(stderr, "lean-tier: compiled=%ld cache_hits=%ld guard_misses=%ld aborts=%ld\n", g_tier_compiled,
          g_tier_cache_hits, g_tier_guard_misses, g_tier_aborts);
}

void leanrt_register_ops(long fn_id, const char *ops) {
  if (fn_id < 0 || fn_id >= LEAN_TIER_MAXFNS) return;
  if (g_tier[fn_id].ops == ops) return;  // same string constant: already registered
  free((void *)g_tier[fn_id].ops);
  size_t n = strlen(ops) + 1;
  char *copy = malloc(n);
  if (!copy) leanrt_panic("out of memory");
  memcpy(copy, ops, n);
  g_tier[fn_id].ops = copy;
}

void leanrt_note_call(long fn_id) {
  if (fn_id < 0 || fn_id >= LEAN_TIER_MAXFNS) return;
  leanrt_tier_calls[fn_id]++;
}

/* FNV-1a x2, like nfceval build::hash_hex. */
static void tier_hash(const char *s, char out[33]) {
  unsigned long long a = 1469598103934665603ULL, b = 0x9e3779b97f4a7c15ULL;
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    a = (a ^ c) * 1099511628211ULL;
    b = (b ^ (c + 31u)) * 1099511628211ULL;
    b ^= b >> 29;
  }
  snprintf(out, 33, "%016llx%016llx", a, b);
}

static int tier_mkdirp(char *d) {
  for (char *p = d + 1; *p; p++) {
    if (*p == '/') {
      *p = 0;
      if (mkdir(d, 0700) != 0 && errno != EEXIST) return -1;
      *p = '/';
    }
  }
  if (mkdir(d, 0700) != 0 && errno != EEXIST) return -1;
  return 0;
}

/* Codegen: one fun's ops -> C with hoisted small-Nat fast paths.
 * Slots are C locals sN (tag in stN): const materializes both; add/sub/mul use
 * __int128 with a SMALL_MAX check, else the generic helper; div/mod check zero
 * (panic, like the generic). Control flow (if/switch/loop/goto/label/break/
 * continue), copy, and calls to boxed leanf_F are supported; heap ops
 * (pap/apply/extern/ctor/proj/ctag/str/world/tagof) refuse a tier version.
 * RC mirrors the generic path (entry incs, dec-before-write, exit decs) so
 * tiered code frees exactly like generic code. */
typedef struct TierTok {
  int kind; /* 0=lparen 1=rparen 2=atom 3=string */
  char text[64];
} TierTok;

static int tier_lex(const char *p, TierTok *toks, int cap) {
  int n = 0;
  while (*p) {
    if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') {
      p++;
      continue;
    }
    if (n >= cap) return -1;
    if (*p == '(') {
      toks[n++].kind = 0;
      p++;
    } else if (*p == ')') {
      toks[n++].kind = 1;
      p++;
    } else if (*p == '"') {
      p++;
      size_t k = 0;
      while (*p && *p != '"' && k + 1 < sizeof toks[0].text) toks[n].text[k++] = *p++;
      toks[n].text[k] = 0;
      if (*p == '"') p++;
      toks[n].kind = 3;
      n++;
    } else {
      size_t k = 0;
      while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && *p != '(' && *p != ')' &&
             k + 1 < sizeof toks[0].text)
        toks[n].text[k++] = *p++;
      toks[n].text[k] = 0;
      toks[n].kind = 2;
      n++;
    }
  }
  return n;
}

typedef struct TierCtx {
  char *src;
  size_t cap;
  size_t n;
  long nlocal;
  long fn_id;
  int lab;
  int failed;
  int has_ret;
  /* loop context stack for break/continue (goto-based loops, matching the
   * generic lowering where continue runs step first). */
  int loop_exit[16];
  int loop_step[16];
  int loop_depth;
  int sw_depth; /* inside a C switch: break is C break, not goto exit */
} TierCtx;

#define TEMIT(c, ...)                                                                                         \
  do {                                                                                                        \
    int w = snprintf((c)->src + (c)->n, (c)->n < (c)->cap ? (c)->cap - (c)->n : 0, __VA_ARGS__);               \
    if (w < 0 || (c)->n + (size_t)w >= (c)->cap) (c)->failed = 1;                                             \
    else (c)->n += (size_t)w;                                                                                 \
  } while (0)

/* Recursive tier emitter over the tokenized dump. Returns the position after
 * the form, or -1 on refuse. Heap ops (pap/apply/extern/ctor/proj/ctag/str/
 * world/tagof) refuse: the C tier cannot provide their RC/heap semantics
 * cheaply (ub bails identically); control flow, copy, calls, and Nat ops emit. */
static int tier_emit_ops(TierCtx *c, TierTok *toks, int ntok, int pos);
static int tier_emit_branch(TierCtx *c, TierTok *toks, int ntok, int pos, const char *name);

static long tier_tok_long(TierTok *toks, int ntok, int *pos) {
  if (*pos >= ntok || toks[*pos].kind != 2) return -2;
  char *e = NULL;
  long v = strtol(toks[*pos].text, &e, 0);
  if (e == toks[*pos].text || *e) return -2;
  (*pos)++;
  return v;
}

static int tier_expect(TierTok *toks, int ntok, int *pos, int kind) {
  if (*pos >= ntok || toks[*pos].kind != kind) return -1;
  (*pos)++;
  return 0;
}

static int tier_slot_ok(TierCtx *c, long s) { return s >= 0 && s < c->nlocal; }

/* (dec s) before overwrite, mirroring the generic path (frees old bignums).
 * Copy to a scratch LO inside the cold branch so sN never has its address taken. */
static void tier_dec(TierCtx *c, long d) {
  TEMIT(c, "if(!(s%ld&1)&&s%ld){LO _t=s%ld;leanrt_dec(&_t);}\n", d, d, d);
}

static int tier_emit_ops(TierCtx *c, TierTok *toks, int ntok, int pos) {
  while (pos < ntok) {
    if (toks[pos].kind == 1) return pos + 1; /* ')' closes the enclosing list */
    if (tier_expect(toks, ntok, &pos, 0) < 0) return -1; /* '(' */
    if (pos >= ntok || toks[pos].kind != 2) return -1;
    const char *op = toks[pos++].text;
    if (!strcmp(op, "const")) {
      long d = tier_tok_long(toks, ntok, &pos);
      long v = tier_tok_long(toks, ntok, &pos);
      if (d == -2 || v == -2 || !tier_slot_ok(c, d)) return -1;
      /* optional trailing bool/unit marker */
      int is_bool = 0, is_unit = 0;
      if (pos < ntok && toks[pos].kind == 2) {
        if (!strcmp(toks[pos].text, "bool")) {
          is_bool = 1;
          pos++;
        } else if (!strcmp(toks[pos].text, "unit")) {
          is_unit = 1;
          pos++;
        }
      }
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      tier_dec(c, d);
      if (is_bool) TEMIT(c, "s%ld=(((LO)%ld)<<1)|1;\n", d, v);
      else if (is_unit) TEMIT(c, "s%ld=1;\n", d);
      else TEMIT(c, "s%ld=(((LO)%ld)<<1)|1;\n", d, v);
    } else if (!strcmp(op, "add") || !strcmp(op, "sub") || !strcmp(op, "mul") || !strcmp(op, "div") ||
               !strcmp(op, "mod") || !strcmp(op, "eq") || !strcmp(op, "lt")) {
      long d = tier_tok_long(toks, ntok, &pos);
      long a = tier_tok_long(toks, ntok, &pos);
      long b = tier_tok_long(toks, ntok, &pos);
      if (d == -2 || a == -2 || b == -2) return -1;
      if (!tier_slot_ok(c, d) || !tier_slot_ok(c, a) || !tier_slot_ok(c, b)) return -1;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      if (!strcmp(op, "eq") || !strcmp(op, "lt")) {
        TEMIT(c, "{LO _a=s%ld,_b=s%ld,_r;if((_a&_b)&1){long x=(long)(_a>>1),y=(long)(_b>>1);_r=(((LO)((x%sy)?1:0))<<1)|1;}\n",
              a, b, !strcmp(op, "eq") ? "==" : "<");
        TEMIT(c, "else{leanrt_nat_%s(&_r,&_a,&_b);}\n", op);
        tier_dec(c, d);
        TEMIT(c, "s%ld=_r;}\n", d);
      } else {
        TEMIT(c, "{LO _a=s%ld,_b=s%ld,_r;int ok=(_a&_b)&1;\n", a, b);
        TEMIT(c, "if(ok){long x=(long)(_a>>1),y=(long)(_b>>1),r;\n");
        if (!strcmp(op, "add"))
          TEMIT(c, "if(!__builtin_add_overflow(x,y,&r)){_r=(((LO)r)<<1)|1;}else ok=0;");
        else if (!strcmp(op, "sub"))
          TEMIT(c, "r=x>=y?x-y:0;_r=(((LO)r)<<1)|1;");
        else if (!strcmp(op, "mul"))
          TEMIT(c, "if(!__builtin_mul_overflow(x,y,&r)){_r=(((LO)r)<<1)|1;}else ok=0;");
        else if (!strcmp(op, "div"))
          TEMIT(c, "if(y==0)leanrt_panic(\"division by zero\");_r=(((LO)(x/y))<<1)|1;");
        else
          TEMIT(c, "if(y==0)leanrt_panic(\"division by zero\");_r=(((LO)(x%%y))<<1)|1;");
        TEMIT(c, "}\nif(!ok){leanrt_nat_%s(&_r,&_a,&_b);}\n", op);
        tier_dec(c, d);
        TEMIT(c, "s%ld=_r;}\n", d);
      }
    } else if (!strcmp(op, "call")) {
      long d = tier_tok_long(toks, ntok, &pos);
      long f = tier_tok_long(toks, ntok, &pos);
      if (d == -2 || f == -2) return -1;
      if (!tier_slot_ok(c, d) || f < 0 || f >= 256) return -1;
      /* collect args (may include -1 erased dummies) */
      long args[64];
      int nargs = 0;
      while (pos < ntok && toks[pos].kind == 2) {
        if (nargs >= 64) return -1;
        long v = tier_tok_long(toks, ntok, &pos);
        if (v == -2 && strcmp(toks[pos - 1].text, "-1")) return -1;
        args[nargs++] = v;
      }
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      /* The slots keep their values: each argument gets a count of its own, and the generic call goes through
       * leanf_apply, which takes every argument it is given and releases the ones the callee only borrows (the
       * lowered functions own some parameters and borrow others). The tier versions only run on small arguments,
       * which need no counting. */
      TEMIT(c, "{extern void leanf_apply(long,LO*,LO*);LO av[%d],_cr=0;\n", nargs > 0 ? nargs : 1);
      for (int i = 0; i < nargs; i++) {
        if (args[i] < 0) {
          TEMIT(c, "av[%d]=1;\n", i);
        } else {
          if (!tier_slot_ok(c, args[i])) return -1;
          TEMIT(c, "av[%d]=s%ld;if(!(av[%d]&1)&&av[%d])leanrt_inc(&av[%d]);\n", i, args[i], i, i, i);
        }
      }
      if (f == c->fn_id) {
        TEMIT(c, "if(!leanf_%ld_tier(&_cr,av))leanf_apply(%ld,&_cr,av);\n", f, f);
      } else {
        TEMIT(c, "if(!leanrt_call_try(%ld,&_cr,av))leanf_apply(%ld,&_cr,av);\n", f, f);
      }
      tier_dec(c, d);
      TEMIT(c, "s%ld=_cr;}\n", d);
    } else if (!strcmp(op, "return")) {
      long d = tier_tok_long(toks, ntok, &pos);
      if (d == -2 || !tier_slot_ok(c, d)) return -1;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      c->has_ret = 1;
      TEMIT(c, "_ret=s%ld;if(!(_ret&1)&&_ret)leanrt_inc(&_ret);goto _cleanup;\n", d);
    } else if (!strcmp(op, "copy")) {
      long d = tier_tok_long(toks, ntok, &pos);
      long s0 = tier_tok_long(toks, ntok, &pos);
      if (d == -2 || s0 == -2 || !tier_slot_ok(c, d) || !tier_slot_ok(c, s0)) return -1;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      if (d != s0) {
        tier_dec(c, d);
        TEMIT(c, "s%ld=s%ld;if(!(s%ld&1)&&s%ld){LO _t=s%ld;leanrt_inc(&_t);}\n", d, s0, d, d, d);
      }
    } else if (!strcmp(op, "inc")) {
      long d = tier_tok_long(toks, ntok, &pos);
      if (d == -2 || !tier_slot_ok(c, d)) return -1;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      TEMIT(c, "if(!(s%ld&1)&&s%ld){LO _t=s%ld;leanrt_inc(&_t);}\n", d, d, d);
    } else if (!strcmp(op, "dec")) {
      long d = tier_tok_long(toks, ntok, &pos);
      if (d == -2 || !tier_slot_ok(c, d)) return -1;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      TEMIT(c, "if(!(s%ld&1)&&s%ld){LO _t=s%ld;leanrt_dec(&_t);s%ld=_t;}\n", d, d, d, d);
    } else if (!strcmp(op, "if")) {
      long cond = tier_tok_long(toks, ntok, &pos);
      if (cond == -2 || !tier_slot_ok(c, cond)) return -1;
      /* (if C (then T...) [(else E...)]). Match generic semantics: trap on
       * non-small conditions (the generic emits an unreachable guard). */
      TEMIT(c, "{if(!(s%ld&1))leanrt_panic(\"tier: non-small if\");if(s%ld>>1){\n", cond, cond);
      pos = tier_emit_branch(c, toks, ntok, pos, "then");
      if (pos < 0) return -1;
      if (pos < ntok && toks[pos].kind == 0) {
        /* peek (else ...): check without consuming */
        int save = pos + 1;
        if (save < ntok && toks[save].kind == 2 && !strcmp(toks[save].text, "else")) {
          TEMIT(c, "}else{\n");
          pos = tier_emit_branch(c, toks, ntok, pos, "else");
          if (pos < 0) return -1;
        }
      }
      TEMIT(c, "}}\n");
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
    } else if (!strcmp(op, "switch")) {
      long v = tier_tok_long(toks, ntok, &pos);
      if (v == -2 || !tier_slot_ok(c, v)) return -1;
      /* (switch V (body (case (const long K) OPS...)... [(default OPS...)])).
       * C switch with fallthrough (no breaks), matching the dump's C semantics.
       * Tag-guarded like the generic path (non-small scrutinee traps). */
      if (tier_expect(toks, ntok, &pos, 0) < 0) return -1; /* (body */
      if (pos >= ntok || toks[pos].kind != 2 || strcmp(toks[pos].text, "body")) return -1;
      pos++;
      TEMIT(c, "{long sv;if(!(s%ld&1))leanrt_panic(\"tier: non-small switch\");sv=(long)(s%ld>>1);\n", v, v);
      TEMIT(c, "switch(sv){\n");
      c->sw_depth++;
      while (pos < ntok && toks[pos].kind == 0) {
        pos++; /* '(' */
        if (pos >= ntok || toks[pos].kind != 2) {
          c->sw_depth--;
          return -1;
        }
        if (!strcmp(toks[pos].text, "case")) {
          pos++;
          /* K is (const long K) */
          if (tier_expect(toks, ntok, &pos, 0) < 0) {
            c->sw_depth--;
            return -1;
          }
          if (pos >= ntok || toks[pos].kind != 2 || strcmp(toks[pos].text, "const")) {
            c->sw_depth--;
            return -1;
          }
          pos++;
          if (pos >= ntok || toks[pos].kind != 2 || strcmp(toks[pos].text, "long")) {
            c->sw_depth--;
            return -1;
          }
          pos++;
          long kv = tier_tok_long(toks, ntok, &pos);
          if (kv == -2) {
            c->sw_depth--;
            return -1;
          }
          if (tier_expect(toks, ntok, &pos, 1) < 0) {
            c->sw_depth--;
            return -1;
          }
          TEMIT(c, "case %ld:{\n", kv);
          pos = tier_emit_ops(c, toks, ntok, pos);
          if (pos < 0) {
            c->sw_depth--;
            return -1;
          }
          TEMIT(c, "}\n");
        } else if (!strcmp(toks[pos].text, "default")) {
          pos++;
          TEMIT(c, "default:{\n");
          pos = tier_emit_ops(c, toks, ntok, pos);
          if (pos < 0) {
            c->sw_depth--;
            return -1;
          }
          TEMIT(c, "}\n");
        } else {
          c->sw_depth--;
          return -1;
        }
      }
      c->sw_depth--;
      TEMIT(c, "}}\n");
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1; /* ) body */
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1; /* ) switch */
    } else if (!strcmp(op, "loop")) {
      /* (loop (body B...) (step S...)) -> head:{B} step:{S} goto head.
       * continue jumps to step (runs step, then loops), like the generic path. */
      if (c->loop_depth >= 16) return -1;
      int my = c->lab++;
      c->loop_exit[c->loop_depth] = my;
      c->loop_step[c->loop_depth] = my;
      c->loop_depth++;
      TEMIT(c, "head_%d:{\n", my);
      pos = tier_emit_branch(c, toks, ntok, pos, "body");
      if (pos < 0) {
        c->loop_depth--;
        return -1;
      }
      TEMIT(c, "}\nstep_%d:{\n", my);
      pos = tier_emit_branch(c, toks, ntok, pos, "step");
      if (pos < 0) {
        c->loop_depth--;
        return -1;
      }
      TEMIT(c, "}\ngoto head_%d;\nexit_%d:;\n", my, my);
      c->loop_depth--;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
    } else if (!strcmp(op, "goto")) {
      long l = tier_tok_long(toks, ntok, &pos);
      if (l == -2) return -1;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      TEMIT(c, "goto l_%ld;\n", l);
    } else if (!strcmp(op, "label")) {
      long l = tier_tok_long(toks, ntok, &pos);
      if (l == -2) return -1;
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      TEMIT(c, "l_%ld:;\n", l);
    } else if (!strcmp(op, "break")) {
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      /* In a C switch: C break (exits switch). Else: exit innermost loop. */
      if (c->sw_depth > 0) {
        TEMIT(c, "break;\n");
      } else {
        if (c->loop_depth <= 0) return -1;
        TEMIT(c, "goto exit_%d;\n", c->loop_exit[c->loop_depth - 1]);
      }
    } else if (!strcmp(op, "continue")) {
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      /* Runs step first (generic semantics), so jump to step, not head. */
      if (c->loop_depth <= 0) return -1;
      TEMIT(c, "goto step_%d;\n", c->loop_step[c->loop_depth - 1]);
    } else if (!strcmp(op, "unreachable")) {
      /* Traps like the generic path (fires only on broken invariants). */
      if (tier_expect(toks, ntok, &pos, 1) < 0) return -1;
      TEMIT(c, "leanrt_panic(\"tier: unreachable\");\n");
    } else {
      /* pap/apply/extern/ctor/proj/ctag/str/world/tagof: refuse. */
      return -1;
    }
    if (c->failed) return -1;
  }
  return pos;
}

/* Emit a named branch: (NAME OPS...) — consumes through the closing paren. */
static int tier_emit_branch(TierCtx *c, TierTok *toks, int ntok, int pos, const char *name) {
  if (tier_expect(toks, ntok, &pos, 0) < 0) return -1;
  if (pos >= ntok || toks[pos].kind != 2 || strcmp(toks[pos].text, name)) return -1;
  pos++;
  pos = tier_emit_ops(c, toks, ntok, pos);
  return pos;
}

static int tier_gen(const char *ops, long fn_id, char *src, size_t cap) {
  long nparam = 0, nlocal = 0;
  if (sscanf(ops, "%ld %ld", &nparam, &nlocal) != 2) return -1;
  const char *body = strchr(ops, '\n');
  if (!body) return -1;
  body++;
  size_t n = 0;
#define EMIT(...)                                                                                             \
  do {                                                                                                        \
    int w = snprintf(src + n, n < cap ? cap - n : 0, __VA_ARGS__);                                             \
    if (w < 0 || n + (size_t)w >= cap) return -1;                                                             \
    n += (size_t)w;                                                                                           \
  } while (0)
  EMIT("#include <stdint.h>\ntypedef uint64_t LO;\n");
  EMIT("extern void leanrt_inc(LO*);extern void leanrt_dec(LO*);\n");
  EMIT("extern void leanrt_nat_add(LO*,LO*,LO*);\nextern void leanrt_nat_sub(LO*,LO*,LO*);\n");
  EMIT("extern void leanrt_nat_mul(LO*,LO*,LO*);\nextern void leanrt_nat_div(LO*,LO*,LO*);\n");
  EMIT("extern void leanrt_nat_mod(LO*,LO*,LO*);\nextern void leanrt_nat_eq(LO*,LO*,LO*);\n");
  EMIT("extern void leanrt_nat_lt(LO*,LO*,LO*);\nextern void leanrt_panic(const char*);\n");
  EMIT("extern int leanrt_call_try(long,LO*,LO*);\n");
  EMIT("int leanf_%ld_tier(LO*d,LO*g){\n", fn_id);
  long nslot = nlocal > 0 ? nlocal : 1;
  EMIT("LO ");
  for (long i = 0; i < nslot; i++) EMIT("%ss%ld=0", i ? "," : "", i);
  EMIT(",_ret=0;\n");
  // Entry guard: all params small-Nat, else miss to generic. This also means
  // entry copies need no incs (smalls); bignums allocated mid-tier are owned
  // by their slots and released by dec-before-write/exit decs.
  for (long i = 0; i < nparam; i++) {
    EMIT("if(!(g[%ld]&1))return 0;s%ld=g[%ld];\n", i, i, i);
  }
  TierTok toks[4096];
  int ntok = tier_lex(body, toks, 4096);
  if (ntok < 0) return -1;
  TierCtx ctx;
  ctx.src = src; ctx.cap = cap; ctx.n = n;
  ctx.nlocal = nlocal; ctx.fn_id = fn_id; ctx.lab = 0; ctx.failed = 0; ctx.has_ret = 0;
  ctx.loop_depth = 0; ctx.sw_depth = 0;
  int end = tier_emit_ops(&ctx, toks, ntok, 0);
  if (end < 0 || ctx.failed) return -1;
  n = ctx.n;
  if (ctx.has_ret) {
    EMIT("_cleanup:\n");
    for (long i = 0; i < nlocal; i++) EMIT("if(!(s%ld&1)&&s%ld){LO _t=s%ld;leanrt_dec(&_t);}\n", i, i, i);
    EMIT("*d=_ret;return 1;\n");
  } else {
    EMIT("return 0;\n");
  }
  EMIT("}\n");
  return (int)n;
#undef EMIT
}

static int tier_compile(long fn_id) {
  const char *ops = g_tier[fn_id].ops;
  if (!ops) return -1;
  char src[131072];
  if (tier_gen(ops, fn_id, src, sizeof src) < 0) return -1;
  char hex[33];
  tier_hash(src, hex);
  const char *tmp = getenv("TMPDIR");
  char dir[512], cfile[560], sofile[560], logfile[560];
  snprintf(dir, sizeof dir, "%s/lean-tier-%u", tmp && *tmp ? tmp : "/tmp", (unsigned)getuid());
  if (tier_mkdirp(dir) != 0) return -1;
  snprintf(cfile, sizeof cfile, "%s/t-%s.c", dir, hex);
  snprintf(sofile, sizeof sofile, "%s/t-%s.so", dir, hex);
  snprintf(logfile, sizeof logfile, "%s/t-%s.log", dir, hex);
  struct stat st;
  void *h = NULL;
  tier_fn_t fn = NULL;
  const char *sym = NULL;
  char symbuf[64];
  snprintf(symbuf, sizeof symbuf, "leanf_%ld_tier", fn_id);
  sym = symbuf;
  if (stat(sofile, &st) == 0) {
    const char *e = NULL;
    h = dlopen(sofile, RTLD_NOW | RTLD_LOCAL);
    if (h) fn = (tier_fn_t)dlsym(h, sym);
    if (!fn) {
      if (h) dlclose(h);
      h = NULL;
      e = dlerror();
      (void)e;
    } else {
      g_tier_cache_hits++;
    }
  }
  if (!fn) {
    FILE *f = fopen(cfile, "wb");
    if (!f) return -1;
    size_t w = fwrite(src, 1, strlen(src), f);
    fclose(f);
    if (w != strlen(src)) return -1;
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
      int fd = open(logfile, O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd >= 0) {
        dup2(fd, 1);
        dup2(fd, 2);
      }
      execlp("cc", "cc", "-O2", "-shared", "-fPIC", "-o", sofile, cfile, (char *)NULL);
      _exit(127);
    }
    int ws = 0;
    while (waitpid(pid, &ws, 0) < 0 && errno == EINTR) {
    }
    if (!WIFEXITED(ws) || WEXITSTATUS(ws) != 0) {
      g_tier_aborts++;
      return -1;
    }
    h = dlopen(sofile, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
      g_tier_aborts++;
      return -1;
    }
    fn = (tier_fn_t)dlsym(h, sym);
    if (!fn) {
      dlclose(h);
      g_tier_aborts++;
      return -1;
    }
    g_tier_compiled++;
  }
  if (g_tier[fn_id].nvers >= LEAN_TIER_MAXVERS) {
    dlclose(h);
    return -1;
  }
  g_tier[fn_id].vers[g_tier[fn_id].nvers] = fn;
  g_tier[fn_id].handles[g_tier[fn_id].nvers] = h;
  g_tier[fn_id].nvers++;
  return 0;
}

/* Registers the stats line once, on the first tier entry (hot or cold). */
/* Arms the stats line and caches the threshold, once. g_tier_armed is what leanrt_call_try tests per call. */
static int g_tier_armed = 0;
static void tier_arm_stats(void) {
  if (g_tier_armed) return;
  g_tier_armed = 1;
  for (int i = 0; i < LEAN_TIER_MAXFNS; i++)
    leanrt_tier_hot_at[i] = tier_enabled() ? tier_threshold() : (long)0x7fffffffffffffffLL;
  atexit(tier_stats);
  tier_threshold();  // fills g_tier_threshold_cache, which leanrt_call_try reads directly
}

int leanrt_tier_try(long fn_id, LO *dst, LO *argv) {
  tier_arm_stats();
  if (fn_id < 0 || fn_id >= LEAN_TIER_MAXFNS) return 0;
  /* Common case on every boxed call: no version yet and not hot. Test that before the enable check. */
  if (g_tier[fn_id].nvers == 0 && leanrt_tier_calls[fn_id] < tier_threshold()) return 0;
  if (!tier_enabled()) return 0;
  if (g_tier[fn_id].nvers == 0) {
    if (g_tier[fn_id].rejects >= 3) return 0;  // dead, mirrors kMaxRejects
    if (tier_compile(fn_id) != 0) {
      g_tier[fn_id].rejects++;
      leanrt_tier_calls[fn_id] = 0;
      if (g_tier[fn_id].rejects >= 3) leanrt_tier_hot_at[fn_id] = (long)0x7fffffffffffffffLL;  /* dead: never hot again */
      return 0;
    }
  }
  for (int v = 0; v < g_tier[fn_id].nvers; v++) {
    int r = g_tier[fn_id].vers[v](dst, argv);
    if (r) return 1;
  }
  g_tier_guard_misses++;
  return 0;
}

/* A boxed call whose inline count reached the threshold: arm the threshold, then try the tier (no count here). */
int leanrt_hot_try(long fn_id, LO *dst, LO *argv) {
  if (__builtin_expect(!g_tier_armed, 0)) tier_arm_stats();
  if ((unsigned long)fn_id >= LEAN_TIER_MAXFNS) return 0;
  if (g_tier[fn_id].nvers == 0 && g_tier[fn_id].rejects >= 3) return 0;
  return leanrt_tier_try(fn_id, dst, argv);
}

/* One call per boxed call from the lowered IR: count it, then try the tier. Same result as
 * leanrt_note_call followed by leanrt_tier_try, with one call crossing into the runtime. */
int leanrt_call_try(long fn_id, LO *dst, LO *argv) {
  if (__builtin_expect(!g_tier_armed, 0)) tier_arm_stats();
  if ((unsigned long)fn_id >= LEAN_TIER_MAXFNS) return 0;
  if (++leanrt_tier_calls[fn_id] < g_tier_threshold_cache && g_tier[fn_id].nvers == 0) return 0;  /* cold: one compare */
  /* Dead functions (three rejections, kMaxRejects) are refused in tier_try too; the check is kept here so a
   * dead function that is past the threshold does not reach the tier. */
  if (g_tier[fn_id].nvers == 0 && g_tier[fn_id].rejects >= 3) return 0;
  return leanrt_tier_try(fn_id, dst, argv);
}
#else /* LEANRT_PORTABLE */
/* No tier in a portable build: it compiles C at run time (fork, exec, dlopen). The lowering does not emit the
 * counters either (LEAN_PATHB_PORTABLE); these are what is left of the interface. */
lrt_word leanrt_tier_calls[256];
lrt_word leanrt_tier_hot_at[256];
static int tier_enabled(void) { return 0; }
void leanrt_register_ops(lrt_word fn_id, const char *ops) { (void)fn_id; (void)ops; }
void leanrt_note_call(lrt_word fn_id) { (void)fn_id; }
int leanrt_tier_try(lrt_word fn_id, LO *dst, LO *argv) { (void)fn_id; (void)dst; (void)argv; return 0; }
int leanrt_hot_try(lrt_word fn_id, LO *dst, LO *argv) { (void)fn_id; (void)dst; (void)argv; return 0; }
int leanrt_call_try(lrt_word fn_id, LO *dst, LO *argv) { (void)fn_id; (void)dst; (void)argv; return 0; }
#endif /* LEANRT_PORTABLE */

/* By-value entry points for the lowering (M2): the value travels in and out as a word, so the lowered frame's
 * slots are only loaded and stored and their addresses do not escape. Each one is the pointer form on a local
 * copy, so the semantics and the RC are exactly those of the pointer forms. */
LO leanrt_nat_add_v(LO a, LO b) { LO d; leanrt_nat_add(&d, &a, &b); return d; }
LO leanrt_nat_sub_v(LO a, LO b) { LO d; leanrt_nat_sub(&d, &a, &b); return d; }
LO leanrt_nat_mul_v(LO a, LO b) { LO d; leanrt_nat_mul(&d, &a, &b); return d; }
LO leanrt_nat_div_v(LO a, LO b) { LO d; leanrt_nat_div(&d, &a, &b); return d; }
LO leanrt_nat_mod_v(LO a, LO b) { LO d; leanrt_nat_mod(&d, &a, &b); return d; }

/* Extern-convention wrappers (dst, argv) for the Nat operations, the targets of an arithmetic instance used as a closure. */
void leanrt_nat_add_w(LO *dst, LO *argv) { leanrt_nat_add(dst, &argv[0], &argv[1]); }
void leanrt_nat_sub_w(LO *dst, LO *argv) { leanrt_nat_sub(dst, &argv[0], &argv[1]); }
void leanrt_nat_mul_w(LO *dst, LO *argv) { leanrt_nat_mul(dst, &argv[0], &argv[1]); }
void leanrt_nat_div_w(LO *dst, LO *argv) { leanrt_nat_div(dst, &argv[0], &argv[1]); }
void leanrt_nat_mod_w(LO *dst, LO *argv) { leanrt_nat_mod(dst, &argv[0], &argv[1]); }
LO leanrt_nat_eq_v(LO a, LO b) { LO d; leanrt_nat_eq(&d, &a, &b); return d; }
LO leanrt_nat_lt_v(LO a, LO b) { LO d; leanrt_nat_lt(&d, &a, &b); return d; }
/* An uninitialized constructor cell for n fields (1..4), when the inline pop finds the free list empty: the lowered
 * code writes the header and the fields itself. */
LO leanrt_ctor_cell_v(lrt_word n) { return (LO)(uintptr_t)ctor_cell(n); }
LO leanrt_ctor1_v(lrt_word tag, LO a) { LO d; leanrt_ctor1(&d, tag, &a); return d; }
LO leanrt_ctor2_v(lrt_word tag, LO a, LO b) { LO d; leanrt_ctor2(&d, tag, &a, &b); return d; }
LO leanrt_ctor3_v(lrt_word tag, LO a, LO b, LO c) { LO d; leanrt_ctor3(&d, tag, &a, &b, &c); return d; }
LO leanrt_ctor4_v(lrt_word tag, LO a, LO b, LO c, LO e) { LO d; leanrt_ctor4(&d, tag, &a, &b, &c, &e); return d; }
LO leanrt_cfield_v(LO src, lrt_word i) { LO d; leanrt_cfield(&d, &src, i); return d; }
LO leanrt_ctag_v(LO src) { LO d; leanrt_ctag(&d, &src); return d; }
void leanrt_free_heap_v(LO v) { free_obj(v); }
/* An exclusive constructor dropped after projections (lean_lower's deferred projection counts): the fields in keep
 * (bit i for field i) were projected without an inc, so their references move to the projections; the others are
 * released, and the cell goes back to its pool. */
static __attribute__((noinline)) void ctor_free_keep_slow(LO v, lrt_word keep);
/* The usual case first, as a leaf: every field was taken (keep covers them) and the cell is pooled. */
void leanrt_ctor_free_keep_v(LO v, lrt_word keep) {
  Ctor *c = (Ctor *)(uintptr_t)v;
  unsigned long nf = c->h.nfields;
  if (nf - 1 < CELL_MAX_SLOTS && (keep & ((1L << nf) - 1)) == (1L << nf) - 1) {
    cell_free_in(&leanrt_pool_ctor[nf], &g_class_ctor[nf], c);
    return;
  }
  ctor_free_keep_slow(v, keep);
}
static void ctor_free_keep_slow(LO v, lrt_word keep) {
  Ctor *c = (Ctor *)(uintptr_t)v;
  lrt_word nf = c->h.nfields;
  if (nf > 62 || (keep & ((1L << nf) - 1)) != (1L << nf) - 1) {  /* usually every field was projected */
    for (lrt_word i = 0; i < nf; i++) {
      if (i < 63 && (keep >> i) & 1) continue;
      LO f = c->fields[i];
      if (LEANRT_IS_HEAP(f) && nfc_rc_release(&hdr_of(f)->rc)) free_obj(f);
    }
  }
  size_t sl = nf > 0 ? (size_t)nf : 1;
  if (sl <= CELL_MAX_SLOTS) cell_free_in(&leanrt_pool_ctor[sl], &g_class_ctor[sl], c);
  else free(c);
}
void leanrt_inc_v(LO v) { leanrt_inc(&v); }
void leanrt_dec_v(LO v) { leanrt_dec(&v); }
