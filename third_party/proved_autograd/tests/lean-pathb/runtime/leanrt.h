/* The value and the helpers of the Lean LCNF Path B runtime (tools/lean/lean_lower.cpp lowers to these).
 * An LO is one 64-bit word, Lean-style:
 *   0          UNBOUND (zeroed memory is an unbound slot)
 *   odd        a scalar: (n << 1) | 1 holds a 63-bit Nat n. Bool and Unit are scalars too (0/1, 0).
 *   even, !=0  a pointer to a heap object whose header is {int64 rc, uint16 kind, uint16 nfields, uint32 tag} (the
 *              last two are a constructor's); kind is one of LEANRT_CTOR, LEANRT_CLOSURE, LEANRT_BIGNUM,
 *              LEANRT_STRING, LEANRT_ARRAY (layouts in leanrt.c).
 * The lowering reads and writes slots as plain words: LEANRT_BOX/LEANRT_UNBOX are the only conversions.
 *
 * Int: a non-negative Int is the same word as the Nat with that value (a scalar up to 2^63-1, else a BIGNUM).
 * A negative Int is always a BIGNUM, never a scalar, so scalars stay unsigned: leanrt_print_value prints a
 * scalar as a Nat and a BIGNUM with its sign (GMP mpz, or the int64 in BigNum.i64 without GMP). */
#ifndef NFCXX_LEAN_LEANRT_H
#define NFCXX_LEAN_LEANRT_H

#include <stddef.h>
#include <stdint.h>

typedef uint64_t LO;
/* An integer the lowered code and the runtime pass each other (a count, a tag, a function number): 64 bits on every
 * target, where a C long is not. */
typedef int64_t lrt_word;

#define LEANRT_BOX(n) ((((LO)(n)) << 1) | (LO)1)
#define LEANRT_UNBOX(w) ((int64_t)((LO)(w) >> 1))
#define LEANRT_IS_SCALAR(w) (((LO)(w)) & 1)
#define LEANRT_IS_HEAP(w) ((((LO)(w)) & 1) == 0 && ((LO)(w)) != 0)

/* Heap object kinds (the header's 16-bit kind, at byte 8). */
enum {
  LEANRT_CTOR = 4,
  LEANRT_CLOSURE = 5,
  LEANRT_BIGNUM = 6,
  LEANRT_STRING = 7,
  LEANRT_ARRAY = 8,
  LEANRT_FLOAT = 9
};

/* Largest Nat that fits a scalar: 2^63 - 1 (the same range as the two-word layout had). */
#define LEANRT_SMALL_MAX ((int64_t)0x7FFFFFFFFFFFFFFFLL)

/* The module's code, lowered: leanf_0 runs the module, leanf_K is the K-th LCNF FunDecl.
 * Declared by the driver; defined by the compiled IR, not by leanrt.c. */
void leanf_0(LO *ret, LO *args);

/* RC: every slot holds one owned reference (or UNBOUND); scalars need no counting. leanrt_inc shares
 * (caller keeps its ref, new owner takes one); leanrt_dec releases, freeing heap objects at zero and
 * cascading to their children (the slot is cleared when its object is freed). leanrt_is_exclusive
 * reports rc <= 1 for heap objects. */
void leanrt_inc(LO *o);
void leanrt_dec(LO *o);
/* Heap-only entry points for the inline tag test the lowering emits: the caller has checked the tag
 * (CTOR..STRING) and that the pointer is non-null. */
void leanrt_inc_heap(LO *o);
void leanrt_dec_heap(LO *o);
void leanrt_free_heap(LO *o); /* count already zero (lowering): free and clear */
int leanrt_is_exclusive(LO *o);

/* Closures/pap: uniform function values. leanrt_apply unpacks and tail-calls the per-module leanf_apply
 * switch. Arity mismatch panics, like Lean. */
void leanrt_closure(LO *dst, lrt_word fn_id, lrt_word arity, lrt_word ncap);
void leanrt_capture(LO *dst, lrt_word i, LO *v);
LO leanrt_pap1_v(lrt_word fn_id, lrt_word arity, LO a);
LO leanrt_pap2_v(lrt_word fn_id, lrt_word arity, LO a, LO b);
LO leanrt_pap3_v(lrt_word fn_id, lrt_word arity, LO a, LO b, LO d);
void leanrt_apply(LO *dst, LO *fn, lrt_word nargs, LO *args);
void leanrt_apply_own(LO *dst, LO fn, lrt_word nargs, LO *args);

/* World token + monotonic clock for IO actions. The token is a scalar, unique per call. */
lrt_word leanrt_world_token(void);
void leanrt_io_monomsnow(LO *dst, LO *world);
void leanrt_set_cli_args(int argc, char **argv);
void leanrt_cli_args(LO *dst, LO *argv);
void leanrt_io_main_exit(LO *dst, LO *argv);
void leanrt_char_of_nat(LO *dst, LO *argv);

/* Heap constructors. cstore/capture take ownership (inc + dec of any previous value); freeing cascades
 * to fields. cfield copies a field and incs it. */
void leanrt_ctor(LO *dst, lrt_word tag, lrt_word nfields);
void leanrt_cstore(LO *dst, lrt_word i, LO *v);
void leanrt_cinit(LO *dst, lrt_word i, LO *v); /* fresh field only: right after leanrt_ctor */
/* Fixed-arity constructors: allocate, store the fields from the slots, take their references. */
void leanrt_ctor1(LO *dst, lrt_word tag, LO *a);
void leanrt_ctor2(LO *dst, lrt_word tag, LO *a, LO *b);
void leanrt_ctor3(LO *dst, lrt_word tag, LO *a, LO *b, LO *d);
void leanrt_ctor4(LO *dst, lrt_word tag, LO *a, LO *b, LO *d, LO *e);
void leanrt_cfield(LO *dst, LO *src, lrt_word i);
void leanrt_ctag(LO *dst, LO *src);

/* Nat arithmetic: the scalar fast path is inline in the IR; overflow and bignums call these (GMP). */
void leanrt_nat_add(LO *dst, LO *a, LO *b);
void leanrt_nat_sub(LO *dst, LO *a, LO *b);
void leanrt_nat_mul(LO *dst, LO *a, LO *b);
void leanrt_nat_div(LO *dst, LO *a, LO *b);
void leanrt_nat_mod(LO *dst, LO *a, LO *b);

/* Int arithmetic and comparisons (Int representation above). Extern convention (dst, argv): the arguments are
 * borrowed. lt/eq write box(0) or box(1), like Nat. Results beyond int64 without GMP panic. */
void leanrt_int_add(LO *dst, LO *argv);
void leanrt_int_sub(LO *dst, LO *argv);
void leanrt_int_mul(LO *dst, LO *argv);
void leanrt_int_neg(LO *dst, LO *argv);
void leanrt_int_lt(LO *dst, LO *argv);
void leanrt_int_eq(LO *dst, LO *argv);

/* Strings: immutable heap objects {rc, kind, len, chars...}. Literals copy from the module string table;
 * append concatenates. Extern convention: (dst, argv) with argv[0..] the borrowed args. */
void leanrt_string_lit(LO *dst, const char *bytes, lrt_word len);
void leanrt_string_lit_shared(LO *slot, const char *bytes, lrt_word len);
void leanrt_string_append(LO *dst, LO *argv);
void leanrt_string_push(LO *dst, LO *argv);
void leanrt_string_eq(LO *dst, LO *argv);
void leanrt_string_lt(LO *dst, LO *argv);

/* Bignum payload access for the driver: the mpz behind a BIGNUM value. NULL when GMP is off or the value
 * is not a bignum. */
const void *leanrt_bignum_mpz(const LO *o);

/* IO.print/println for String messages + IO.getEnv + IO.sleep: extern convention (dst, argv). */
void leanrt_io_print(LO *dst, LO *argv);
void leanrt_io_println(LO *dst, LO *argv);
void leanrt_io_getenv(LO *dst, LO *argv);
void leanrt_io_sleep(LO *dst, LO *argv);

/* Comparisons to a 0/1 scalar (inline fast path when both args are scalars). */
void leanrt_nat_eq(LO *dst, LO *a, LO *b);
void leanrt_nat_lt(LO *dst, LO *a, LO *b);

/* Tier dispatch (mirrors lib/ast tier_dispatch): calls go through leanrt_note_call + leanrt_tier_try; a hot
 * function is specialized to C (scalar fast path, entry guards), compiled to a cached .so and dlopen'ed.
 * Guard miss -> 0 -> generic runs. LEANTIER=0 disables; LEANTIER_THRESHOLD sets the call count (default
 * 2000); LEANTIER_STATS=1 prints counters on stderr at exit. */
void leanrt_note_call(lrt_word fn_id);
int leanrt_tier_try(lrt_word fn_id, LO *dst, LO *argv);
int leanrt_call_try(lrt_word fn_id, LO *dst, LO *argv);
int leanrt_hot_try(lrt_word fn_id, LO *dst, LO *argv);
extern lrt_word leanrt_tier_calls[256];
extern lrt_word leanrt_tier_hot_at[256]; /* lowered calls: note_call + tier_try in one call */
void leanrt_register_ops(lrt_word fn_id, const char *ops);

/* Library entry: a module whose entry is `String -> String` can be linked into a host program (no driver).
 * leanrt_call_string runs the entry on the n bytes at `in` and returns the result as a malloc'ed, NUL-terminated
 * string (its length in *out_len when out_len is not NULL); the caller frees it with leanrt_free_string. Calls are
 * serialized, run on a thread with a large stack, and never compile a tier. A panic inside the call does not end
 * the process: the call returns NULL and leanrt_last_panic gives the message.
 * leanrt_lib_arg is the extern the entry wrapper (fun 0) reads its argument through. */
char *leanrt_call_string(const char *in, size_t n, size_t *out_len);
/* The same on the caller's stack, without starting a thread: for many small requests whose recursion is known to be
 * shallow. There is no 512 MiB stack behind it. */
char *leanrt_call_string_here(const char *in, size_t n, size_t *out_len);
void leanrt_free_string(char *s);
const char *leanrt_last_panic(void);
void leanrt_lib_arg(LO *dst, LO *argv);

/* Panic: prints "panic: <msg>" on stderr and exits with 1, like Lean (inside leanrt_call_string: fails the call). */
void leanrt_panic(const char *msg);
/* Print a value as Lean's toString shows it (numbers, strings, #[...] arrays, (tag fields) constructors). */
void leanrt_print_value(LO v);
/* Lean's `panic msg` (panicCore): prints argv[1] on stderr and gives argv[0], the Inhabited default. */
void leanrt_panic_msg(LO *dst, LO *argv);
void leanrt_check_unbound(LO *g, const char *name);
void leanrt_init_frame(LO *loc, lrt_word n);

/* By-value forms for the lowering (leanrt.c, end): a value is one word in and out. */
LO leanrt_nat_add_v(LO a, LO b);
LO leanrt_nat_sub_v(LO a, LO b);
LO leanrt_nat_mul_v(LO a, LO b);
LO leanrt_nat_div_v(LO a, LO b);
LO leanrt_nat_mod_v(LO a, LO b);
LO leanrt_nat_eq_v(LO a, LO b);
LO leanrt_nat_lt_v(LO a, LO b);
LO leanrt_ctor_cell_v(lrt_word n);
LO leanrt_ctor1_v(lrt_word tag, LO a);
LO leanrt_ctor2_v(lrt_word tag, LO a, LO b);
LO leanrt_ctor3_v(lrt_word tag, LO a, LO b, LO c);
LO leanrt_ctor4_v(lrt_word tag, LO a, LO b, LO c, LO e);
LO leanrt_cfield_v(LO src, lrt_word i);
LO leanrt_ctag_v(LO src);
void leanrt_free_heap_v(LO v);
void leanrt_ctor_free_keep_v(LO v, lrt_word keep);

/* The rest of the functions the lowering calls by name ((extern D "leanrt_x" ARGS...) in a dump is a call of
 * leanrt_x(dst, argv); the _v and _w forms take and return words). They are declared here so that a module emitted
 * as C (scripts/lean-pathb-c-emit.rb) calls each one through its own prototype: on a target where an int, a lrt_word
 * and a pointer are not interchangeable in a call (WebAssembly), that is what makes the call well-formed. A function
 * the lowering can name has to be in this header; tests/lean-pathb/portable/run.sh compiles with
 * -Werror=implicit-function-declaration. */
LO leanrt_arr_fget_v(LO arr, LO idx);
LO leanrt_arr_inbounds_v(LO arr, LO idx);
void leanrt_array_any(LO *dst, LO *argv);
void leanrt_array_filter(LO *dst, LO *argv);
void leanrt_array_find_idx(LO *dst, LO *argv);
void leanrt_array_get(LO *dst, LO *argv);
void leanrt_array_get_bang(LO *dst, LO *argv);
void leanrt_array_get_opt(LO *dst, LO *argv);
void leanrt_array_getd(LO *dst, LO *argv);
void leanrt_array_mk_empty(LO *dst, LO *argv);
void leanrt_array_mk(LO *dst, LO *argv);
void leanrt_array_pop(LO *dst, LO *argv);
void leanrt_array_push(LO *dst, LO *argv);
void leanrt_array_set(LO *dst, LO *argv);
void leanrt_array_size(LO *dst, LO *argv);
void leanrt_array_swap(LO *dst, LO *argv);
void leanrt_array_tolist(LO *dst, LO *argv);
void leanrt_char_tostring(LO *dst, LO *argv);
void leanrt_closure_shared(LO *slot, lrt_word fn_id, lrt_word arity);
void leanrt_dec_v(LO v);
void leanrt_fin_ofnat(LO *dst, LO *argv);
void leanrt_float_add(LO *dst, LO *argv);
void leanrt_float_beq(LO *dst, LO *argv);
void leanrt_float_div(LO *dst, LO *argv);
void leanrt_float_floor(LO *dst, LO *argv);
void leanrt_float_fmod(LO *dst, LO *argv);
void leanrt_float_le(LO *dst, LO *argv);
void leanrt_float_lt(LO *dst, LO *argv);
void leanrt_float_mul(LO *dst, LO *argv);
void leanrt_float_neg(LO *dst, LO *argv);
void leanrt_float_ofint(LO *dst, LO *argv);
void leanrt_float_ofnat(LO *dst, LO *argv);
void leanrt_float_ofscientific(LO *dst, LO *argv);
void leanrt_float_pow(LO *dst, LO *argv);
void leanrt_float_sub(LO *dst, LO *argv);
void leanrt_float_tostring(LO *dst, LO *argv);
void leanrt_hashmap_contains(LO *dst, LO *argv);
void leanrt_hashmap_empty(LO *dst, LO *argv);
void leanrt_hashmap_fold(LO *dst, LO *argv);
void leanrt_hashmap_get_d(LO *dst, LO *argv);
void leanrt_hashmap_get_opt(LO *dst, LO *argv);
void leanrt_hashmap_insert(LO *dst, LO *argv);
void leanrt_hashmap_size(LO *dst, LO *argv);
void leanrt_hashmap_tolist(LO *dst, LO *argv);
void leanrt_hashset_contains(LO *dst, LO *argv);
void leanrt_hashset_insert(LO *dst, LO *argv);
void leanrt_inc_v(LO v);
void leanrt_int_ediv(LO *dst, LO *argv);
void leanrt_int_emod(LO *dst, LO *argv);
void leanrt_int_isneg(LO *dst, LO *argv);
void leanrt_int_le(LO *dst, LO *argv);
void leanrt_int_natabs(LO *dst, LO *argv);
void leanrt_int_pow(LO *dst, LO *argv);
void leanrt_int_tonat(LO *dst, LO *argv);
void leanrt_int_tostring(LO *dst, LO *argv);
void leanrt_io_eprintln(LO *dst, LO *argv);
void leanrt_io_read_file(LO *dst, LO *argv);
void leanrt_io_write_file(LO *dst, LO *argv);
void leanrt_list_append(LO *dst, LO *argv);
void leanrt_list_get_bang(LO *dst, LO *argv);
void leanrt_list_get_opt(LO *dst, LO *argv);
void leanrt_list_reverse(LO *dst, LO *argv);
void leanrt_name_eq(LO *dst, LO *argv);
void leanrt_name_prefix(LO *dst, LO *argv);
void leanrt_name_tostring(LO *dst, LO *argv);
void leanrt_nat_add_w(LO *dst, LO *argv);
void leanrt_nat_deceq(LO *dst, LO *argv);
void leanrt_nat_decle(LO *dst, LO *argv);
void leanrt_nat_declt(LO *dst, LO *argv);
void leanrt_nat_div_w(LO *dst, LO *argv);
void leanrt_nat_gcd(LO *dst, LO *argv);
void leanrt_nat_land(LO *dst, LO *argv);
void leanrt_nat_lor(LO *dst, LO *argv);
void leanrt_nat_mod_w(LO *dst, LO *argv);
void leanrt_nat_mul_w(LO *dst, LO *argv);
void leanrt_nat_pow(LO *dst, LO *argv);
void leanrt_nat_shl(LO *dst, LO *argv);
void leanrt_nat_shr(LO *dst, LO *argv);
void leanrt_nat_sub_w(LO *dst, LO *argv);
void leanrt_nat_xor(LO *dst, LO *argv);
void leanrt_string_atend(LO *dst, LO *argv);
void leanrt_string_bytesize(LO *dst, LO *argv);
void leanrt_string_data(LO *dst, LO *argv);
void leanrt_string_drop(LO *dst, LO *argv);
void leanrt_string_extract(LO *dst, LO *argv);
void leanrt_string_get(LO *dst, LO *argv);
void leanrt_string_intercalate(LO *dst, LO *argv);
void leanrt_string_length(LO *dst, LO *argv);
void leanrt_string_next(LO *dst, LO *argv);
void leanrt_string_prev(LO *dst, LO *argv);
void leanrt_string_startswith(LO *dst, LO *argv);
void leanrt_string_toint(LO *dst, LO *argv);
void leanrt_string_tonat(LO *dst, LO *argv);
/* The C functions of Lean's own runtime that its library calls by name (String.Internal.*, String.ofList): all
 * borrow their arguments. */
void leanrt_string_isempty(LO *dst, LO *argv);
void leanrt_string_pushn(LO *dst, LO *argv);
void leanrt_string_posof(LO *dst, LO *argv);
void leanrt_string_offsetofpos(LO *dst, LO *argv);
void leanrt_string_any(LO *dst, LO *argv);
void leanrt_string_foldl(LO *dst, LO *argv);
void leanrt_string_contains(LO *dst, LO *argv);
void leanrt_string_oflist(LO *dst, LO *argv);
void leanrt_string_memcmp(LO *dst, LO *argv);
void leanrt_string_getbyte(LO *dst, LO *argv);
void leanrt_u8_land(LO *dst, LO *argv);
void leanrt_usize_repr(LO *dst, LO *argv);

void leanrt_beq_via(LO *dst, LO *argv);

#endif /* NFCXX_LEAN_LEANRT_H */
