/*
 * wrela_ffi_shim.c — Thread-safe zero-copy C-FFI shim for in-process Lean 4 Wrela compiler.
 *
 * Initializes the Lean 4 runtime + WrelaFfi module tree exactly once via
 * pthread_once(), serializes FFI calls via pthread_mutex_t, passes raw byte
 * buffers directly to Lean ByteArray/String without hex encoding, and unpacks
 * Lean's (String × ByteArray × String) results directly into C heap buffers
 * with zero hex encoding or WGSL JSON escaping overhead.
 */
#include <lean/lean.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

extern void lean_initialize_runtime_module(void);
extern lean_object *initialize_wrelaSpec_WrelaFfi(uint8_t builtin);

/* Lean @[export] entrypoints from spec/WrelaFfi.lean */
extern lean_object *wrela_ffi_compile_raw(
    lean_object *source,
    lean_object *trace_str,
    uint8_t strict_prod,
    lean_object *hot_kernels_csv,
    lean_object *entry_fn,
    lean_object *target_str,
    lean_object *kernel_str,
    uint8_t internal_core_ir);

extern lean_object *wrela_ffi_prove_laws_json(lean_object *source);

extern lean_object *wrela_ffi_check_law_cert_json(
    lean_object *source,
    lean_object *law_name,
    lean_object *cert_str);

extern lean_object *wrela_ffi_lower_adjoint_raw(
    lean_object *source,
    lean_object *loss_probe);

extern lean_object *wrela_ffi_eval_decl_json(
    lean_object *source,
    lean_object *state_bytes,
    lean_object *input_bytes,
    uint32_t ticks);

extern lean_object *wrela_ffi_compile_end_to_end_raw(
    lean_object *source,
    uint8_t strict_prod,
    uint8_t enable_par_wgsl,
    uint8_t enable_simd);

typedef struct {
    char *meta_json;
    size_t meta_len;
    uint8_t *wasm_bytes;
    size_t wasm_len;
    char *wgsl_text;
    size_t wgsl_len;
} WrelaFfiRawResult;

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_ffi_mutex = PTHREAD_MUTEX_INITIALIZER;
static int g_init_ok = 0;

static void wrela_ffi_do_init(void) {
    lean_initialize_runtime_module();
    lean_object *res = initialize_wrelaSpec_WrelaFfi(1 /* builtin */);
    if (lean_io_result_is_ok(res)) {
        lean_dec_ref(res);
        lean_io_mark_end_initialization();
        g_init_ok = 1;
    } else {
        lean_dec_ref(res);
        g_init_ok = 0;
    }
}

static int wrela_ffi_ensure_init(void) {
    pthread_once(&g_init_once, wrela_ffi_do_init);
    return g_init_ok;
}

static lean_object *mk_lean_byte_array(const uint8_t *data, size_t len) {
    lean_object *arr = lean_alloc_sarray(1, len, len);
    if (len > 0 && data != NULL) {
        memcpy(lean_sarray_cptr(arr), data, len);
    }
    return arr;
}

static lean_object *mk_lean_string_opt(const char *s, size_t len) {
    if (s == NULL || len == 0) {
        return lean_mk_string_from_bytes("", 0);
    }
    return lean_mk_string_from_bytes(s, len);
}

static char *dup_lean_string_borrow(lean_object *s, size_t *out_len) {
    if (s == NULL) {
        if (out_len) *out_len = 0;
        return NULL;
    }
    const char *cstr = lean_string_cstr(s);
    size_t sz = lean_string_size(s);
    size_t byte_len = (sz > 0) ? (sz - 1) : 0;
    char *out = (char *)malloc(byte_len + 1);
    if (out != NULL) {
        if (byte_len > 0) {
            memcpy(out, cstr, byte_len);
        }
        out[byte_len] = '\0';
        if (out_len) *out_len = byte_len;
    } else if (out_len) {
        *out_len = 0;
    }
    return out;
}

static char *dup_and_dec_lean_string(lean_object *s) {
    char *out = dup_lean_string_borrow(s, NULL);
    if (s != NULL) {
        lean_dec(s);
    }
    return out;
}

static int unpack_triple_and_dec(lean_object *triple, WrelaFfiRawResult *out) {
    memset(out, 0, sizeof(*out));
    if (triple == NULL) {
        return 0;
    }
    lean_object *meta_obj = lean_ctor_get(triple, 0);
    lean_object *rest_obj = lean_ctor_get(triple, 1);
    lean_object *wasm_obj = lean_ctor_get(rest_obj, 0);
    lean_object *wgsl_obj = lean_ctor_get(rest_obj, 1);

    out->meta_json = dup_lean_string_borrow(meta_obj, &out->meta_len);
    size_t wlen = lean_sarray_size(wasm_obj);
    if (wlen > 0) {
        out->wasm_bytes = (uint8_t *)malloc(wlen);
        if (out->wasm_bytes != NULL) {
            memcpy(out->wasm_bytes, lean_sarray_cptr(wasm_obj), wlen);
            out->wasm_len = wlen;
        }
    }
    out->wgsl_text = dup_lean_string_borrow(wgsl_obj, &out->wgsl_len);
    lean_dec(triple);
    return (out->meta_json != NULL) ? 1 : 0;
}

int wrela_ffi_init(void) {
    pthread_mutex_lock(&g_ffi_mutex);
    int ok = wrela_ffi_ensure_init();
    pthread_mutex_unlock(&g_ffi_mutex);
    return ok;
}

void wrela_ffi_free_str(char *ptr) {
    free(ptr);
}

void wrela_ffi_free_raw_result(WrelaFfiRawResult *res) {
    if (res == NULL) return;
    free(res->meta_json);
    free(res->wasm_bytes);
    free(res->wgsl_text);
    memset(res, 0, sizeof(*res));
}

int wrela_c_compile_raw(
    const uint8_t *src_ptr, size_t src_len,
    const char *trace_ptr, size_t trace_len,
    uint8_t strict_prod,
    const char *hot_ptr, size_t hot_len,
    const char *entry_ptr, size_t entry_len,
    const char *target_ptr, size_t target_len,
    const char *kernel_ptr, size_t kernel_len,
    uint8_t internal_core_ir,
    WrelaFfiRawResult *out) {
    if (out == NULL) return 0;
    pthread_mutex_lock(&g_ffi_mutex);
    if (!wrela_ffi_ensure_init()) {
        pthread_mutex_unlock(&g_ffi_mutex);
        memset(out, 0, sizeof(*out));
        return 0;
    }
    lean_object *triple = wrela_ffi_compile_raw(
        mk_lean_byte_array(src_ptr, src_len),
        mk_lean_string_opt(trace_ptr, trace_len),
        strict_prod,
        mk_lean_string_opt(hot_ptr, hot_len),
        mk_lean_string_opt(entry_ptr, entry_len),
        mk_lean_string_opt(target_ptr, target_len),
        mk_lean_string_opt(kernel_ptr, kernel_len),
        internal_core_ir);
    int ok = unpack_triple_and_dec(triple, out);
    pthread_mutex_unlock(&g_ffi_mutex);
    return ok;
}

char *wrela_c_prove_laws_json(const uint8_t *src_ptr, size_t src_len) {
    pthread_mutex_lock(&g_ffi_mutex);
    if (!wrela_ffi_ensure_init()) {
        pthread_mutex_unlock(&g_ffi_mutex);
        return NULL;
    }
    lean_object *res = wrela_ffi_prove_laws_json(
        mk_lean_byte_array(src_ptr, src_len));
    char *out = dup_and_dec_lean_string(res);
    pthread_mutex_unlock(&g_ffi_mutex);
    return out;
}

char *wrela_c_check_law_cert_json(
    const uint8_t *src_ptr, size_t src_len,
    const char *law_ptr, size_t law_len,
    const char *cert_ptr, size_t cert_len) {
    pthread_mutex_lock(&g_ffi_mutex);
    if (!wrela_ffi_ensure_init()) {
        pthread_mutex_unlock(&g_ffi_mutex);
        return NULL;
    }
    lean_object *res = wrela_ffi_check_law_cert_json(
        mk_lean_byte_array(src_ptr, src_len),
        mk_lean_string_opt(law_ptr, law_len),
        mk_lean_string_opt(cert_ptr, cert_len));
    char *out = dup_and_dec_lean_string(res);
    pthread_mutex_unlock(&g_ffi_mutex);
    return out;
}

int wrela_c_lower_adjoint_raw(
    const uint8_t *src_ptr, size_t src_len,
    const char *loss_ptr, size_t loss_len,
    WrelaFfiRawResult *out) {
    if (out == NULL) return 0;
    pthread_mutex_lock(&g_ffi_mutex);
    if (!wrela_ffi_ensure_init()) {
        pthread_mutex_unlock(&g_ffi_mutex);
        memset(out, 0, sizeof(*out));
        return 0;
    }
    lean_object *triple = wrela_ffi_lower_adjoint_raw(
        mk_lean_byte_array(src_ptr, src_len),
        mk_lean_string_opt(loss_ptr, loss_len));
    int ok = unpack_triple_and_dec(triple, out);
    pthread_mutex_unlock(&g_ffi_mutex);
    return ok;
}

char *wrela_c_eval_decl_json(
    const uint8_t *src_ptr, size_t src_len,
    const uint8_t *state_ptr, size_t state_len,
    const uint8_t *input_ptr, size_t input_len,
    uint32_t ticks) {
    pthread_mutex_lock(&g_ffi_mutex);
    if (!wrela_ffi_ensure_init()) {
        pthread_mutex_unlock(&g_ffi_mutex);
        return NULL;
    }
    lean_object *res = wrela_ffi_eval_decl_json(
        mk_lean_byte_array(src_ptr, src_len),
        mk_lean_byte_array(state_ptr, state_len),
        mk_lean_byte_array(input_ptr, input_len),
        ticks);
    char *out = dup_and_dec_lean_string(res);
    pthread_mutex_unlock(&g_ffi_mutex);
    return out;
}

int wrela_c_compile_end_to_end_raw(
    const uint8_t *src_ptr, size_t src_len,
    uint8_t strict_prod,
    uint8_t enable_par_wgsl,
    uint8_t enable_simd,
    WrelaFfiRawResult *out) {
    if (out == NULL) return 0;
    pthread_mutex_lock(&g_ffi_mutex);
    if (!wrela_ffi_ensure_init()) {
        pthread_mutex_unlock(&g_ffi_mutex);
        memset(out, 0, sizeof(*out));
        return 0;
    }
    lean_object *triple = wrela_ffi_compile_end_to_end_raw(
        mk_lean_byte_array(src_ptr, src_len),
        strict_prod,
        enable_par_wgsl,
        enable_simd);
    int ok = unpack_triple_and_dec(triple, out);
    pthread_mutex_unlock(&g_ffi_mutex);
    return ok;
}
