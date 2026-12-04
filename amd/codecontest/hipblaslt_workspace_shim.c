/* An experiment, not a fix: caps the workspace TransformerEngine lets hipBLASLt's algorithm heuristic use.
 *
 * Fault 1 (plan/amd-support/design.md, 10.1): on ROCm 10.0 hipBLASLt's heuristic offers, for some bf16 shapes, an
 * algorithm that then fails in hipblasLtMatmul. AMD's open issue (ROCm/rocm-libraries#15320) says the failure goes
 * away when the heuristic is given a workspace limit of 8 MiB or less. TransformerEngine has no setting for the
 * limit, so this library, preloaded, lowers the limit TransformerEngine sets to KIT_HIPBLASLT_MAX_WORKSPACE_BYTES.
 * probe_fault1.sh is what says whether that helps.
 *
 * Only calls made from TransformerEngine's own library are changed; PyTorch sets a limit of its own (76 MiB) for its
 * matrix multiplies, and those calls are passed on untouched. A preloaded library sits in front of hipBLASLt for
 * every caller in the process, so it has to find the real function even in a process that has not loaded
 * TransformerEngine (a vLLM worker): there hipBLASLt is not in the global scope and dlsym(RTLD_NEXT) finds nothing.
 * The first version called that null pointer, and a vLLM worker died at start (the first smoke run, 2026-11-22).
 *
 *   gcc -shared -fPIC -O2 -o /root/amd-milestones/hipblaslt_workspace_shim.so hipblaslt_workspace_shim.c -ldl
 *   LD_PRELOAD=/root/amd-milestones/hipblaslt_workspace_shim.so KIT_HIPBLASLT_MAX_WORKSPACE_BYTES=8388608 python ...
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* hipblasLtMatmulPreferenceAttributes_t: HIPBLASLT_MATMUL_PREF_SEARCH_MODE = 0, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1 */
#define KIT_PREF_MAX_WORKSPACE_BYTES 1

typedef int (*set_attribute_fn)(void *, int, const void *, size_t);

/* Is the code at this address part of TransformerEngine's library (.../transformer_engine/libtransformer_engine.so)? */
static int in_transformer_engine(void *address) {
    Dl_info info;
    return dladdr(address, &info) && info.dli_fname && strstr(info.dli_fname, "transformer_engine") != NULL;
}

/* hipBLASLt's own function: the next one in the search order, or the one of the hipBLASLt already loaded. */
static set_attribute_fn find_real(void) {
    static const char *sonames[] = {"libhipblaslt.so.1", "libhipblaslt.so", NULL};
    set_attribute_fn f = (set_attribute_fn)dlsym(RTLD_NEXT, "hipblasLtMatmulPreferenceSetAttribute");
    for (int i = 0; !f && sonames[i]; i++) {
        void *handle = dlopen(sonames[i], RTLD_LAZY | RTLD_NOLOAD);
        if (handle) f = (set_attribute_fn)dlsym(handle, "hipblasLtMatmulPreferenceSetAttribute");
    }
    if (!f) { fprintf(stderr, "hipblaslt_workspace_shim: hipBLASLt's hipblasLtMatmulPreferenceSetAttribute not found\n"); abort(); }
    return f;
}

int hipblasLtMatmulPreferenceSetAttribute(void *pref, int attr, const void *buf, size_t size) {
    static set_attribute_fn real = NULL;
    static int said = 0;
    if (!real) real = find_real();
    const char *cap = getenv("KIT_HIPBLASLT_MAX_WORKSPACE_BYTES");
    if (cap && attr == KIT_PREF_MAX_WORKSPACE_BYTES && size == sizeof(uint64_t) && in_transformer_engine(__builtin_return_address(0))) {
        uint64_t want = strtoull(cap, NULL, 10);
        uint64_t given = *(const uint64_t *)buf;
        if (!said) { said = 1; fprintf(stderr, "hipblaslt_workspace_shim: TransformerEngine's workspace limit %llu -> %llu bytes\n", (unsigned long long)given, (unsigned long long)(given > want ? want : given)); }
        if (given > want) return real(pref, attr, &want, size);
    }
    return real(pref, attr, buf, size);
}
