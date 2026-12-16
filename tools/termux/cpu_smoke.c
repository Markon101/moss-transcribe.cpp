#include <stdio.h>
#include <math.h>
#include <sys/auxv.h>
#include "ggml-cpu.h"

int main(void) {
    ggml_cpu_init();
    printf("HWCAP=%lx HWCAP2=%lx ggml NEON=%d DOT=%d I8MM=%d\n",
           getauxval(AT_HWCAP), getauxval(AT_HWCAP2), ggml_cpu_has_neon(),
           ggml_cpu_has_dotprod(), ggml_cpu_has_matmul_int8());
    struct ggml_context *ctx = ggml_init((struct ggml_init_params){16 << 20, NULL, false});
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 128, 4);
    struct ggml_tensor *x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    float ones[512];
    for (int i = 0; i < 512; ++i) ones[i] = 1;
    ggml_quantize_chunk(GGML_TYPE_Q4_0, ones, w->data, 0, 4, 128, NULL);
    ggml_set_f32(x, 1);
    struct ggml_tensor *y = ggml_mul_mat(ctx, w, x);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) return 1;
    for (int i = 0; i < 4; ++i) {
        float value = ggml_get_f32_1d(y, i);
        printf("row %d = %f\n", i, value);
        if (!isfinite(value) || fabsf(value - 128) > 0.2f) return 2;
    }
    ggml_free(ctx);
    return 0;
}
