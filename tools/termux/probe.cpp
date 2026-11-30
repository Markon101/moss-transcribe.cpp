#include "backend.hpp"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// Exercise CPU GELU_ERF -> a tensor view -> HTP Q8 matmul -> CPU GELU_ERF.
// The first boundary also guards against separately pinning tensor views.
int main() {
    if (!mt::backend()) return 1;
    const int K = 256, N = 128, T = 4;
    ggml_init_params ip{};
    ip.mem_size = 1024 * 1024;
    ip.no_alloc = true;
    ggml_context* wc = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(wc, GGML_TYPE_Q8_0, K, N);
    ggml_backend_buffer_t wb = mt::allocate_ctx_tensors(wc);
    if (!wb) return 2;
    ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> weights(K * N), inputs(K * T);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            weights[n*K+k] = ((n + k/16) % 2 == 0) ? 1.0f : -1.0f;
    for (int i = 0; i < K*T; ++i) inputs[i] = float(i % 17 - 8) * 0.0625f + 0.125f;
    std::vector<unsigned char> quant(ggml_nbytes(w));
    ggml_quantize_init(GGML_TYPE_Q8_0);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, weights.data(), quant.data(), 0, N, K, nullptr);
    ggml_backend_tensor_set(w, quant.data(), 0, quant.size());
    const float qscale = ggml_fp16_to_fp32(ggml_fp32_to_fp16(1.0f/127.0f)) * 127.0f;
    const auto gelu = [](double x) {
        return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
    };
    double max_error = 0.0;
    for (int repeat = 0; repeat < 3; ++repeat) {
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
        ggml_set_input(x);
        ggml_tensor* act = ggml_gelu_erf(ctx, x);
        ggml_tensor* view = ggml_reshape_2d(ctx, act, K, T);
        ggml_tensor* y = ggml_gelu_erf(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, w, view), 0.125f));
        ggml_set_output(y);
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, y);
        if (!mt::compute_graph_with_inputs(graph, [&]() {
            ggml_backend_tensor_set(x, inputs.data(), 0, inputs.size()*sizeof(float));
        })) return 3;
        std::vector<float> out;
        if (!mt::read_tensor_f32(y, &out)) return 4;
        for (int t = 0; t < T; ++t) for (int n = 0; n < N; ++n) {
            double sum = 0;
            for (int k = 0; k < K; ++k) sum += weights[n*K+k] * qscale * gelu(inputs[t*K+k]);
            sum *= 0.125;
            const double expected = gelu(sum);
            if (!std::isfinite(out[t*N+n])) return 5;
            max_error = std::max(max_error, std::abs(out[t*N+n] - expected));
        }
        ggml_free(ctx);
    }
    std::printf("{\"backend\":\"%s\",\"graphs\":3,\"max_abs_error\":%.9g,\"passed\":%s}\n",
                mt::backend_name(), max_error, max_error < 0.005 ? "true" : "false");
    ggml_backend_buffer_free(wb);
    ggml_free(wc);
    ggml_quantize_free();
    return max_error < 0.005 ? 0 : 6;
}
