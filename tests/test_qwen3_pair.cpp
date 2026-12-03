#include "ggml_extend.hpp"
#include "qwen3.hpp"

#include <cmath>
#include <cstdio>

namespace {
constexpr int hidden = 8;
constexpr int head = 4;
constexpr int capacity = 4;

ggml_tensor* values(ggml_context* ctx, int width, int rows, int seed) {
    auto* tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto* data = static_cast<float*>(tensor->data);
    for (int i = 0; i < width * rows; ++i) data[i] = ((i * seed) % 13 - 6) * 0.05f;
    return tensor;
}

mt::Qwen3KVSlot cache(ggml_context* ctx, int past, int seed) {
    auto* k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, head, 1, capacity, 1);
    auto* v = ggml_dup_tensor(ctx, k);
    auto* keys = static_cast<ggml_fp16_t*>(k->data);
    auto* vals = static_cast<ggml_fp16_t*>(v->data);
    for (int i = 0; i < head * capacity; ++i) {
        keys[i] = ggml_fp32_to_fp16((i % 5 - 2) * 0.1f * seed);
        vals[i] = ggml_fp32_to_fp16((i % 7 - 3) * 0.15f * seed);
    }
    return {k, v, past};
}
}  // namespace

int main() {
    auto ctx = mt::make_ctx(2 << 20);
    if (!ctx) return 1;
    auto* graph_ctx = ctx.get();
    auto* graph = ggml_new_graph(graph_ctx);
    auto* input = values(graph_ctx, hidden, 2, 7);
    auto* positions = ggml_new_tensor_1d(graph_ctx, GGML_TYPE_I32, 2);
    auto* pos = static_cast<int32_t*>(positions->data);
    pos[0] = 0;
    pos[1] = 2;
    auto* norm = values(graph_ctx, hidden, 1, 3);
    auto* head_norm = values(graph_ctx, head, 1, 3);
    mt::Qwen3Layer layer{};
    layer.attn_norm = norm;
    layer.attn_q = values(graph_ctx, hidden, hidden, 1);
    layer.attn_k = values(graph_ctx, hidden, head, 2);
    layer.attn_v = values(graph_ctx, hidden, head, 3);
    layer.attn_o = values(graph_ctx, hidden, hidden, 4);
    layer.q_norm = head_norm;
    layer.k_norm = head_norm;
    layer.ffn_norm = norm;
    layer.ffn_gate = values(graph_ctx, hidden, hidden, 5);
    layer.ffn_up = values(graph_ctx, hidden, hidden, 6);
    layer.ffn_down = values(graph_ctx, hidden, hidden, 7);

    mt::Qwen3Hparams hp{};
    hp.hidden = hidden;
    hp.head_dim = head;
    hp.n_heads = 2;
    hp.n_kv_heads = 1;
    hp.use_flash_attn = true;
    auto first = cache(graph_ctx, pos[0], 1);
    auto second = cache(graph_ctx, pos[1], 4);
    auto* paired = mt::qwen3_layer_forward(graph_ctx, input, positions, nullptr, nullptr, nullptr,
        layer, hp, graph, first.k, first.v, first.past, &second).y;
    ggml_build_forward_expand(graph, paired);

    ggml_tensor* reference[2];
    for (int lane = 0; lane < 2; ++lane) {
        auto slot = cache(graph_ctx, pos[lane], lane ? 4 : 1);
        auto* column = ggml_view_2d(graph_ctx, input, hidden, 1, input->nb[1], lane * input->nb[1]);
        auto* position = ggml_view_1d(graph_ctx, positions, 1, lane * sizeof(int32_t));
        reference[lane] = mt::qwen3_layer_forward(graph_ctx, column, position, nullptr, nullptr,
            nullptr, layer, hp, graph, slot.k, slot.v, slot.past).y;
        ggml_build_forward_expand(graph, reference[lane]);
    }
    auto* cpu = ggml_backend_cpu_init();
    if (!cpu) return 1;
    const auto status = ggml_backend_graph_compute(cpu, graph);
    ggml_backend_free(cpu);
    if (status != GGML_STATUS_SUCCESS) return 1;
    const auto* paired_values = static_cast<const float*>(paired->data);
    for (int lane = 0; lane < 2; ++lane) {
        const auto* expected = static_cast<const float*>(reference[lane]->data);
        for (int i = 0; i < hidden; ++i) {
            if (!(std::fabs(paired_values[lane * hidden + i] - expected[i]) < 1e-5f)) {
                std::fprintf(stderr, "Paired decoder disagrees with history %d at element %d\n", lane, i);
                return 1;
            }
        }
    }
    return 0;
}
