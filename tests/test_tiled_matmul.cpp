#include "ggml_extend.hpp"

#include <cstdio>
#include <cstring>

int main() {
    // Three tiles with a one-row tail. Distinct rows detect reversed slices,
    // wrong offsets and concatenation along the wrong axis.
    constexpr int width = 8, left_rows = 5, right_rows = 7;
    auto context = mt::make_ctx(1 << 20);
    if (!context) return 1;
    auto* left = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, width, left_rows);
    auto* right = ggml_new_tensor_2d(context.get(), GGML_TYPE_F32, width, right_rows);
    auto* a = static_cast<float*>(left->data);
    auto* b = static_cast<float*>(right->data);
    for (int i = 0; i < width * left_rows; ++i) a[i] = static_cast<float>(i % 9 - 4);
    for (int i = 0; i < width * right_rows; ++i) b[i] = static_cast<float>(i % 13 - 6);

    auto* reference = ggml_mul_mat(context.get(), left, right);
    auto* tiled = mt::mul_mat_tiled_rhs(context.get(), left, right, 3);
    auto* graph = ggml_new_graph(context.get());
    ggml_build_forward_expand(graph, reference);
    ggml_build_forward_expand(graph, tiled);
    auto* cpu = ggml_backend_cpu_init();
    if (!cpu) return 1;
    const auto status = ggml_backend_graph_compute(cpu, graph);
    ggml_backend_free(cpu);
    if (status != GGML_STATUS_SUCCESS || tiled->ne[0] != left_rows || tiled->ne[1] != right_rows ||
        std::memcmp(reference->data, tiled->data, ggml_nbytes(reference))) {
        std::fprintf(stderr, "Tiled matmul differs from the unsplit projection\n");
        return 1;
    }
    return 0;
}
