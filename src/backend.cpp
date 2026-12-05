#include "backend.hpp"

#include "common.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

namespace mt {

namespace {

ggml_backend_t  g_backend  = nullptr;
ggml_gallocr_t  g_gallocr  = nullptr;
std::string     g_name;
std::once_flag  g_once;
ggml_backend_t g_cpu = nullptr;
ggml_gallocr_t g_host_gallocr = nullptr;
ggml_backend_sched_t g_sched = nullptr;
bool g_require_htp = false;
unsigned long g_graph_index = 0;
thread_local GraphTiming* g_timing = nullptr;

void cpu_threads(ggml_backend_t b) {
    int nt = 4;
    if (const char* e = std::getenv("MTD_THREADS")) nt = std::atoi(e);
    if (nt < 1) nt = 4;
    ggml_backend_cpu_set_n_threads(b, nt);
}

std::string lower(const std::string& s) {
    std::string r = s;
    for (auto& c : r) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return r;
}

// Map a user-facing backend name to a ggml device type. Returns true if
// the name was recognized (even when no matching device is registered).
bool name_to_type(const std::string& name_lower, enum ggml_backend_dev_type* out) {
    if (name_lower == "cpu")      { *out = GGML_BACKEND_DEVICE_TYPE_CPU;  return true; }
    if (name_lower == "cuda")     { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "metal")    { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "vulkan")   { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "hipblas")  { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "rocm")     { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    if (name_lower == "gpu")      { *out = GGML_BACKEND_DEVICE_TYPE_GPU;  return true; }
    return false;
}

// Try to init a backend whose ggml_backend_dev_get_name matches the
// requested name (case-insensitive substring). Returns null if no
// matching device is loaded.
ggml_backend_t init_named(const std::string& name_lower) {
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        const char* dev_name = ggml_backend_dev_name(dev);
        if (!dev_name) continue;
        std::string ln = lower(dev_name);
        if (ln.find(name_lower) != std::string::npos) {
            ggml_backend_t b = ggml_backend_dev_init(dev, /*params=*/nullptr);
            if (b) return b;
        }
    }
    return nullptr;
}

void init() {
    const char* env = std::getenv("MTD_DEVICE");
    std::string want = env ? lower(env) : "";
    g_require_htp = want == "npu" || want == "hexagon" || want.rfind("htp", 0) == 0;
    if (want == "npu" || want == "hexagon") want = "htp0";
    const char* encoder = std::getenv("MTD_HTP_ENCODER");
    if (g_require_htp && encoder && std::strcmp(encoder, "cpu") && std::strcmp(encoder, "htp")) {
        MT_LOGE("backend: MTD_HTP_ENCODER must be cpu or htp");
        g_name = "none";
        return;
    }

    // The CPU backend is already linked. Avoid opening accelerator sessions
    // for explicit CPU runs, while preserving discovery as a fallback.
    if (want == "cpu") g_backend = ggml_backend_cpu_init();
    if (!g_backend) ggml_backend_load_all();

    // 1. Honor MTD_DEVICE verbatim if it matches a registered
    // device.
    if (!g_backend && !want.empty()) {
        if (want == "cpu") {
            g_backend = ggml_backend_dev_init(
                ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
        } else {
            g_backend = init_named(want);
            if (!g_backend) {
                enum ggml_backend_dev_type t;
                if (name_to_type(want, &t)) {
                    ggml_backend_dev_t dev = ggml_backend_dev_by_type(t);
                    if (dev) g_backend = ggml_backend_dev_init(dev, nullptr);
                }
            }
            if (!g_backend && g_require_htp) {
                MT_LOGE("backend: requested HTP device %s unavailable; refusing CPU fallback", env);
                g_name = "none";
                return;
            }
            if (!g_backend) {
                MT_LOGW("backend: MTD_DEVICE=%s requested but no "
                            "matching device registered — falling back",
                            env);
            }
        }
    }

    // 2. Default: best-available, with GPU preferred over CPU.
    if (!g_backend) {
        g_backend = ggml_backend_init_best();
    }
    // 3. Belt-and-braces CPU fallback.
    if (!g_backend) {
        g_backend = ggml_backend_dev_init(
            ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    }

    if (!g_backend) {
        // ggml_backend_init_best already falls back to CPU if no GPU; if
        // we still don't have a backend, init_by_type(CPU) at least.
        g_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }

    if (g_backend) {
        const char* name = ggml_backend_name(g_backend);
        g_name = name ? name : "(unnamed)";
        // Use all available cores by default (ggml's "0" actually means the
        // GGML_DEFAULT_N_THREADS=4 fallback, not all cores). Override with the
        // MTD_THREADS env var (useful for matched-thread benchmarking).
        if (ggml_backend_is_cpu(g_backend)) {
            int nt = 0;
            if (const char* e = std::getenv("MTD_THREADS")) nt = std::atoi(e);
            if (nt <= 0) nt = (int) std::thread::hardware_concurrency();
            if (nt <= 0) nt = 4;
            ggml_backend_cpu_set_n_threads(g_backend, nt);
            MT_LOGI("CPU threads: %d", nt);
        }
        if (g_require_htp) {
            ggml_backend_dev_t dev = ggml_backend_get_device(g_backend);
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            // This fork advertises HTP as GPU-class; identify its actual
            // registry rather than interpreting that generic device class.
            if (!reg || std::strcmp(ggml_backend_reg_name(reg), "HTP") != 0) {
                MT_LOGE("backend: requested device does not belong to the HTP backend");
                g_backend = nullptr;
                g_name = "none";
                return;
            }
            g_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
            if (!g_cpu) { g_backend = nullptr; g_name = "none"; return; }
            cpu_threads(g_cpu);
            g_host_gallocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu));
            ggml_backend_t backends[] = {g_backend, g_cpu};
            g_sched = ggml_backend_sched_new(backends, nullptr, 2, 32768, false, false);
            MT_LOGI("backend: %s with explicit CPU support for unsupported operations", g_name.c_str());
            return;
        }
        // Allocator for graph intermediates. ggml_gallocr_new takes a
        // single buffer type; we use the backend's default.
        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g_backend);
        g_gallocr = ggml_gallocr_new(buft);
        MT_LOGI("backend: %s", g_name.c_str());
    } else {
        MT_LOGE("backend: failed to initialize any backend");
        g_name = "none";
    }
}

// All tensors and outputs remain valid until the next call resets the
// scheduler. The caller must download graph outputs before that next call.
bool scheduled_compute(ggml_cgraph* graph, const std::function<void()>& set_inputs) {
    const auto placing = GraphTiming::tick();
    ggml_backend_sched_reset(g_sched);
    const int nn = ggml_graph_n_nodes(graph);
    for (int i = 0; i < nn; ++i) {
        ggml_tensor* node = ggml_graph_node(graph, i);
        // Views share their source's buffer. Let the scheduler inherit the
        // source backend so it inserts copies for cross-backend consumers.
        if (node->view_src == nullptr && ggml_backend_supports_op(g_backend, node))
            ggml_backend_sched_set_tensor_backend(g_sched, node, g_backend);
    }
    GraphTiming::add(&GraphTiming::placement_ms, placing);
    const auto allocating = GraphTiming::tick();
    if (!ggml_backend_sched_alloc_graph(g_sched, graph)) {
        MT_LOGE("backend: HTP/CPU scheduler allocation failed");
        return false;
    }
    GraphTiming::add(&GraphTiming::allocation_ms, allocating);
    const auto checking = GraphTiming::tick();
    int htp = 0, cpu = 0, htp_mm = 0, cpu_mm = 0, htp_flash = 0, cpu_flash = 0;
    for (int i = 0; i < nn; ++i) {
        ggml_tensor* node = ggml_graph_node(graph, i);
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE ||
            node->op == GGML_OP_TRANSPOSE) continue;
        const bool on_htp = ggml_backend_sched_get_tensor_backend(g_sched, node) == g_backend;
        (on_htp ? htp : cpu)++;
        if (node->op == GGML_OP_MUL_MAT) (on_htp ? htp_mm : cpu_mm)++;
        if (node->op == GGML_OP_FLASH_ATTN_EXT) (on_htp ? htp_flash : cpu_flash)++;
    }
    if (cpu_flash > 0) {
        MT_LOGE("backend: requested flash attention was assigned to CPU");
        return false;
    }
    if (htp_mm + cpu_mm > 0 && htp_mm == 0) {
        MT_LOGE("backend: graph has matrix products but none assigned to HTP; refusing CPU-only execution");
        return false;
    }
    if (g_timing) {
        ++g_timing->graphs;
        g_timing->htp_ops += htp;
        g_timing->cpu_ops += cpu;
        g_timing->flash_ops += htp_flash;
        g_timing->splits += ggml_backend_sched_get_n_splits(g_sched);
        g_timing->htp_workspace = ggml_backend_sched_get_buffer_size(g_sched, g_backend);
        g_timing->cpu_workspace = ggml_backend_sched_get_buffer_size(g_sched, g_cpu);
    }
    GraphTiming::add(&GraphTiming::placement_ms, checking);
    if (set_inputs) set_inputs();
    const auto executing = GraphTiming::tick();
    // The synchronous scheduler API waits for all its backends before it returns.
    const auto status = ggml_backend_sched_graph_compute(g_sched, graph);
    GraphTiming::add(&GraphTiming::execute_ms, executing);
    if (const char* path = std::getenv("MTD_PLACEMENT_TRACE")) {
        FILE* fp = std::fopen(path, "a");
        if (!fp) { MT_LOGE("backend: cannot write placement trace"); return false; }
        std::fprintf(fp,
            "{\"graph\":%lu,\"primary\":\"%s\",\"htp_ops\":%d,\"cpu_ops\":%d,"
            "\"htp_matmuls\":%d,\"cpu_matmuls\":%d,\"htp_flash\":%d,\"cpu_flash\":%d,"
            "\"splits\":%d,\"status\":%d}\n",
            ++g_graph_index, g_name.c_str(), htp, cpu, htp_mm, cpu_mm, htp_flash, cpu_flash,
            ggml_backend_sched_get_n_splits(g_sched), (int)status);
        const bool wrote = !std::ferror(fp);
        const int closed = std::fclose(fp);
        if (!wrote || closed != 0) return false;
    }
    return status == GGML_STATUS_SUCCESS;
}

}  // namespace

GraphTiming::GraphTiming(bool enabled) : enabled_(enabled) {
    if (enabled_) g_timing = this;
}

GraphTiming::~GraphTiming() {
    if (!enabled_) return;
    g_timing = nullptr;
    MT_LOGI("time graph: build=%.3f ms placement=%.3f ms allocation=%.3f ms "
            "upload=%.3f ms execute_sync=%.3f ms read=%.3f ms graphs=%zu "
            "htp_ops=%zu cpu_ops=%zu htp_flash=%zu splits=%zu "
            "htp_workspace=%zu cpu_workspace=%zu input_bytes=%zu read_bytes=%zu",
            build_ms, placement_ms, allocation_ms, upload_ms, execute_ms, read_ms, graphs,
            htp_ops, cpu_ops, flash_ops, splits, htp_workspace, cpu_workspace, upload_bytes, read_bytes);
}

GraphTiming::Clock::time_point GraphTiming::tick() {
    return g_timing ? Clock::now() : Clock::time_point{};
}

void GraphTiming::add(double GraphTiming::*field, Clock::time_point since) {
    if (g_timing) g_timing->*field += std::chrono::duration<double, std::milli>(Clock::now() - since).count();
}

void upload_tensor(ggml_tensor* tensor, const void* data, size_t bytes) {
    const auto started = GraphTiming::tick();
    ggml_backend_tensor_set(tensor, data, 0, bytes);
    if (g_timing) g_timing->upload_bytes += bytes;
    GraphTiming::add(&GraphTiming::upload_ms, started);
}

void read_tensor(const ggml_tensor* tensor, void* data, size_t bytes) {
    const auto started = GraphTiming::tick();
    ggml_backend_tensor_get(tensor, data, 0, bytes);
    if (g_timing) g_timing->read_bytes += bytes;
    GraphTiming::add(&GraphTiming::read_ms, started);
}

ggml_backend_t backend() {
    std::call_once(g_once, init);
    return g_backend;
}

const char* backend_name() {
    std::call_once(g_once, init);
    return g_name.c_str();
}

bool htp_enabled() {
    return backend() && g_require_htp;
}

bool htp_cpu_encoder() {
    const char* encoder = std::getenv("MTD_HTP_ENCODER");
    return htp_enabled() && encoder && std::strcmp(encoder, "cpu") == 0;
}

bool compute_graph(ggml_cgraph* graph) {
    ggml_backend_t b = backend();
    if (!b || !graph) return false;
    if (g_sched) return scheduled_compute(graph, {});
    if (!g_gallocr) return false;
    if (!ggml_gallocr_alloc_graph(g_gallocr, graph)) {
        MT_LOGE("backend: gallocr_alloc_graph failed");
        return false;
    }
    return ggml_backend_graph_compute(b, graph) == GGML_STATUS_SUCCESS;
}

bool compute_graph_with_inputs(ggml_cgraph* graph,
                               const std::function<void()>& set_inputs, GraphTarget target) {
    ggml_backend_t b = backend();
    if (!b || !graph) return false;
    const bool host = target == GraphTarget::Host && g_sched;
    if (g_sched && !host) return scheduled_compute(graph, set_inputs);
    if (host) b = g_cpu;
    const auto allocator = host ? g_host_gallocr : g_gallocr;
    if (!allocator) return false;
    // Allocate first: input + intermediate tensors get their backend buffers.
    const auto allocating = GraphTiming::tick();
    if (!ggml_gallocr_alloc_graph(allocator, graph)) {
        MT_LOGE("backend: gallocr_alloc_graph failed");
        return false;
    }
    GraphTiming::add(&GraphTiming::allocation_ms, allocating);
    if (g_timing) {
        ++g_timing->graphs;
        g_timing->cpu_workspace = std::max(g_timing->cpu_workspace, ggml_gallocr_get_buffer_size(allocator, 0));
        if (ggml_backend_is_cpu(b)) g_timing->cpu_ops += ggml_graph_n_nodes(graph);
    }
    // Now the input leaves have real (possibly device) buffers — upload data.
    if (set_inputs) set_inputs();
    const auto executing = GraphTiming::tick();
    const auto status = ggml_backend_graph_compute(b, graph);
    GraphTiming::add(&GraphTiming::execute_ms, executing);
    return status == GGML_STATUS_SUCCESS;
}

ggml_backend_buffer_t allocate_ctx_tensors(ggml_context* ctx) {
    ggml_backend_t b = backend();
    if (!b || !ctx) return nullptr;
    return ggml_backend_alloc_ctx_tensors(ctx, b);
}

bool backend_supports_flash_attn() {
    static std::once_flag detect_once;
    static bool supported = false;
    std::call_once(detect_once, [] {
        const char* env = std::getenv("MTD_FLASH_ATTN");
        if (env && (std::string(env) == "0" || lower(env) == "false" || lower(env) == "off")) {
            MT_LOGI("backend: flash-attn disabled via MTD_FLASH_ATTN=%s", env);
            supported = false;
            return;
        }

        ggml_backend_t b = backend();
        if (!b) {
            supported = false;
            return;
        }

        // Build a tiny dummy FA op (no allocation) and ask the backend
        // whether it can run it. Shapes are arbitrary - we only need
        // the op kind + dtypes to match what we'd build for real.
        struct ggml_init_params ip {};
        ip.mem_size  = ggml_tensor_overhead() * 16;
        ip.no_alloc  = true;
        ggml_context* ctx = ggml_init(ip);
        const int hd = 128, n_h = 8, n_kv = 2, seq = 16;
        ggml_tensor* q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hd, seq, n_h,  1);
        const auto kv_type = g_require_htp ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor* k    = ggml_new_tensor_4d(ctx, kv_type, hd, seq, n_kv, 1);
        ggml_tensor* v    = ggml_new_tensor_4d(ctx, kv_type, hd, seq, n_kv, 1);
        ggml_tensor* mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, seq, seq);
        ggml_tensor* op   = ggml_flash_attn_ext(ctx, q, k, v, mask,
                                                1.0f / 11.31f, 0.0f, 0.0f);
        supported = op && ggml_backend_supports_op(b, op);
        ggml_free(ctx);

        MT_LOGI("backend: flash-attn %s on %s",
                    supported ? "available" : "unavailable",
                    g_name.c_str());
    });
    return supported;
}

bool read_tensor_f32(const struct ggml_tensor* t, std::vector<float>* out) {
    if (!t || !out || t->type != GGML_TYPE_F32) return false;
    const int64_t n = ggml_nelements(t);
    out->resize((size_t)n);
    // ggml_backend_tensor_get takes a const tensor and issues one DtoH copy
    // (a plain memcpy on CPU backends).
    read_tensor(t, out->data(), (size_t)n * sizeof(float));
    return true;
}

bool read_tensor_i32(const struct ggml_tensor* t, std::vector<int32_t>* out) {
    if (!t || !out || t->type != GGML_TYPE_I32) return false;
    const int64_t n = ggml_nelements(t);
    out->resize((size_t)n);
    ggml_backend_tensor_get(t, out->data(), 0, (size_t)n * sizeof(int32_t));
    return true;
}

}  // namespace mt
