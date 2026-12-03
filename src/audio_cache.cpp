#include "audio_cache.hpp"
#include "common.hpp"

#include <cstdlib>

#ifdef MT_AUDIO_CACHE
#include "backend.hpp"

#include <array>
#include <cstdio>
#include <filesystem>
#include <openssl/sha.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mt {
namespace {

constexpr size_t max_payload = 64 * 1024 * 1024;
using Digest = std::array<unsigned char, SHA256_DIGEST_LENGTH>;

Digest digest(const void* data, size_t size) {
    Digest result{};
    SHA256(static_cast<const unsigned char*>(data), size, result.data());
    return result;
}

std::string hex(const Digest& hash) {
    static const char digits[] = "0123456789abcdef";
    std::string result;
    for (auto value : hash) {
        result += digits[value >> 4];
        result += digits[value & 15];
    }
    return result;
}

Digest payload_digest(const std::string& path, const std::vector<float>& values) {
    const auto payload = digest(values.data(), values.size() * sizeof(float));
    const auto record = std::filesystem::path(path).filename().string() + hex(payload);
    return digest(record.data(), record.size());
}

}  // namespace

std::string audio_cache_model_identity(const std::string& model) {
    if (!std::getenv("MTD_AUDIO_CACHE_DIR")) return {};
    struct stat st{};
    if (stat(model.c_str(), &st) != 0) return {};
#ifdef __APPLE__
    const auto changed = st.st_ctimespec;
#else
    const auto changed = st.st_ctim;
#endif
    return std::to_string(st.st_dev) + "/" + std::to_string(st.st_ino) + "/" +
           std::to_string(st.st_size) + "/" + std::to_string(changed.tv_sec) + "/" +
           std::to_string(changed.tv_nsec);
}

std::string audio_cache_path(const std::vector<float>& pcm, const std::string& model) {
    const char* dir = std::getenv("MTD_AUDIO_CACHE_DIR");
    if (!dir || !*dir || pcm.empty() || model.empty()) return {};
    // Bump the version when audio arithmetic or the payload format changes.
    std::string key = "moss-audio-v1/" + hex(digest(pcm.data(), pcm.size() * sizeof(float))) +
                      "/" + model + "/" + backend_name();
    for (const char* env : {"MTD_HTP_ENCODER", "MTD_HTP_TILE", "MTD_HTP_CONV_TILE", "MTD_ENCODER_FLASH_ATTN", "MTD_THREADS",
                            "MTD_MEL_THREADS", "MTD_AUDIO_CACHE_RUNTIME",
                            "GGML_HEXAGON_NHVX", "GGML_HEXAGON_USE_HMX", "GGML_HEXAGON_OPFILTER"}) {
        const char* value = std::getenv(env);
        key += std::string("/") + env + "=" + (value ? value : "");
    }
    const char* activation = std::getenv("MTD_HTP_FAST_GELU");
    if (activation && std::string(activation) == "1") key += "/fast-gelu";
    return (std::filesystem::path(dir) / (hex(digest(key.data(), key.size())) + ".emb")).string();
}

bool read_audio_cache(const std::string& path, int hidden, std::vector<float>& values) {
    if (path.empty() || hidden <= 0) return false;
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= static_cast<off_t>(Digest{}.size())) return false;
    const size_t bytes = static_cast<size_t>(st.st_size - Digest{}.size());
    if (bytes > max_payload || bytes % (static_cast<size_t>(hidden) * sizeof(float))) return false;
    FILE* file = std::fopen(path.c_str(), "rb");
    if (!file) return false;
    Digest stored{};
    std::vector<float> data(bytes / sizeof(float));
    const bool read = std::fread(stored.data(), 1, stored.size(), file) == stored.size() &&
                      std::fread(data.data(), 1, bytes, file) == bytes &&
                      std::fgetc(file) == EOF && !std::ferror(file);
    std::fclose(file);
    if (!read || stored != payload_digest(path, data)) return false;
    values.swap(data);
    return true;
}

void write_audio_cache(const std::string& path, const std::vector<float>& values) {
    const size_t bytes = values.size() * sizeof(float);
    if (path.empty() || !bytes || bytes > max_payload) return;
    std::error_code error;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), error);
    if (error) return;

    const auto header = payload_digest(path, values);
    std::string temp = path + ".XXXXXX";
    const int fd = mkstemp(temp.data());
    if (fd < 0) return;
    FILE* file = fdopen(fd, "wb");
    if (file) {
        const bool written = std::fwrite(header.data(), 1, header.size(), file) == header.size() &&
                             std::fwrite(values.data(), 1, bytes, file) == bytes;
        if (std::fclose(file) == 0 && written && std::rename(temp.c_str(), path.c_str()) == 0) return;
    } else {
        close(fd);
    }
    unlink(temp.c_str());
}

}  // namespace mt
#else
namespace mt {
std::string audio_cache_model_identity(const std::string&) {
    const char* dir = std::getenv("MTD_AUDIO_CACHE_DIR");
    if (dir && *dir) MT_LOGW("audio cache: build lacks OpenSSL support");
    return {};
}
std::string audio_cache_path(const std::vector<float>&, const std::string&) { return {}; }
bool read_audio_cache(const std::string&, int, std::vector<float>&) { return false; }
void write_audio_cache(const std::string&, const std::vector<float>&) {}
}  // namespace mt
#endif
