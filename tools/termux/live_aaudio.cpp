#include "live_process.hpp"

#include <aaudio/AAudio.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

static volatile std::sig_atomic_t stopping = 0;
static void stop_input(int) { stopping = 1; }

static double monotonic_seconds() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    const bool ephemeral = argc == 6 && std::strcmp(argv[5], "--ephemeral") == 0;
    if (argc != 5 && !ephemeral) {
        std::fprintf(stderr, "usage: moss-live-aaudio RATE CHANNELS PRESET_ID DEVICE_ID [--ephemeral]\n");
        return 2;
    }
    if (!mt::prepare_live_process(ephemeral)) return 1;
    int values[4];
    for (int i = 0; i < 4; ++i) {
        char* end = nullptr;
        errno = 0;
        long value = std::strtol(argv[i + 1], &end, 10);
        if (errno || end == argv[i + 1] || *end || value < 0 || value > 192000) return 2;
        values[i] = static_cast<int>(value);
    }
    const int rate = values[0], channels = values[1], preset = values[2], device = values[3];
    if (rate < 8000 || channels < 1 || channels > 2) return 2;
    std::signal(SIGTERM, stop_input);
    std::signal(SIGINT, stop_input);
    std::signal(SIGPIPE, SIG_IGN);

    AAudioStreamBuilder* builder = nullptr;
    auto result = AAudio_createStreamBuilder(&builder);
    if (result != AAUDIO_OK) {
        std::fprintf(stderr, "AAudio builder: %s\n", AAudio_convertResultToText(result));
        return 1;
    }
    AAudioStreamBuilder_setDirection(builder, AAUDIO_DIRECTION_INPUT);
    AAudioStreamBuilder_setSharingMode(builder, AAUDIO_SHARING_MODE_SHARED);
    AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16);
    AAudioStreamBuilder_setSampleRate(builder, rate);
    AAudioStreamBuilder_setChannelCount(builder, channels);
    AAudioStreamBuilder_setInputPreset(builder, preset);
    if (device) AAudioStreamBuilder_setDeviceId(builder, device);
    AAudioStream* stream = nullptr;
    result = AAudioStreamBuilder_openStream(builder, &stream);
    AAudioStreamBuilder_delete(builder);
    if (result != AAUDIO_OK) {
        std::fprintf(stderr, "AAudio opening microphone: %s\n", AAudio_convertResultToText(result));
        return 1;
    }
    if (AAudioStream_getSampleRate(stream) != rate || AAudioStream_getChannelCount(stream) != channels ||
        AAudioStream_getFormat(stream) != AAUDIO_FORMAT_PCM_I16 ||
        (device && AAudioStream_getDeviceId(stream) != device)) {
        std::fprintf(stderr, "AAudio negotiated a different input format or route\n");
        AAudioStream_close(stream);
        return 1;
    }
    std::fprintf(stderr,
        R"json(AAudio input {"rate":%d,"channels":%d,"device_id":%d,"preset":%d,"burst_frames":%d,"buffer_capacity_frames":%d,"buffer_size_frames":%d,"performance_mode":%d})json" "\n",
        rate, channels, AAudioStream_getDeviceId(stream), AAudioStream_getInputPreset(stream),
        AAudioStream_getFramesPerBurst(stream), AAudioStream_getBufferCapacityInFrames(stream),
        AAudioStream_getBufferSizeInFrames(stream),
        AAudioStream_getPerformanceMode(stream));

    result = AAudioStream_requestStart(stream);
    if (result != AAUDIO_OK) {
        std::fprintf(stderr, "AAudio starting microphone: %s\n", AAudio_convertResultToText(result));
        AAudioStream_close(stream);
        return 1;
    }
    const int frames = rate / 50;  // 20 ms per pipe write.
    std::vector<int16_t> pcm(frames * channels);
    uint64_t captured = 0;
    double first_frame = -1, max_gap = 0, previous = 0;
    const double started = monotonic_seconds();
    bool write_failed = false;
    unsigned reads = 0, timestamp_samples = 0;
    double timestamp_age_sum = 0;
    while (!stopping) {
        result = AAudioStream_read(stream, pcm.data(), frames, 250000000);
        if (result < 0 && result != AAUDIO_ERROR_TIMEOUT) break;
        if (result <= 0) continue;
        const double now = monotonic_seconds();
        if (first_frame < 0) first_frame = now - started;
        if (previous && now - previous > max_gap) max_gap = now - previous;
        previous = now;
        captured += result;
        if (++reads % 50 == 0) {
            int64_t frame_position = 0, timestamp_ns = 0;
            if (AAudioStream_getTimestamp(stream, CLOCK_MONOTONIC, &frame_position, &timestamp_ns) == AAUDIO_OK) {
                const double consumed = static_cast<double>(AAudioStream_getFramesRead(stream) - 1 - frame_position);
                const double age = monotonic_seconds() - timestamp_ns * 1e-9 - consumed / rate;
                if (age >= 0 && age < 1.0) {
                    timestamp_age_sum += age;
                    ++timestamp_samples;
                }
            }
        }
        const size_t n = static_cast<size_t>(result) * channels;
        if (std::fwrite(pcm.data(), sizeof(int16_t), n, stdout) != n || std::fflush(stdout) != 0) {
            write_failed = true;
            break;
        }
    }
    const auto xruns = AAudioStream_getXRunCount(stream);
    AAudioStream_requestStop(stream);
    AAudioStream_close(stream);
    std::fprintf(stderr,
        R"json(AAudio capture {"frames":%llu,"first_read_s":%.6f,"max_read_gap_s":%.6f,"xruns":%d})json" "\n",
                 static_cast<unsigned long long>(captured), first_frame, max_gap, xruns);
    if (timestamp_samples) {
        std::fprintf(stderr,
            R"json(AAudio timestamps {"samples":%u,"estimated_tail_age_s":%.6f})json" "\n",
            timestamp_samples, timestamp_age_sum / timestamp_samples);
    }
    if (!stopping && !write_failed && result < 0) {
        std::fprintf(stderr, "AAudio reading microphone: %s\n", AAudio_convertResultToText(result));
        return 1;
    }
    return 0;
}
