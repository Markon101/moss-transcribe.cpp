#pragma once

#include <string>
#include <vector>

namespace mt {

std::string audio_cache_model_identity(const std::string& model);
std::string audio_cache_path(const std::vector<float>& pcm, const std::string& model_identity);
bool read_audio_cache(const std::string& path, int hidden, std::vector<float>& values);
void write_audio_cache(const std::string& path, const std::vector<float>& values);

}  // namespace mt
