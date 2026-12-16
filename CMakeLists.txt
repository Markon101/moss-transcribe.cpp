cmake_minimum_required(VERSION 3.18)
project(moss_transcribe CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(MT_BUILD_TESTS "Build tests" OFF)
option(MT_BUILD_CLI "Build CLI" ON)
option(MT_SHARED "Build shared lib" OFF)
foreach(be CUDA METAL VULKAN HIP)
  option(MT_GGML_${be} "Enable ggml ${be}" OFF)
  if(MT_GGML_${be})
    set(GGML_${be} ON CACHE BOOL "" FORCE)
  endif()
endforeach()
option(GGML_NATIVE "Optimize ggml for the build host" ON)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)

# For the shared build, ggml MUST be compiled as a static PIC library so it
# links INTO libmoss-transcribe.so -- a LocalAI backend dlopen's the .so and
# would die at runtime ("cannot open libggml.so") if ggml stayed external.
if(MT_SHARED)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
endif()

set(MT_GGML_RUNTIME_DIR "" CACHE PATH "Optional matched Termux Hexagon ggml runtime")
if(MT_GGML_RUNTIME_DIR)
  if(MT_SHARED OR MT_GGML_CUDA OR MT_GGML_METAL OR MT_GGML_VULKAN OR MT_GGML_HIP)
    message(FATAL_ERROR "The external Termux runtime is a separate build configuration")
  endif()
  include(cmake/termux-ggml.cmake)
else()
  add_subdirectory(third_party/ggml)
endif()

set(MT_SRC
  src/common.cpp
  src/backend.cpp
  src/model_loader.cpp
  src/audio_io.cpp
  src/fft.cpp
  src/mel.cpp
  src/whisper_encoder.cpp
  src/audio_adaptor.cpp
  src/tokenizer.cpp
  src/audio_span.cpp
  src/qwen3.cpp
  src/qwen3_decoder.cpp
  src/generate.cpp
  src/audio_encoder.cpp
  src/audio_cache.cpp
  src/transcribe.cpp
  src/transcript_parser.cpp
  src/subtitle.cpp
  src/moss_transcribe_capi.cpp
)
if(MT_SHARED)
  add_library(moss-transcribe SHARED ${MT_SRC})
  set_target_properties(moss-transcribe PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
else()
  add_library(moss-transcribe STATIC ${MT_SRC})
endif()
target_include_directories(moss-transcribe PUBLIC include PRIVATE src third_party)
target_link_libraries(moss-transcribe PUBLIC ggml)
if(UNIX)
  find_package(OpenSSL QUIET)
  if(OpenSSL_FOUND)
    target_compile_definitions(moss-transcribe PRIVATE MT_AUDIO_CACHE)
    target_link_libraries(moss-transcribe PRIVATE OpenSSL::Crypto)
  endif()
endif()

if(MT_BUILD_CLI)
  add_executable(moss-transcribe-cli src/cli.cpp)
  set_target_properties(moss-transcribe-cli PROPERTIES OUTPUT_NAME moss-transcribe)
  target_link_libraries(moss-transcribe-cli PRIVATE moss-transcribe)
endif()

if(MT_GGML_RUNTIME_DIR)
  add_executable(moss-npu-probe tools/termux/probe.cpp)
  target_include_directories(moss-npu-probe PRIVATE src)
  target_link_libraries(moss-npu-probe PRIVATE moss-transcribe)
  if(ANDROID AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$"
     AND (NOT CMAKE_CROSSCOMPILING OR CMAKE_SYSTEM_VERSION VERSION_GREATER_EQUAL 28))
    add_executable(moss-live-aaudio tools/termux/live_aaudio.cpp)
    target_include_directories(moss-live-aaudio PRIVATE src)
    if(NOT CMAKE_CROSSCOMPILING)
      # Termux clang defaults to API 24. Only this optional helper needs 28.
      target_compile_options(moss-live-aaudio PRIVATE --target=aarch64-linux-android28)
      target_link_options(moss-live-aaudio PRIVATE --target=aarch64-linux-android28)
    endif()
    target_link_libraries(moss-live-aaudio PRIVATE aaudio)
  endif()
endif()

if(MT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
