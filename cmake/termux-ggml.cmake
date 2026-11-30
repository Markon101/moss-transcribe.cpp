# Headers and libraries must come from one snapshot; the official port's
# pinned ggml submodule is a different revision from the phone's HTP build.
get_filename_component(MT_GGML_RUNTIME_DIR "${MT_GGML_RUNTIME_DIR}" ABSOLUTE)
foreach(component ggml-base ggml-cpu ggml-opencl ggml-hexagon ggml)
  set(component_lib "${MT_GGML_RUNTIME_DIR}/lib/lib${component}.so")
  if(NOT EXISTS "${component_lib}")
    message(FATAL_ERROR "Missing ${component_lib}; see docs/TERMUX_HTP.md")
  endif()
  add_library(${component} SHARED IMPORTED GLOBAL)
  set_target_properties(${component} PROPERTIES IMPORTED_LOCATION "${component_lib}"
    INTERFACE_INCLUDE_DIRECTORIES "${MT_GGML_RUNTIME_DIR}/include")
endforeach()
set_target_properties(ggml PROPERTIES
  INTERFACE_LINK_LIBRARIES "ggml-base;ggml-cpu;ggml-hexagon;ggml-opencl")
set(CMAKE_BUILD_RPATH "${MT_GGML_RUNTIME_DIR}/lib")
message(STATUS "Using private Qwen HTP runtime snapshot: ${MT_GGML_RUNTIME_DIR}")
