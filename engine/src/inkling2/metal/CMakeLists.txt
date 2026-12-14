# engine/src/inkling2/metal/CMakeLists.txt - Apple Silicon Metal backend plugin for strata-inkling
# MIT License - Copyright (c) 2026 Strata contributors

enable_language(OBJCXX)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

set(_ink_eng_root "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(_ink_gen_hdr "${CMAKE_CURRENT_BINARY_DIR}/ink_metal_embedded_shaders.h")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_custom_command(
  OUTPUT "${_ink_gen_hdr}"
  COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.py"
          "${CMAKE_CURRENT_SOURCE_DIR}" "${_ink_gen_hdr}"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/embed_shaders.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_codecs.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_ops.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_dspark.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_vision.metal"
    "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_mpp.metal"
  COMMENT "Embedding Inkling-2-Mini Metal shaders"
)

add_library(strata_inkling_metal STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_metal_backend.mm"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
  "${_ink_gen_hdr}"
)
target_include_directories(strata_inkling_metal PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_BINARY_DIR}"
  "${_ink_eng_root}/include"
  "${_ink_eng_root}/src/hy4flash/run"
  "${_ink_eng_root}/metal/src"
  "${_ink_eng_root}/third_party/stb"
)
target_compile_definitions(strata_inkling_metal PRIVATE
  INK_METAL_EMBEDDED_SHADERS=1
  INK_METAL_HAS_MPP_SRC=1
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
target_compile_options(strata_inkling_metal PRIVATE -O3 -fobjc-arc)
target_link_libraries(strata_inkling_metal PUBLIC strata_zstd_dec
  "-framework Metal" "-framework Foundation" "-framework MetalPerformanceShaders")

target_compile_definitions(strata_inkling_core PUBLIC INKLING_ENABLE_METAL=1)
target_link_libraries(strata-inkling PRIVATE strata_inkling_metal)

# GPU bitwise-equivalence harness for the fused attention-projection kernels.
# Synthetic fixed-seed tensors only; never loads .strata weights.
add_executable(ink_attnproj_bitwise_check
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_attnproj_bitwise_check.cpp"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
)
target_include_directories(ink_attnproj_bitwise_check PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/metal/src"
)
target_compile_options(ink_attnproj_bitwise_check PRIVATE -O3)
target_compile_definitions(ink_attnproj_bitwise_check PRIVATE
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
set_source_files_properties("${_ink_eng_root}/metal/src/mtl_rt.mm" PROPERTIES COMPILE_OPTIONS -fobjc-arc)
target_link_libraries(ink_attnproj_bitwise_check PRIVATE
  "-framework Metal" "-framework Foundation")

# Correctness harness for the I4G64S int4-group-64 symmetric-zneg GEMV kernels.
# CPU-reference epsilon comparison (format-owner kernels, no bitwise replication target).
# Synthetic fixed-seed tensors only; never loads .strata weights.
add_executable(ink_i4g64s_check
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_i4g64s_check.cpp"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
)
target_include_directories(ink_i4g64s_check PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/metal/src"
)
target_compile_options(ink_i4g64s_check PRIVATE -O3)
target_compile_definitions(ink_i4g64s_check PRIVATE
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
target_link_libraries(ink_i4g64s_check PRIVATE
  "-framework Metal" "-framework Foundation")

add_executable(ink_i4g64s_race
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_i4g64s_race.cpp"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
)
target_include_directories(ink_i4g64s_race PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/metal/src"
)
target_compile_options(ink_i4g64s_race PRIVATE -O3)
target_compile_definitions(ink_i4g64s_race PRIVATE
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
target_link_libraries(ink_i4g64s_race PRIVATE
  "-framework Metal" "-framework Foundation")

add_executable(ink_xq8p_check
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_xq8p_check.cpp"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
)
target_include_directories(ink_xq8p_check PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/metal/src"
)
target_compile_options(ink_xq8p_check PRIVATE -O3)
target_compile_definitions(ink_xq8p_check PRIVATE
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
target_link_libraries(ink_xq8p_check PRIVATE
  "-framework Metal" "-framework Foundation")

# GPU bitwise-equivalence harness for the FMT_BF16X exact-order kernels vs the F32
# reference kernels (controllers + router BF16 restoration). Synthetic fixed-seed
# tensors only; never loads .strata weights.
add_executable(ink_bf16w_bitwise_check
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_bf16w_bitwise_check.cpp"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
)
target_include_directories(ink_bf16w_bitwise_check PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/metal/src"
)
target_compile_options(ink_bf16w_bitwise_check PRIVATE -O3)
target_compile_definitions(ink_bf16w_bitwise_check PRIVATE
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
target_link_libraries(ink_bf16w_bitwise_check PRIVATE
  "-framework Metal" "-framework Foundation")

# GPU bitwise-equivalence harness for the fused QKVR-prep kernel (Target A).
# Synthetic fixed-seed tensors only; never loads .strata weights.
add_executable(ink_qkvr_bitwise_check
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_qkvr_bitwise_check.cpp"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
)
target_include_directories(ink_qkvr_bitwise_check PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/metal/src"
)
target_compile_options(ink_qkvr_bitwise_check PRIVATE -O3)
target_compile_definitions(ink_qkvr_bitwise_check PRIVATE
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
target_link_libraries(ink_qkvr_bitwise_check PRIVATE
  "-framework Metal" "-framework Foundation")

# GPU bitwise harness for the INK_MOE_SPARSE column-GEMV gu escape (D2).
# Synthetic fixed-seed tensors only; never loads .strata weights.
add_executable(ink_sparse_bitwise_check
  "${CMAKE_CURRENT_SOURCE_DIR}/ink_sparse_bitwise_check.cpp"
  "${_ink_eng_root}/metal/src/mtl_rt.mm"
)
target_include_directories(ink_sparse_bitwise_check PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_ink_eng_root}/metal/src"
)
target_compile_options(ink_sparse_bitwise_check PRIVATE -O3)
target_compile_definitions(ink_sparse_bitwise_check PRIVATE
  STRATA_GGML_COMMON_DEFAULT=""
  STRATA_METAL_KERNELS_DEFAULT=""
)
target_link_libraries(ink_sparse_bitwise_check PRIVATE
  "-framework Metal" "-framework Foundation")
