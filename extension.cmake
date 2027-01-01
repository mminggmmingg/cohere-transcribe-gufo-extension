# Cohere Transcribe 2 on the XDNA 2 NPU.

# Only the files that use these need AVX-512; provider.cpp checks the CPU first.
set(_cohere_transcribe_avx512
  -mavx2 -mfma -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mavx512bf16)
set(_cohere_transcribe_opt -O3)
if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "Cohere Transcribe on Windows requires clang-cl")
  endif()
  list(TRANSFORM _cohere_transcribe_avx512 PREPEND "/clang:")
  set(_cohere_transcribe_opt /clang:-O3 /utf-8 /clang:-Werror=unknown-argument)
endif()

gufo_extension_target(
  NAME gufo_cohere_transcribe
  SOURCES
    src/audio.cpp
    src/cpu.cpp
    src/decoder_npu.cpp
    src/fused_decoder.cpp
    src/int8_matrix.cpp
    src/model.cpp
    src/packed_weights.cpp
    src/provider.cpp
    src/text.cpp
    src/weights.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    Threads::Threads
)

if(TARGET gufo_cohere_transcribe)
  target_compile_options(gufo_cohere_transcribe PRIVATE ${_cohere_transcribe_opt})
  target_include_directories(gufo_cohere_transcribe PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}/src>")
  set_source_files_properties(
    "${CMAKE_CURRENT_LIST_DIR}/src/int8_matrix.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/model.cpp"
    TARGET_DIRECTORY gufo_cohere_transcribe
    PROPERTIES COMPILE_OPTIONS "${_cohere_transcribe_avx512}")
endif()

gufo_extension_target(
  NAME cohere_transcribe_test
  SOURCES
    tests/cohere_transcribe_test.cpp
    tests/kernels_check.cpp
  LINK_LIBRARIES
    gufo_cohere_transcribe
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET cohere_transcribe_test)
  target_compile_options(cohere_transcribe_test PRIVATE ${_cohere_transcribe_opt})
  set_source_files_properties(
    "${CMAKE_CURRENT_LIST_DIR}/tests/kernels_check.cpp"
    TARGET_DIRECTORY cohere_transcribe_test
    PROPERTIES COMPILE_OPTIONS "${_cohere_transcribe_avx512}")
  add_test(NAME cohere_transcribe.host COMMAND cohere_transcribe_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(cohere_transcribe.host PROPERTIES LABELS
    "cohere-transcribe;cpu")
endif()

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/cohere_transcribe)
