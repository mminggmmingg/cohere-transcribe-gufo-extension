cmake_minimum_required(VERSION 3.29)
project(cohere_release_module LANGUAGES CXX)

# The v0.45.0 Windows runtime ZIP ships without an SDK. Build a module for
# that exact executable with Gufo's own discovery and registration generators.
if(NOT WIN32 OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
   NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang" OR
   NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" OR
   NOT CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL 24.0.0 OR
   NOT GUFO_EXTENSION_MODULES STREQUAL "cohere_transcribe")
  message(FATAL_ERROR "This build kit requires the Windows x64 Gufo 0.45.0 release and its TheRock 10.1.0 clang-cl")
endif()
file(SHA256 "${GUFO_RELEASE_HOST}" host_hash)
if(NOT host_hash STREQUAL "d864fc35efa263c26e0b021d7c233e7a4f38343f344892be6e87c88aace822ac")
  message(FATAL_ERROR "The Gufo executable is not the supported Windows release")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
set(BUILD_TESTING OFF)
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN PSAPI_VERSION=2)
find_package(Threads REQUIRED)

add_library(gufo_ext_runtime INTERFACE)
target_include_directories(gufo_ext_runtime INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
include("${GUFO_SOURCE}/cmake/GufoExtensionVersion.cmake")
configure_file("${GUFO_SOURCE}/cmake/GufoExtensionVersion.hpp.in"
  "generated/gufo/ext/detail/api_version.hpp" @ONLY)

add_library(gufo_host_import UNKNOWN IMPORTED)
set_target_properties(gufo_host_import PROPERTIES
  IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/gufo.lib")
set(GUFO_EXTENSION_MODULE_HOST gufo_host_import)

# Use the loader identity belonging to the SHA-256-verified host above. The
# ordinary Gufo SDK additionally hashes absolute compiler paths and HIP flags
# from its release builder. This extension compiles only native host C++.
set_property(GLOBAL PROPERTY GUFO_EXTENSION_BUILD_ID
  "ea4f5519f079789ec28616fb5806ad0ee81ede197dd24bb352d7ec23af11b274")
include("${GUFO_SOURCE}/cmake/GufoExtensionDiscovery.cmake")
gufo_discover_extensions()
gufo_build_discovered_extensions()
gufo_extension_modules(EXTENSIONS cohere_transcribe)
