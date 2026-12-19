cmake_minimum_required(VERSION 3.21)
project(privacy-filter C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(PF_VULKAN "Enable the ggml Vulkan backend" OFF)
option(PF_CUDA   "Enable the ggml CUDA backend"   OFF)
option(PF_FUZZ   "Build libFuzzer targets (clang only)" OFF)
# OFF lets a consumer (e.g. the LocalAI gRPC backend) add_subdirectory() this
# project and link the pf lib without pulling in the CLI/bench/test tree.
option(PF_BUILD_TOOLS "Build pf-cli, the Windows app and pf-bench" ON)
option(PF_BUILD_TESTS "Build the test suite"      ON)
set(PF_FUZZ_SANITIZERS "fuzzer,address,undefined" CACHE STRING
    "Sanitizers for fuzz builds")

if (PF_VULKAN)
    set(GGML_VULKAN ON)
endif()
if (PF_CUDA)
    set(GGML_CUDA ON)
    # ggml's VMM pool uses the CUDA *driver* API (cuMem*), which links
    # libcuda.so.1 — present only at runtime via the GPU driver. A GPU-less
    # build container then can't link the final binary against the shared
    # libggml-cuda.so. This classifier is tiny and single-GPU, so the legacy
    # cudaMalloc pool is equivalent; disabling VMM drops the driver dependency.
    set(GGML_CUDA_NO_VMM ON)
endif()
set(GGML_BUILD_TESTS    OFF)
set(GGML_BUILD_EXAMPLES OFF)

# ggml defaults to a shared lib (libggml.so.0), which the bare pf-cli binary
# can't find at runtime (no RPATH to ../ggml/src). Default to a static build
# so pf-cli ships as a single self-contained executable -- except for the
# backend-DL portable layout (release-portable), which *requires* shared libs.
if (NOT DEFINED BUILD_SHARED_LIBS AND NOT GGML_BACKEND_DL)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" )
endif()
add_subdirectory(ggml)

if (PF_FUZZ)
    if (NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "PF_FUZZ requires clang (libFuzzer)")
    endif()
    add_compile_options(-fsanitize=${PF_FUZZ_SANITIZERS} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${PF_FUZZ_SANITIZERS})
endif()

# cl parses -Wextra as /W + numeric warning level (error D8021).
if (MSVC)
    set(PF_WARNING_FLAGS /W4)
    # Source files are UTF-8 and the CLI writes UTF-8 (Japanese labels/help);
    # without /utf-8 cl assumes the OEM codepage and mangles both literals
    # and stdout.
    set(PF_MSVC_UTF8 /utf-8)
else()
    set(PF_WARNING_FLAGS -Wall -Wextra)
    set(PF_MSVC_UTF8 "")
endif()

add_library(pf STATIC
    src/backend.cpp
    src/gguf_loader.cpp
    src/model.cpp
    src/ner.cpp
    src/pf.cpp
    src/tokenizer.cpp
)
target_include_directories(pf PUBLIC include)
target_link_libraries(pf PUBLIC ggml)
target_compile_options(pf PRIVATE ${PF_WARNING_FLAGS} ${PF_MSVC_UTF8})

if (PF_BUILD_TOOLS)
    set(PF_VERSION "local" CACHE STRING "Application release tag or build ID")
    if (NOT PF_VERSION MATCHES "^[A-Za-z0-9._+-]+$")
        message(FATAL_ERROR "PF_VERSION must be a tag or commit identifier")
    endif()
    set(manifest "${CMAKE_CURRENT_SOURCE_DIR}/packaging/model.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${manifest}")
    file(READ "${manifest}" model)
    string(JSON PF_REPO GET "${model}" repo)
    string(JSON PF_REVISION GET "${model}" revision)
    string(JSON PF_FILENAME GET "${model}" q8 file)
    string(JSON PF_SHA256 GET "${model}" q8 sha256)
    configure_file(app/version.h.in generated/version.h @ONLY)

    add_library(pf-app STATIC app/mask.cpp app/structured.cpp)
    target_link_libraries(pf-app PUBLIC pf)
    target_include_directories(pf-app PUBLIC app "${CMAKE_CURRENT_BINARY_DIR}/generated" PRIVATE src)
    target_compile_options(pf-app PRIVATE ${PF_WARNING_FLAGS} ${PF_MSVC_UTF8})

    add_executable(pf-cli app/pf-cli.cpp third_party/json11/json11.cpp)
    target_link_libraries(pf-cli PRIVATE pf-app)
    target_include_directories(pf-cli PRIVATE src third_party/json11)
    target_compile_options(pf-cli PRIVATE ${PF_WARNING_FLAGS} ${PF_MSVC_UTF8})

    if (WIN32)
        add_executable(privacy-filter-jp WIN32 app/windows.cpp app/windows.rc)
        target_link_libraries(privacy-filter-jp PRIVATE pf-app comdlg32 shell32 bcrypt)
        target_compile_options(privacy-filter-jp PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:${PF_WARNING_FLAGS};${PF_MSVC_UTF8}>")
        if (MINGW)
            target_link_options(privacy-filter-jp PRIVATE -municode)
            target_link_options(pf-cli PRIVATE -municode)
        endif()
    endif()

    add_executable(pf-bench tests/performance/pf-bench.cpp)
    target_link_libraries(pf-bench PRIVATE pf)
    target_include_directories(pf-bench PRIVATE src)
    target_compile_options(pf-bench PRIVATE ${PF_WARNING_FLAGS} ${PF_MSVC_UTF8})

    # CMake's install component sets the final portable layout separately.
    if (BUILD_SHARED_LIBS AND NOT WIN32)
        set_target_properties(pf-cli pf-bench
            PROPERTIES BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
    endif()
    if (GGML_BACKEND_DL AND GGML_CPU_ALL_VARIANTS AND (WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux"))
        include(packaging/install.cmake)
    endif()
endif()

if (PF_FUZZ)
    foreach(target fuzz_tokenizer fuzz_gguf)
        add_executable(${target} tests/fuzz/${target}.cpp)
        target_link_libraries(${target} PRIVATE pf)
        target_include_directories(${target} PRIVATE src)
    endforeach()
endif()

if (PF_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
