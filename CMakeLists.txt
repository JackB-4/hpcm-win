cmake_minimum_required(VERSION 3.20)
project(hpcm_win VERSION 2.6.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Universal x64 baseline for all shared/host code (runtime CPUID dispatches AVX2 / AVX-VNNI / AVX-512 VNNI!)
if(MSVC)
    add_compile_options(/O2 /Oi /EHsc /DNDEBUG)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/native/include ${CMAKE_CURRENT_SOURCE_DIR}/native/core)

add_library(hpcm_core SHARED
    native/core/hpcm_model.cpp
    native/core/hpcm_codec.cpp
    native/core/hpcm_gpu_cuda.cpp
    native/core/hpcm_gpu_vulkan.cpp
    native/core/hpcm_gpu_d3d12.cpp
    native/core/hpcm_cpu_sse.cpp
    native/core/hpcm_cpu.cpp
    native/core/hpcm_cpu_vnni.cpp
    native/core/hpcm_cpu_avx512.cpp
)
if(MSVC)
    set_source_files_properties(native/core/hpcm_cpu.cpp native/core/hpcm_cpu_vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(native/core/hpcm_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
endif()
target_compile_definitions(hpcm_core PRIVATE HPCM_CORE_EXPORTS)
target_link_libraries(hpcm_core PRIVATE ole32 oleaut32 windowscodecs d3d12 dxgi cabinet)

add_library(hpcm_wic SHARED
    native/wic/hpcm_wic.cpp
    native/wic/hpcm_wic.def
)
target_link_libraries(hpcm_wic PRIVATE hpcm_core ole32 oleaut32 windowscodecs advapi32 shell32 gdi32)

add_executable(hpcm_svc WIN32 native/service/hpcm_svc.cpp)
target_link_libraries(hpcm_svc PRIVATE hpcm_core ole32 oleaut32 shell32 advapi32)

add_executable(hpcm native/cli/hpcm_cli.cpp)
target_link_libraries(hpcm PRIVATE hpcm_core ole32 oleaut32 shell32 windowscodecs winhttp)

add_executable(hpcm_gui WIN32 native/gui/hpcm_gui.cpp)
target_link_libraries(hpcm_gui PRIVATE hpcm_core user32 gdi32 comctl32 comdlg32 shell32 ole32)
