cmake_minimum_required(VERSION 3.24)
project(biobrain VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT DEFINED CMAKE_CXX_FLAGS_RELEASE)
  set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
endif()

option(BIOBRAIN_ENABLE_CUDA "Build the CUDA backend" AUTO)
set(BIOBRAIN_CUDA_ARCHS "86" CACHE STRING "CUDA architectures: 86 A40, 120 RTX PRO 6000 Blackwell, or 120-virtual for PTX")
option(BIOBRAIN_BUILD_TESTS "Build the test suite" ON)

set(BIOBRAIN_CUDA_ENABLED OFF)
if(BIOBRAIN_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(BIOBRAIN_CUDA_ENABLED ON)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES ${BIOBRAIN_CUDA_ARCHS})
    endif()
    message(STATUS "biobrain: CUDA backend enabled, architectures=${CMAKE_CUDA_ARCHITECTURES}")
  else()
    message(STATUS "biobrain: CUDA toolkit not found, building CPU backend only")
  endif()
else()
  message(STATUS "biobrain: CUDA disabled, building CPU backend only")
endif()

set(BIOBRAIN_CORE_SOURCES
  src/config.cpp
  src/memory.cpp
  src/storage.cpp
  src/glia.cpp
  src/arena.cpp
  src/scenario.cpp
  src/checkpoint.cpp
  src/brain.cpp
  src/runtime.cpp
  src/spatial.cpp
  src/action.cpp
  src/persistence.cpp
  src/viewer.cpp
  src/tiers.cpp
  src/human.cpp
  src/human_field.cpp
  src/human_spike.cpp
  src/human_io.cpp
  src/human_kernels_cpu.cpp
  src/human_gpu.cpp
  src/feed.cpp
  src/world.cpp
  src/life.cpp
  src/work.cpp
  src/pc.cpp
  src/vision.cpp
  src/neuro.cpp
  src/agent.cpp
  src/tinynet.cpp
  src/mind.cpp
  src/memory_store.cpp
  src/flesh.cpp
  src/speech.cpp
  src/create.cpp
  src/workspace.cpp
  src/room.cpp
  src/awareness.cpp
)

if(BIOBRAIN_CUDA_ENABLED)
  list(APPEND BIOBRAIN_CORE_SOURCES cuda/kernels.cu src/cuda_backend.cpp cuda/human_kernels.cu)
else()
  list(APPEND BIOBRAIN_CORE_SOURCES src/cuda_stub.cpp)
endif()

add_library(biobrain_core STATIC ${BIOBRAIN_CORE_SOURCES})
target_include_directories(biobrain_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(biobrain_core PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(biobrain_core PUBLIC Threads::Threads)
if(WIN32)
  target_link_libraries(biobrain_core PUBLIC ws2_32 user32 gdi32)
endif()
if(MSVC)
  target_compile_options(biobrain_core PRIVATE /W4)
else()
  target_compile_options(biobrain_core PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(MINGW)
  target_link_options(biobrain_core PUBLIC -static)
endif()
if(BIOBRAIN_CUDA_ENABLED)
  target_compile_definitions(biobrain_core PUBLIC BIOBRAIN_HAVE_CUDA=1)
  target_link_libraries(biobrain_core PUBLIC CUDA::cudart)
  set_target_properties(biobrain_core PROPERTIES CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
  target_compile_options(biobrain_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
endif()

add_executable(biobrain src/main.cpp)
target_link_libraries(biobrain PRIVATE biobrain_core)
if(MINGW)
  target_link_options(biobrain PRIVATE -static)
endif()

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/web)
  file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/web DESTINATION ${CMAKE_BINARY_DIR})
endif()

if(BIOBRAIN_BUILD_TESTS)
  enable_testing()
  foreach(t core_tests arena_tests brain_tests checkpoint_tests sim_tests human_tests life_tests neuro_tests agent_tests mind_tests soul_tests room_tests fast_tests awareness_tests)
    add_executable(biobrain_${t} tests/${t}.cpp)
    target_link_libraries(biobrain_${t} PRIVATE biobrain_core)
    if(MINGW)
      target_link_options(biobrain_${t} PRIVATE -static)
    endif()
    add_test(NAME ${t} COMMAND biobrain_${t})
  endforeach()
endif()
