cmake_minimum_required(VERSION 3.18)
project(cil_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(pybind11 CONFIG REQUIRED)
# No global -mavx2: the AVX2 path is compiled with a function target attribute
# and selected at run time, so the scalar path stays a fair baseline.
pybind11_add_module(_native binding.cpp nv12_to_rgb.cpp)
target_compile_options(_native PRIVATE -O3 -Wall -Wextra)
