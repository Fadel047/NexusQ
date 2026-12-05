
cmake_minimum_required(VERSION 3.20)

project(NexusQ
    VERSION 0.1.0
    DESCRIPTION "Modern C++ quantitative finance library"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(NEXUSQ_BUILD_TESTS "Build NexusQ tests" ON)
option(NEXUSQ_BUILD_EXAMPLES "Build NexusQ examples" ON)

include(FetchContent)

# Eigen
FetchContent_Declare(
    Eigen3
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

set(EIGEN_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_BLAS OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_LAPACK OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_DEMOS OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_CMAKE_PACKAGE OFF CACHE BOOL "" FORCE)

FetchContent_MakeAvailable(Eigen3)

# Library modules
add_subdirectory(libs/core)
add_subdirectory(libs/math)
add_subdirectory(libs/common)
add_subdirectory(libs/engines)

add_subdirectory(libs/fx)
add_subdirectory(libs/equity)
add_subdirectory(libs/ir)
add_subdirectory(libs/credit)
add_subdirectory(libs/commodity)

add_subdirectory(libs/cross_asset)
add_subdirectory(libs/risk)

# Aggregate target
add_library(nexusq INTERFACE)
add_library(NexusQ::nexusq ALIAS nexusq)

target_link_libraries(nexusq INTERFACE
    NexusQ::core
    NexusQ::math
    NexusQ::common
    NexusQ::engines
    NexusQ::fx
    NexusQ::equity
    NexusQ::ir
    NexusQ::credit
    NexusQ::commodity
    NexusQ::cross_asset
    NexusQ::risk
)

# Tests
if(NEXUSQ_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Examples
if(NEXUSQ_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
