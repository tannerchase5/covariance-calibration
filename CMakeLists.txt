cmake_minimum_required(VERSION 3.16)
project(ekf_covariance_dataset LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/external/eigen/Eigen/Core)
    message(FATAL_ERROR "Eigen submodule missing: run 'git submodule update --init'")
endif()

add_library(calibration STATIC
    cpp/AngRateEkf.cpp
    cpp/AttitudeEkf.cpp
    cpp/Ball1DEkf.cpp
    cpp/Singer9DEkf.cpp
    cpp/normalizeQuat.cpp
    cpp/rotFromQuat.cpp
)
target_include_directories(calibration PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
target_include_directories(calibration SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/external/eigen)
target_compile_definitions(calibration PUBLIC
    EIGEN_DONT_VECTORIZE
    EIGEN_DONT_ALIGN
)

add_executable(expand_dataset cpp/ExpandDataset.cpp cpp/DatasetIo.cpp)
target_link_libraries(expand_dataset PRIVATE calibration)
