cmake_minimum_required(VERSION 3.20)
project(hbm_scheduler LANGUAGES CXX)

set(RAMULATOR_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/submodules/ramulator2" CACHE PATH
    "Ramulator 2.1 source tree or project-owned build copy")
find_library(RAMULATOR_LIBRARY NAMES ramulator HINTS "${RAMULATOR_ROOT}" REQUIRED)
find_path(RAMULATOR_FMT_INCLUDE fmt/format.h HINTS "${RAMULATOR_ROOT}/ext/fmt/include" REQUIRED)

add_library(hbm_epoch_driver SHARED src_extensions/native/epoch_driver.cpp)
target_compile_features(hbm_epoch_driver PRIVATE cxx_std_20)
target_include_directories(hbm_epoch_driver PRIVATE "${RAMULATOR_ROOT}/src" "${RAMULATOR_FMT_INCLUDE}")
target_link_libraries(hbm_epoch_driver PRIVATE "${RAMULATOR_LIBRARY}")
