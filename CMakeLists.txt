cmake_minimum_required(VERSION 3.20)
project(bitstar_25d VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TERRAIN_WITH_OMPL "Build the real OMPL BIT* worker" ON)

include(CTest)

add_library(terrain25d src/Terrain.cpp)
target_include_directories(terrain25d PUBLIC include)

if(MSVC)
  target_compile_options(terrain25d PRIVATE /W4)
else()
  target_compile_options(terrain25d PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(terrain_cli apps/terrain_cli.cpp)
target_link_libraries(terrain_cli PRIVATE terrain25d)

add_executable(terrain_tests tests/unit/terrain_tests.cpp)
target_link_libraries(terrain_tests PRIVATE terrain25d)
add_test(NAME terrain_unit COMMAND terrain_tests)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME independent_geometry COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_SOURCE_DIR}/tests/test_geometry.py --cli $<TARGET_FILE:terrain_cli>)

if(TERRAIN_WITH_OMPL)
  find_package(ompl 1.7.0 EXACT CONFIG REQUIRED)
  include(cmake/OmplTargets.cmake)
endif()

include(cmake/TerrainCompareTargets.cmake)
include(cmake/NativePaperTargets.cmake)
include(cmake/SafeLengthTargets.cmake)
include(cmake/SemExposureTargets.cmake)
include(cmake/RpBitTargets.cmake)
include(cmake/RpRefineReplayTargets.cmake)
include(cmake/RpBitFastTargets.cmake)
include(cmake/RpLatticeTargets.cmake)
include(cmake/RpOmplTargets.cmake)
include(cmake/SemCppTargets.cmake)
