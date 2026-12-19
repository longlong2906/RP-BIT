find_package(Eigen3 3.3 REQUIRED NO_MODULE)

set_target_properties(terrain25d PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(putn_static STATIC src/PutnStatic.cpp)
set_target_properties(putn_static PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(putn_static PUBLIC terrain25d Eigen3::Eigen)

add_library(terrain_compare_c SHARED src/TerrainC.cpp)
target_compile_definitions(terrain_compare_c PRIVATE TERRAIN_C_EXPORTS)
target_link_libraries(terrain_compare_c PRIVATE putn_static)

add_executable(putn_static_tests tests/test_putn_static.cpp)
target_link_libraries(putn_static_tests PRIVATE putn_static)
add_test(NAME putn_static COMMAND putn_static_tests)

add_test(NAME terrain_capi COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_terrain_capi.py --library $<TARGET_FILE:terrain_compare_c>)
