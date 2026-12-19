add_library(terrain_ompl src/OmplIntegration.cpp)
target_link_libraries(terrain_ompl PUBLIC terrain25d ompl::ompl)

# Build Boost.JSON implementation once, from the same pinned Boost headers.
add_library(terrain_json src/Json.cpp)
target_link_libraries(terrain_json PUBLIC ompl::ompl)

add_executable(terrain_benchmark apps/terrain_benchmark.cpp)
target_link_libraries(terrain_benchmark PRIVATE terrain_ompl terrain_json)

add_executable(ompl_adapter_tests tests/integration/ompl_adapter_tests.cpp)
target_link_libraries(ompl_adapter_tests PRIVATE terrain_ompl)
add_test(NAME ompl_adapter COMMAND ompl_adapter_tests)

add_executable(aitstar_patch_tests tests/integration/aitstar_patch_tests.cpp)
target_link_libraries(aitstar_patch_tests PRIVATE terrain_ompl)
add_test(NAME aitstar_paper_formulas COMMAND aitstar_patch_tests ${CMAKE_SOURCE_DIR}/.deps/ompl-1.7.0)

if(WIN32)
  # Restrict runtime lookup to these tests; no global PATH modification.
  set_tests_properties(ompl_adapter aitstar_paper_formulas PROPERTIES
    ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CMAKE_SOURCE_DIR}/.deps/install/lib;PATH=path_list_prepend:C:/mingw64/bin")
endif()
