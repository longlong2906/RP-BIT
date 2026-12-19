if(TERRAIN_WITH_OMPL)
  target_sources(terrain_ompl PRIVATE src/RpOmpl.cpp)

  add_executable(rp_ompl_tests tests/integration/rp_ompl_tests.cpp)
  target_link_libraries(rp_ompl_tests PRIVATE terrain_ompl)

  add_test(NAME rp_ompl_core COMMAND rp_ompl_tests)
  set_tests_properties(rp_ompl_core PROPERTIES LABELS rp_bit TIMEOUT 600)
  if(WIN32)
    set_tests_properties(rp_ompl_core PROPERTIES ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:${CMAKE_SOURCE_DIR}/.deps/install/lib;PATH=path_list_prepend:C:/mingw64/bin")
  endif()

  add_test(NAME rp_ompl_worker COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_SOURCE_DIR}/tests/test_rp_ompl_worker.py --worker $<TARGET_FILE:terrain_benchmark>)
  set_tests_properties(rp_ompl_worker PROPERTIES LABELS rp_bit RUN_SERIAL TRUE TIMEOUT 900)
endif()
