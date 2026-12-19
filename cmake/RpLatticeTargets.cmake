if(TERRAIN_WITH_OMPL)
  target_sources(terrain_ompl PRIVATE src/RpLattice.cpp)

  add_executable(rp_lattice_tests tests/integration/rp_lattice_tests.cpp)
  target_link_libraries(rp_lattice_tests PRIVATE terrain_ompl)

  add_test(NAME rp_lattice_core COMMAND rp_lattice_tests)
  set_tests_properties(rp_lattice_core PROPERTIES LABELS rp_bit TIMEOUT 600)
  if(WIN32)
    set_tests_properties(rp_lattice_core PROPERTIES ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:${CMAKE_SOURCE_DIR}/.deps/install/lib;PATH=path_list_prepend:C:/mingw64/bin")
  endif()

  add_test(NAME rp_lattice_worker COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_SOURCE_DIR}/tests/test_rp_lattice_worker.py --worker $<TARGET_FILE:terrain_benchmark>)
  set_tests_properties(rp_lattice_worker PROPERTIES LABELS rp_bit RUN_SERIAL TRUE TIMEOUT 900)
endif()
