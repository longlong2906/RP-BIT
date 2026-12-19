# Exact SEM-risk exposure integral.
if(TERRAIN_WITH_OMPL)
  target_sources(terrain_ompl PRIVATE src/SemExposure.cpp)

  add_executable(sem_exposure_tests tests/unit/sem_exposure_tests.cpp)
  target_link_libraries(sem_exposure_tests PRIVATE terrain_ompl)

  add_test(NAME sem_exposure_integral COMMAND sem_exposure_tests)
  set_tests_properties(sem_exposure_integral PROPERTIES LABELS sem_exposure TIMEOUT 120)
  if(WIN32)
    set_tests_properties(sem_exposure_integral PROPERTIES ENVIRONMENT_MODIFICATION
      "PATH=path_list_prepend:${CMAKE_SOURCE_DIR}/.deps/install/lib;PATH=path_list_prepend:C:/mingw64/bin")
  endif()
endif()
