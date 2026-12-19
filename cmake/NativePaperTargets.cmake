# Schema 11 is opt-in at runtime; all legacy worker defaults remain unchanged.
add_executable(putn_paper_tests tests/test_putn_paper.cpp)
target_link_libraries(putn_paper_tests PRIVATE putn_static)
add_test(NAME putn_paper COMMAND putn_paper_tests)
foreach(name native_session_policy native_paper_oracle sem_native_planner native_paper_worker)
  add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_${name}.py)
endforeach()
add_test(NAME native_models COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_SOURCE_DIR}/tests/test_native_models.py --library $<TARGET_FILE:terrain_compare_c>)
