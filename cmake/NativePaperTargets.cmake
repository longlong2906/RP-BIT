# Comparison methods (PUTN, SEM-RRT*), test maps, trial execution and the independent validation.
add_executable(putn_paper_tests tests/test_putn_paper.cpp)
target_link_libraries(putn_paper_tests PRIVATE putn_static)
add_test(NAME putn_paper COMMAND putn_paper_tests)

foreach(name native_paper_oracle oracle_clipping_roundoff shared_sem_evaluator sem_native_planner
             native_paper_worker terrain_maps trial_execution trial_validation)
  add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_${name}.py)
endforeach()

set_tests_properties(trial_execution PROPERTIES RUN_SERIAL TRUE)

add_test(NAME native_models COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_SOURCE_DIR}/tests/test_native_models.py --library $<TARGET_FILE:terrain_compare_c>)
