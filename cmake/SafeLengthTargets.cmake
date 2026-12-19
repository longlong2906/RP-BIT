# Safe domain: SEM support, risk cap and swept slope cap.
target_sources(terrain25d PRIVATE src/Safety.cpp)

add_executable(safety_tests tests/unit/safety_tests.cpp)
target_link_libraries(safety_tests PRIVATE terrain25d)
add_test(NAME safe_length_unit COMMAND safety_tests)

add_executable(safety_check apps/safety_check.cpp)
target_link_libraries(safety_check PRIVATE terrain25d)

add_test(NAME safe_length_field COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_safe_length_field.py)

add_test(NAME safe_length_oracle COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/test_safe_length_oracle.py
  --cli $<TARGET_FILE:safety_check>)

set_tests_properties(safe_length_unit safe_length_field safe_length_oracle
  PROPERTIES LABELS safe_length)
