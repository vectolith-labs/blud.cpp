add_executable(blud_runtime_tests runtime_tests.cpp)
target_link_libraries(blud_runtime_tests PRIVATE blud::blud)
add_test(NAME blud_runtime_tests COMMAND blud_runtime_tests)
