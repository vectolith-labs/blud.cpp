add_executable(blud_quickstart quickstart.cpp)
target_link_libraries(blud_quickstart PRIVATE blud::blud)

add_executable(blud_infer infer.cpp)
target_link_libraries(blud_infer PRIVATE blud::blud)

add_executable(blud_bench bench.cpp)
target_link_libraries(blud_bench PRIVATE blud::blud)
