cmake_minimum_required(VERSION 3.20)
project(blud_cpp VERSION 0.1.0 DESCRIPTION "Native C++ agent runtime for BLUD" LANGUAGES CXX)

option(BLUD_BUILD_TESTS "Build blud.cpp tests" ON)
option(BLUD_BUILD_EXAMPLES "Build blud.cpp examples" ON)

add_library(blud src/runtime.cpp)
add_library(blud::blud ALIAS blud)
target_compile_features(blud PUBLIC cxx_std_20)
target_include_directories(blud PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
set_target_properties(blud PROPERTIES CXX_EXTENSIONS OFF VERSION ${PROJECT_VERSION} SOVERSION ${PROJECT_VERSION_MAJOR})

if(MSVC)
    target_compile_options(blud PRIVATE /W4 /permissive-)
else()
    target_compile_options(blud PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(BLUD_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
if(BLUD_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
