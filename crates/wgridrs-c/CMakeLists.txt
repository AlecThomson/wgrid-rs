# Builds the library with cargo and provides it as the target `wgridrs::wgridrs`.
#
# Links statically unless BUILD_SHARED_LIBS is set.

cmake_minimum_required(VERSION 3.20)
project(wgridrs LANGUAGES C CXX)

find_program(CARGO cargo REQUIRED)
find_package(Threads REQUIRED)

if(BUILD_SHARED_LIBS)
  set(type SHARED)
else()
  set(type STATIC)
endif()
set(directory ${CMAKE_CURRENT_BINARY_DIR}/cargo)
set(library ${directory}/release/${CMAKE_${type}_LIBRARY_PREFIX}wgridrs${CMAKE_${type}_LIBRARY_SUFFIX})

add_custom_target(
  wgridrs_cargo
  COMMAND ${CARGO} build --release --locked --package wgridrs-c --target-dir ${directory}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  BYPRODUCTS ${library}
  USES_TERMINAL)

add_library(wgridrs::wgridrs ${type} IMPORTED GLOBAL)
add_dependencies(wgridrs::wgridrs wgridrs_cargo)
set_target_properties(wgridrs::wgridrs PROPERTIES IMPORTED_LOCATION ${library} IMPORTED_NO_SONAME TRUE)
target_include_directories(wgridrs::wgridrs INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(NOT BUILD_SHARED_LIBS)
  target_link_libraries(wgridrs::wgridrs INTERFACE Threads::Threads ${CMAKE_DL_LIBS} m)
endif()

if(PROJECT_IS_TOP_LEVEL)
  enable_testing()
  foreach(test c cpp)
    add_executable(${test} tests/test.${test})
    target_link_libraries(${test} PRIVATE wgridrs::wgridrs m)
    target_compile_options(${test} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME ${test} COMMAND ${test})
  endforeach()
  foreach(language c cpp)
    add_executable(example_${language} examples/image.${language})
    target_link_libraries(example_${language} PRIVATE wgridrs::wgridrs m)
    target_compile_options(example_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME example_${language} COMMAND example_${language})
    set_tests_properties(example_${language} PROPERTIES PASS_REGULAR_EXPRESSION "source: 2\\.000")
  endforeach()
  target_compile_features(c PRIVATE c_std_99)
  target_compile_features(cpp PRIVATE cxx_std_17)
  target_compile_features(example_c PRIVATE c_std_99)
  target_compile_features(example_cpp PRIVATE cxx_std_17)
endif()
