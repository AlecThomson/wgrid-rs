# Uses the library as another project does after it is installed.

cmake_minimum_required(VERSION 3.21)
project(package LANGUAGES C CXX)
enable_testing()

find_package(wgridrs REQUIRED)
foreach(language c cpp)
  add_executable(example_${language} ../../examples/image.${language})
  target_link_libraries(example_${language} PRIVATE wgridrs::wgridrs m)
  add_test(NAME example_${language} COMMAND example_${language})
  set_tests_properties(example_${language} PROPERTIES PASS_REGULAR_EXPRESSION "source: 2\\.000")
endforeach()
