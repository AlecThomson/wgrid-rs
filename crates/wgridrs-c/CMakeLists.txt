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
  target_compile_features(c PRIVATE c_std_99)
  target_compile_features(cpp PRIVATE cxx_std_17)
endif()
