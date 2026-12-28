# Builds the library with cargo and provides it as the target `wgridrs::wgridrs`.
#
# Links statically unless BUILD_SHARED_LIBS is set.

cmake_minimum_required(VERSION 3.21)
file(STRINGS ${CMAKE_CURRENT_LIST_DIR}/../../Cargo.toml version REGEX "^version = " LIMIT_COUNT 1)
string(REGEX MATCH "[0-9.]+" version "${version}")
project(wgridrs VERSION ${version} LANGUAGES C CXX)

option(WGRIDRS_INSTALL "Install the library, its headers and a CMake package"
       ${PROJECT_IS_TOP_LEVEL})

set(WGRIDRS_GPU "" CACHE STRING "Kinds of GPUs to support: any of cuda, hip, metal and vulkan")

find_program(CARGO cargo REQUIRED)
find_package(Threads REQUIRED)

if(BUILD_SHARED_LIBS)
  set(type SHARED)
  set(dependencies "")
else()
  set(type STATIC)
  set(dependencies Threads::Threads ${CMAKE_DL_LIBS} m)
  if("cuda" IN_LIST WGRIDRS_GPU OR "hip" IN_LIST WGRIDRS_GPU)
    # For LLVM, which compiles the kernels.
    list(APPEND dependencies stdc++)
  endif()
  if("metal" IN_LIST WGRIDRS_GPU)
    # From `cargo rustc --crate-type staticlib -- --print native-static-libs`.
    foreach(framework CoreFoundation CoreGraphics Foundation IOKit Metal QuartzCore)
      list(APPEND dependencies "-framework ${framework}")
    endforeach()
    list(APPEND dependencies objc iconv)
  endif()
endif()
set(directory ${CMAKE_CURRENT_BINARY_DIR}/cargo)
set(filename ${CMAKE_${type}_LIBRARY_PREFIX}wgridrs${CMAKE_${type}_LIBRARY_SUFFIX})
set(library ${directory}/release/${filename})

string(REPLACE ";" "," features "${WGRIDRS_GPU}")
add_custom_target(
  wgridrs_cargo ALL
  COMMAND ${CARGO} build --release --locked --package wgridrs-c --target-dir ${directory}
          --features=${features}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  BYPRODUCTS ${library}
  USES_TERMINAL)

add_library(wgridrs::wgridrs ${type} IMPORTED GLOBAL)
add_dependencies(wgridrs::wgridrs wgridrs_cargo)
set_target_properties(wgridrs::wgridrs PROPERTIES IMPORTED_LOCATION ${library} IMPORTED_NO_SONAME TRUE)
target_include_directories(wgridrs::wgridrs INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(wgridrs::wgridrs INTERFACE ${dependencies})
# For wgridrs.hpp. This does not affect C.
target_compile_features(wgridrs::wgridrs INTERFACE cxx_std_17)

if(WGRIDRS_INSTALL)
  include(CMakePackageConfigHelpers)
  include(GNUInstallDirs)
  set(package_directory ${CMAKE_INSTALL_LIBDIR}/cmake/wgridrs)
  configure_package_config_file(
    wgridrsConfig.cmake.in wgridrsConfig.cmake
    INSTALL_DESTINATION ${package_directory}
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR)
  # Versions before 1.0 may differ in every minor release.
  write_basic_package_version_file(wgridrsConfigVersion.cmake COMPATIBILITY SameMinorVersion)
  install(FILES ${library} DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(FILES include/wgridrs.h include/wgridrs.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/wgridrsConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/wgridrsConfigVersion.cmake
          DESTINATION ${package_directory})
endif()

if(PROJECT_IS_TOP_LEVEL)
  enable_testing()
  add_executable(c tests/test.c)
  add_executable(cpp17 tests/test.cpp)
  add_executable(cpp20 tests/test.cpp)
  add_executable(guide tests/guide.cpp)
  add_executable(example_c examples/image.c)
  add_executable(example_cpp examples/image.cpp)
  foreach(test c cpp17 cpp20 guide example_c example_cpp)
    target_link_libraries(${test} PRIVATE wgridrs::wgridrs m)
    target_compile_options(${test} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    # Also shows warnings about the headers of the library.
    set_target_properties(${test} PROPERTIES NO_SYSTEM_FROM_IMPORTED TRUE)
    if(WGRIDRS_GPU)
      target_compile_definitions(${test} PRIVATE TEST_GPU)
    endif()
    add_test(NAME ${test} COMMAND ${test})
  endforeach()
  set_tests_properties(example_c example_cpp PROPERTIES PASS_REGULAR_EXPRESSION "source: 2\\.000")
  target_compile_definitions(c PRIVATE PACKAGE_VERSION="${PROJECT_VERSION}")
  target_compile_features(c PRIVATE c_std_99)
  target_compile_features(cpp17 PRIVATE cxx_std_17)
  target_compile_features(cpp20 PRIVATE cxx_std_20)
  target_compile_features(guide PRIVATE cxx_std_20)
  target_compile_features(example_c PRIVATE c_std_99)
endif()
