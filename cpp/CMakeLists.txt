cmake_minimum_required(VERSION 3.15...3.31)

project(FeatureExtractorONNX VERSION 1.0
                             DESCRIPTION "Multi-Model C++23 Feature Extraction Library (DINOv2, OSNet, CLIP, generic)"
                             LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

set(FE_IS_STANDALONE TRUE)

option(ENABLE_TESTS "Enable C++ tests" OFF)

include(CTest)
include(CMakePackageConfigHelpers)

add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/src)
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/examples)
add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/benchmarks)

if(ENABLE_TESTS)
  add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/tests)
endif()

set(FE_CMAKE_DIR lib/cmake/feature_extractor)

install(EXPORT feature_extractorTargets
  NAMESPACE feature_extractor::
  DESTINATION ${FE_CMAKE_DIR}
)

configure_package_config_file(
  ${CMAKE_CURRENT_LIST_DIR}/cmake/feature_extractorConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/feature_extractorConfig.cmake
  INSTALL_DESTINATION ${FE_CMAKE_DIR}
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/feature_extractorConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/feature_extractorConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/feature_extractorConfigVersion.cmake
  DESTINATION ${FE_CMAKE_DIR}
)
