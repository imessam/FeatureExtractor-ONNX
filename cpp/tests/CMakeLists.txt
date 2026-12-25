cmake_minimum_required(VERSION 3.15...3.31)

find_package(GTest QUIET)
if(GTest_FOUND)
  message(STATUS "FeatureExtractor-ONNX: using system GTest ${GTest_VERSION}")
else()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(fe_tests
  test_config.cpp
  test_similarity.cpp
  test_factory.cpp
  test_extractors.cpp
)

target_compile_features(fe_tests PUBLIC cxx_std_23)
target_link_libraries(fe_tests PRIVATE feature_extractor GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(fe_tests)
