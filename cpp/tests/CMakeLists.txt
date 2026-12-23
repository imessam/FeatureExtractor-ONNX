cmake_minimum_required(VERSION 3.15...3.31)

add_executable(fe_tests
  test_config.cpp
  test_similarity.cpp
  test_factory.cpp
  test_extractors.cpp
)

target_link_libraries(fe_tests PRIVATE feature_extractor GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(fe_tests)
