cmake_minimum_required(VERSION 3.15...3.31)

add_executable(feature_extract_cli extract_cli.cpp)
target_link_libraries(feature_extract_cli PRIVATE feature_extractor)

add_executable(feature_demo demo.cpp)
target_link_libraries(feature_demo PRIVATE feature_extractor)
