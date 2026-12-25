cmake_minimum_required(VERSION 3.15...3.31)

add_executable(feature_benchmark benchmark.cpp)
target_link_libraries(feature_benchmark PRIVATE feature_extractor)
