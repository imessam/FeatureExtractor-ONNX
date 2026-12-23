cmake_minimum_required(VERSION 3.15...3.31)

set(FE_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/types.cpp
  ${CMAKE_CURRENT_LIST_DIR}/similarity.cpp
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/onnx_runtime.cpp
  ${CMAKE_CURRENT_LIST_DIR}/base_onnx_extractor.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_dinov2.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_osnet.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_clip.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_generic.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_factory.cpp
)

get_filename_component(FE_PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

if(NOT TARGET feature_extractor)
  add_library(feature_extractor STATIC ${FE_SOURCES})

  target_compile_features(feature_extractor PUBLIC cxx_std_20)

  target_compile_definitions(feature_extractor PUBLIC
    "SOURCE_ROOT_FEATURE_EXTRACTOR=${FE_PROJECT_ROOT}"
  )

  target_include_directories(feature_extractor PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<BUILD_INTERFACE:${ONNXRUNTIME_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
  )
  foreach(_inc_dir IN LISTS libs_include_feature_extractor)
    target_include_directories(feature_extractor PUBLIC
      $<BUILD_INTERFACE:${_inc_dir}>
    )
  endforeach()

  set(FE_DEPS
    config_utils
    yaml-cpp
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBRARY}
    Threads::Threads
  )

  if(HAS_EXTERNAL_LOGGER_FOUND AND TARGET Logger::logger)
    target_compile_definitions(feature_extractor PUBLIC HAS_EXTERNAL_LOGGER=1)
    list(APPEND FE_DEPS Logger::logger)
  endif()

  target_link_libraries(feature_extractor PUBLIC ${FE_DEPS})

  if(FE_CLANG_TIDY_CMD)
    set_target_properties(feature_extractor PROPERTIES
      CXX_CLANG_TIDY "${FE_CLANG_TIDY_CMD}"
    )
  endif()

  install(TARGETS feature_extractor config_utils
    EXPORT feature_extractorTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
  )

  install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
    DESTINATION include
  )

  install(DIRECTORY ${FE_PROJECT_ROOT}/libs/DetectionData/cpp/include/
    DESTINATION include
  )

  install(DIRECTORY ${FE_PROJECT_ROOT}/libs/Config/cpp/include/
    DESTINATION include
  )
endif()
