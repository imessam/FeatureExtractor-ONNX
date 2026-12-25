cmake_minimum_required(VERSION 3.15...3.31)

get_filename_component(FE_PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
include(${FE_PROJECT_ROOT}/cpp/cmake/common.cmake)
include(${FE_PROJECT_ROOT}/libs/CMakeLists.txt)

set(FE_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/types.cpp
  ${CMAKE_CURRENT_LIST_DIR}/similarity.cpp
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/base_onnx_extractor.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_dinov2.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_osnet.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_clip.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_generic.cpp
  ${CMAKE_CURRENT_LIST_DIR}/extractor_factory.cpp
)

if(NOT TARGET feature_extractor)
  add_library(feature_extractor STATIC ${FE_SOURCES})

  target_compile_features(feature_extractor PUBLIC cxx_std_23)

  target_compile_definitions(feature_extractor PUBLIC
    "SOURCE_ROOT_FEATURE_EXTRACTOR=${FE_PROJECT_ROOT}"
  )

  target_include_directories(feature_extractor PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<INSTALL_INTERFACE:include>
  )

  target_link_libraries(feature_extractor PUBLIC ${libs_targets_feature_extractor})

  if(FE_IS_STANDALONE)
    set(_fe_install_targets
      feature_extractor
      detection_data
      config_utils
      onnx_runtime_wrapper
    )
    if(TARGET external_logger)
      list(APPEND _fe_install_targets external_logger)
    endif()
    install(TARGETS ${_fe_install_targets}
      EXPORT feature_extractorTargets
      ARCHIVE DESTINATION lib
      LIBRARY DESTINATION lib
      RUNTIME DESTINATION bin
      INCLUDES DESTINATION include
    )
    install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
      DESTINATION include
    )
  endif()
endif()
