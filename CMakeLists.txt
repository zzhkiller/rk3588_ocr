cmake_minimum_required(VERSION 3.16)
project(rk3588_ocr LANGUAGES CXX)

option(DEPLOY_RKNN "Build with RKNN backend" OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)

include_directories(
    ${OpenCV_INCLUDE_DIRS}
    /Users/zhaozhouxing/libs/onnxruntime/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src   # ← 关键：让编译器找到 backends/ort_detector.hpp
    ${PROJECT_SOURCE_DIR}/include
)

if(NOT DEPLOY_RKNN)
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
  find_package(ONNXRuntime REQUIRED)
  add_definitions(-DUSE_ONNXRUNTIME)
endif()

# ONNXRuntime (手动指定路径)
set(ONNXRUNTIME_ROOT /Users/zhaozhouxing/libs/onnxruntime)
include_directories(${ONNXRUNTIME_ROOT}/include)
link_directories(${ONNXRUNTIME_ROOT}/lib)
# include_directories(${PROJECT_SOURCE_DIR}/include)

add_executable(ocr_cli src/main.cpp src/pipeline.cpp src/decoder.cpp)
add_library(ocr SHARED src/c_api/ocr_c_api.cpp src/pipeline.cpp src/decoder.cpp)
add_executable(ocr_bench src/bench.cpp src/pipeline.cpp src/decoder.cpp)

if(DEPLOY_RKNN)
  add_definitions(-DUSE_RKNN)
  target_sources(ocr_cli PRIVATE src/backends/rknn_detector.cpp src/backends/rknn_recognizer.cpp)
  target_sources(ocr PRIVATE src/backends/rknn_detector.cpp src/backends/rknn_recognizer.cpp)
  target_sources(ocr_bench PRIVATE src/backends/rknn_detector.cpp src/backends/rknn_recognizer.cpp)
  target_link_libraries(ocr_cli PRIVATE ${OpenCV_LIBS} rknn_api)
  target_link_libraries(ocr PRIVATE ${OpenCV_LIBS} rknn_api)
  target_link_libraries(ocr_bench PRIVATE ${OpenCV_LIBS} rknn_api)
else()
  target_sources(ocr_cli PRIVATE src/backends/ort_detector.cpp src/backends/ort_recognizer.cpp)
  target_sources(ocr PRIVATE src/backends/ort_detector.cpp src/backends/ort_recognizer.cpp)
  target_sources(ocr_bench PRIVATE src/backends/ort_detector.cpp src/backends/ort_recognizer.cpp)
  target_link_libraries(ocr_cli PRIVATE ${OpenCV_LIBS} onnxruntime)
  target_link_libraries(ocr PRIVATE ${OpenCV_LIBS} onnxruntime)
  target_link_libraries(ocr_bench PRIVATE ${OpenCV_LIBS} onnxruntime)
endif()

install(TARGETS ocr_cli ocr ocr_bench RUNTIME DESTINATION bin LIBRARY DESTINATION lib)