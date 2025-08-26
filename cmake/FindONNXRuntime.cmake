# Try CMake config first
find_package(onnxruntime CONFIG QUIET)
if(onnxruntime_FOUND)
  message(STATUS "Found ONNX Runtime via CONFIG")
  return()
endif()

# Fallback to environment variable ONNXRUNTIME_DIR
if(DEFINED ENV{ONNXRUNTIME_DIR})
  set(ORT_CMAKE_DIR "$ENV{ONNXRUNTIME_DIR}")
elseif(ONNXRUNTIME_DIR)
  set(ORT_CMAKE_DIR "${ONNXRUNTIME_DIR}")
endif()

if(ORT_CMAKE_DIR AND EXISTS "${ORT_CMAKE_DIR}/onnxruntime-config.cmake")
  include("${ORT_CMAKE_DIR}/onnxruntime-config.cmake")
  message(STATUS "Found ONNX Runtime via ONNXRUNTIME_DIR: ${ORT_CMAKE_DIR}")
else()
  message(FATAL_ERROR "ONNX Runtime not found. Install via brew or set ONNXRUNTIME_DIR.")
endif()