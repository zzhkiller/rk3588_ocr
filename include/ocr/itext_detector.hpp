#pragma once
#include "ocr/core.hpp"

class ITextDetector {
public:
  virtual ~ITextDetector() = default;
  virtual std::vector<OCRBox> detect(const cv::Mat& bgr) = 0;
};