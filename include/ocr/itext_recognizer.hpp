#pragma once
#include "ocr/core.hpp"

class ITextRecognizer {
public:
  virtual ~ITextRecognizer() = default;
  virtual OCRWord recognize(const cv::Mat& line_img, const OCRBox& from_box) = 0;
};