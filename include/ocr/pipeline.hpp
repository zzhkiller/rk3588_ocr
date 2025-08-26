#pragma once
#include "ocr/core.hpp"
#include <memory>

class ITextDetector; class ITextRecognizer;

class OCRPipeline {
public:
  OCRPipeline(std::unique_ptr<ITextDetector> det,
              std::unique_ptr<ITextRecognizer> rec,
              const OCRConfig& cfg);
  OCRResult run(const cv::Mat& bgr);
private:
  std::unique_ptr<ITextDetector> det_;
  std::unique_ptr<ITextRecognizer> rec_;
  OCRConfig cfg_;
};