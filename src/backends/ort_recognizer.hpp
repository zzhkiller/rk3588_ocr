#pragma once
#ifdef USE_ONNXRUNTIME
#include "ocr/itext_recognizer.hpp"
#include <onnxruntime_cxx_api.h>

class ORTTextRecognizer : public ITextRecognizer {
public:
  ORTTextRecognizer(const std::string& model_path, const std::string& keys_path);
  OCRWord recognize(const cv::Mat& line_img, const OCRBox& from_box) override;
private:
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "ocr-rec"};
  Ort::Session session_{nullptr};
  Ort::SessionOptions opts_;
  std::vector<std::string> keys_;
};
#endif