#pragma once
#ifdef USE_ONNXRUNTIME
#include "ocr/itext_detector.hpp"
#include <onnxruntime_cxx_api.h>

class ORTTextDetector : public ITextDetector {
public:
  ORTTextDetector(const std::string& model_path, int max_side_len, float det_thresh,
                  float box_thresh, float unclip_ratio);
  std::vector<OCRBox> detect(const cv::Mat& bgr) override;
private:
  Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "ocr-det"};
  Ort::Session session_{nullptr};
  Ort::SessionOptions opts_;
  int max_side_;
  float det_thresh_, box_thresh_, unclip_;
};
#endif