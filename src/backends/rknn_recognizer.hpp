#pragma once
#ifdef USE_RKNN
#include "ocr/itext_recognizer.hpp"
#include <rknn_api.h>
class RKNNTextRecognizer : public ITextRecognizer {
public:
  RKNNTextRecognizer(const std::string& rknn_path, const std::string& keys_path);
  ~RKNNTextRecognizer();
  OCRWord recognize(const cv::Mat& line_img, const OCRBox& from_box) override;
private:
  rknn_context ctx_ = 0; std::vector<std::string> keys_;
};
#endif