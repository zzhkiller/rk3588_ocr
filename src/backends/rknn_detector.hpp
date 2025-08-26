#pragma once
#ifdef USE_RKNN
#include "ocr/itext_detector.hpp"
#include <rknn_api.h>
class RKNNTextDetector : public ITextDetector {
public:
  RKNNTextDetector(const std::string& rknn_path, int max_side_len, float det_thresh,
                   float box_thresh, float unclip_ratio);
  ~RKNNTextDetector();
  std::vector<OCRBox> detect(const cv::Mat& bgr) override;
private:
  rknn_context ctx_ = 0; int max_side_; float det_thresh_, box_thresh_, unclip_;
};
#endif