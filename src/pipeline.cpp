#include "ocr/pipeline.hpp"
#include "ocr/itext_detector.hpp"
#include "ocr/itext_recognizer.hpp"
#include "ocr/decoder.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>

OCRPipeline::OCRPipeline(std::unique_ptr<ITextDetector> det,
                         std::unique_ptr<ITextRecognizer> rec,
                         const OCRConfig& cfg)
 : det_(std::move(det)), rec_(std::move(rec)), cfg_(cfg) {}

OCRResult OCRPipeline::run(const cv::Mat& bgr){
  OCRResult r;
  auto boxes = det_->detect(bgr);
  std::sort(boxes.begin(), boxes.end(), [](const OCRBox& a, const OCRBox& b){
    return a.points[1]<b.points[1] || (a.points[1]==b.points[1] && a.points[0]<b.points[0]);
  });
  for(auto& b : boxes){
    cv::Mat crop = warp_and_crop_quad(bgr, b, 32);
    auto w = rec_->recognize(crop, b);
    if(!w.text.empty()) r.words.push_back(std::move(w));
  }
  return r;
}