#ifdef USE_RKNN
#include "backends/rknn_recognizer.hpp"
#include "ocr/decoder.hpp"
#include <opencv2/imgproc.hpp>

RKNNTextRecognizer::RKNNTextRecognizer(const std::string& rknn_path, const std::string& keys_path){
  // TODO: load RKNN and keys
}
RKNNTextRecognizer::~RKNNTextRecognizer(){ if(ctx_) rknn_destroy(ctx_); }
OCRWord RKNNTextRecognizer::recognize(const cv::Mat& line_img, const OCRBox& box){
  // TODO: preprocess -> rknn -> decode
  OCRWord w; w.text=""; w.score=0; w.box=box; return w;
}
#endif