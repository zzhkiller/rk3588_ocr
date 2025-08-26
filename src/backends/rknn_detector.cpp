#ifdef USE_RKNN
#include "backends/rknn_detector.hpp"
#include "ocr/decoder.hpp"
#include <opencv2/imgproc.hpp>
#include <vector>
#include <cstdio>

RKNNTextDetector::RKNNTextDetector(const std::string& rknn_path, int max_side_len,
                                   float det_thresh, float box_thresh, float unclip)
  : max_side_(max_side_len), det_thresh_(det_thresh), box_thresh_(box_thresh), unclip_(unclip) {
  FILE* fp = fopen(rknn_path.c_str(), "rb"); if(!fp) return;
  fseek(fp, 0, SEEK_END); long size = ftell(fp); fseek(fp,0,SEEK_SET);
  std::vector<uint8_t> buf(size); fread(buf.data(),1,size,fp); fclose(fp);
  rknn_init(&ctx_, buf.data(), size, 0);
}
RKNNTextDetector::~RKNNTextDetector(){ if(ctx_) rknn_destroy(ctx_); }
std::vector<OCRBox> RKNNTextDetector::detect(const cv::Mat& bgr){
  // TODO: rknn_inputs_set / rknn_run / rknn_outputs_get，得到 prob_mat -> db_postprocess
  return {};
}
#endif