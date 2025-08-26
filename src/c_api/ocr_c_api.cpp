#include "ocr/ocr_c_api.h"
#include "ocr/pipeline.hpp"
#include "ocr/itext_detector.hpp"
#include "ocr/itext_recognizer.hpp"
#include "ocr/core.hpp"
#ifdef USE_ONNXRUNTIME
  #include "backends/ort_detector.hpp"
  #include "backends/ort_recognizer.hpp"
#endif
#ifdef USE_RKNN
  #include "backends/rknn_detector.hpp"
  #include "backends/rknn_recognizer.hpp"
#endif
#include <opencv2/imgcodecs.hpp>
#include <vector>
#include <memory>
#include <string>

struct OCRHandle_t {
  std::unique_ptr<OCRPipeline> pipe;
  std::vector<std::string> text_buf;
  std::vector<OCRWordC> word_view;
};

OCRHandle ocr_create(const char* det_model, const char* rec_model, const char* keys_path){
  OCRConfig cfg; if(det_model) cfg.det_model=det_model; if(rec_model) cfg.rec_model=rec_model; if(keys_path) cfg.keys_path=keys_path;
#ifdef USE_RKNN
  auto det = std::make_unique<RKNNTextDetector>(cfg.det_model, cfg.max_side_len, cfg.det_thresh, cfg.box_thresh, cfg.unclip_ratio);
  auto rec = std::make_unique<RKNNTextRecognizer>(cfg.rec_model, cfg.keys_path);
#else
  auto det = std::make_unique<ORTTextDetector>(cfg.det_model, cfg.max_side_len, cfg.det_thresh, cfg.box_thresh, cfg.unclip_ratio);
  auto rec = std::make_unique<ORTTextRecognizer>(cfg.rec_model, cfg.keys_path);
#endif
  auto h = new OCRHandle_t; h->pipe = std::make_unique<OCRPipeline>(std::move(det), std::move(rec), cfg); return h;
}

void ocr_destroy(OCRHandle h){ if(h){ delete h; } }

OCRResultC ocr_run_image(OCRHandle h, const char* image_path){
  static OCRResultC empty{nullptr,0};
  if(!h || !image_path) return empty;
  cv::Mat img = cv::imread(image_path); if(img.empty()) return empty;
  OCRResult r = h->pipe->run(img);
  h->text_buf.clear(); h->word_view.clear(); h->text_buf.reserve(r.words.size()); h->word_view.reserve(r.words.size());
  for(auto& w : r.words){
    h->text_buf.push_back(w.text);
    OCRWordC wc{}; wc.text = h->text_buf.back().c_str(); wc.score = w.score; 
    for(int i=0;i<8;i++) wc.box.points[i]=w.box.points[i]; wc.box.score=w.box.score;
    h->word_view.push_back(wc);
  }
  OCRResultC view{ h->word_view.data(), h->word_view.size() };
  return view;
}