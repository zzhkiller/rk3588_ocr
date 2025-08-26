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
#include <iostream>

static void print_json(const OCRResult& r){
  std::cout << "{\n  \"words\": [\n";
  for(size_t i=0;i<r.words.size();++i){
    const auto& w = r.words[i];
    std::cout << "    {\n";
    std::cout << "      \"text\": \"" << w.text << "\",\n";
    std::cout << "      \"score\": " << w.score << ",\n";
    std::cout << "      \"box\": { \"points\": [";
    for(int k=0;k<8;++k){ std::cout << w.box.points[k]; if(k<7) std::cout << ", "; }
    std::cout << "], \"score\": " << w.box.score << " }\n";
    std::cout << "    }" << (i+1<r.words.size()?",":"") << "\n";
  }
  std::cout << "  ]\n}" << std::endl;
}

int main(int argc, char** argv){
  if(argc<2){ std::cerr << "Usage: ocr_cli <image> [det_model] [rec_model] [keys.txt]\n"; return 1; }
  OCRConfig cfg; 
  if(argc>2) cfg.det_model = argv[2];
  if(argc>3) cfg.rec_model = argv[3];
  if(argc>4) cfg.keys_path = argv[4];

  cv::Mat img = cv::imread(argv[1]);
  if(img.empty()){ std::cerr << "Fail to read image: " << argv[1] << "\n"; return 2; }

#ifdef USE_RKNN
  auto det = std::make_unique<RKNNTextDetector>(cfg.det_model, cfg.max_side_len, cfg.det_thresh, cfg.box_thresh, cfg.unclip_ratio);
  auto rec = std::make_unique<RKNNTextRecognizer>(cfg.rec_model, cfg.keys_path);
#else
  auto det = std::make_unique<ORTTextDetector>(cfg.det_model, cfg.max_side_len, cfg.det_thresh, cfg.box_thresh, cfg.unclip_ratio);
  auto rec = std::make_unique<ORTTextRecognizer>(cfg.rec_model, cfg.keys_path);
#endif

  OCRPipeline pipe(std::move(det), std::move(rec), cfg);
  OCRResult r = pipe.run(img);
  print_json(r);
  return 0;
}