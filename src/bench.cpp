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
#include <filesystem>
#include <chrono>
#include <iostream>
#include <fstream>
#include <unordered_map>

static std::unordered_map<std::string,std::string> load_labels(const std::string& path){
  std::unordered_map<std::string,std::string> m; if(path.empty()) return m;
  std::ifstream ifs(path); std::string line; 
  while(std::getline(ifs,line)){
    auto pos = line.find('\t'); if(pos==std::string::npos) continue;
    m[line.substr(0,pos)] = line.substr(pos+1);
  }
  return m;
}

int main(int argc, char** argv){
  if(argc<2){ std::cerr << "Usage: ocr_bench <image_dir> [labels.txt] [det_model] [rec_model] [keys.txt]\n"; return 1; }
  std::string imgdir = argv[1];
  std::string labels_path = argc>2?argv[2]:"";
  OCRConfig cfg; if(argc>3) cfg.det_model=argv[3]; if(argc>4) cfg.rec_model=argv[4]; if(argc>5) cfg.keys_path=argv[5];

#ifdef USE_RKNN
  auto det = std::make_unique<RKNNTextDetector>(cfg.det_model, cfg.max_side_len, cfg.det_thresh, cfg.box_thresh, cfg.unclip_ratio);
  auto rec = std::make_unique<RKNNTextRecognizer>(cfg.rec_model, cfg.keys_path);
#else
  auto det = std::make_unique<ORTTextDetector>(cfg.det_model, cfg.max_side_len, cfg.det_thresh, cfg.box_thresh, cfg.unclip_ratio);
  auto rec = std::make_unique<ORTTextRecognizer>(cfg.rec_model, cfg.keys_path);
#endif
  OCRPipeline pipe(std::move(det), std::move(rec), cfg);

  auto labels = load_labels(labels_path);
  size_t n=0, correct=0; 
  using clk=std::chrono::high_resolution_clock; 
  auto t0 = clk::now();

  for(auto& e : std::filesystem::directory_iterator(imgdir)){
    if(!e.is_regular_file()) continue; 
    auto path = e.path();
    std::string ext = path.extension().string(); 
    for(auto& c:ext) c=tolower(c);
    if(ext!=".jpg" && ext!=".png" && ext!=".jpeg" && ext!=".bmp") continue;
    cv::Mat img = cv::imread(path.string()); if(img.empty()) continue;
    auto r = pipe.run(img);
    std::string pred; for(auto& w : r.words) pred += w.text;
    if(!labels.empty()){
      auto it = labels.find(path.filename().string());
      if(it!=labels.end()){ if(pred==it->second) correct++; }
    }
    n++;
  }
  auto t1 = clk::now();
  double sec = std::chrono::duration<double>(t1-t0).count();
  double ips = n>0? (double)n/sec : 0.0;
  double lat_ms = n>0? (sec*1000.0)/n : 0.0;

  std::cout << "{\n";
  std::cout << "  \"count\": " << n << ",\n";
  std::cout << "  \"throughput_ips\": " << ips << ",\n";
  std::cout << "  \"avg_latency_ms\": " << lat_ms << ",\n";
  if(!labels.empty()){
    double acc = n>0? (double)correct/(double)n : 0.0;
    std::cout << "  \"exact_match_acc\": " << acc << "\n";
  } else {
    std::cout << "  \"exact_match_acc\": null\n";
  }
  std::cout << "}" << std::endl;
  return 0;
}