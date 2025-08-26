#ifdef USE_ONNXRUNTIME
#include "backends/ort_recognizer.hpp"
#include "ocr/decoder.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>

using namespace Ort;

ORTTextRecognizer::ORTTextRecognizer(const std::string& model_path, const std::string& keys_path){
  opts_.SetIntraOpNumThreads(4);
  opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = Session(env_, model_path.c_str(), opts_);
  keys_ = load_keys(keys_path);
}

OCRWord ORTTextRecognizer::recognize(const cv::Mat& line_img_bgr, const OCRBox& from_box){
  cv::Mat gray; if (line_img_bgr.channels()==3) cv::cvtColor(line_img_bgr, gray, cv::COLOR_BGR2GRAY); else gray = line_img_bgr;
  const int H = 32; float scale = (float)H / (float)gray.rows; cv::Mat resized; cv::resize(gray, resized, cv::Size((int)(gray.cols*scale), H));
  resized.convertTo(resized, CV_32FC1, 1.0/255.0);
  cv::Mat blob; cv::dnn::blobFromImage(resized, blob); // [1,1,H,W]
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t,4> ishape{1, (int64_t)blob.size[1], (int64_t)blob.size[2], (int64_t)blob.size[3]};
  Value input = Value::CreateTensor<float>(mem, (float*)blob.data, (size_t)blob.total(), ishape.data(), 4);
  const char* iname = session_.GetInputNameAllocated(0, Ort::AllocatorWithDefaultOptions()).get();
  const char* oname = session_.GetOutputNameAllocated(0, Ort::AllocatorWithDefaultOptions()).get();
  auto output = session_.Run(RunOptions{nullptr}, &iname, &input, 1, &oname, 1);
  auto& out0 = output.front(); auto shp = out0.GetTensorTypeAndShapeInfo().GetShape(); int T = (int)shp[1]; int C = (int)shp[2];
  const float* logits_raw = out0.GetTensorData<float>();
  std::vector<std::vector<float>> logits(T, std::vector<float>(C));
  for (int t=0; t<T; ++t) for (int c=0; c<C; ++c) logits[t][c] = logits_raw[t*C + c];
  float avg_score=0.f; std::string text = ctc_greedy_decode(logits, keys_, avg_score);
  OCRWord w; w.text=text; w.score=avg_score; w.box=from_box; return w;
}
#endif