#ifdef USE_ONNXRUNTIME
#include "backends/ort_detector.hpp"
#include "ocr/decoder.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/dnn.hpp>

using namespace Ort;

ORTTextDetector::ORTTextDetector(const std::string& model_path, int max_side_len,
                                 float det_thresh, float box_thresh, float unclip)
  : max_side_(max_side_len), det_thresh_(det_thresh), box_thresh_(box_thresh), unclip_(unclip) {
  opts_.SetIntraOpNumThreads(4);
  opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  session_ = Session(env_, model_path.c_str(), opts_);
}

std::vector<OCRBox> ORTTextDetector::detect(const cv::Mat& bgr) {
  cv::Mat img;
  bgr.convertTo(img, CV_32FC3, 1.0/255.0);
  int h = img.rows, w = img.cols;
  float scale = 1.0f;
  if (std::max(h, w) > max_side_) { 
    scale = (float)max_side_ / (float)std::max(h,w); 
    cv::resize(img, img, cv::Size((int)(w*scale), (int)(h*scale))); 
  }

  cv::Mat chw;
  cv::dnn::blobFromImage(img, chw); // [1,3,H,W]

  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::array<int64_t,4> ishape{1, (int64_t)chw.size[1], (int64_t)chw.size[2], (int64_t)chw.size[3]};
  Value input_tensor = Value::CreateTensor<float>(mem, (float*)chw.data, (size_t)chw.total(), ishape.data(), 4);

  Ort::AllocatorWithDefaultOptions allocator;

  // 获取输入输出名字，保持生命周期
  auto input_name_alloc = session_.GetInputNameAllocated(0, allocator);
  std::string input_name = input_name_alloc.get();

  auto output_name_alloc = session_.GetOutputNameAllocated(0, allocator);
  std::string output_name = output_name_alloc.get();

  // 构造 Run 所需的数组
  std::array<const char*, 1> input_names = { input_name.c_str() };
  std::array<const char*, 1> output_names = { output_name.c_str() };

  // 运行模型
  auto output_tensors = session_.Run(
      Ort::RunOptions{nullptr},
      input_names.data(), &input_tensor, 1,
      output_names.data(), 1
  );

  auto& out0 = output_tensors.front();
  float* prob = out0.GetTensorMutableData<float>();
  auto out_shape = out0.GetTensorTypeAndShapeInfo().GetShape();
  int oh = (int)out_shape[2];
  int ow = (int)out_shape[3];
  cv::Mat prob_mat(oh, ow, CV_32FC1, prob);

  cv::Size src_size(w, h);
  auto boxes = db_postprocess(prob_mat, det_thresh_, box_thresh_, unclip_, src_size);

  if (scale != 1.0f) {
    for (auto& b : boxes)
      for (int i=0; i<8; i++)
        b.points[i] /= scale;
  }

  return boxes;
}
#endif
