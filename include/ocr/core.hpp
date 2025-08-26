#pragma once
#include <string>
#include <vector>
#include <array>
#include <opencv2/core.hpp>

struct OCRBox { std::array<float, 8> points; float score{0.0f}; };
struct OCRWord { std::string text; float score{0.0f}; OCRBox box; };
struct OCRResult { std::vector<OCRWord> words; };

struct OCRConfig {
  std::string det_model = "models/det.onnx";
  std::string rec_model = "models/rec.onnx";
  std::string keys_path = "models/keys.txt";
  float det_thresh = 0.3f;
  float box_thresh = 0.6f;
  float unclip_ratio = 1.6f;
  int max_side_len = 1536;
};