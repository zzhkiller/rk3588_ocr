#pragma once
#include "ocr/core.hpp"
#include <string>
#include <vector>

std::vector<OCRBox> db_postprocess(const cv::Mat& prob, float bin_thresh,
                                   float box_thresh, float unclip_ratio,
                                   const cv::Size& src_size);
std::string ctc_greedy_decode(const std::vector<std::vector<float>>& logits,
                              const std::vector<std::string>& keys,
                              float& avg_score);
std::vector<std::string> load_keys(const std::string& path);
cv::Mat warp_and_crop_quad(const cv::Mat& src, const OCRBox& box, int dst_h);