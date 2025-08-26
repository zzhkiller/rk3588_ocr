#include "ocr/decoder.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <numeric>
#include <cmath>

std::vector<OCRBox> db_postprocess(const cv::Mat& prob, float bin_thresh, float box_thresh,
                                   float unclip_ratio, const cv::Size& src_size){
  cv::Mat bin; cv::threshold(prob, bin, bin_thresh, 1.0, cv::THRESH_BINARY);
  bin.convertTo(bin, CV_8UC1, 255.0);
  std::vector<std::vector<cv::Point>> contours; 
  cv::findContours(bin, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);
  std::vector<OCRBox> boxes;
  for (auto& c : contours){
    if (cv::contourArea(c) < 16) continue;
    cv::RotatedRect rr = cv::minAreaRect(c);
    cv::Point2f pts[4]; rr.points(pts);
    OCRBox b{};
    for(int i=0;i<4;i++){
      b.points[i*2]  = pts[i].x * (float)src_size.width  / prob.cols;
      b.points[i*2+1]= pts[i].y * (float)src_size.height / prob.rows;
    }
    b.score = 1.0f;
    boxes.push_back(b);
  }
  return boxes;
}

std::vector<std::string> load_keys(const std::string& path){
  std::ifstream ifs(path);
  std::vector<std::string> keys; std::string line;
  while(std::getline(ifs, line)) keys.push_back(line);
  if(keys.empty() || keys.front()!="") keys.insert(keys.begin(), "");
  return keys;
}

std::string ctc_greedy_decode(const std::vector<std::vector<float>>& logits,
                              const std::vector<std::string>& keys, float& avg_score){
  std::string out; avg_score=0; int cnt=0; int last=-1;
  for(size_t t=0;t<logits.size();++t){
    int best = int(std::max_element(logits[t].begin(), logits[t].end()) - logits[t].begin());
    float prob = logits[t][best];
    if(best!=0 && best!=last){ out += (best<(int)keys.size()?keys[best]:"?"); avg_score+=prob; cnt++; }
    last = best;
  }
  if(cnt>0) avg_score/=cnt; else avg_score=0;
  return out;
}

cv::Mat warp_and_crop_quad(const cv::Mat& src, const OCRBox& box, int dst_h){
  cv::Point2f s[4] = {{box.points[0],box.points[1]}, {box.points[2],box.points[3]}, {box.points[4],box.points[5]}, {box.points[6],box.points[7]}};
  float w1 = std::hypot(s[0].x-s[1].x, s[0].y-s[1].y);
  float w2 = std::hypot(s[2].x-s[3].x, s[2].y-s[3].y);
  int dst_w = (int)std::max(w1,w2);
  dst_w = std::max(32, std::min(dst_w, 2048));
  cv::Point2f d[4] = {{0,0},{(float)dst_w,0},{(float)dst_w,(float)dst_h},{0,(float)dst_h}};
  cv::Mat M = cv::getPerspectiveTransform(s, d);
  cv::Mat out; cv::warpPerspective(src, out, M, cv::Size(dst_w, dst_h));
  return out;
}