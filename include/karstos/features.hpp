#pragma once
// Feature extraction, pair selection, geometric verification and track building.
#include <utility>
#include <vector>

#include "karstos/types.hpp"

namespace karstos {

struct ImageFeatures {
  std::vector<cv::Point2f> kp;    // pixels (distorted, as observed)
  std::vector<cv::Point2d> xn;    // normalized, undistorted
  std::vector<cv::Vec3b> color;
  cv::Mat desc;                   // float descriptors, one row per keypoint
  std::vector<int> track;         // track id per keypoint (-1 = none)
};

struct PairMatch {
  int i = -1, j = -1;                       // frame indices
  std::vector<std::pair<int, int>> inliers; // keypoint index pairs (epipolar inliers)
};

using Track = std::vector<std::pair<int, int>>;  // (frame index, keypoint index)

struct FeatureOptions {
  int max_features = 1500;
  double ratio = 0.8;
  int min_inliers = 30;
  double pair_window_s = 1.6;  // match frames whose timestamps differ by at most this
  bool exhaustive = false;     // match all pairs (small datasets / unordered photos)
  double max_view_angle_deg = 80;  // pairs with priors: skip if optical axes differ more than this
};

ImageFeatures extractImageFeatures(const cv::Mat& bgr, const CameraModel& cam, const FeatureOptions& opt);
// Ratio test + essential-matrix check. Returns false with fewer than opt.min_inliers inliers.
bool matchPair(const ImageFeatures& A, const ImageFeatures& B, const CameraModel& ca, const CameraModel& cb,
               const FeatureOptions& opt, std::vector<std::pair<int, int>>& inliers);

std::vector<ImageFeatures> extractFeatures(const Dataset& ds, const FeatureOptions& opt);
std::vector<std::pair<int, int>> selectPairs(const Dataset& ds, const FeatureOptions& opt);
std::vector<PairMatch> matchPairs(const Dataset& ds, const std::vector<ImageFeatures>& feats,
                                  const std::vector<std::pair<int, int>>& pairs, const FeatureOptions& opt);
std::vector<Track> buildTracks(std::vector<ImageFeatures>& feats, const std::vector<PairMatch>& matches);

}  // namespace karstos
