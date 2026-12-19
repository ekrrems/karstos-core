#include "karstos/features.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "karstos/geometry.hpp"

namespace karstos {

ImageFeatures extractImageFeatures(const cv::Mat& img, const CameraModel& cam, const FeatureOptions& opt) {
  ImageFeatures F;
  cv::Mat gray;
  cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
  std::vector<cv::KeyPoint> kps;
  cv::SIFT::create(opt.max_features, 3, 0.02, 10, 1.6)->detectAndCompute(gray, cv::noArray(), kps, F.desc);
  for (const auto& k : kps) {
    F.kp.push_back(k.pt);
    int x = std::clamp(int(k.pt.x), 0, img.cols - 1), y = std::clamp(int(k.pt.y), 0, img.rows - 1);
    F.color.push_back(img.at<cv::Vec3b>(y, x));
  }
  F.xn = normalizePixels(cam, F.kp);
  F.track.assign(F.kp.size(), -1);
  return F;
}

std::vector<ImageFeatures> extractFeatures(const Dataset& ds, const FeatureOptions& opt) {
  std::vector<ImageFeatures> feats(ds.frames.size());
  cv::parallel_for_(cv::Range(0, int(ds.frames.size())), [&](const cv::Range& r) {
    for (int i = r.start; i < r.end; ++i) {
      const Frame& f = ds.frames[i];
      cv::Mat img = cv::imread(ds.root + "/" + f.image_path, cv::IMREAD_COLOR);
      if (img.empty()) throw std::runtime_error("cannot read " + f.image_path);
      feats[i] = extractImageFeatures(img, ds.cameraOf(f), opt);
    }
  });
  return feats;
}

std::vector<std::pair<int, int>> selectPairs(const Dataset& ds, const FeatureOptions& opt) {
  const int n = int(ds.frames.size());
  std::vector<int> per_cam(ds.cameras.size(), 0);
  for (const auto& f : ds.frames) per_cam[f.cam_index]++;
  std::vector<std::pair<int, int>> pairs;
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      const Frame &a = ds.frames[i], &b = ds.frames[j];
      // cameras with very few frames (fixed CCTV snapshots) are matched against everything
      bool sparse_cam = per_cam[a.cam_index] <= 3 || per_cam[b.cam_index] <= 3;
      if (!(opt.exhaustive || sparse_cam || std::abs(a.timestamp - b.timestamp) <= opt.pair_window_s)) continue;
      // with orientation priors (phone VIO), skip pairs that look in clearly different directions
      if (!opt.exhaustive && a.has_prior && b.has_prior) {
        double c = a.prior.Rwc().col(2).dot(b.prior.Rwc().col(2));
        if (c < std::cos(opt.max_view_angle_deg * M_PI / 180.0)) continue;
      }
      pairs.push_back({i, j});
    }
  return pairs;
}

bool matchPair(const ImageFeatures& A, const ImageFeatures& B, const CameraModel& ca, const CameraModel& cb,
               const FeatureOptions& opt, std::vector<std::pair<int, int>>& inliers) {
  inliers.clear();
  if (A.desc.rows < 8 || B.desc.rows < 8) return false;
  cv::BFMatcher matcher(cv::NORM_L2);
  std::vector<std::vector<cv::DMatch>> knn;
  matcher.knnMatch(A.desc, B.desc, knn, 2);
  std::vector<std::pair<int, int>> cand;
  std::vector<int> used(B.kp.size(), -1);
  for (const auto& m : knn) {
    if (m.size() < 2 || m[0].distance > opt.ratio * m[1].distance) continue;
    if (used[m[0].trainIdx] >= 0) continue;  // keep matches one-to-one
    used[m[0].trainIdx] = m[0].queryIdx;
    cand.push_back({m[0].queryIdx, m[0].trainIdx});
  }
  if ((int)cand.size() < opt.min_inliers) return false;
  std::vector<cv::Point2d> pa, pb;
  for (auto [a, b] : cand) {
    pa.push_back(A.xn[a]);
    pb.push_back(B.xn[b]);
  }
  double f = 0.5 * (ca.fx + cb.fx);
  cv::Mat mask;
  // USAC (OpenCV >= 4.5) is ~10x faster than classic RANSAC here with the same inliers
  cv::Mat E = cv::findEssentialMat(pa, pb, cv::Mat::eye(3, 3, CV_64F), cv::USAC_DEFAULT, 0.999, 1.5 / f, 2000, mask);
  if (E.empty() || E.rows != 3) return false;
  for (size_t k = 0; k < cand.size(); ++k)
    if (mask.at<uchar>(int(k))) inliers.push_back(cand[k]);
  return (int)inliers.size() >= opt.min_inliers;
}

std::vector<PairMatch> matchPairs(const Dataset& ds, const std::vector<ImageFeatures>& feats,
                                  const std::vector<std::pair<int, int>>& pairs, const FeatureOptions& opt) {
  std::vector<PairMatch> out;
  std::mutex mtx;
  cv::parallel_for_(cv::Range(0, int(pairs.size())), [&](const cv::Range& r) {
    for (int p = r.start; p < r.end; ++p) {
      PairMatch pm;
      pm.i = pairs[p].first;
      pm.j = pairs[p].second;
      if (!matchPair(feats[pm.i], feats[pm.j], ds.cameraOf(ds.frames[pm.i]), ds.cameraOf(ds.frames[pm.j]), opt,
                     pm.inliers))
        continue;
      std::lock_guard<std::mutex> lk(mtx);
      out.push_back(std::move(pm));
    }
  });
  std::sort(out.begin(), out.end(), [](const PairMatch& a, const PairMatch& b) {
    return a.i != b.i ? a.i < b.i : a.j < b.j;
  });
  return out;
}

std::vector<Track> buildTracks(std::vector<ImageFeatures>& feats, const std::vector<PairMatch>& matches) {
  std::vector<int> offset(feats.size() + 1, 0);
  for (size_t i = 0; i < feats.size(); ++i) offset[i + 1] = offset[i] + int(feats[i].kp.size());
  std::vector<int> parent(offset.back());
  std::iota(parent.begin(), parent.end(), 0);
  std::function<int(int)> find = [&](int x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  for (const auto& m : matches)
    for (auto [a, b] : m.inliers) {
      int ra = find(offset[m.i] + a), rb = find(offset[m.j] + b);
      if (ra != rb) parent[ra] = rb;
    }
  std::map<int, Track> groups;
  for (size_t i = 0; i < feats.size(); ++i)
    for (int k = 0; k < (int)feats[i].kp.size(); ++k) {
      groups[find(offset[i] + k)].push_back({int(i), k});
    }
  std::vector<Track> tracks;
  for (auto& [root, t] : groups) {
    if (t.size() < 2) continue;
    // drop inconsistent tracks (two keypoints of the same image)
    std::vector<int> imgs;
    for (auto& o : t) imgs.push_back(o.first);
    std::sort(imgs.begin(), imgs.end());
    if (std::adjacent_find(imgs.begin(), imgs.end()) != imgs.end()) continue;
    int id = int(tracks.size());
    for (auto& [img, kp] : t) feats[img].track[kp] = id;
    tracks.push_back(std::move(t));
  }
  return tracks;
}

}  // namespace karstos
