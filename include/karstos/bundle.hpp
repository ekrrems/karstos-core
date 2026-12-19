#pragma once
// Reconstruction state + Ceres bundle adjustment with three residual types:
//   1. reprojection (classic BA, H&Z appendix 6)
//   2. Manhattan line residual n_cam . (R d_world)   -> drift-free rotation
//   3. pose prior on camera center (phone VIO / ARKit) -> metric scale, gravity, no gauge freedom
#include <vector>

#include "karstos/features.hpp"
#include "karstos/manhattan.hpp"
#include "karstos/types.hpp"

namespace karstos {

struct Point3D {
  Eigen::Vector3d X = Eigen::Vector3d::Zero();
  cv::Vec3b color;
  int track = -1;
  bool valid = false;
};

struct Reconstruction {
  std::vector<bool> registered;     // per frame
  std::vector<Pose> poses;          // per frame (valid if registered)
  std::vector<int> reg_order;       // registration order
  std::vector<Point3D> points;
  std::vector<int> track_point;     // per track: point index or -1
  bool has_manhattan = false;
  ManhattanFrame manhattan;
  bool prior_aligned = false;       // world frame == prior (VIO) frame

  int numRegistered() const { return int(reg_order.size()); }
  int numPoints() const {
    int n = 0;
    for (const auto& p : points) n += p.valid;
    return n;
  }
};

struct BAOptions {
  bool use_manhattan = true;
  double manhattan_weight = 0.5;  // multiplied by the line length in pixels (residual ~ pixels at the line end)
  bool use_priors = true;
  double prior_sigma = 0.15;      // m
  double prior_rot_sigma_deg = 0;  // > 0: also hold camera orientation to the prior (live mapping)
  // > 0: hold the motion between consecutive frames to VIO (m of random-walk noise per sqrt(m) walked).
  // VIO drifts slowly but is very accurate from one frame to the next. Needs a single moving camera.
  double prior_step_sigma = 0;
  int max_iterations = 50;
  bool fix_first = true;          // gauge fix when no priors
};

struct SfmContext {
  const Dataset& ds;
  const std::vector<ImageFeatures>& feats;
  const std::vector<Track>& tracks;
  const std::vector<ImageLines>* lines;
};

// Optimize poses of `var_images` and all points they observe. Other registered images that
// see those points contribute residuals with their poses held fixed.
// Returns final cost / number of residuals (for logging).
double bundleAdjust(const SfmContext& ctx, Reconstruction& rec, const std::vector<int>& var_images,
                    const BAOptions& opt);

// Mean reprojection error (pixels) over all valid observations.
double meanReprojectionError(const SfmContext& ctx, const Reconstruction& rec);

}  // namespace karstos
