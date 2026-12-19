#pragma once
// Incremental multi-camera SfM tuned for warehouses:
// SIFT + epipolar verification -> tracks -> two-view init -> PnP registration ->
// triangulation -> local/global BA with Manhattan line residuals and VIO pose priors.
#include <string>

#include "karstos/bundle.hpp"
#include "karstos/features.hpp"
#include "karstos/manhattan.hpp"

namespace karstos {

struct SfmOptions {
  FeatureOptions features;
  LineOptions lines;
  BAOptions ba;
  bool use_manhattan = true;
  bool use_priors = true;
  int manhattan_min_images = 12;  // estimate the Manhattan frame once this many images are registered
  int prior_min_images = 8;       // align to the prior frame once this many images with priors exist
  int local_window = 10;
  int global_every = 20;
  double max_reproj_px = 4.0;
  double min_tri_angle_deg = 1.5;
  int min_pnp_inliers = 20;
  int min_inliers_no_prior = 80;  // stricter gate for frames without a VIO prior (fixed cameras)
  bool align_to_warehouse = true;  // rotate result so X = aisle direction, Z = up, floor at z = 0
  bool verbose = true;
};

struct SfmResult {
  Reconstruction rec;
  std::vector<ImageFeatures> feats;
  std::vector<Track> tracks;
  std::vector<ImageLines> lines;
  int num_pairs = 0;
  double seconds_features = 0, seconds_matching = 0, seconds_mapping = 0;
  double mean_reproj_px = 0;
  std::string frame_note;  // describes the output coordinate frame
};

SfmResult runSfm(const Dataset& ds, const SfmOptions& opt);

}  // namespace karstos
