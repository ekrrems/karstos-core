#pragma once
// Accuracy evaluation against ground truth (synthetic data, or a surveyed real site).
#include <map>
#include <string>

#include "karstos/dataset.hpp"
#include "karstos/geometry.hpp"
#include "karstos/twin.hpp"

namespace karstos {

struct PoseEval {
  int n = 0;
  double ate_rmse = 0, ate_max = 0, ate_median = 0;  // camera center error after alignment (GT units, m)
  double rot_mean_deg = 0, rot_max_deg = 0;
  double scale = 1;
  Sim3 est_to_gt;
};

// Align estimated poses to ground truth (similarity if with_scale) and measure errors.
// Position error uses the best fit of the camera centers. Orientations get a small weight in that
// fit: centers alone cannot fix the roll about a straight walking line. Rotation error is measured
// after aligning the orientations themselves, so it does not inherit the tilt of the center fit.
PoseEval evaluatePoses(const std::map<int, PoseRecord>& est, const std::map<int, PoseRecord>& gt, bool with_scale);

// RMSE of the raw priors in a dataset against ground truth (what the phone VIO alone gives).
double priorRmse(const Dataset& ds, const std::map<int, PoseRecord>& gt);

struct RackEval {
  int gt_faces = 0, found_faces = 0;
  double face_err_mean = 0;  // m
  int gt_levels = 0, found_levels = 0;
};
// Compares a rack model (already in the GT frame) with racks_gt.yaml.
RackEval evaluateRacks(const RackModel& rm, const std::string& racks_gt_yaml, double tol = 0.3);

}  // namespace karstos
