#pragma once
// Accuracy against ground truth.
#include <map>
#include <string>

#include "karstos/dataset.hpp"
#include "karstos/geometry.hpp"
#include "karstos/twin.hpp"

namespace karstos {

struct PoseEval {
	int n = 0;
	double ate_rmse = 0, ate_max = 0, ate_median = 0;  // m, camera centers after alignment
	double rot_mean_deg = 0, rot_max_deg = 0;
	double scale = 1;
	Sim3 est_to_gt;
};

// Aligns the estimated poses to ground truth and measures the errors. Orientations get a small weight,
// because centers alone cannot fix the roll along a straight walk.
PoseEval evaluatePoses(const std::map<int, PoseRecord>& est, const std::map<int, PoseRecord>& gt, bool with_scale);

// RMSE of the raw priors: what VIO alone gives.
double priorRmse(const Dataset& ds, const std::map<int, PoseRecord>& gt);

struct RackEval {
	int gt_faces = 0, found_faces = 0;
	double face_err_mean = 0;  // m
	int gt_levels = 0, found_levels = 0;
};
// Compares a rack model in the GT frame with racks_gt.yaml.
RackEval evaluateRacks(const RackModel& rm, const std::string& racks_gt_yaml, double tol = 0.3);

}  // namespace karstos
