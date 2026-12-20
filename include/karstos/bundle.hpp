#pragma once
// Reconstruction state and Ceres bundle adjustment with three residuals: reprojection,
// Manhattan lines (drift-free rotation) and a VIO pose prior (metric scale, gravity).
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
	std::vector<bool> registered;  // per frame
	std::vector<Pose> poses;       // valid if registered
	std::vector<int> reg_order;
	std::vector<Point3D> points;
	std::vector<int> track_point;  // point index per track, or -1
	bool has_manhattan = false;
	ManhattanFrame manhattan;
	bool prior_aligned = false;  // world frame == VIO frame

	int numRegistered() const { return int(reg_order.size()); }
	int numPoints() const {
		int n = 0;
		for (const auto& p : points) n += p.valid;
		return n;
	}
};

struct BAOptions {
	bool use_manhattan = true;
	double manhattan_weight = 0.5;  // times the line length in pixels
	bool use_priors = true;
	double prior_sigma = 0.15;       // m
	double prior_rot_sigma_deg = 0;  // > 0: also hold the orientation to the prior
	// > 0: hold the motion between consecutive frames to VIO, in m per sqrt(m) walked. Single moving camera only.
	double prior_step_sigma = 0;
	int max_iterations = 50;
	bool fix_first = true;  // without priors
};

struct SfmContext {
	const Dataset& ds;
	const std::vector<ImageFeatures>& feats;
	const std::vector<Track>& tracks;
	const std::vector<ImageLines>* lines;
};

// Optimizes `var_images` and the points they see; other registered images stay fixed.
// Returns the final cost per residual.
double bundleAdjust(const SfmContext& ctx, Reconstruction& rec, const std::vector<int>& var_images,
	const BAOptions& opt);

// Mean reprojection error in pixels.
double meanReprojectionError(const SfmContext& ctx, const Reconstruction& rec);

}  // namespace karstos
