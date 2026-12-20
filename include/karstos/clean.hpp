#pragma once
// Finds untrustworthy points: wrong matches and points with almost no parallax.
// The map keeps them, so a point can come back once more views confirm it.
#include <cstdint>
#include <vector>

#include "karstos/sfm.hpp"

namespace karstos {

struct CleanOptions {
	// Tuned on two simulated walks: removes over 99% of the points more than 30 cm off, keeps 61-66% of the good ones.
	double max_sigma = 0.2;     // m, uncertainty for 1 px of image noise
	double max_error_px = 1.5;  // mean reprojection error
	double radius = 0.3;        // m, where trusted neighbors are counted
	int min_neighbors = 6;
};

struct PointQuality {
	int views = 0;
	double sigma = 1e9;  // m, from the projection Jacobians (H&Z ch. 5)
	double error_px = 1e9;
};

PointQuality pointQuality(const SfmResult& res, const Dataset& ds, const Point3D& P);

// One flag per map point. `unit` scales the lengths for maps without metric scale.
std::vector<uint8_t> trustedPoints(const SfmResult& res, const Dataset& ds, const CleanOptions& opt = {},
	double unit = 1);

}  // namespace karstos
