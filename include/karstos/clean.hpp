#pragma once
// Which mapped points can be trusted? Wrong matches and points seen under almost no parallax look like
// dust floating around the racks. Nothing is removed from the map itself: this only decides what to
// show and export, so a point can come back once more views confirm it.
#include <cstdint>
#include <vector>

#include "karstos/sfm.hpp"

namespace karstos {

struct CleanOptions {
  // Tuned against the true surfaces of two simulated walks: removes over 99% of the points that are more
  // than 30 cm off and keeps 61-66% of the good ones. The number of views hardly mattered.
  double max_sigma = 0.2;     // m, uncertainty along the weakest direction for 1 px of image noise
  double max_error_px = 1.5;  // mean reprojection error
  double radius = 0.3;        // m, a trusted point has company ...
  int min_neighbors = 6;      // ... of at least this many other trusted points
};

struct PointQuality {
  int views = 0;
  double sigma = 1e9;  // m. Covariance from the projection Jacobians, (sum J^T J)^-1 (H&Z ch. 5)
  double error_px = 1e9;
};

PointQuality pointQuality(const SfmResult& res, const Dataset& ds, const Point3D& P);

// One flag per entry of res.rec.points. `unit` scales the lengths above for maps without metric scale.
std::vector<uint8_t> trustedPoints(const SfmResult& res, const Dataset& ds, const CleanOptions& opt = {},
                                   double unit = 1);

}  // namespace karstos
