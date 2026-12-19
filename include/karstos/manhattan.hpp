#pragma once
// Manhattan-world structure: warehouses are built from three orthogonal directions
// (uprights = vertical, beams = along the aisle, box/rack depth = across the aisle).
// Every straight image line spans an "interpretation plane" with normal n (camera frame).
// A line with world direction d satisfies n . (R d) = 0, which constrains camera rotation
// without drift. This is the vanishing-point constraint of H&Z ch. 8 written as a residual.
#include <vector>

#include "karstos/types.hpp"

namespace karstos {

struct ImageLines {
  std::vector<Eigen::Vector3d> n_cam;  // unit interpretation-plane normals (camera frame)
  std::vector<double> length_px;
  std::vector<Eigen::Vector4d> ends;  // end points x1, y1, x2, y2 in normalized coordinates
};

struct LineOptions {
  int max_lines = 60;
  double min_length_px = 35;
};

ImageLines detectImageLines(const cv::Mat& gray, const CameraModel& cam, const LineOptions& opt);
std::vector<ImageLines> detectLines(const Dataset& ds, const LineOptions& opt);

struct ManhattanFrame {
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();  // columns: three orthogonal world directions
  int inliers = 0;
  int total = 0;
};

// Robustly estimate the dominant orthogonal triad from world-frame plane normals.
ManhattanFrame estimateManhattan(const std::vector<Eigen::Vector3d>& normals_world,
                                 const std::vector<double>& weights, double thresh_deg = 1.5, unsigned seed = 1);

// Index (0..2) of the Manhattan direction a world normal belongs to, or -1 if none within thresh.
int assignDirection(const ManhattanFrame& mf, const Eigen::Vector3d& n_world, double thresh_deg = 2.0);

}  // namespace karstos
