#pragma once
// Warehouses have three orthogonal directions: up, along and across the aisle. An image line with direction d
// and plane normal n satisfies n . (R d) = 0, which fixes the camera rotation without drift (H&Z ch. 8).
#include <vector>

#include "karstos/types.hpp"

namespace karstos {

struct ImageLines {
	std::vector<Eigen::Vector3d> n_cam;  // plane normals in the camera frame
	std::vector<double> length_px;
	std::vector<Eigen::Vector4d> ends;  // x1, y1, x2, y2 in normalized coordinates
};

struct LineOptions {
	int max_lines = 60;
	double min_length_px = 35;
};

ImageLines detectImageLines(const cv::Mat& gray, const CameraModel& cam, const LineOptions& opt);
std::vector<ImageLines> detectLines(const Dataset& ds, const LineOptions& opt);

struct ManhattanFrame {
	Eigen::Matrix3d D = Eigen::Matrix3d::Identity();  // columns: the three directions
	int inliers = 0;
	int total = 0;
};

// Finds the three directions from world-frame plane normals.
ManhattanFrame estimateManhattan(const std::vector<Eigen::Vector3d>& normals_world,
	const std::vector<double>& weights, double thresh_deg = 1.5, unsigned seed = 1);

// Direction (0..2) a world normal belongs to, or -1.
int assignDirection(const ManhattanFrame& mf, const Eigen::Vector3d& n_world, double thresh_deg = 2.0);

}  // namespace karstos
