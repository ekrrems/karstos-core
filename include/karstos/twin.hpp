#pragma once
// Digital twin outputs: point cloud (PLY), views, rack structure and a YAML summary.
#include <string>
#include <vector>

#include "karstos/sfm.hpp"

namespace karstos {

struct RackModel {
	std::vector<double> faces_y;   // y of the rack faces toward an aisle
	std::vector<double> aisles_y;  // y of the aisle centers
	std::vector<double> levels_z;  // z of the storage levels
	double x_min = 0, x_max = 0;   // rack extent along the aisle
};

// Finds rack faces, aisles and levels. min_sep: smallest distance between two faces (about 0.8 m).
RackModel analyzeRacks(const std::vector<Eigen::Vector3d>& pts, double min_sep, double floor_cut);

std::vector<Eigen::Vector3d> validPoints(const Reconstruction& rec, const std::vector<uint8_t>* keep = nullptr);

// keep: one flag per map point (clean.hpp), nullptr writes all.
void exportPly(const std::string& path, const SfmResult& res, const Dataset& ds,
	const std::vector<uint8_t>* keep = nullptr);
void exportViews(const std::string& prefix, const SfmResult& res, const Dataset& ds, const RackModel& racks,
	const std::vector<uint8_t>* keep = nullptr);
void exportPoses(const std::string& path, const SfmResult& res, const Dataset& ds);
void exportTwinYaml(const std::string& path, const SfmResult& res, const Dataset& ds, const RackModel& racks);

}  // namespace karstos
