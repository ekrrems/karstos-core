#pragma once
// Digital twin outputs: colored point cloud (PLY), top/side views, rack structure,
// and a YAML summary that downstream modules (inventory, slot table, LLM query) consume.
#include <string>
#include <vector>

#include "karstos/sfm.hpp"

namespace karstos {

struct RackModel {
  std::vector<double> faces_y;   // aisle-facing rack faces (warehouse frame, across-aisle axis)
  std::vector<double> aisles_y;  // aisle center lines
  std::vector<double> levels_z;  // storage levels (pallet bands)
  double x_min = 0, x_max = 0;   // rack extent along the aisle
};

// Detect rack faces / aisles / levels from a point cloud in the warehouse frame.
// min_sep: minimum distance between two faces (use ~0.8 for metric maps).
RackModel analyzeRacks(const std::vector<Eigen::Vector3d>& pts, double min_sep, double floor_cut);

std::vector<Eigen::Vector3d> validPoints(const Reconstruction& rec, const std::vector<uint8_t>* keep = nullptr);

// keep: one flag per map point (see clean.hpp); nullptr writes all valid points.
void exportPly(const std::string& path, const SfmResult& res, const Dataset& ds,
               const std::vector<uint8_t>* keep = nullptr);
void exportViews(const std::string& prefix, const SfmResult& res, const Dataset& ds, const RackModel& racks,
                 const std::vector<uint8_t>* keep = nullptr);
void exportPoses(const std::string& path, const SfmResult& res, const Dataset& ds);
void exportTwinYaml(const std::string& path, const SfmResult& res, const Dataset& ds, const RackModel& racks);

}  // namespace karstos
