#pragma once
// Writes every output of a finished map and prints the summary.
#include <string>

#include "karstos/dense.hpp"
#include "karstos/sfm.hpp"

namespace karstos {

// Writes poses.csv, twin_points.ply, twin_*.png, twin.yaml and report.txt into `out`. If data_dir
// holds gt_poses.csv / racks_gt.yaml, the report includes the ground-truth check. With `clean`,
// twin_points.ply and the views leave out untrusted points (clean.hpp) and twin_points_all.ply has all.
// With `dense`, also writes twin_dense.ply from the images in data_dir and returns its points.
struct ExportOptions {
  bool clean = false;
  bool dense = false;
};
std::vector<DensePoint> exportAll(const std::string& out, const SfmResult& res, const Dataset& ds,
                                  const std::string& data_dir, const ExportOptions& opt = {});

}  // namespace karstos
