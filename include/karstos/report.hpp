#pragma once
// Writes every output of a finished map and prints the summary.
#include <string>

#include "karstos/sfm.hpp"

namespace karstos {

// Writes poses.csv, twin_points.ply, twin_*.png, twin.yaml and report.txt into `out`. If data_dir
// holds gt_poses.csv / racks_gt.yaml, the report includes the ground-truth check. With `clean`,
// twin_points.ply and the views leave out untrusted points (clean.hpp) and twin_points_all.ply has all.
void exportAll(const std::string& out, const SfmResult& res, const Dataset& ds, const std::string& data_dir,
               bool clean = false);

}  // namespace karstos
