#pragma once
// Writes every output of a finished map and prints the summary.
#include <string>

#include "karstos/dense.hpp"
#include "karstos/sfm.hpp"

namespace karstos {

// Writes poses, point cloud, views, twin.yaml and report.txt, with accuracy if data_dir has ground truth.
// `clean` leaves untrusted points out, `dense` also writes twin_dense.ply and returns its points.
struct ExportOptions {
	bool clean = false;
	bool dense = false;
};
std::vector<DensePoint> exportAll(const std::string& out, const SfmResult& res, const Dataset& ds,
	const std::string& data_dir, const ExportOptions& opt = {});

}  // namespace karstos
