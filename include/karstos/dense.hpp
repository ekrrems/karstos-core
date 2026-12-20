#pragma once
// Dense, flat racks: image patches are tested on planes facing the three building directions (H&Z ch. 13).
// Two separate views must agree on a point.
#include <string>
#include <vector>

#include "karstos/sfm.hpp"

namespace karstos {

struct DensePoint {
	Eigen::Vector3f X;
	cv::Vec3b bgr;
};
struct DenseOptions {
	int step = 6;               // px between patches
	int radius = 3;             // patch half size, px
	double min_score = 0.85;    // correlation with the other views
	int min_neighbors = 20;     // within 10 cm cells, with fewer the point is dropped
	double min_texture = 4.0;   // gray levels, standard deviation
	double view_spacing = 0.4;  // m between reference views
};
// Needs ds.root and a map with a Manhattan frame, otherwise returns nothing.
std::vector<DensePoint> densifyPlanes(const SfmResult& res, const Dataset& ds, const DenseOptions& opt = {});

void exportDensePly(const std::string& path, const std::vector<DensePoint>& pts);

}  // namespace karstos
