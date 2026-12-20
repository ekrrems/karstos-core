#pragma once
// Focal length from vanishing points (H&Z ch. 8): the straight lines of a warehouse calibrate the camera.
#include "karstos/manhattan.hpp"
#include "karstos/types.hpp"

namespace karstos {

struct FocalEstimate {
	double focal = 0;   // px
	double spread = 1;  // relative difference between two halves of the images
	int images = 0;
	bool reliable = false;  // enough images, a clear optimum, both halves agree
};

// lines: one entry per frame, from detectLines with the current focal length.
FocalEstimate estimateFocal(const Dataset& ds, int cam_index, const std::vector<ImageLines>& lines);

// Replaces the focal length of every camera that has a reliable estimate.
std::vector<FocalEstimate> calibrateFocals(Dataset& ds);

}  // namespace karstos
