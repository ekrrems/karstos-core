#pragma once
// Focal length from vanishing points (H&Z ch. 8): the images of three orthogonal directions fix the
// focal length when pixels are square and the principal point is known. Warehouses are full of
// orthogonal lines, so ordinary footage calibrates itself.
#include "karstos/manhattan.hpp"
#include "karstos/types.hpp"

namespace karstos {

struct FocalEstimate {
  double focal = 0;      // px
  double spread = 1;     // relative difference between two independent halves of the images
  int images = 0;
  bool reliable = false;  // enough images, a clear optimum and both halves agree
};

// lines: one entry per frame (from detectLines, made with the current focal length).
FocalEstimate estimateFocal(const Dataset& ds, int cam_index, const std::vector<ImageLines>& lines);

// Replaces the focal length of every camera with a reliable estimate; the others keep theirs.
std::vector<FocalEstimate> calibrateFocals(Dataset& ds);

}  // namespace karstos
