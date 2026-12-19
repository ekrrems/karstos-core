#pragma once
// Synthetic warehouse generator: pallet racks, beams, boxes with unique printed labels,
// floor and walls, rendered from N moving cameras (a phone/rig walking the aisles)
// and optional fixed CCTV cameras. Writes a dataset in the Karstos frame format plus
// ground truth (gt_poses.csv, racks_gt.yaml) so every module can be measured.
#include <memory>
#include <string>
#include <vector>

#include "karstos/types.hpp"

namespace karstos {

struct SynthParams {
  int moving_cameras = 3;      // cameras walking the aisles (left/right/forward looking)
  int fixed_cameras = 0;       // CCTV-style cameras at aisle ends (static)
  int aisles = 2;              // aisles between rack rows
  int bays = 6;                // bays per rack row
  int levels = 3;              // storage levels (floor + beam levels)
  double bay_width = 2.7;      // m
  double rack_depth = 1.1;     // m (one-sided row)
  double aisle_width = 3.2;    // m
  double level_height = 1.4;   // m between beam levels
  double step = 0.5;           // m walked between frames
  double fps = 2.0;            // frames per second (timestamp spacing)
  int width = 640, height = 480;
  double prior_drift = 0.01;   // m random-walk drift per frame on the simulated VIO prior (0 = perfect)
  double noise_sigma = 2.0;    // image noise (gray levels)
  unsigned seed = 7;
};

struct Rect2 {
  double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

// The simulated building: render it from any camera pose and test a walking person against it.
class SynthWorld {
 public:
  explicit SynthWorld(const SynthParams& p);
  ~SynthWorld();
  cv::Mat render(const CameraModel& cam, const Pose& pose, double noise_sigma) const;
  bool blocked(double x, double y, double radius) const;  // inside a rack row or beyond the walls
  const std::vector<Rect2>& racks() const;                // solid footprint of each rack row
  Rect2 walls() const;
  const std::vector<double>& aisleY() const;
  const std::vector<double>& faceY() const;  // ground-truth rack faces
  double distanceToSurface(const Eigen::Vector3d& X) const;  // m to the nearest real surface
  double rackLength() const;                 // racks span x = [0, rackLength()]
  double rackHeight() const;
  double wallHeight() const;
  Pose cctvPose(int i) const;  // fixed cameras high at the aisle ends: near ends first, then far ends
  void saveRacksGt(const std::string& path) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Camera orientation (world_from_camera) looking along yaw/pitch with a level horizon.
Eigen::Matrix3d lookRotation(double yaw, double pitch);

// Generates the dataset into out_dir (created if missing). Returns number of frames written.
int generateSynthWarehouse(const SynthParams& p, const std::string& out_dir);

}  // namespace karstos
