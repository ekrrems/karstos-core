#pragma once
// Live mapping: feed one posed image at a time and the map grows with every call.
// Uses the same registration, triangulation and bundle adjustment as the batch pipeline.
// The VIO pose of the first frames defines the world frame, so the map is metric from the start.
#include <memory>
#include <string>

#include "karstos/sfm.hpp"

namespace karstos {

struct LiveOptions {
  SfmOptions sfm;
  int recent = 5;             // always match against this many previous keyframes
  int nearby = 7;             // plus the closest earlier keyframes that look the same way
  double nearby_radius = 3.0;     // m
  double nearby_angle_deg = 50;   // max angle between optical axes
  int min_support = 25;           // points two new frames must share to start a map (or a separate part of it)
  int min_link_matches = 40;      // verified matches that tie a frame to the map when PnP has too few points
  // VIO is accurate over short distances: a PnP pose further than this from it is wrong (look-alike racks)
  double max_pnp_shift = 0.08;    // m
  double max_pnp_turn_deg = 2.0;
  // Back at a place mapped long ago, VIO has drifted: allow this much more per sqrt(m) walked since then
  double loop_shift = 0.03;
};

struct LiveUpdate {
  bool registered = false;
  bool from_prior = false;  // placed from VIO + matches because PnP had too few known points
  int matched_frames = 0;
  double seconds = 0;
};

class LiveMapper {
 public:
  LiveMapper(const CameraModel& cam, const LiveOptions& opt);
  ~LiveMapper();

  // image_path is only stored in the dataset record; nothing is read from disk.
  LiveUpdate addFrame(const cv::Mat& bgr, double timestamp, const Pose& vio, const std::string& image_path);

  const SfmResult& result() const;
  const Dataset& dataset() const;

  // Best guess of the current camera pose in the map, given the current VIO pose.
  Pose correct(const Pose& vio) const;

  // Final global adjustment on a copy, rotated into the warehouse frame. Mapping can continue.
  SfmResult finalize() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace karstos
