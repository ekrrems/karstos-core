#pragma once
// Dataset I/O. A dataset folder looks like:
//   cameras.yaml   intrinsics per camera (OpenCV FileStorage YAML)
//   frames.csv     frame_id,camera_id,timestamp,image,has_prior,px,py,pz,qw,qx,qy,qz
//   images/...     image files referenced by frames.csv
// The optional prior is the camera pose in world (center p, rotation q = world_from_camera),
// e.g. from ARKit/ARCore, a robot's odometry, or a surveyed fixed CCTV camera.
#include <map>
#include <string>
#include <vector>

#include "karstos/types.hpp"

namespace karstos {

Dataset loadDataset(const std::string& root);
void saveCameras(const std::string& path, const std::vector<CameraModel>& cams);
std::vector<CameraModel> loadCameras(const std::string& path);

struct PoseRecord {
  int frame_id = -1;
  std::string camera_id;
  double timestamp = 0;
  std::string image;
  Pose pose;
};
void savePosesCsv(const std::string& path, const std::vector<PoseRecord>& recs);
std::map<int, PoseRecord> loadPosesCsv(const std::string& path);  // keyed by frame_id

}  // namespace karstos
