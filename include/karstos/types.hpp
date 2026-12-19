#pragma once
// Core data types: the Karstos frame format.
// Convention: world Z is up. Pose stores world->camera (x_cam = R * x_world + t),
// camera axes follow OpenCV (x right, y down, z forward).
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace karstos {

struct CameraModel {
  std::string id;
  int width = 0, height = 0;
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;

  cv::Matx33d K() const { return {fx, 0, cx, 0, fy, cy, 0, 0, 1}; }
  cv::Mat dist() const { return (cv::Mat_<double>(1, 5) << k1, k2, p1, p2, k3); }
  bool hasDistortion() const { return k1 != 0 || k2 != 0 || p1 != 0 || p2 != 0 || k3 != 0; }
};

struct Pose {
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();  // world -> camera rotation
  Eigen::Vector3d t = Eigen::Vector3d::Zero();      // world -> camera translation

  Eigen::Vector3d center() const { return -R.transpose() * t; }
  Eigen::Matrix3d Rwc() const { return R.transpose(); }
  static Pose fromCenter(const Eigen::Matrix3d& Rwc, const Eigen::Vector3d& C) {
    Pose p;
    p.R = Rwc.transpose();
    p.t = -p.R * C;
    return p;
  }
  Eigen::Vector3d toCamera(const Eigen::Vector3d& Xw) const { return R * Xw + t; }
};

struct Frame {
  int id = -1;
  std::string camera_id;
  int cam_index = -1;
  double timestamp = 0;
  std::string image_path;  // relative to dataset root
  bool has_prior = false;  // pose from phone VIO / ARKit / robot odometry
  Pose prior;
};

struct Dataset {
  std::string root;
  std::vector<CameraModel> cameras;
  std::vector<Frame> frames;

  int cameraIndex(const std::string& id) const {
    for (size_t i = 0; i < cameras.size(); ++i)
      if (cameras[i].id == id) return static_cast<int>(i);
    return -1;
  }
  const CameraModel& cameraOf(const Frame& f) const { return cameras.at(f.cam_index); }
};

}  // namespace karstos
