#pragma once
// Small geometry toolbox (Hartley & Zisserman ch. 6, 12; Umeyama 1991).
#include <vector>

#include "karstos/types.hpp"

namespace karstos {

// Project a world point to pixels with the full camera model (incl. distortion).
// Returns false if the point is behind the camera.
bool projectPoint(const CameraModel& cam, const Pose& pose, const Eigen::Vector3d& Xw, Eigen::Vector2d& uv);

// Pixel -> normalized image coordinates (undistorted), i.e. a ray direction (x, y, 1).
Eigen::Vector2d normalizePixel(const CameraModel& cam, const Eigen::Vector2d& uv);
std::vector<cv::Point2d> normalizePixels(const CameraModel& cam, const std::vector<cv::Point2f>& uv);

// Linear (DLT) triangulation from N >= 2 views, using normalized observations.
bool triangulateDLT(const std::vector<Pose>& poses, const std::vector<Eigen::Vector2d>& xn, Eigen::Vector3d& X);

// Largest angle (degrees) between viewing rays of a 3D point from the given camera centers.
double maxTriangulationAngleDeg(const std::vector<Eigen::Vector3d>& centers, const Eigen::Vector3d& X);

// Similarity transform (s, R, t) minimizing || dst - (s R src + t) ||.
struct Sim3 {
  double s = 1;
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  Eigen::Vector3d apply(const Eigen::Vector3d& x) const { return s * R * x + t; }
};
Sim3 umeyama(const std::vector<Eigen::Vector3d>& src, const std::vector<Eigen::Vector3d>& dst, bool with_scale = true);

// Apply a similarity transform to a camera pose (world frame change).
Pose transformPose(const Pose& p, const Sim3& T);

double rotationAngleDeg(const Eigen::Matrix3d& Ra, const Eigen::Matrix3d& Rb);

}  // namespace karstos
