#include "karstos/geometry.hpp"

#include <algorithm>
#include <Eigen/SVD>
#include <cmath>
#include <opencv2/calib3d.hpp>

namespace karstos {

bool projectPoint(const CameraModel& cam, const Pose& pose, const Eigen::Vector3d& Xw, Eigen::Vector2d& uv) {
  Eigen::Vector3d Xc = pose.toCamera(Xw);
  if (Xc.z() <= 1e-6) return false;
  double x = Xc.x() / Xc.z(), y = Xc.y() / Xc.z();
  double r2 = x * x + y * y;
  double radial = 1 + cam.k1 * r2 + cam.k2 * r2 * r2 + cam.k3 * r2 * r2 * r2;
  double xd = x * radial + 2 * cam.p1 * x * y + cam.p2 * (r2 + 2 * x * x);
  double yd = y * radial + cam.p1 * (r2 + 2 * y * y) + 2 * cam.p2 * x * y;
  uv = {cam.fx * xd + cam.cx, cam.fy * yd + cam.cy};
  return true;
}

Eigen::Vector2d normalizePixel(const CameraModel& cam, const Eigen::Vector2d& uv) {
  if (!cam.hasDistortion()) return {(uv.x() - cam.cx) / cam.fx, (uv.y() - cam.cy) / cam.fy};
  std::vector<cv::Point2d> in{{uv.x(), uv.y()}}, out;
  cv::undistortPoints(in, out, cam.K(), cam.dist());
  return {out[0].x, out[0].y};
}

std::vector<cv::Point2d> normalizePixels(const CameraModel& cam, const std::vector<cv::Point2f>& uv) {
  std::vector<cv::Point2d> out;
  if (uv.empty()) return out;
  if (!cam.hasDistortion()) {
    out.reserve(uv.size());
    for (const auto& p : uv) out.emplace_back((p.x - cam.cx) / cam.fx, (p.y - cam.cy) / cam.fy);
    return out;
  }
  std::vector<cv::Point2d> in(uv.begin(), uv.end());
  cv::undistortPoints(in, out, cam.K(), cam.dist());
  return out;
}

bool triangulateDLT(const std::vector<Pose>& poses, const std::vector<Eigen::Vector2d>& xn, Eigen::Vector3d& X) {
  const int n = static_cast<int>(poses.size());
  if (n < 2) return false;
  Eigen::MatrixXd A(2 * n, 4);
  for (int i = 0; i < n; ++i) {
    Eigen::Matrix<double, 3, 4> P;
    P << poses[i].R, poses[i].t;
    A.row(2 * i) = xn[i].x() * P.row(2) - P.row(0);
    A.row(2 * i + 1) = xn[i].y() * P.row(2) - P.row(1);
  }
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
  Eigen::Vector4d h = svd.matrixV().col(3);
  if (std::abs(h(3)) < 1e-12) return false;
  X = h.head<3>() / h(3);
  for (int i = 0; i < n; ++i)
    if (poses[i].toCamera(X).z() <= 0) return false;
  return true;
}

double maxTriangulationAngleDeg(const std::vector<Eigen::Vector3d>& centers, const Eigen::Vector3d& X) {
  double best = 0;
  for (size_t i = 0; i < centers.size(); ++i)
    for (size_t j = i + 1; j < centers.size(); ++j) {
      Eigen::Vector3d a = (centers[i] - X).normalized(), b = (centers[j] - X).normalized();
      double ang = std::acos(std::clamp(a.dot(b), -1.0, 1.0)) * 180.0 / M_PI;
      best = std::max(best, ang);
    }
  return best;
}

Sim3 umeyama(const std::vector<Eigen::Vector3d>& src, const std::vector<Eigen::Vector3d>& dst, bool with_scale) {
  Sim3 T;
  const size_t n = src.size();
  if (n < 3 || n != dst.size()) return T;
  Eigen::Vector3d ms = Eigen::Vector3d::Zero(), md = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < n; ++i) {
    ms += src[i];
    md += dst[i];
  }
  ms /= double(n);
  md /= double(n);
  Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
  double var_s = 0;
  for (size_t i = 0; i < n; ++i) {
    Eigen::Vector3d a = src[i] - ms, b = dst[i] - md;
    S += b * a.transpose();
    var_s += a.squaredNorm();
  }
  S /= double(n);
  var_s /= double(n);
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(S, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0) D(2, 2) = -1;
  T.R = svd.matrixU() * D * svd.matrixV().transpose();
  T.s = with_scale && var_s > 1e-12 ? (svd.singularValues().asDiagonal() * D).trace() / var_s : 1.0;
  T.t = md - T.s * T.R * ms;
  return T;
}

Pose transformPose(const Pose& p, const Sim3& T) {
  Pose q;
  q.R = p.R * T.R.transpose();
  q.t = T.s * p.t - q.R * T.t;
  return q;
}

double rotationAngleDeg(const Eigen::Matrix3d& Ra, const Eigen::Matrix3d& Rb) {
  Eigen::AngleAxisd aa(Ra.transpose() * Rb);
  return std::abs(aa.angle()) * 180.0 / M_PI;
}

}  // namespace karstos
