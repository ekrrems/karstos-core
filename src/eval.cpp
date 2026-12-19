#include "karstos/eval.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>

namespace karstos {

namespace {

Eigen::Matrix3d nearestRotation(const Eigen::Matrix3d& M) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
  if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0) D(2, 2) = -1;
  return svd.matrixU() * D * svd.matrixV().transpose();
}

// Umeyama fit of the centers; `orient` = mean of R_gt * R_est^T adds a weak rotation term.
Sim3 alignCenters(const std::vector<Eigen::Vector3d>& src, const std::vector<Eigen::Vector3d>& dst,
                  const Eigen::Matrix3d& orient, bool with_scale) {
  const double n = double(src.size());
  Eigen::Vector3d ms = Eigen::Vector3d::Zero(), md = Eigen::Vector3d::Zero();
  for (size_t k = 0; k < src.size(); ++k) ms += src[k] / n, md += dst[k] / n;
  Eigen::Matrix3d S = Eigen::Matrix3d::Zero();
  double va = 0, vb = 0;
  for (size_t k = 0; k < src.size(); ++k) {
    Eigen::Vector3d a = src[k] - ms, b = dst[k] - md;
    S += b * a.transpose() / n;
    va += a.squaredNorm() / n;
    vb += b.squaredNorm() / n;
  }
  const double norm = std::sqrt(va * vb);
  Sim3 T;
  T.R = nearestRotation(norm > 1e-12 ? Eigen::Matrix3d(S / norm + 1e-3 * orient) : orient);
  if (with_scale && va > 1e-12) T.s = (T.R.transpose() * S).trace() / va;
  T.t = md - T.s * T.R * ms;
  return T;
}

}  // namespace

PoseEval evaluatePoses(const std::map<int, PoseRecord>& est, const std::map<int, PoseRecord>& gt, bool with_scale) {
  PoseEval e;
  std::vector<Eigen::Vector3d> src, dst;
  std::vector<int> ids;
  for (const auto& [id, r] : est) {
    auto it = gt.find(id);
    if (it == gt.end()) continue;
    src.push_back(r.pose.center());
    dst.push_back(it->second.pose.center());
    ids.push_back(id);
  }
  e.n = int(src.size());
  if (e.n < 3) return e;
  Eigen::Matrix3d orient = Eigen::Matrix3d::Zero();
  for (int id : ids) orient += gt.at(id).pose.Rwc() * est.at(id).pose.Rwc().transpose() / double(e.n);
  const Eigen::Matrix3d R_orient = nearestRotation(orient);
  e.est_to_gt = alignCenters(src, dst, orient, with_scale);
  e.scale = e.est_to_gt.s;
  double se = 0, sr = 0;
  std::vector<double> errs;
  for (int k = 0; k < e.n; ++k) {
    double d = (e.est_to_gt.apply(src[k]) - dst[k]).norm();
    errs.push_back(d);
    se += d * d;
    e.ate_max = std::max(e.ate_max, d);
    Eigen::Matrix3d Rwc = R_orient * est.at(ids[k]).pose.Rwc();
    double a = rotationAngleDeg(Rwc, gt.at(ids[k]).pose.Rwc());
    sr += a;
    e.rot_max_deg = std::max(e.rot_max_deg, a);
  }
  e.ate_rmse = std::sqrt(se / e.n);
  std::nth_element(errs.begin(), errs.begin() + errs.size() / 2, errs.end());
  e.ate_median = errs[errs.size() / 2];
  e.rot_mean_deg = sr / e.n;
  return e;
}

double priorRmse(const Dataset& ds, const std::map<int, PoseRecord>& gt) {
  double s = 0;
  int n = 0;
  for (const auto& f : ds.frames) {
    if (!f.has_prior) continue;
    auto it = gt.find(f.id);
    if (it == gt.end()) continue;
    s += (f.prior.center() - it->second.pose.center()).squaredNorm();
    n++;
  }
  return n ? std::sqrt(s / n) : 0;
}

RackEval evaluateRacks(const RackModel& rm, const std::string& path, double tol) {
  RackEval e;
  cv::FileStorage fs(path, cv::FileStorage::READ);
  if (!fs.isOpened()) return e;
  std::vector<double> faces, levels;
  fs["face_y"] >> faces;
  fs["levels_z"] >> levels;
  e.gt_faces = int(faces.size());
  e.gt_levels = int(levels.size());
  double s = 0;
  for (double f : faces) {
    double best = 1e9;
    for (double d : rm.faces_y) best = std::min(best, std::abs(d - f));
    if (best < tol) e.found_faces++, s += best;
  }
  e.face_err_mean = e.found_faces ? s / e.found_faces : 0;
  for (double l : levels) {
    for (double d : rm.levels_z)
      if (std::abs(d - l) < 0.2) {
        e.found_levels++;
        break;
      }
  }
  return e;
}

}  // namespace karstos
