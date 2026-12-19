#include "karstos/clean.hpp"

#include <Eigen/Eigenvalues>
#include <cmath>
#include <unordered_map>

#include "karstos/geometry.hpp"

namespace karstos {

PointQuality pointQuality(const SfmResult& res, const Dataset& ds, const Point3D& P) {
  PointQuality q;
  Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
  double err = 0;
  for (auto [img, kp] : res.tracks[P.track]) {
    if (!res.rec.registered[img]) continue;
    const CameraModel& cam = ds.cameraOf(ds.frames[img]);
    const Pose& pose = res.rec.poses[img];
    Eigen::Vector2d uv;
    if (!projectPoint(cam, pose, P.X, uv)) continue;
    const Eigen::Vector3d c = pose.toCamera(P.X);
    Eigen::Matrix<double, 2, 3> J;
    J << cam.fx / c.z(), 0, -cam.fx * c.x() / (c.z() * c.z()), 0, cam.fy / c.z(), -cam.fy * c.y() / (c.z() * c.z());
    J = (J * pose.R).eval();
    H += J.transpose() * J;
    const auto& o = res.feats[img].kp[kp];
    err += (uv - Eigen::Vector2d(o.x, o.y)).norm();
    q.views++;
  }
  if (q.views < 2) return q;
  q.error_px = err / q.views;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es;
  es.computeDirect(H, Eigen::EigenvaluesOnly);
  if (es.eigenvalues()(0) > 1e-12) q.sigma = 1 / std::sqrt(es.eigenvalues()(0));
  return q;
}

std::vector<uint8_t> trustedPoints(const SfmResult& res, const Dataset& ds, const CleanOptions& opt, double unit) {
  const auto& pts = res.rec.points;
  const int n = int(pts.size());
  std::vector<uint8_t> keep(n, 0);
  cv::parallel_for_(cv::Range(0, n), [&](const cv::Range& r) {
    for (int i = r.start; i < r.end; ++i) {
      if (!pts[i].valid) continue;
      const PointQuality q = pointQuality(res, ds, pts[i]);
      keep[i] = q.views >= 2 && q.sigma <= opt.max_sigma * unit && q.error_px <= opt.max_error_px;
    }
  });
  // drop loners: count trusted points nearby with a hash grid
  const double rad = opt.radius * unit;
  auto cell = [&](const Eigen::Vector3d& X, int k) { return int64_t(std::floor(X[k] / rad)); };
  auto key = [](int64_t x, int64_t y, int64_t z) {
    return (x & 0x1fffff) | (y & 0x1fffff) << 21 | (z & 0x1fffff) << 42;
  };
  std::unordered_map<int64_t, std::vector<int>> grid;
  for (int i = 0; i < n; ++i)
    if (keep[i]) grid[key(cell(pts[i].X, 0), cell(pts[i].X, 1), cell(pts[i].X, 2))].push_back(i);
  std::vector<uint8_t> out = keep;
  cv::parallel_for_(cv::Range(0, n), [&](const cv::Range& r) {
    for (int i = r.start; i < r.end; ++i) {
      if (!keep[i]) continue;
      const Eigen::Vector3d& X = pts[i].X;
      int near = -1;  // not counting itself
      for (int k = 0; k < 27 && near < opt.min_neighbors; ++k) {
        auto it = grid.find(key(cell(X, 0) + k % 3 - 1, cell(X, 1) + k / 3 % 3 - 1, cell(X, 2) + k / 9 - 1));
        if (it == grid.end()) continue;
        for (int j : it->second)
          if ((pts[j].X - X).squaredNorm() <= rad * rad && ++near >= opt.min_neighbors) break;
      }
      out[i] = near >= opt.min_neighbors;
    }
  });
  return out;
}

}  // namespace karstos
