#include "karstos/bundle.hpp"

#include <algorithm>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <array>
#include <map>
#include <set>
#include <thread>

#include "karstos/geometry.hpp"

namespace karstos {
namespace {

struct ReprojCost {
  ReprojCost(double u, double v, const CameraModel& c)
      : u(u), v(v), fx(c.fx), fy(c.fy), cx(c.cx), cy(c.cy), k1(c.k1), k2(c.k2), p1(c.p1), p2(c.p2), k3(c.k3) {}
  template <typename T>
  bool operator()(const T* pose, const T* X, T* r) const {
    T p[3];
    ceres::AngleAxisRotatePoint(pose, X, p);
    p[0] += pose[3];
    p[1] += pose[4];
    p[2] += pose[5];
    if (p[2] < T(1e-3)) p[2] = T(1e-3);  // keep the step finite if a point crosses the camera plane
    T x = p[0] / p[2], y = p[1] / p[2];
    T r2 = x * x + y * y;
    T radial = T(1) + T(k1) * r2 + T(k2) * r2 * r2 + T(k3) * r2 * r2 * r2;
    T xd = x * radial + T(2 * p1) * x * y + T(p2) * (r2 + T(2) * x * x);
    T yd = y * radial + T(p1) * (r2 + T(2) * y * y) + T(2 * p2) * x * y;
    r[0] = T(fx) * xd + T(cx) - T(u);
    r[1] = T(fy) * yd + T(cy) - T(v);
    return true;
  }
  double u, v, fx, fy, cx, cy, k1, k2, p1, p2, k3;
};

struct ManhattanCost {
  ManhattanCost(const Eigen::Vector3d& n, const Eigen::Vector3d& d, double w) : n(n), d(d), w(w) {}
  template <typename T>
  bool operator()(const T* pose, T* r) const {
    T dw[3] = {T(d.x()), T(d.y()), T(d.z())}, dc[3];
    ceres::AngleAxisRotatePoint(pose, dw, dc);
    r[0] = T(w) * (T(n.x()) * dc[0] + T(n.y()) * dc[1] + T(n.z()) * dc[2]);
    return true;
  }
  Eigen::Vector3d n, d;
  double w;
};

struct PriorCenterCost {
  PriorCenterCost(const Eigen::Vector3d& c, double inv_sigma) : c(c), s(inv_sigma) {}
  template <typename T>
  bool operator()(const T* pose, T* r) const {
    T neg[3] = {-pose[0], -pose[1], -pose[2]}, tt[3] = {pose[3], pose[4], pose[5]}, Rt_t[3];
    ceres::AngleAxisRotatePoint(neg, tt, Rt_t);  // R^T t
    for (int k = 0; k < 3; ++k) r[k] = T(s) * (-Rt_t[k] - T(c[k]));
    return true;
  }
  Eigen::Vector3d c;
  double s;
};

struct PriorStepCost {
  PriorStepCost(const Eigen::Vector3d& d, double inv_sigma) : d(d), s(inv_sigma) {}
  template <typename T>
  bool operator()(const T* a, const T* b, T* r) const {
    T na[3] = {-a[0], -a[1], -a[2]}, nb[3] = {-b[0], -b[1], -b[2]}, ca[3], cb[3];
    ceres::AngleAxisRotatePoint(na, a + 3, ca);  // -center
    ceres::AngleAxisRotatePoint(nb, b + 3, cb);
    for (int k = 0; k < 3; ++k) r[k] = T(s) * (ca[k] - cb[k] - T(d[k]));
    return true;
  }
  Eigen::Vector3d d;
  double s;
};

struct PriorRotationCost {
  PriorRotationCost(const Eigen::Matrix3d& R_cw, double inv_sigma) : s(inv_sigma) {
    const Eigen::Matrix3d inv = R_cw.transpose();
    ceres::RotationMatrixToQuaternion(inv.data(), q_inv);
  }
  template <typename T>
  bool operator()(const T* pose, T* r) const {
    T q[4], qi[4] = {T(q_inv[0]), T(q_inv[1]), T(q_inv[2]), T(q_inv[3])}, d[4], aa[3];
    ceres::AngleAxisToQuaternion(pose, q);
    ceres::QuaternionProduct(q, qi, d);
    ceres::QuaternionToAngleAxis(d, aa);
    for (int k = 0; k < 3; ++k) r[k] = T(s) * aa[k];
    return true;
  }
  double q_inv[4], s;
};

void toParams(const Pose& p, double* q) {
  Eigen::AngleAxisd aa(p.R);
  Eigen::Vector3d v = aa.angle() * aa.axis();
  q[0] = v.x(), q[1] = v.y(), q[2] = v.z();
  q[3] = p.t.x(), q[4] = p.t.y(), q[5] = p.t.z();
}
Pose fromParams(const double* q) {
  Pose p;
  Eigen::Vector3d v(q[0], q[1], q[2]);
  double a = v.norm();
  p.R = a < 1e-12 ? Eigen::Matrix3d::Identity() : Eigen::AngleAxisd(a, v / a).toRotationMatrix();
  p.t = {q[3], q[4], q[5]};
  return p;
}

}  // namespace

double bundleAdjust(const SfmContext& ctx, Reconstruction& rec, const std::vector<int>& var_images,
                    const BAOptions& opt) {
  std::set<int> var(var_images.begin(), var_images.end());
  std::map<int, std::array<double, 6>> params;
  ceres::Problem problem;
  auto poseBlock = [&](int img) -> double* {
    auto it = params.find(img);
    if (it == params.end()) {
      std::array<double, 6> a;
      toParams(rec.poses[img], a.data());
      it = params.emplace(img, a).first;
    }
    return it->second.data();
  };

  // points observed by the variable images
  std::set<int> pts;
  for (int img : var)
    for (int t : ctx.feats[img].track)
      if (t >= 0 && rec.track_point[t] >= 0 && rec.points[rec.track_point[t]].valid) pts.insert(rec.track_point[t]);

  ceres::LossFunction* huber = new ceres::HuberLoss(2.0);
  int nres = 0;
  for (int pi : pts) {
    Point3D& P = rec.points[pi];
    for (auto [img, kp] : ctx.tracks[P.track]) {
      if (!rec.registered[img]) continue;
      const auto& uv = ctx.feats[img].kp[kp];
      const CameraModel& cam = ctx.ds.cameraOf(ctx.ds.frames[img]);
      Eigen::Vector2d pr;  // skip gross outlier observations (wrong track merges)
      if (!projectPoint(cam, rec.poses[img], P.X, pr) || (pr - Eigen::Vector2d(uv.x, uv.y)).norm() > 40.0) continue;
      auto* cost = new ceres::AutoDiffCostFunction<ReprojCost, 2, 6, 3>(new ReprojCost(uv.x, uv.y, cam));
      problem.AddResidualBlock(cost, huber, poseBlock(img), P.X.data());
      nres++;
    }
  }
  if (nres == 0) return 0;

  const bool priors = opt.use_priors && rec.prior_aligned;
  if (opt.use_manhattan && rec.has_manhattan && ctx.lines) {
    ceres::LossFunction* cauchy = new ceres::CauchyLoss(2.0);
    for (int img : var) {
      const auto& L = (*ctx.lines)[img];
      const Eigen::Matrix3d Rt = rec.poses[img].R.transpose();
      for (size_t k = 0; k < L.n_cam.size(); ++k) {
        int dir = assignDirection(rec.manhattan, Rt * L.n_cam[k], 2.0);
        if (dir < 0) continue;
        auto* cost = new ceres::AutoDiffCostFunction<ManhattanCost, 1, 6>(
            // angular noise of a fitted segment ~ 1/length: weight longer lines more
            new ManhattanCost(L.n_cam[k], rec.manhattan.D.col(dir), opt.manhattan_weight * L.length_px[k]));
        problem.AddResidualBlock(cost, cauchy, poseBlock(img));
      }
    }
  }
  if (priors) {
    ceres::LossFunction* ph = new ceres::HuberLoss(3.0);
    for (int img : var) {
      const Frame& f = ctx.ds.frames[img];
      if (!f.has_prior) continue;
      auto* cost = new ceres::AutoDiffCostFunction<PriorCenterCost, 3, 6>(
          new PriorCenterCost(f.prior.center(), 1.0 / opt.prior_sigma));
      problem.AddResidualBlock(cost, ph, poseBlock(img));
      if (opt.prior_rot_sigma_deg > 0)
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<PriorRotationCost, 3, 6>(
                new PriorRotationCost(f.prior.R, 180 / M_PI / opt.prior_rot_sigma_deg)),
            ph, poseBlock(img));
    }
  }

  if (priors && opt.prior_step_sigma > 0) {
    int last = -1;
    for (int img = 0; img < int(rec.registered.size()); ++img) {
      if (!rec.registered[img] || !ctx.ds.frames[img].has_prior) continue;
      if (last >= 0 && (var.count(last) || var.count(img))) {
        const Eigen::Vector3d d = ctx.ds.frames[img].prior.center() - ctx.ds.frames[last].prior.center();
        const double sigma = 0.003 + opt.prior_step_sigma * std::sqrt(d.norm());
        double *pa = poseBlock(last), *pb = poseBlock(img);
        problem.AddResidualBlock(
            new ceres::AutoDiffCostFunction<PriorStepCost, 3, 6, 6>(new PriorStepCost(d, 1 / sigma)), nullptr, pa, pb);
      }
      last = img;
    }
  }

  // fixed poses: everything not in var; gauge fix if no priors
  for (auto& [img, blk] : params) {
    bool fixed = !var.count(img);
    // without priors the map has 7 gauge DoF (pose + scale): hold the two init cameras
    if (!priors && opt.fix_first && rec.reg_order.size() >= 2 && (img == rec.reg_order[0] || img == rec.reg_order[1]))
      fixed = true;
    if (fixed) problem.SetParameterBlockConstant(blk.data());
  }
  // if all poses are free and no priors, gauge is still fixed by the first image being in params
  ceres::Solver::Options so;
  so.max_num_iterations = opt.max_iterations;
  so.num_threads = std::max(1u, std::thread::hardware_concurrency());
  if (ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::SUITE_SPARSE)) {
    so.linear_solver_type = ceres::SPARSE_SCHUR;
    so.sparse_linear_algebra_library_type = ceres::SUITE_SPARSE;
  } else if (ceres::IsSparseLinearAlgebraLibraryTypeAvailable(ceres::EIGEN_SPARSE)) {
    so.linear_solver_type = ceres::SPARSE_SCHUR;
    so.sparse_linear_algebra_library_type = ceres::EIGEN_SPARSE;
  } else {
    so.linear_solver_type = ceres::ITERATIVE_SCHUR;
    so.preconditioner_type = ceres::SCHUR_JACOBI;
  }
  if (params.size() <= 20) so.linear_solver_type = ceres::DENSE_SCHUR;
  so.function_tolerance = 1e-5;
  so.minimizer_progress_to_stdout = false;
  ceres::Solver::Summary sum;
  ceres::Solve(so, &problem, &sum);

  for (auto& [img, blk] : params)
    if (var.count(img)) rec.poses[img] = fromParams(blk.data());
  return sum.final_cost / std::max(1, nres);
}

double meanReprojectionError(const SfmContext& ctx, const Reconstruction& rec) {
  double s = 0;
  int n = 0;
  for (const auto& P : rec.points) {
    if (!P.valid) continue;
    for (auto [img, kp] : ctx.tracks[P.track]) {
      if (!rec.registered[img]) continue;
      Eigen::Vector2d uv;
      if (!projectPoint(ctx.ds.cameraOf(ctx.ds.frames[img]), rec.poses[img], P.X, uv)) continue;
      const auto& o = ctx.feats[img].kp[kp];
      s += (uv - Eigen::Vector2d(o.x, o.y)).norm();
      n++;
    }
  }
  return n ? s / n : 0;
}

}  // namespace karstos
