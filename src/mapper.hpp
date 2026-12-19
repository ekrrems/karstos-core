#pragma once
// Incremental mapping steps (registration, triangulation, BA scheduling), shared by the batch
// pipeline (sfm.cpp) and the live mapper (live.cpp). Internal header: not installed.
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

#include "karstos/geometry.hpp"
#include "karstos/sfm.hpp"

namespace karstos::detail {

struct Mapper {
  const Dataset& ds;
  const SfmOptions& opt;
  SfmResult& R;
  Reconstruction& rec;
  SfmContext ctx;
  std::vector<int> fail_count;
  int rejected_by_prior = 0;

  Mapper(const Dataset& d, const SfmOptions& o, SfmResult& r)
      : ds(d), opt(o), R(r), rec(r.rec), ctx{d, r.feats, r.tracks, o.use_manhattan ? &r.lines : nullptr} {}

  template <typename... A>
  void log(const char* fmt, A... a) {
    if (opt.verbose) {
      std::printf(fmt, a...);
      std::fflush(stdout);
    }
  }

  BAOptions baOpts() const {
    BAOptions b = opt.ba;
    b.use_manhattan = opt.use_manhattan;
    b.use_priors = opt.use_priors;
    return b;
  }

  bool checkPoint(const Eigen::Vector3d& X, const std::vector<std::pair<int, int>>& obs) const {
    for (auto [img, kp] : obs) {
      Eigen::Vector2d uv;
      if (!projectPoint(ds.cameraOf(ds.frames[img]), rec.poses[img], X, uv)) return false;
      const auto& o = R.feats[img].kp[kp];
      if ((uv - Eigen::Vector2d(o.x, o.y)).norm() > opt.max_reproj_px) return false;
    }
    return true;
  }

  void setPoint(int t, const Eigen::Vector3d& X, int img, int kp) {
    Point3D P;
    P.X = X;
    P.track = t;
    P.valid = true;
    P.color = R.feats[img].color[kp];
    if (rec.track_point[t] >= 0) {
      rec.points[rec.track_point[t]] = P;
    } else {
      rec.track_point[t] = int(rec.points.size());
      rec.points.push_back(P);
    }
  }

  // Triangulate a track from its registered observations. Falls back to the best two-view
  // pair involving `focus` if the full multi-view solution is contaminated.
  bool triangulateTrack(int t, int focus) {
    if (rec.track_point[t] >= 0 && rec.points[rec.track_point[t]].valid) return false;
    std::vector<std::pair<int, int>> obs;
    for (auto o : R.tracks[t])
      if (rec.registered[o.first]) obs.push_back(o);
    if (obs.size() < 2) return false;
    auto solve = [&](const std::vector<std::pair<int, int>>& use, Eigen::Vector3d& X) {
      std::vector<Pose> poses;
      std::vector<Eigen::Vector2d> xn;
      std::vector<Eigen::Vector3d> centers;
      for (auto [img, kp] : use) {
        poses.push_back(rec.poses[img]);
        const auto& p = R.feats[img].xn[kp];
        xn.push_back({p.x, p.y});
        centers.push_back(rec.poses[img].center());
      }
      if (!triangulateDLT(poses, xn, X)) return false;
      if (maxTriangulationAngleDeg(centers, X) < opt.min_tri_angle_deg) return false;
      return checkPoint(X, use);
    };
    Eigen::Vector3d X;
    if (solve(obs, X)) {
      setPoint(t, X, obs[0].first, obs[0].second);
      return true;
    }
    if (focus < 0) return false;
    auto fit = std::find_if(obs.begin(), obs.end(), [&](auto& o) { return o.first == focus; });
    if (fit == obs.end()) return false;
    int best_support = 0;
    Eigen::Vector3d bestX;
    for (const auto& o : obs) {
      if (o.first == focus) continue;
      Eigen::Vector3d Y;
      if (!solve({*fit, o}, Y)) continue;
      int support = 0;
      for (const auto& q : obs) support += checkPoint(Y, {q});
      if (support > best_support) best_support = support, bestX = Y;
    }
    if (best_support >= 2) {
      setPoint(t, bestX, fit->first, fit->second);
      return true;
    }
    return false;
  }

  int triangulateImage(int img) {
    int n = 0;
    for (int t : R.feats[img].track)
      if (t >= 0) n += triangulateTrack(t, img);
    return n;
  }

  int filterPoints() {
    int removed = 0;
    for (auto& P : rec.points) {
      if (!P.valid) continue;
      double s = 0;
      int n = 0;
      std::vector<Eigen::Vector3d> centers;
      for (auto [img, kp] : R.tracks[P.track]) {
        if (!rec.registered[img]) continue;
        Eigen::Vector2d uv;
        if (!projectPoint(ds.cameraOf(ds.frames[img]), rec.poses[img], P.X, uv)) {
          s += 1e6;
          n++;
          continue;
        }
        const auto& o = R.feats[img].kp[kp];
        s += (uv - Eigen::Vector2d(o.x, o.y)).norm();
        n++;
        centers.push_back(rec.poses[img].center());
      }
      if (n < 2 || s / n > opt.max_reproj_px || maxTriangulationAngleDeg(centers, P.X) < 0.5 * opt.min_tri_angle_deg) {
        P.valid = false;
        removed++;
      }
    }
    return removed;
  }

  bool initialize() {
    std::vector<const PairMatch*> cand;
    for (const auto& m : matches_) cand.push_back(&m);
    std::sort(cand.begin(), cand.end(), [](auto a, auto b) { return a->inliers.size() > b->inliers.size(); });
    if (cand.size() > 40) cand.resize(40);
    const PairMatch* best = nullptr;
    Pose bestPose;
    double best_score = -1;
    for (const PairMatch* m : cand) {
      std::vector<cv::Point2d> pa, pb;
      for (auto [a, b] : m->inliers) {
        pa.push_back(R.feats[m->i].xn[a]);
        pb.push_back(R.feats[m->j].xn[b]);
      }
      double f = ds.cameraOf(ds.frames[m->i]).fx;
      cv::Mat mask;
      cv::Mat E = cv::findEssentialMat(pa, pb, cv::Mat::eye(3, 3, CV_64F), cv::RANSAC, 0.999, 1.5 / f, 2000, mask);
      if (E.rows != 3) continue;
      cv::Mat Rcv, tcv;
      cv::recoverPose(E, pa, pb, cv::Mat::eye(3, 3, CV_64F), Rcv, tcv, mask);
      Pose P1;
      cv::cv2eigen(Rcv, P1.R);
      cv::cv2eigen(tcv, P1.t);
      Pose P0;
      std::vector<double> angles;
      int good = 0;
      for (size_t k = 0; k < pa.size(); ++k) {
        Eigen::Vector3d X;
        if (!triangulateDLT({P0, P1}, {{pa[k].x, pa[k].y}, {pb[k].x, pb[k].y}}, X)) continue;
        double ang = maxTriangulationAngleDeg({P0.center(), P1.center()}, X);
        Eigen::Vector3d x0 = P0.toCamera(X), x1 = P1.toCamera(X);
        double e0 = (Eigen::Vector2d(x0.x() / x0.z(), x0.y() / x0.z()) - Eigen::Vector2d(pa[k].x, pa[k].y)).norm() * f;
        double e1 = (Eigen::Vector2d(x1.x() / x1.z(), x1.y() / x1.z()) - Eigen::Vector2d(pb[k].x, pb[k].y)).norm() * f;
        if (e0 > opt.max_reproj_px || e1 > opt.max_reproj_px || ang < opt.min_tri_angle_deg) continue;
        angles.push_back(ang);
        good++;
      }
      if (good < 50) continue;
      std::nth_element(angles.begin(), angles.begin() + angles.size() / 2, angles.end());
      double med = angles[angles.size() / 2];
      // prefer pairs with real parallax: many points AND a wide median triangulation angle
      double score = good * std::min(1.0, med / 4.0);
      if (score > best_score) best_score = score, best = m, bestPose = P1;
    }
    if (!best) return false;
    rec.registered[best->i] = rec.registered[best->j] = true;
    rec.poses[best->i] = Pose();
    rec.poses[best->j] = bestPose;
    rec.reg_order = {best->i, best->j};
    int n = triangulateImage(best->j);
    if (getenv("KARSTOS_DEBUG")) log("  init pts %d err %.2f\n", rec.numPoints(), meanReprojectionError(ctx, rec));
    log("[init] frames %d + %d (%s, %s): %zu inliers, %d points\n", best->i, best->j,
        ds.frames[best->i].camera_id.c_str(), ds.frames[best->j].camera_id.c_str(), best->inliers.size(), n);
    globalBA();
    return rec.numPoints() >= 30;
  }

  int nextImage() const {
    int best = -1, best_n = 0;
    for (size_t i = 0; i < ds.frames.size(); ++i) {
      if (rec.registered[i] || fail_count[i] >= 3) continue;
      int n = 0;
      for (int t : R.feats[i].track)
        if (t >= 0 && rec.track_point[t] >= 0 && rec.points[rec.track_point[t]].valid) n++;
      if (n > best_n) best_n = n, best = int(i);
    }
    return best_n >= opt.min_pnp_inliers ? best : -1;
  }

  bool registerImage(int img) {
    std::vector<cv::Point3d> obj;
    std::vector<cv::Point2d> pix;
    const auto& F = R.feats[img];
    for (size_t k = 0; k < F.kp.size(); ++k) {
      int t = F.track[k];
      if (t < 0 || rec.track_point[t] < 0 || !rec.points[rec.track_point[t]].valid) continue;
      const auto& X = rec.points[rec.track_point[t]].X;
      obj.emplace_back(X.x(), X.y(), X.z());
      pix.emplace_back(F.kp[k].x, F.kp[k].y);
    }
    if ((int)obj.size() < opt.min_pnp_inliers) return false;
    const CameraModel& cam = ds.cameraOf(ds.frames[img]);
    cv::Mat rvec, tvec, inl;
    bool ok = cv::solvePnPRansac(obj, pix, cam.K(), cam.dist(), rvec, tvec, false, 1000, float(opt.max_reproj_px), 0.999,
                                 inl, cv::SOLVEPNP_EPNP);
    if (getenv("KARSTOS_DEBUG") && !ds.frames[img].has_prior)
      log("  pnp %d (%s): %d/%zu inliers\n", img, ds.frames[img].camera_id.c_str(), inl.rows, obj.size());
    if (!ok || inl.rows < opt.min_pnp_inliers) return false;
    // frames without a prior (e.g. fixed CCTV) cannot be sanity-checked: demand much stronger evidence
    if (!ds.frames[img].has_prior && (inl.rows < opt.min_inliers_no_prior || inl.rows < 0.5 * obj.size())) return false;
    std::vector<cv::Point3d> oi;
    std::vector<cv::Point2d> pi;
    for (int k = 0; k < inl.rows; ++k) {
      oi.push_back(obj[inl.at<int>(k)]);
      pi.push_back(pix[inl.at<int>(k)]);
    }
    cv::solvePnPRefineLM(oi, pi, cam.K(), cam.dist(), rvec, tvec);
    cv::Mat Rcv;
    cv::Rodrigues(rvec, Rcv);
    Pose P;
    cv::cv2eigen(Rcv, P.R);
    cv::cv2eigen(tvec, P.t);
    // Repetitive racks can fool PnP into the wrong bay/aisle: reject poses far from the VIO prior.
    const Frame& f = ds.frames[img];
    if (opt.use_priors && rec.prior_aligned && f.has_prior) {
      double d = (P.center() - f.prior.center()).norm();
      if (d > std::max(1.0, 6 * opt.ba.prior_sigma)) {
        rejected_by_prior++;
        return false;
      }
    }
    rec.poses[img] = P;
    rec.registered[img] = true;
    rec.reg_order.push_back(img);
    return true;
  }

  void applyTransform(const Sim3& T) {
    for (int img : rec.reg_order) rec.poses[img] = transformPose(rec.poses[img], T);
    for (auto& P : rec.points) P.X = T.apply(P.X);
    rec.manhattan.D = T.R * rec.manhattan.D;
  }

  void maybeAlignPriors() {
    if (!opt.use_priors || rec.prior_aligned) return;
    std::vector<Eigen::Vector3d> src, dst;
    for (int img : rec.reg_order)
      if (ds.frames[img].has_prior) {
        src.push_back(rec.poses[img].center());
        dst.push_back(ds.frames[img].prior.center());
      }
    if ((int)src.size() < opt.prior_min_images) return;
    Eigen::Vector3d mn = dst[0], mx = dst[0];
    for (auto& d : dst) mn = mn.cwiseMin(d), mx = mx.cwiseMax(d);
    if ((mx - mn).norm() < 1.0) return;  // need some travel for a stable scale
    // Rotation from the prior orientations (VIO gives gravity + heading); a center-only fit is
    // degenerate for a straight aisle walk (rotation about the walking line is unobservable).
    Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
    for (int img : rec.reg_order)
      if (ds.frames[img].has_prior) M += ds.frames[img].prior.Rwc() * rec.poses[img].Rwc().transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d Ds = Eigen::Matrix3d::Identity();
    if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0) Ds(2, 2) = -1;
    Sim3 T;
    T.R = svd.matrixU() * Ds * svd.matrixV().transpose();
    Eigen::Vector3d ms = Eigen::Vector3d::Zero(), md = Eigen::Vector3d::Zero();
    for (size_t k = 0; k < src.size(); ++k) ms += T.R * src[k], md += dst[k];
    ms /= double(src.size());
    md /= double(src.size());
    double num = 0, den = 0;
    for (size_t k = 0; k < src.size(); ++k) {
      Eigen::Vector3d a = T.R * src[k] - ms, b = dst[k] - md;
      num += a.dot(b);
      den += a.squaredNorm();
    }
    T.s = den > 1e-12 ? num / den : 1.0;
    if (T.s <= 0) return;
    T.t = md - T.s * ms;
    applyTransform(T);
    rec.prior_aligned = true;
    if (getenv("KARSTOS_DEBUG")) log("  prior: s %.4f num %.4g den %.4g\n", T.s, num, den);
    log("[prior] aligned map to VIO frame with %zu frames (scale %.3f)\n", src.size(), T.s);
    globalBA();
  }

  void maybeManhattan() {
    if (!opt.use_manhattan || rec.has_manhattan || rec.numRegistered() < opt.manhattan_min_images) return;
    std::vector<Eigen::Vector3d> N;
    std::vector<double> W;
    for (int img : rec.reg_order) {
      const auto& L = R.lines[img];
      Eigen::Matrix3d Rt = rec.poses[img].R.transpose();
      for (size_t k = 0; k < L.n_cam.size(); ++k) {
        N.push_back(Rt * L.n_cam[k]);
        W.push_back(std::sqrt(L.length_px[k]));
      }
    }
    ManhattanFrame mf = estimateManhattan(N, W, 1.5, 3);
    double ratio = mf.total ? double(mf.inliers) / mf.total : 0;
    if (ratio < 0.3) {
      log("[manhattan] weak structure (%.0f%% of lines), skipping\n", 100 * ratio);
      return;
    }
    rec.manhattan = mf;
    rec.has_manhattan = true;
    log("[manhattan] frame from %d lines, %.0f%% explained\n", mf.total, 100 * ratio);
    globalBA();
  }

  void globalBA() {
    bundleAdjust(ctx, rec, rec.reg_order, baOpts());
    filterPoints();
    for (size_t t = 0; t < R.tracks.size(); ++t) triangulateTrack(int(t), -1);
  }

  void localBA() {
    int n = rec.numRegistered();
    std::vector<int> var(rec.reg_order.begin() + std::max(0, n - opt.local_window), rec.reg_order.end());
    bundleAdjust(ctx, rec, var, baOpts());
  }

  void alignWarehouse() {
    if (!opt.align_to_warehouse || rec.numRegistered() < 3) return;
    Eigen::Vector3d up_hint = Eigen::Vector3d::Zero();
    if (rec.prior_aligned) {
      up_hint = Eigen::Vector3d::UnitZ();
    } else {
      for (int img : rec.reg_order) up_hint -= rec.poses[img].Rwc().col(1);
      up_hint.normalize();
    }
    Eigen::Vector3d up = up_hint;
    if (rec.has_manhattan) {
      int bi = 0;
      for (int j = 1; j < 3; ++j)
        if (std::abs(rec.manhattan.D.col(j).dot(up_hint)) > std::abs(rec.manhattan.D.col(bi).dot(up_hint))) bi = j;
      up = rec.manhattan.D.col(bi);
      if (up.dot(up_hint) < 0) up = -up;
    }
    // dominant horizontal motion direction = aisle direction
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (int img : rec.reg_order) mean += rec.poses[img].center();
    mean /= rec.numRegistered();
    Eigen::Matrix3d C = Eigen::Matrix3d::Zero();
    for (int img : rec.reg_order) {
      Eigen::Vector3d d = rec.poses[img].center() - mean;
      d -= d.dot(up) * up;
      C += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(C);
    Eigen::Vector3d aisle = es.eigenvectors().col(2);
    if (rec.has_manhattan) {
      int bi = -1;
      double bv = -1;
      for (int j = 0; j < 3; ++j) {
        double v = std::abs(rec.manhattan.D.col(j).dot(aisle));
        if (std::abs(rec.manhattan.D.col(j).dot(up)) > 0.9) continue;
        if (v > bv) bv = v, bi = j;
      }
      if (bi >= 0) {
        Eigen::Vector3d d = rec.manhattan.D.col(bi);
        aisle = d.dot(aisle) < 0 ? Eigen::Vector3d(-d) : d;
      }
    }
    aisle = (aisle - aisle.dot(up) * up).normalized();
    Sim3 T;
    T.R.row(0) = aisle.transpose();
    T.R.row(1) = up.cross(aisle).transpose();
    T.R.row(2) = up.transpose();
    applyTransform(T);
    if (!rec.prior_aligned) {
      std::vector<double> z;
      for (const auto& P : rec.points)
        if (P.valid) z.push_back(P.X.z());
      if (!z.empty()) {
        std::nth_element(z.begin(), z.begin() + z.size() / 50, z.end());
        Sim3 S;
        S.t = {0, 0, -z[z.size() / 50]};
        applyTransform(S);
      }
      R.frame_note = "warehouse frame: X along aisles, Z up, floor at z=0, scale arbitrary (no priors)";
    } else {
      R.frame_note = "warehouse frame: metric (from VIO priors), X along aisles, Z up";
    }
  }

  void run(const std::vector<PairMatch>& matches) {
    matches_ = matches;
    const int n = int(ds.frames.size());
    rec.registered.assign(n, false);
    rec.poses.assign(n, Pose());
    rec.track_point.assign(R.tracks.size(), -1);
    fail_count.assign(n, 0);
    if (!initialize()) {
      log("%s", "[sfm] initialization failed\n");
      return;
    }
    for (int pass = 0; pass < 2; ++pass) {
      while (true) {
        maybeAlignPriors();
        maybeManhattan();
        int img = nextImage();
        if (img < 0) break;
        if (!registerImage(img)) {
          fail_count[img]++;
          continue;
        }
        int nt = triangulateImage(img);
        localBA();
        if (getenv("KARSTOS_DEBUG"))
          log("  reg %d (%s) tri %d -> pts %d err %.2f\n", img, ds.frames[img].camera_id.c_str(), nt, rec.numPoints(),
              meanReprojectionError(ctx, rec));
        if (rec.numRegistered() % opt.global_every == 0) globalBA();
        if (rec.numRegistered() % 25 == 0)
          log("[sfm] %d/%d frames registered, %d points\n", rec.numRegistered(), n, rec.numPoints());
      }
      globalBA();
      std::fill(fail_count.begin(), fail_count.end(), 0);  // retry failures once against the grown map
    }
    globalBA();
    alignWarehouse();
    log("[sfm] done: %d/%d frames, %d points, %d PnP poses rejected by prior gate\n", rec.numRegistered(), n,
        rec.numPoints(), rejected_by_prior);
  }

  std::vector<PairMatch> matches_;
};

}  // namespace karstos::detail
