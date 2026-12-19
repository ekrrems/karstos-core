#include "karstos/live.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <opencv2/imgproc.hpp>

#include "mapper.hpp"

namespace karstos {

struct LiveMapper::Impl {
  LiveOptions opt;
  Dataset ds;
  SfmResult res;
  detail::Mapper m;
  std::vector<std::vector<std::pair<int, int>>> links;  // per frame: (older frame, inlier matches)
  std::vector<double> walked;  // per frame: distance along the VIO path
  int since_global = 0;

  Impl(const CameraModel& cam, const LiveOptions& o) : opt(o), m(ds, opt.sfm, res) {
    opt.sfm.verbose = false;
    opt.sfm.ba.prior_rot_sigma_deg = 0.5;
    opt.sfm.ba.prior_step_sigma = 0.015;
    opt.sfm.ba.prior_sigma = 1.0;  // only anchors the map: absolute VIO positions drift, steps do not
    opt.sfm.ba.max_iterations = 15;
    ds.cameras = {cam};
    res.rec.prior_aligned = true;  // VIO poses define the world frame
  }

  Reconstruction& rec() { return res.rec; }

  // Map pose of a frame = its VIO pose moved by the correction of the closest registered frame in time.
  Pose corrected(const Pose& vio, int index) const {
    const auto& rc = res.rec;
    int ref = -1;
    for (int img : rc.reg_order)
      if (ref < 0 || std::abs(img - index) < std::abs(ref - index)) ref = img;
    if (ref < 0) return vio;
    const Pose &est = rc.poses[ref], &pri = ds.frames[ref].prior;
    const Eigen::Matrix3d dR = est.Rwc() * pri.Rwc().transpose();
    return Pose::fromCenter(dR * vio.Rwc(), est.center() + dR * (vio.center() - pri.center()));
  }

  std::vector<int> candidates(int cur) const {
    std::vector<int> out;
    for (int i = cur - 1; i >= 0 && (int)out.size() < opt.recent; --i) out.push_back(i);
    const Pose& p = ds.frames[cur].prior;
    const double min_dot = std::cos(opt.nearby_angle_deg * M_PI / 180);
    std::vector<std::pair<double, int>> near;
    for (int i = 0; i < cur - opt.recent; ++i) {
      if (!res.rec.registered[i]) continue;  // only frames in the map can bring a lost phone back
      const Pose& q = ds.frames[i].prior;
      const double d = (p.center() - q.center()).norm(), c = p.Rwc().col(2).dot(q.Rwc().col(2));
      if (d < opt.nearby_radius && c > min_dot) near.push_back({d + 2.0 * (1 - c), i});
    }
    std::sort(near.begin(), near.end());
    for (size_t k = 0; k < near.size() && (int)k < opt.nearby; ++k) out.push_back(near[k].second);
    return out;
  }

  // Racks repeat: the same beam one bay further on can pass the image-only check. VIO knows how the
  // phone moved between the two images, so every match must fit that motion and a sensible depth.
  bool agreesWithVio(int a, int b, std::vector<std::pair<int, int>>& inliers) const {
    const Pose &A = ds.frames[a].prior, &B = ds.frames[b].prior;
    const double f = ds.cameras[0].fx, sigma = 0.005 + 0.02 * std::sqrt(walked[b] - walked[a]);
    const double tol_px = 3 + 2.5 * sigma * f / 2;  // drift seen at 2 m
    const Eigen::Matrix3d R = B.R * A.R.transpose();
    const Eigen::Vector3d t = B.t - R * A.t;
    std::vector<std::pair<int, int>> keep;
    for (auto [ka, kb] : inliers) {
      const auto &pa = res.feats[a].xn[ka], &pb = res.feats[b].xn[kb];
      const Eigen::Vector3d xa(pa.x, pa.y, 1), xb(pb.x, pb.y, 1);
      if (t.norm() < 0.05) {  // turning on the spot: no depth, the pixel must simply rotate
        const Eigen::Vector3d p = R * xa;
        if (p.z() > 0 && (p.head<2>() / p.z() - xb.head<2>()).norm() * f < tol_px + t.norm() * f / 0.5)
          keep.push_back({ka, kb});
        continue;
      }
      const Eigen::Vector3d line = t.cross(R * xa);
      if (std::abs(xb.dot(line)) / std::max(1e-9, line.head<2>().norm()) * f > tol_px) continue;
      const double angle = rotationAngleDeg(Eigen::Quaterniond::FromTwoVectors(R * xa, xb).toRotationMatrix(),
                                            Eigen::Matrix3d::Identity());
      Eigen::Vector3d X;
      if (angle > 2 && (!triangulateDLT({A, B}, {xa.head<2>(), xb.head<2>()}, X) || A.toCamera(X).z() < 0.3 ||
                        B.toCamera(X).z() < 0.3))
        continue;
      keep.push_back({ka, kb});
    }
    const bool ok = (int)keep.size() >= opt.sfm.features.min_inliers && keep.size() > 0.5 * inliers.size();
    inliers = std::move(keep);
    return ok;
  }

  // Add the new frame's keypoints to existing tracks without renumbering them.
  void extendTracks(int cur, const std::vector<PairMatch>& matches) {
    auto& feats = res.feats;
    std::map<int, std::vector<std::pair<int, int>>> seen;  // keypoint -> observations in older frames
    for (const auto& pm : matches)
      for (auto [a, b] : pm.inliers) seen[b].push_back({pm.i, a});
    struct Vote {
      int votes, kp, track;
    };
    std::vector<Vote> votes;
    for (auto& [kp, obs] : seen) {
      std::map<int, int> count;
      for (auto [img, k] : obs)
        if (feats[img].track[k] >= 0) count[feats[img].track[k]]++;
      for (auto [t, n] : count) votes.push_back({n, kp, t});
    }
    std::stable_sort(votes.begin(), votes.end(), [](const Vote& a, const Vote& b) { return a.votes > b.votes; });
    std::map<int, bool> taken;  // a track may hold only one keypoint per image
    for (const Vote& v : votes) {
      if (feats[cur].track[v.kp] >= 0 || taken[v.track]) continue;
      feats[cur].track[v.kp] = v.track;
      taken[v.track] = true;
      res.tracks[v.track].push_back({cur, v.kp});
    }
    for (auto& [kp, obs] : seen) {
      int t = feats[cur].track[kp];
      for (auto [img, k] : obs) {
        if (feats[img].track[k] >= 0) continue;
        if (t < 0) {
          t = int(res.tracks.size());
          res.tracks.push_back({{cur, kp}});
          rec().track_point.push_back(-1);
          feats[cur].track[kp] = t;
        }
        const int image = img;
        auto& T = res.tracks[t];
        if (std::any_of(T.begin(), T.end(), [&](const auto& o) { return o.first == image; })) continue;
        T.push_back({img, k});
        feats[img].track[k] = t;
      }
    }
  }

  bool hasPoint(int t) { return t >= 0 && rec().track_point[t] >= 0 && rec().points[rec().track_point[t]].valid; }

  // Drop this frame's observations that disagree with the map (wrong matches on look-alike boxes).
  int detachOutliers(int img) {
    int good = 0;
    auto& F = res.feats[img];
    for (size_t k = 0; k < F.kp.size(); ++k) {
      const int t = F.track[k];
      if (!hasPoint(t)) continue;
      Eigen::Vector2d uv;
      const auto& X = rec().points[rec().track_point[t]].X;
      if (projectPoint(ds.cameras[0], rec().poses[img], X, uv) &&
          (uv - Eigen::Vector2d(F.kp[k].x, F.kp[k].y)).norm() < 1.5 * opt.sfm.max_reproj_px) {
        good++;
        continue;
      }
      auto& T = res.tracks[t];
      T.erase(std::remove(T.begin(), T.end(), std::make_pair(img, int(k))), T.end());
      F.track[k] = -1;
    }
    return good;
  }

  void settle(int img) {
    m.triangulateImage(img);
    m.localBA();
    detachOutliers(img);
    m.triangulateImage(img);
    since_global++;
  }

  void place(int img) {
    rec().poses[img] = corrected(ds.frames[img].prior, img);
    rec().registered[img] = true;
    rec().reg_order.push_back(img);
  }

  void unplace(int img) {
    rec().registered[img] = false;
    auto& ro = rec().reg_order;
    ro.erase(std::remove(ro.begin(), ro.end(), img), ro.end());
    for (int t : res.feats[img].track) {
      if (!hasPoint(t)) continue;
      int n = 0;
      for (auto& o : res.tracks[t]) n += rec().registered[o.first];
      if (n < 2) rec().points[rec().track_point[t]].valid = false;
    }
  }

  int support(int img) {
    int n = 0;
    for (size_t k = 0; k < res.feats[img].kp.size(); ++k) {
      const int t = res.feats[img].track[k];
      if (hasPoint(t) && m.checkPoint(rec().points[rec().track_point[t]].X, {{img, int(k)}})) n++;
    }
    return n;
  }

  // PnP needs known 3D points. When the view is new, trust VIO for the pose and let the verified
  // matches prove it: without enough points that reproject well the frame stays out of the map.
  bool registerFromPrior(int img) {
    int partner = -1, best = 0;
    for (auto [j, n] : links[img])
      if (n + (rec().registered[j] ? 1000 : 0) > best) best = n + (rec().registered[j] ? 1000 : 0), partner = j;
    if (partner < 0) return false;
    const bool add_partner = !rec().registered[partner];
    if (add_partner) place(partner);
    place(img);
    m.triangulateImage(img);
    // Turning on the spot adds no new depth, so a frame tied to the map by enough matches is kept.
    const bool linked = !add_partner && best - 1000 >= opt.min_link_matches;
    if (!linked && support(img) < opt.min_support) {
      unplace(img);
      if (add_partner) unplace(partner);
      return false;
    }
    settle(img);
    if (add_partner) settle(partner);
    return true;
  }

  bool registerByPnP(int img) {
    const Pose expect = corrected(ds.frames[img].prior, img);
    if (!m.registerImage(img)) return false;
    Pose& got = rec().poses[img];
    int oldest = img;
    for (auto [j, n] : links[img])
      if (rec().registered[j]) oldest = std::min(oldest, j);
    const double shift = (got.center() - expect.center()).norm();
    const double allowed = opt.max_pnp_shift + opt.loop_shift * std::sqrt(walked[img] - walked[oldest]);
    if (shift > allowed || rotationAngleDeg(got.Rwc(), expect.Rwc()) > opt.max_pnp_turn_deg) {
      got = expect;
    } else if (shift > 0.08 && img - oldest > 20 && support(img) >= 2 * opt.min_support) {
      // loop closure: spread the correction over the whole walk before judging any match by it
      m.triangulateImage(img);
      m.globalBA();
      since_global = 0;
      detachOutliers(img);
      return true;
    }
    settle(img);
    return true;
  }

  void registerPending() {
    for (int k = 0; k < 4; ++k) {
      const int img = m.nextImage();
      if (img < 0) return;
      if (!registerByPnP(img)) m.fail_count[img]++;
    }
  }
};

LiveMapper::LiveMapper(const CameraModel& cam, const LiveOptions& opt) : impl_(new Impl(cam, opt)) {}
LiveMapper::~LiveMapper() = default;
const SfmResult& LiveMapper::result() const { return impl_->res; }
const Dataset& LiveMapper::dataset() const { return impl_->ds; }
Pose LiveMapper::correct(const Pose& vio) const { return impl_->corrected(vio, int(impl_->ds.frames.size())); }

LiveUpdate LiveMapper::addFrame(const cv::Mat& bgr, double timestamp, const Pose& vio, const std::string& image_path) {
  const auto t0 = std::chrono::steady_clock::now();
  Impl& I = *impl_;
  const CameraModel& cam = I.ds.cameras[0];
  const int cur = int(I.ds.frames.size());

  Frame f;
  f.id = cur;
  f.camera_id = cam.id;
  f.cam_index = 0;
  f.timestamp = timestamp;
  f.image_path = image_path;
  f.has_prior = true;
  f.prior = vio;
  I.ds.frames.push_back(f);
  I.res.feats.push_back(extractImageFeatures(bgr, cam, I.opt.sfm.features));
  cv::Mat gray;
  cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
  I.res.lines.push_back(I.opt.sfm.use_manhattan ? detectImageLines(gray, cam, I.opt.sfm.lines) : ImageLines());
  I.rec().registered.push_back(false);
  I.rec().poses.push_back(Pose());
  I.m.fail_count.push_back(0);
  I.links.emplace_back();
  I.walked.push_back(cur ? I.walked.back() + (vio.center() - I.ds.frames[cur - 1].prior.center()).norm() : 0.0);

  const std::vector<int> cand = I.candidates(cur);
  std::vector<PairMatch> found(cand.size());
  cv::parallel_for_(cv::Range(0, int(cand.size())), [&](const cv::Range& r) {
    for (int k = r.start; k < r.end; ++k) {
      found[k].j = cur;
      if (matchPair(I.res.feats[cand[k]], I.res.feats[cur], cam, cam, I.opt.sfm.features, found[k].inliers) &&
          I.agreesWithVio(cand[k], cur, found[k].inliers))
        found[k].i = cand[k];
    }
  });
  std::vector<PairMatch> matches;
  for (auto& pm : found)
    if (pm.i >= 0) {
      I.links[cur].push_back({pm.i, int(pm.inliers.size())});
      matches.push_back(std::move(pm));
    }
  I.extendTracks(cur, matches);

  LiveUpdate up;
  up.matched_frames = int(matches.size());
  if (!I.registerByPnP(cur)) up.from_prior = I.registerFromPrior(cur);
  up.registered = I.rec().registered[cur];
  if (up.registered) I.registerPending();
  if (!I.rec().has_manhattan && cur % 5 == 4) I.m.maybeManhattan();
  // larger maps change less per frame and cost more to adjust
  if (I.since_global >= std::max(I.opt.sfm.global_every, I.rec().numRegistered() / 8)) {
    I.m.globalBA();
    I.since_global = 0;
  }
  up.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return up;
}

SfmResult LiveMapper::finalize() const {
  SfmResult out = impl_->res;
  SfmOptions opt = impl_->opt.sfm;
  opt.ba.max_iterations = 50;
  detail::Mapper m(impl_->ds, opt, out);
  if (out.rec.numRegistered() >= 2) {
    m.globalBA();
    m.globalBA();
    m.alignWarehouse();
  }
  out.mean_reproj_px = meanReprojectionError(m.ctx, out.rec);
  return out;
}

}  // namespace karstos
