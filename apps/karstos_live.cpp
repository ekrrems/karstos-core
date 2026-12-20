// Live warehouse simulator: drive a virtual phone (or let it explore by itself) and watch the map grow.
//   karstos_live                          browser UI on http://127.0.0.1:8765
//   karstos_live --headless --autopilot   no UI: explore, finish, write the results
#include <httplib.h>

#include <Eigen/SVD>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <random>
#include <sstream>
#include <thread>

#include "args.hpp"
#include "karstos/clean.hpp"
#include "karstos/dataset.hpp"
#include "karstos/eval.hpp"
#include "karstos/explore.hpp"
#include "karstos/live.hpp"
#include "karstos/report.hpp"
#include "karstos/synth.hpp"
#include "karstos/twin.hpp"
#include "live_page.hpp"

namespace fs = std::filesystem;
using namespace karstos;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double kDeg = M_PI / 180;
constexpr double kPhoneHeight = 1.5, kBody = 0.25;                 // m
constexpr double kWalk = 0.8, kTurn = 60 * kDeg, kTilt = 45 * kDeg;  // per second
double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }
double yawOf(const Pose& p) {
  Eigen::Vector3d f = p.Rwc().col(2);
  return std::atan2(f.y(), f.x());
}
double pitchOf(const Pose& p) { return std::asin(std::clamp(p.Rwc()(2, 2), -1.0, 1.0)); }

struct Command {
  double forward = 0, side = 0, turn = 0, tilt = 0;  // -1..1; side > 0 is right, turn > 0 is left
  bool any() const { return forward != 0 || side != 0 || turn != 0 || tilt != 0; }
};

struct Keyframe {
  cv::Mat image;
  double time = 0;
  Pose vio, truth;
  bool arrived = false;  // autopilot reached its target (or cannot get there)
};

// Everything the UI and the autopilot read. Replaced as a whole after each keyframe.
struct Snapshot {
  int version = 0;
  std::vector<float> xyz;
  std::vector<uint8_t> rgb;
  std::vector<uint8_t> trusted;             // per point: not an outlier
  size_t trusted_count = 0;
  std::vector<Eigen::Vector3d> path;        // registered camera centers, in time order
  std::vector<Eigen::Vector3d> last_points;  // mapped points seen by the latest registered frame
  Eigen::Matrix3d corr_R = Eigen::Matrix3d::Identity();  // map <- VIO
  Eigen::Vector3d corr_t = Eigen::Vector3d::Zero();
  int frames = 0, registered = 0, lost_count = 0, from_prior = 0;
  bool lost = false;  // too long without seeing anything known; shorter gaps are bridged by VIO
  ExploreInput::View last_good{{0, 0}, 0};
  std::vector<ExploreInput::View> views;  // registered camera poses, in time order
  ExplorePlan plan;
  int plan_id = 0;
  bool explored = false;
  double seen_area = 0, rack_seen = 0, ate = -1, map_ms = 0, reproj = 0;
  std::vector<uint8_t> grid;  // cropped: 0 unknown, 1 open, 2 open+seen, 3 solid, 4 solid+scanned
  int gw = 0, gh = 0;
  double gx = 0, gy = 0, gcell = 0.2;
};

class Session {
 public:
  Session(const SynthParams& sp, const std::string& out) : sp_(sp), world_(sp), out_(out), vio_rng_(sp.seed + 1) {
    cam_.id = "phone";
    cam_.width = 640, cam_.height = 480;
    cam_.fx = cam_.fy = 480;
    cam_.cx = 320, cam_.cy = 240;
    x_ = -1.2, y_ = world_.aisleY()[0];
    mapper_ = std::make_unique<LiveMapper>(cam_, LiveOptions());
    explorer_ = std::make_unique<Explorer>(Eigen::Vector2d(x_, y_));
    fs::create_directories(out_ + "/dataset/images");
    saveCameras(out_ + "/dataset/cameras.yaml", {cam_});
    world_.saveRacksGt(out_ + "/dataset/racks_gt.yaml");
    const double H = sp.levels * sp.level_height;
    for (size_t f = 0; f < world_.faceY().size(); ++f)
      for (double x = 0.15; x < world_.rackLength(); x += 0.3)
        for (double z = 0.3; z < H; z += 0.3)
          patches_.push_back({{x, world_.faceY()[f], z}, f % 2 == 0 ? 1.0 : -1.0, false});
    snap_ = std::make_shared<Snapshot>();
    cctv_ = cam_;
    cctv_.id = "cctv";
    cctv_.fx = cctv_.fy = 0.65 * cctv_.width;
  }
  ~Session() { stop(); }

  // ---------- simulator ----------
  Pose truePose() const { return Pose::fromCenter(lookRotation(yaw_, pitch_), {x_, y_, kPhoneHeight}); }
  Pose vioPose() const {
    return Pose::fromCenter(lookRotation(yaw_, pitch_), Eigen::Vector3d(x_, y_, kPhoneHeight) + drift_);
  }
  Pose mapPose(const Snapshot& s) const {
    Pose v = vioPose();
    return Pose::fromCenter(s.corr_R * v.Rwc(), s.corr_R * v.center() + s.corr_t);
  }
  cv::Mat camera() const { return world_.render(cam_, truePose(), sp_.noise_sigma); }

  // Move the phone. Returns false if something solid stopped it.
  bool move(const Command& c, double dt) {
    yaw_ = wrap(yaw_ + c.turn * kTurn * dt);
    pitch_ = std::clamp(pitch_ + c.tilt * kTilt * dt, -50 * kDeg, 50 * kDeg);
    time_ += dt;
    Eigen::Vector2d v(c.forward * std::cos(yaw_) + c.side * std::sin(yaw_),
                      c.forward * std::sin(yaw_) - c.side * std::cos(yaw_));
    if (v.norm() > 1) v.normalize();
    v *= kWalk * dt;
    const double ox = x_, oy = y_;
    bool hit = false;
    if (!world_.blocked(x_ + v.x(), y_ + v.y(), kBody)) {
      x_ += v.x(), y_ += v.y();
    } else {  // slide along the obstacle
      hit = v.norm() > 1e-9;
      if (!world_.blocked(x_ + v.x(), y_, kBody)) x_ += v.x();
      if (!world_.blocked(x_, y_ + v.y(), kBody)) y_ += v.y();
    }
    const double d = std::hypot(x_ - ox, y_ - oy);
    walked_ = walked_ + d;
    nod_ += d + 0.8 * std::abs(c.turn) * kTurn * dt;
    if (d > 0) {  // same random walk as the batch generator: prior_drift per `step` meters
      std::normal_distribution<double> n(0, sp_.prior_drift * std::sqrt(d / sp_.step));
      drift_ += Eigen::Vector3d(n(vio_rng_), n(vio_rng_), 0.3 * n(vio_rng_));
    }
    if (hit) {
      const Snapshot s = *snapshot();
      const Eigen::Vector3d p = mapPose(s).center();
      const Eigen::Vector3d dir = s.corr_R * Eigen::Vector3d(v.x(), v.y(), 0).normalized();
      const Eigen::Vector2d b = p.head<2>() + dir.head<2>() * (kBody + 0.1);
      std::lock_guard<std::mutex> lk(bump_mtx_);
      if (bumps_.empty() || (bumps_.back().pos - b).norm() > 0.1)
        bumps_.push_back({b, std::atan2(dir.y(), dir.x())});
      bumps_seen_++;
    }
    return !hit;
  }

  // Autopilot: follows the planner using only the phone's own map and VIO.
  Command autopilot(double dt) {
    const auto s = snapshot();
    Command c;
    const Pose me = mapPose(*s);
    const Eigen::Vector2d p = me.center().head<2>();
    const double yaw = yawOf(me);
    auto steer = [&](const Eigen::Vector2d& to, double speed) {
      Eigen::Vector2d d = to - p;
      if (d.norm() < 1e-6) return;
      const double v = std::min(speed, d.norm() / (kWalk * dt));
      d.normalize();
      c.forward = v * (d.x() * std::cos(yaw) + d.y() * std::sin(yaw));
      c.side = v * (d.x() * std::sin(yaw) - d.y() * std::cos(yaw));
    };
    auto face = [&](double to) { c.turn = std::clamp(wrap(to - yaw) / (kTurn * dt), -1.0, 1.0); };
    // nod while moving, so the upper and lower shelves both get seen
    const double want = (12 + 24 * std::sin(2 * M_PI * nod_ / 2.2)) * kDeg;
    c.tilt = std::clamp((want - pitchOf(me)) / (kTilt * dt), -1.0, 1.0);

    if (s->registered < 3) {  // sidestep: the first map points need parallax
      c.side = std::fmod(time_, 4.0) < 2.0 ? 0.5 : -0.5;
      c.tilt = 0;
      return c;
    }
    if (s->lost) {
      // retrace the walk: take up earlier mapped views, same heading and tilt, until one is recognized
      const int n = int(s->views.size());
      if (retrace_ < 0 || retrace_ >= n) retrace_ = n - 1;
      const ExploreInput::View& v = s->views[retrace_];
      steer(v.pos, 0.7);
      face(v.yaw);
      c.tilt = std::clamp((v.pitch - pitchOf(me)) / (kTilt * dt), -1.0, 1.0);
      if ((v.pos - p).norm() < 0.15 && std::abs(wrap(v.yaw - yaw)) < 5 * kDeg && std::abs(v.pitch - pitchOf(me)) < 4 * kDeg)
        retrace_ = retrace_ > 0 ? std::max(0, retrace_ - 4) : n - 1;
      return c;
    }
    retrace_ = -1;
    if (!s->plan.found || s->plan_id == served_plan_) return {};
    const auto& path = s->plan.path;
    const Eigen::Vector2d goal = s->plan.target.pos;
    if ((goal - p).norm() > 0.12) {
      size_t k = 0;
      for (size_t i = 0; i < path.size(); ++i)
        if ((path[i] - p).norm() < (path[k] - p).norm()) k = i;
      steer(path[std::min(path.size() - 1, k + 2)], 1.0);
      face((goal - p).norm() > 0.6 ? s->plan.look_yaw : s->plan.target.yaw);
    } else {
      if ((goal - sweep_at_).norm() > 1e-6) sweep_at_ = goal, sweep_ = 0;
      face(s->plan.target.yaw);
      c.tilt = 0;
      if (std::abs(wrap(s->plan.target.yaw - yaw)) < 4 * kDeg) {  // look up, then level, then move on
        const double to = (sweep_ == 0 ? 32 : -5) * kDeg - pitchOf(me);
        c.tilt = std::clamp(to / (kTilt * dt), -1.0, 1.0);
        if (std::abs(to) < 3 * kDeg && ++sweep_ == 2) {
          sweep_ = 0;
          served_plan_ = s->plan_id;
          arrived_ = true;
          return {};
        }
      }
    }
    return c;
  }

  // Is it time to hand the current view to the mapper?
  bool keyframeDue(bool autopilot_on) {
    const Pose v = vioPose();
    const double turn = std::acos(std::clamp(v.Rwc().col(2).dot(last_kf_.Rwc().col(2)), -1.0, 1.0));
    const bool moved = !have_kf_ || (v.center() - last_kf_.center()).norm() >= 0.25 || turn >= 12 * kDeg;
    if (!moved && !arrived_ && autopilot_on && queued() == 0 && time_ - last_kf_time_ > 1.5) {
      // no progress: the first time replan with the new bump, then give the target up
      if (++stuck_ >= 2) arrived_ = true;
      return true;
    }
    if (moved) stuck_ = 0;
    return moved || arrived_;
  }
  Keyframe takeKeyframe(const cv::Mat& img) {
    Keyframe k;
    k.image = img;
    k.time = time_;
    k.vio = vioPose();
    k.truth = truePose();
    k.arrived = arrived_;
    arrived_ = false;
    last_kf_ = k.vio;
    last_kf_time_ = time_;
    have_kf_ = true;
    return k;
  }

  // ---------- mapping (one thread at a time) ----------
  void process(const Keyframe& k) {
    char name[64];
    const int id = int(mapper_->dataset().frames.size());
    std::snprintf(name, sizeof(name), "images/phone_%05d.jpg", id);
    cv::imwrite(out_ + "/dataset/" + name, k.image, {cv::IMWRITE_JPEG_QUALITY, 92});
    if (!dense()->xyz.empty()) setDense(std::make_shared<DenseCloud>());  // the map moved on
    const auto t0 = Clock::now();
    const LiveUpdate up = mapper_->addFrame(k.image, k.time, k.vio, name);
    frames_csv_.push_back({id, cam_.id, k.time, name, k.vio});
    gt_[id] = {id, cam_.id, k.time, name, k.truth};
    from_prior_ += up.from_prior;
    lost_ = up.registered ? 0 : lost_ + 1;
    publish(k, up);
    const double ms = std::chrono::duration<double>(Clock::now() - t0).count() * 1000;
    max_ms_ = std::max(max_ms_, ms);
    sum_ms_ += ms;
    if (id % 20 == 19) save();
  }

  void save() {
    if (mapper_->result().rec.numPoints() == 0) return;
    const std::vector<uint8_t> keep = trustedPoints(mapper_->result(), mapper_->dataset());
    exportPly(out_ + "/twin_points.ply.tmp", mapper_->result(), mapper_->dataset(), clean_ ? &keep : nullptr);
    fs::rename(out_ + "/twin_points.ply.tmp", out_ + "/twin_points.ply");
    saveRecords();
  }

  bool finish() {
    saveRecords();
    if (mapper_->result().rec.numRegistered() < 3) return false;
    exportExplored(out_ + "/explored.png");
    const SfmResult final = mapper_->finalize();
    const std::vector<DensePoint> dense =
        exportAll(out_, final, mapper_->dataset(), out_ + "/dataset", {clean_, true});
    // the results are in the warehouse frame: bring the dense model back to the frame of the live view
    const Reconstruction &live = mapper_->result().rec, &fin = final.rec;
    Eigen::Matrix3d M = Eigen::Matrix3d::Zero();
    Eigen::Vector3d cl = Eigen::Vector3d::Zero(), cf = Eigen::Vector3d::Zero();
    for (int i : fin.reg_order) {
      M += live.poses[i].Rwc() * fin.poses[i].Rwc().transpose();
      cl += live.poses[i].center(), cf += fin.poses[i].center();
    }
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
    const Eigen::Vector3d t = (cl - R * cf) / double(fin.numRegistered());
    auto d = std::make_shared<DenseCloud>();
    for (const DensePoint& p : dense) {
      const Eigen::Vector3f X = (R * p.X.cast<double>() + t).cast<float>();
      d->xyz.insert(d->xyz.end(), X.data(), X.data() + 3);
      for (int k = 2; k >= 0; --k) d->rgb.push_back(p.bgr[k]);
    }
    setDense(d);
    std::printf("recorded walk: %s/dataset\noutputs: %s\n", out_.c_str(), out_.c_str());
    std::fflush(stdout);
    return true;
  }

  // Dense model built by finish(); empty while mapping.
  struct DenseCloud {
    std::vector<float> xyz;
    std::vector<uint8_t> rgb;
  };
  std::shared_ptr<const DenseCloud> dense() const {
    std::lock_guard<std::mutex> lk(snap_mtx_);
    return dense_;
  }
  void setDense(std::shared_ptr<const DenseCloud> d) {
    std::lock_guard<std::mutex> lk(snap_mtx_);
    dense_ = d;
  }

  std::shared_ptr<const Snapshot> snapshot() const {
    std::lock_guard<std::mutex> lk(snap_mtx_);
    return snap_;
  }

  // ---------- interactive mode ----------
  void start(bool autopilot_on) {
    auto_ = autopilot_on;
    map_thread_ = std::thread([this] { mapLoop(); });
    sim_thread_ = std::thread([this] { simLoop(); });
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lk(q_mtx_);
      quit_ = true;
    }
    q_cv_.notify_all();
    if (sim_thread_.joinable()) sim_thread_.join();
    if (map_thread_.joinable()) map_thread_.join();
  }
  // After stop(): keep a walk that was not finished.
  bool saveUnfinished() {
    if (phase_ == 2 || frames_csv_.empty()) return false;
    save();
    return true;
  }
  const std::string& folder() const { return out_; }
  // seq grows with every request: a late "move" must not override the "stop" sent after it
  void drive(const Command& c, double seq) {
    std::lock_guard<std::mutex> lk(cmd_mtx_);
    if (seq <= cmd_seq_) return;
    cmd_seq_ = seq;
    cmd_ = c;
    cmd_at_ = Clock::now();
    if (c.any()) auto_ = false, paused_ = false;
  }
  void toggleAuto() {
    auto_ = !auto_;
    if (auto_) paused_ = false;
  }
  void togglePause() { paused_ = !paused_; }
  void toggleClean() { clean_ = !clean_; }
  bool clean() const { return clean_; }
  void request(const std::string& what) {
    std::lock_guard<std::mutex> lk(q_mtx_);
    if (what == "finish") {
      want_finish_ = true, paused_ = true, auto_ = false;
      phase_ = 1;
    } else {
      want_save_ = true;
    }
    q_cv_.notify_all();
  }
  std::string jpeg() const {
    std::lock_guard<std::mutex> lk(view_mtx_);
    return jpeg_;
  }
  std::string stateJson() const;

  // ---------- fixed cameras: for the overview only, the map never uses them ----------
  int cctvCount() const { return sp_.fixed_cameras; }
  std::string layoutJson() const;
  // What fixed camera i sees now, with the person carrying the phone drawn in.
  std::string cctvJpeg(int i) const {
    const Pose pose = world_.cctvPose(i);
    cv::Mat img = world_.render(cctv_, pose, 0);
    Eigen::Vector2d at;
    {
      std::lock_guard<std::mutex> lk(view_mtx_);
      at = true_at_;
    }
    int x0 = img.cols, y0 = img.rows, x1 = 0, y1 = 0;
    bool front = true;
    for (int k = 0; k < 8; ++k) {
      const Eigen::Vector3d X(at.x() + (k & 1 ? 0.25 : -0.25), at.y() + (k & 2 ? 0.25 : -0.25), k & 4 ? 1.75 : 0.0);
      Eigen::Vector2d uv;
      if (pose.toCamera(X).z() < 0.3 || !projectPoint(cctv_, pose, X, uv)) {
        front = false;
        break;
      }
      x0 = std::min(x0, int(uv.x())), x1 = std::max(x1, int(uv.x()));
      y0 = std::min(y0, int(uv.y())), y1 = std::max(y1, int(uv.y()));
    }
    if (front && x1 > 0 && y1 > 0 && x0 < img.cols && y0 < img.rows) {
      cv::rectangle(img, {x0, y0}, {x1, y1}, {138, 211, 95}, 2, cv::LINE_AA);
      cv::putText(img, "phone", {std::max(2, x0), std::max(16, y0 - 6)}, cv::FONT_HERSHEY_SIMPLEX, 0.55, {138, 211, 95}, 2,
                  cv::LINE_AA);
    }
    std::vector<uchar> buf;
    cv::imencode(".jpg", img, buf, {cv::IMWRITE_JPEG_QUALITY, 80});
    return std::string(buf.begin(), buf.end());
  }

  // numbers for the headless summary
  double walked() const { return walked_; }
  double seconds() const { return time_; }
  int bumps() const { return bumps_seen_; }
  double maxMs() const { return max_ms_; }
  double cleanMs() const { return clean_ms_ / std::max<size_t>(1, frames_csv_.size()); }
  // Share of points further than `far` meters from every real surface, before and after cleaning.
  std::string outlierSummary(double far) const {
    const auto s = snapshot();
    size_t all = s->trusted.size(), bad = 0, bad_kept = 0;
    for (size_t i = 0; i < all; ++i) {
      const bool b = world_.distanceToSurface({s->xyz[3 * i], s->xyz[3 * i + 1], s->xyz[3 * i + 2]}) > far;
      bad += b, bad_kept += b && s->trusted[i];
    }
    char t[160];
    std::snprintf(t, sizeof(t), "points > %.0f cm off: %zu of %zu before cleaning, %zu of %zu after", far * 100, bad, all,
                  bad_kept, s->trusted_count);
    return t;
  }
  double meanMs() const { return sum_ms_ / std::max<size_t>(1, frames_csv_.size()); }
  std::string seenByHeight() const {
    std::map<int, std::pair<int, int>> m;  // decimeters -> seen, all
    for (const auto& q : patches_) {
      auto& e = m[int(std::lround(q.p.z() * 10))];
      e.first += q.seen, e.second++;
    }
    std::string o;
    for (auto& [z, e] : m) {
      char b[48];
      std::snprintf(b, sizeof(b), "%.1fm:%d%% ", z / 10.0, 100 * e.first / e.second);
      o += b;
    }
    return o;
  }
  Eigen::Vector2d truePos() const { return {x_, y_}; }
  const SynthWorld& world() const { return world_; }

 private:
  // The top-down map as the autopilot sees it, with the walk drawn in.
  void exportExplored(const std::string& path) const {
    const auto s = snapshot();
    if (!s->gw) return;
    const int k = 6;
    const cv::Vec3b col[] = {{26, 23, 20}, {67, 61, 52}, {117, 108, 92}, {60, 92, 176}, {90, 190, 255}};
    cv::Mat img(s->gh * k, s->gw * k, CV_8UC3);
    for (int y = 0; y < img.rows; ++y)
      for (int x = 0; x < img.cols; ++x) img.at<cv::Vec3b>(img.rows - 1 - y, x) = col[s->grid[(y / k) * s->gw + x / k]];
    auto px = [&](const Eigen::Vector3d& p) {
      return cv::Point(int((p.x() - s->gx) / s->gcell * k), int(img.rows - 1 - (p.y() - s->gy) / s->gcell * k));
    };
    for (size_t i = 1; i < s->path.size(); ++i)
      cv::line(img, px(s->path[i - 1]), px(s->path[i]), {255, 199, 124}, 1, cv::LINE_AA);
    cv::imwrite(path, img);
  }

  struct Patch {
    Eigen::Vector3d p;
    double ny;
    bool seen;
  };

  void saveRecords() {
    savePosesCsv(out_ + "/dataset/frames.csv", frames_csv_);
    std::vector<PoseRecord> g;
    for (auto& [id, r] : gt_) g.push_back(r);
    savePosesCsv(out_ + "/dataset/gt_poses.csv", g);
  }

  void publish(const Keyframe& k, const LiveUpdate& up) {
    const SfmResult& R = mapper_->result();
    const Reconstruction& rec = R.rec;
    const Dataset& ds = mapper_->dataset();
    auto s = std::make_shared<Snapshot>();
    const auto old = snapshot();
    s->version = old->version + 1;
    s->frames = int(ds.frames.size());
    s->registered = rec.numRegistered();
    s->from_prior = from_prior_;
    s->lost_count = lost_;
    s->map_ms = up.seconds * 1000;
    s->last_good = old->last_good;
    const Pose corr = mapper_->correct(Pose());
    s->corr_R = corr.Rwc();
    s->corr_t = corr.center();

    ExploreInput in;
    const int cur = s->frames - 1;
    for (int i = 0; i < s->frames; ++i)
      if (rec.registered[i]) {
        const Pose& p = rec.poses[i];
        s->path.push_back(p.center());
        in.views.push_back({p.center().head<2>(), yawOf(p), pitchOf(p)});
      }
    if (up.registered) s->last_good = {rec.poses[cur].center().head<2>(), yawOf(rec.poses[cur])};
    const auto c0 = Clock::now();
    const std::vector<uint8_t> keep = trustedPoints(R, ds);
    clean_ms_ += std::chrono::duration<double>(Clock::now() - c0).count() * 1000;
    for (size_t i = 0; i < rec.points.size(); ++i) {
      const Point3D& P = rec.points[i];
      if (!P.valid) continue;
      s->trusted.push_back(keep[i]);
      s->trusted_count += keep[i];
      for (int a = 0; a < 3; ++a) s->xyz.push_back(float(P.X[a]));
      for (int a = 2; a >= 0; --a) s->rgb.push_back(P.color[a]);
      std::vector<int> seen;
      for (auto& o : R.tracks[P.track])
        if (rec.registered[o.first]) seen.push_back(o.first);
      if (std::find(seen.begin(), seen.end(), cur) != seen.end()) s->last_points.push_back(P.X);
      if (seen.size() < 3) continue;  // two-view points are the noisiest
      if (P.X.z() > 0.2 && P.X.z() < 3.0) in.solids.push_back(P.X);
      for (int img : seen) in.rays.push_back({rec.poses[img].center(), P.X});
    }
    {
      std::lock_guard<std::mutex> lk(bump_mtx_);
      in.bumps = bumps_;
    }
    if (up.registered) last_seen_ = k.vio.center();
    s->lost = s->registered >= 3 && lost_ >= 2 && ((k.vio.center() - last_seen_).norm() > 2.0 || lost_ > 30);
    if ((k.arrived || (s->lost && !old->lost)) && old->plan.found) given_up_.push_back(old->plan.target);
    const Pose me = mapper_->correct(k.vio);
    if (!up.registered && s->registered >= 3) given_up_.push_back({me.center().head<2>(), yawOf(me)});
    in.given_up = given_up_;
    s->views = in.views;
    explorer_->update(in);
    s->plan_id = old->plan_id + 1;
    if (s->registered >= 3) s->plan = explorer_->plan(me.center().head<2>(), yawOf(me));
    s->explored = s->registered >= 10 && !s->plan.found;
    s->seen_area = explorer_->seenArea();
    cropGrid(*s);

    // measured against the simulator, for display only (the autopilot never reads these)
    if (up.registered) {
      int n = 0;
      for (auto& q : patches_) {
        Eigen::Vector2d uv;
        const Eigen::Vector3d d = k.truth.center() - q.p;
        if (!q.seen && d.norm() < 4 && d.y() * q.ny / d.norm() > 0.42 && projectPoint(cam_, k.truth, q.p, uv) &&
            uv.x() > 0 && uv.y() > 0 && uv.x() < cam_.width && uv.y() < cam_.height)
          q.seen = true;
        n += q.seen;
      }
      rack_seen_ = double(n) / patches_.size();
    }
    s->rack_seen = rack_seen_;
    std::map<int, PoseRecord> est;
    for (int i = 0; i < s->frames; ++i)
      if (rec.registered[i]) est[i].pose = rec.poses[i];
    if (est.size() >= 5) s->ate = evaluatePoses(est, gt_, false).ate_rmse;
    std::lock_guard<std::mutex> lk(snap_mtx_);
    snap_ = s;
  }

  void cropGrid(Snapshot& s) const {
    const Explorer& e = *explorer_;
    int x0 = e.size(), y0 = e.size(), x1 = -1, y1 = -1;
    for (int y = 0; y < e.size(); ++y)
      for (int x = 0; x < e.size(); ++x)
        if (e.at(x, y) != Explorer::kUnknown)
          x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
    if (x1 < 0) return;
    s.gw = x1 - x0 + 1, s.gh = y1 - y0 + 1;
    s.gcell = e.cellSize();
    s.gx = e.origin().x() + x0 * s.gcell, s.gy = e.origin().y() + y0 * s.gcell;
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x) {
        const auto c = e.at(x, y);
        s.grid.push_back(c == Explorer::kUnknown ? 0 : (c == Explorer::kFree ? 1 : 3) + (e.looked(x, y) ? 1 : 0));
      }
  }

  size_t queued() const {
    std::lock_guard<std::mutex> lk(q_mtx_);
    return queue_.size() + (busy_ ? 1 : 0);
  }

  void mapLoop() {
    while (true) {
      Keyframe k;
      bool have = false, fin = false, sav = false;
      {
        std::unique_lock<std::mutex> lk(q_mtx_);
        q_cv_.wait(lk, [&] { return quit_ || !queue_.empty() || want_finish_ || want_save_; });
        if (quit_) return;
        if (!queue_.empty()) {
          k = std::move(queue_.front());
          queue_.pop_front();
          have = true;
        } else {
          fin = want_finish_, sav = want_save_;
          want_finish_ = want_save_ = false;
        }
        busy_ = true;
      }
      try {
        if (have) process(k);
        if (sav) save(), saved_++;
        if (fin) phase_ = finish() ? 2 : 0;
      } catch (const std::exception& e) {
        std::printf("mapping error: %s\n", e.what());
        std::fflush(stdout);
        std::lock_guard<std::mutex> lk(cmd_mtx_);
        error_ = "mapping error, see the terminal";
        if (fin) phase_ = 0;
      }
      std::lock_guard<std::mutex> lk(q_mtx_);
      busy_ = false;
    }
  }

  void simLoop() {
    auto last = Clock::now();
    std::array<double, 5> drawn{};  // what the last picture showed: position, heading, tilt, map version
    bool first = true;
    while (true) {
      {
        std::lock_guard<std::mutex> lk(q_mtx_);
        if (quit_) return;
      }
      const auto now = Clock::now();
      const double dt = std::clamp(std::chrono::duration<double>(now - last).count(), 0.001, 0.1);
      last = now;
      const size_t waiting = queued();
      const auto s = snapshot();
      if (auto_ && s->explored) auto_ = false;
      Command c;
      if (!paused_) {
        if (auto_) {
          if (waiting < 3) c = autopilot(dt);
        } else if (waiting < 6) {
          std::lock_guard<std::mutex> lk(cmd_mtx_);
          if (now - cmd_at_ < std::chrono::milliseconds(500)) c = cmd_;  // stops if the page goes away
        }
        move(c, dt);
      }
      const bool due = !paused_ && keyframeDue(auto_);
      const std::array<double, 5> now_at{x_, y_, yaw_, pitch_, double(s->version)};
      if (!first && !due && now_at == drawn) {  // nothing new to see: drawing it again would only heat the computer
        std::this_thread::sleep_until(now + std::chrono::milliseconds(50));
        continue;
      }
      first = false, drawn = now_at;
      const cv::Mat img = camera();
      if (due) {
        std::lock_guard<std::mutex> lk(q_mtx_);
        queue_.push_back(takeKeyframe(img.clone()));
        q_cv_.notify_all();
      }
      drawView(img, *s);
      const double used = std::chrono::duration<double>(Clock::now() - now).count();
      fps_ = 0.9 * fps_ + 0.1 / std::max(used, 0.05);
      render_ms_ = 0.9 * render_ms_ + 100 * used;
      std::this_thread::sleep_until(now + std::chrono::milliseconds(50));
    }
  }

  void drawView(const cv::Mat& img, const Snapshot& s) {
    cv::Mat v = img.clone();
    const Pose me = mapPose(s);
    for (const auto& X : s.last_points) {
      Eigen::Vector2d uv;
      if (projectPoint(cam_, me, X, uv) && uv.x() > 0 && uv.y() > 0 && uv.x() < v.cols && uv.y() < v.rows)
        cv::circle(v, {int(uv.x()), int(uv.y())}, 2, {90, 230, 90}, cv::FILLED, cv::LINE_AA);
    }
    std::vector<uchar> buf;
    cv::imencode(".jpg", v, buf, {cv::IMWRITE_JPEG_QUALITY, 80});
    const Eigen::Vector3d c = me.center();
    std::lock_guard<std::mutex> lk(view_mtx_);
    jpeg_.assign(buf.begin(), buf.end());
    ui_pose_ = {c.x(), c.y(), c.z(), yawOf(me), pitchOf(me)};
    true_at_ = {x_, y_};
  }

  SynthParams sp_;
  SynthWorld world_;
  std::string out_;
  CameraModel cam_, cctv_;
  // simulator state (simulation thread)
  double x_ = 0, y_ = 0, yaw_ = 0, pitch_ = 0, time_ = 0, nod_ = 0, last_kf_time_ = 0;
  std::atomic<double> walked_{0};
  Eigen::Vector3d drift_ = Eigen::Vector3d::Zero();
  std::mt19937 vio_rng_;
  Pose last_kf_;
  bool have_kf_ = false, arrived_ = false;
  int stuck_ = 0, served_plan_ = -1, sweep_ = 0, retrace_ = -1;
  Eigen::Vector2d sweep_at_{1e9, 1e9};
  std::atomic<int> bumps_seen_{0};
  // map state (mapping thread)
  std::unique_ptr<LiveMapper> mapper_;
  std::unique_ptr<Explorer> explorer_;
  std::vector<PoseRecord> frames_csv_;
  std::map<int, PoseRecord> gt_;
  std::vector<ExploreInput::View> given_up_;
  std::vector<Patch> patches_;
  int lost_ = 0, from_prior_ = 0;
  Eigen::Vector3d last_seen_ = Eigen::Vector3d::Zero();
  double rack_seen_ = 0, max_ms_ = 0, sum_ms_ = 0, clean_ms_ = 0;
  // shared
  mutable std::mutex snap_mtx_, bump_mtx_, q_mtx_, cmd_mtx_, view_mtx_;
  std::shared_ptr<const Snapshot> snap_;
  std::shared_ptr<const DenseCloud> dense_ = std::make_shared<DenseCloud>();
  std::vector<ExploreInput::View> bumps_;
  std::condition_variable q_cv_;
  std::deque<Keyframe> queue_;
  bool quit_ = false, busy_ = false, want_finish_ = false, want_save_ = false;
  Command cmd_;
  Clock::time_point cmd_at_{};
  double cmd_seq_ = 0;
  std::string error_, jpeg_;
  std::array<double, 5> ui_pose_{};
  Eigen::Vector2d true_at_{0, 0};
  std::atomic<bool> auto_{false}, paused_{false};
  std::atomic<bool> clean_{true};  // leave outliers out of the picture and the PLY
  std::atomic<int> phase_{0}, saved_{0};  // phase: 0 mapping, 1 finishing, 2 finished
  std::atomic<double> fps_{0}, render_ms_{0};
  std::thread map_thread_, sim_thread_;
};

std::string jsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (c == '\n') o += "\\n";
    else if (static_cast<unsigned char>(c) >= 32) o += c;
  }
  return o;
}

std::string Session::layoutJson() const {
  std::ostringstream o;
  const Rect2 w = world_.walls();
  o << "{\"walls\":[" << w.x0 << ',' << w.y0 << ',' << w.x1 << ',' << w.y1 << ',' << world_.wallHeight()
    << "],\"rackHeight\":" << world_.rackHeight() << ",\"levels\":" << sp_.levels << ",\"levelHeight\":" << sp_.level_height
    << ",\"bayWidth\":" << sp_.bay_width << ",\"racks\":[";
  for (size_t i = 0; i < world_.racks().size(); ++i) {
    const Rect2& r = world_.racks()[i];
    o << (i ? "," : "") << '[' << r.x0 << ',' << r.y0 << ',' << r.x1 << ',' << r.y1 << ']';
  }
  o << "],\"tanX\":" << cctv_.cx / cctv_.fx << ",\"tanY\":" << cctv_.cy / cctv_.fy << ",\"cameras\":[";
  for (int i = 0; i < cctvCount(); ++i) {
    const Pose p = world_.cctvPose(i);
    const Eigen::Vector3d c = p.center();
    o << (i ? "," : "") << '[' << c.x() << ',' << c.y() << ',' << c.z() << ',' << yawOf(p) << ',' << pitchOf(p) << ']';
  }
  o << "]}";
  return o.str();
}

std::string Session::stateJson() const {
  const auto s = snapshot();
  std::array<double, 5> p;
  {
    std::lock_guard<std::mutex> lk(view_mtx_);
    p = ui_pose_;
  }
  std::string err;
  {
    std::lock_guard<std::mutex> lk(cmd_mtx_);
    err = error_;
  }
  std::string report;
  if (phase_ == 2) {
    std::ifstream in(out_ + "/report.txt");
    std::stringstream b;
    b << in.rdbuf();
    report = b.str();
  }
  std::ostringstream o;
  o.precision(5);
  const char* track = s->registered < 3 ? "start" : s->lost ? "lost" : s->lost_count >= 2 ? "vio" : "ok";
  o << "{\"version\":" << s->version << ",\"tracking\":\"" << track << "\",\"auto\":" << (auto_ ? "true" : "false")
    << ",\"paused\":" << (paused_ ? "true" : "false") << ",\"phase\":" << phase_ << ",\"saved\":" << saved_
    << ",\"explored\":" << (s->explored ? "true" : "false") << ",\"frames\":" << s->frames
    << ",\"registered\":" << s->registered << ",\"points\":" << (clean_ ? s->trusted_count : s->trusted.size())
    << ",\"dense\":" << dense()->xyz.size() / 3 << ",\"outliers\":" << s->trusted.size() - s->trusted_count << ",\"clean\":" << (clean_ ? "true" : "false") << ",\"area\":" << s->seen_area
    << ",\"racks\":" << s->rack_seen << ",\"ate\":" << s->ate << ",\"mapMs\":" << s->map_ms << ",\"queue\":" << queued()
    << ",\"fps\":" << fps_ << ",\"renderMs\":" << render_ms_ << ",\"walked\":" << walked_ << ",\"bumps\":" << bumps_seen_
    << ",\"out\":\"" << jsonEscape(fs::absolute(out_).string()) << "\",\"error\":\"" << jsonEscape(err)
    << "\",\"report\":\"" << jsonEscape(report) << "\",\"pose\":[" << p[0] << ',' << p[1] << ',' << p[2] << ',' << p[3]
    << ',' << p[4] << "],\"goal\":";
  if (s->lost)
    o << "{\"x\":" << s->last_good.pos.x() << ",\"y\":" << s->last_good.pos.y() << ",\"yaw\":" << s->last_good.yaw
      << ",\"path\":[]}";
  else if (s->plan.found) {
    o << "{\"x\":" << s->plan.target.pos.x() << ",\"y\":" << s->plan.target.pos.y()
      << ",\"yaw\":" << s->plan.target.yaw << ",\"path\":[";
    for (size_t i = 0; i < s->plan.path.size(); ++i)
      o << (i ? "," : "") << '[' << s->plan.path[i].x() << ',' << s->plan.path[i].y() << ']';
    o << "]}";
  } else
    o << "null";
  o << ",\"path\":[";
  for (size_t i = 0; i < s->path.size(); ++i)
    o << (i ? "," : "") << '[' << s->path[i].x() << ',' << s->path[i].y() << ',' << s->path[i].z() << ',' << s->views[i].yaw << ',' << s->views[i].pitch
      << ']';
  o << "]}";
  return o.str();
}

template <typename T>
void put(std::string& b, const T* v, size_t n) {
  if (n) b.append(reinterpret_cast<const char*>(v), n * sizeof(T));
}

std::string newOutDir(const std::string& base) {
  char stamp[32];
  const std::time_t t = std::time(nullptr);
  std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", std::localtime(&t));
  std::string dir = base + "/" + stamp;
  for (int k = 2; fs::exists(dir); ++k) dir = base + "/" + stamp + "_" + std::to_string(k);
  return dir;
}

int runHeadless(const SynthParams& sp, const std::string& out, int max_frames) {
  Session s(sp, out);
  const double dt = 1.0 / 15;
  bool inside = false;
  int visited = 0;
  std::vector<bool> aisle(s.world().aisleY().size(), false);
  const auto t0 = Clock::now();
  int last_print = 0;
  for (int step = 0; step < 200000; ++step) {
    const auto snap = s.snapshot();
    if (snap->explored || snap->frames >= max_frames) break;
    s.move(s.autopilot(dt), dt);
    const Eigen::Vector2d p = s.truePos();
    inside = inside || s.world().blocked(p.x(), p.y(), kBody - 1e-6);
    for (size_t a = 0; a < aisle.size(); ++a)
      if (std::abs(p.y() - s.world().aisleY()[a]) < 1 && std::abs(p.x() - s.world().rackLength() / 2) < 1)
        aisle[a] = true;
    if (s.keyframeDue(true)) s.process(s.takeKeyframe(s.camera()));
    const auto now = s.snapshot();
    if (now->frames >= last_print + 25) {
      last_print = now->frames;
      std::printf("[live] %d frames (%d in map), %zu points, racks seen %.0f%%, error %.3f m, at (%.1f, %.1f)%s\n",
                  now->frames, now->registered, now->xyz.size() / 3, 100 * now->rack_seen, now->ate, p.x(), p.y(),
                  now->lost ? " LOST" : "");
      if (now->plan.found)
        std::printf("       target (%.1f, %.1f) yaw %.0f gain %.0f\n", now->plan.target.pos.x(), now->plan.target.pos.y(),
                    now->plan.target.yaw / kDeg, now->plan.gain);
      std::fflush(stdout);
    }
  }
  for (bool a : aisle) visited += a;
  const auto e = s.snapshot();
  std::printf(
      "\nexploration %s: %d frames (%d in map, %d placed from VIO), %.0f m walked in %.0f simulated s\n"
      "aisles visited %d/%zu, rack faces seen %.1f%%, entered a rack: %s, bumps %d, keyframe time mean %.0f ms, "
      "slowest %.0f ms, "
      "run took %.0f s\n",
      e->explored ? "complete" : "STOPPED AT THE FRAME LIMIT", e->frames, e->registered, e->from_prior, s.walked(),
      s.seconds(), visited, aisle.size(), 100 * e->rack_seen, inside ? "YES" : "no", s.bumps(), s.meanMs(), s.maxMs(),
      std::chrono::duration<double>(Clock::now() - t0).count());
  std::printf("%s\n%s\noutlier check %.0f ms per keyframe\n", s.outlierSummary(0.3).c_str(), s.outlierSummary(0.1).c_str(),
              s.cleanMs());
  std::printf("rack faces seen by height: %s\n", s.seenByHeight().c_str());
  return s.finish() ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (a.has("help")) {
    std::printf(
        "usage: karstos_live [options]\n"
        "  --port 8765      browser UI on http://127.0.0.1:PORT\n"
        "  --out out/live   each run gets its own folder in here\n"
        "  --autopilot      start exploring immediately\n"
        "  --keep-running   go on after the page is closed (stop with Ctrl-C)\n"
        "  --headless       no UI: explore on autopilot, then write the results\n"
        "  --max-frames 1500  headless safety limit\n"
        "  --aisles 2 --bays 6 --levels 3 --seed 7   warehouse layout\n"
        "  --cctv 4         fixed cameras shown in the warehouse view (default: both ends of every aisle)\n");
    return 0;
  }
  if (!a.has("verbose")) std::cerr.setstate(std::ios::failbit);  // Ceres (miniglog) logs every step to cerr
  SynthParams sp;
  sp.aisles = std::clamp(a.i("aisles", sp.aisles), 1, 6);
  sp.bays = std::clamp(a.i("bays", sp.bays), 1, 12);
  sp.levels = std::clamp(a.i("levels", sp.levels), 1, 5);
  sp.fixed_cameras = std::clamp(a.i("cctv", 2 * sp.aisles), 0, 2 * sp.aisles);
  sp.seed = unsigned(a.i("seed", int(sp.seed)));
  const std::string base = a.str("out", "out/live");
  try {
    if (a.has("headless")) return runHeadless(sp, newOutDir(base), a.i("max-frames", 1500));

    std::mutex mtx;
    std::shared_ptr<Session> session;
    auto fresh = [&](bool autopilot_on) {
      auto s = std::make_shared<Session>(sp, newOutDir(base));
      s->start(autopilot_on);
      return s;
    };
    session = fresh(a.has("autopilot"));
    auto get = [&] {
      std::lock_guard<std::mutex> lk(mtx);
      return session;
    };

    httplib::Server srv;
    // the library's default lets two programs share a port; then the browser may reach an old simulator
    srv.set_socket_options([](socket_t sock) { httplib::set_socket_opt(sock, SOL_SOCKET, SO_REUSEADDR, 1); });
    // only this machine's own page may talk to the app
    srv.set_pre_routing_handler([](const httplib::Request& q, httplib::Response& r) {
      const std::string h = q.get_header_value("Host");
      const std::string name = h.substr(0, h.find(':'));
      if ((name != "127.0.0.1" && name != "localhost") || (q.method == "POST" && !q.has_header("X-Karstos"))) {
        r.status = 403;
        return httplib::Server::HandlerResponse::Handled;
      }
      r.set_header("Cache-Control", "no-store");
      return httplib::Server::HandlerResponse::Unhandled;
    });
    srv.Get("/", [](const httplib::Request&, httplib::Response& r) { r.set_content(kLivePage, "text/html"); });
    srv.Get("/frame.jpg", [&](const httplib::Request&, httplib::Response& r) {
      const std::string j = get()->jpeg();
      if (j.empty())
        r.status = 204;  // nothing rendered yet; the page asks again
      else
        r.set_content(j, "image/jpeg");
    });
    srv.Get("/state", [&](const httplib::Request&, httplib::Response& r) {
      r.set_content(get()->stateJson(), "application/json");
    });
    srv.Get("/layout", [&](const httplib::Request&, httplib::Response& r) {
      r.set_content(get()->layoutJson(), "application/json");
    });
    srv.Get("/cctv.jpg", [&](const httplib::Request& q, httplib::Response& r) {
      const auto s = get();
      const int i = std::atoi(q.get_param_value("i").c_str());
      if (i < 0 || i >= s->cctvCount())
        r.status = 404;
      else
        r.set_content(s->cctvJpeg(i), "image/jpeg");
    });
    // little-endian: int32 n, n * float32[3], n * uint8[3]
    srv.Get("/cloud", [&](const httplib::Request& q, httplib::Response& r) {
      const auto session = get();
      const auto s = session->snapshot();
      const bool clean = session->clean(), want_dense = q.has_param("dense");
      std::vector<float> xyz;
      std::vector<uint8_t> rgb;
      for (size_t i = 0; i < s->trusted.size(); ++i)
        if (!want_dense && (!clean || s->trusted[i])) {
          xyz.insert(xyz.end(), &s->xyz[3 * i], &s->xyz[3 * i] + 3);
          rgb.insert(rgb.end(), &s->rgb[3 * i], &s->rgb[3 * i] + 3);
        }
      if (want_dense) xyz = session->dense()->xyz, rgb = session->dense()->rgb;
      std::string b;
      const int32_t n = int32_t(xyz.size() / 3);
      put(b, &n, 1);
      put(b, xyz.data(), xyz.size());
      put(b, rgb.data(), rgb.size());
      r.set_content(b, "application/octet-stream");
    });
    // int32 w, h; float32 x, y, cell; w * h * uint8
    srv.Get("/grid", [&](const httplib::Request&, httplib::Response& r) {
      const auto s = get()->snapshot();
      std::string b;
      const int32_t d[2] = {s->gw, s->gh};
      const float f[3] = {float(s->gx), float(s->gy), float(s->gcell)};
      put(b, d, 2);
      put(b, f, 3);
      put(b, s->grid.data(), s->grid.size());
      r.set_content(b, "application/octet-stream");
    });
    srv.Post("/drive", [&](const httplib::Request& q, httplib::Response&) {
      auto v = [&](const char* k) {
        const double x = std::atof(q.get_param_value(k).c_str());
        return std::isfinite(x) ? std::clamp(x, -1.0, 1.0) : 0.0;
      };
      get()->drive({v("f"), v("s"), v("t"), v("p")}, std::atof(q.get_param_value("n").c_str()));
    });
    srv.Post("/action", [&](const httplib::Request& q, httplib::Response& r) {
      const std::string n = q.get_param_value("name");
      if (n == "auto") {
        get()->toggleAuto();
      } else if (n == "pause") {
        get()->togglePause();
      } else if (n == "clean") {
        get()->toggleClean();
      } else if (n == "save" || n == "finish") {
        get()->request(n);
      } else if (n == "reset") {
        auto next = fresh(false);
        std::shared_ptr<Session> old;
        {
          std::lock_guard<std::mutex> lk(mtx);
          old = session;
          session = next;
        }
        old->stop();
      } else {
        r.status = 400;
      }
    });
    // Every open page holds this connection. Unlike its other requests, it also stays open in a background tab, so
    // when the last one is gone the page is really closed, and the simulator stops too.
    std::atomic<int> pages{0};
    std::atomic<bool> opened{false}, closing{false};
    srv.Get("/alive", [&](const httplib::Request&, httplib::Response& r) {
      pages++, opened = true;
      r.set_content_provider(
          "text/event-stream",
          [&](size_t, httplib::DataSink& sink) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            return !closing && sink.write(":\n\n", 3);
          },
          [&](bool) { pages--; });
    });
    const int port = a.i("port", 8765);
    if (!srv.bind_to_port("127.0.0.1", port)) {
      std::printf("port %d is in use: stop the other karstos_live or pass --port\n", port);
      return 1;
    }
    std::printf("Karstos live simulator: http://127.0.0.1:%d  (Ctrl-C to stop)\n", port);
    if (!a.has("keep-running")) std::printf("It stops by itself when you close the page.\n");
    std::fflush(stdout);
    std::atomic<bool> ended{false};
    std::thread watch([&] {
      auto seen = Clock::now();
      while (!ended) {
        if (pages > 0 || !opened) seen = Clock::now();
        if (!a.has("keep-running") && Clock::now() - seen > std::chrono::seconds(5)) {  // a reload takes less
          closing = true;
          srv.stop();
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
    });
    srv.listen_after_bind();
    ended = true;
    watch.join();
    const auto s = get();
    s->stop();
    if (s->saveUnfinished()) std::printf("page closed, walk saved: %s\n", s->folder().c_str());
    else std::printf("page closed, stopped\n");
  } catch (const std::exception& e) {
    std::printf("error: %s\n", e.what());
    return 1;
  }
  return 0;
}
