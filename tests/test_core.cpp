// Unit tests for the geometry building blocks (no framework needed: ctest runs this binary).
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <opencv2/imgcodecs.hpp>
#include <random>

#include "karstos/clean.hpp"
#include "karstos/dense.hpp"
#include "karstos/eval.hpp"
#include "karstos/explore.hpp"
#include "karstos/focal.hpp"
#include "karstos/geometry.hpp"
#include "karstos/live.hpp"
#include "karstos/manhattan.hpp"
#include "karstos/synth.hpp"

using namespace karstos;
static int failures = 0;
#define CHECK(cond, msg)                         \
  do {                                           \
    if (!(cond)) {                               \
      std::printf("FAIL: %s\n", msg);            \
      failures++;                                \
    } else {                                     \
      std::printf("ok:   %s\n", msg);            \
    }                                            \
  } while (0)

// One phone walking a straight line: positions alone do not fix the roll about that line.
static void testStraightWalkEval() {
  std::map<int, PoseRecord> gt, est;
  Sim3 T;
  T.R = Eigen::AngleAxisd(2.5, Eigen::Vector3d(1, 0.2, 0.1).normalized()).toRotationMatrix();
  T.t = {3, -1, 2};
  for (int i = 0; i < 20; ++i) {
    gt[i].pose = Pose::fromCenter(lookRotation(0.9, 0.05), {0.3 * i, 2.7, 1.5});
    est[i].pose = transformPose(gt[i].pose, T);
  }
  const PoseEval e = evaluatePoses(est, gt, true);
  CHECK(e.ate_rmse < 1e-6 && e.rot_mean_deg < 1e-3, "straight walk: pose error is zero");
  const Eigen::Vector3d side(1, 5, 0.5);  // a point off the line must map back to where it was
  CHECK((e.est_to_gt.apply(T.apply(side)) - side).norm() < 1e-3, "straight walk: roll is recovered");
}

static void testCollision() {
  SynthParams p;
  p.bays = 2;
  const SynthWorld w(p);
  const Rect2 r = w.racks()[0];
  CHECK(!w.blocked(1.0, w.aisleY()[0], 0.25), "aisle center is walkable");
  CHECK(w.blocked(1.0, 0.5 * (r.y0 + r.y1), 0.25), "inside a rack is blocked");
  CHECK(w.blocked(1.0, r.y1 + 0.2, 0.25) && !w.blocked(1.0, r.y1 + 0.3, 0.25), "body radius is kept from a rack");
  CHECK(w.blocked(w.walls().x1 + 1, w.aisleY()[0], 0.25), "outside the walls is blocked");
  bool inside = true;
  for (int i = 0; i < 2 * p.aisles; ++i) {
    const Pose c = w.cctvPose(i);
    inside = inside && !w.blocked(c.center().x(), c.center().y(), 0) &&
             c.toCamera({w.rackLength() / 2, w.aisleY()[i % p.aisles], 1.0}).z() > 0;
  }
  CHECK(inside, "fixed cameras hang inside the building and look along their aisle");
}

// A 10 x 4 m room with a dividing wall at x = 5 that leaves a gap at y > 2.6.
static void testExplorer() {
  ExploreInput in;
  auto solid = [&](double x, double y) {
    in.solids.push_back({x, y, 1.0});
    in.solids.push_back({x, y, 1.0});
  };
  for (double x = 0.05; x < 10; x += 0.1) solid(x, 0.1), solid(x, 3.9);
  for (double y = 0.1; y < 4; y += 0.1) solid(0.1, y), solid(9.9, y);
  for (double y = 0.1; y < 2.6; y += 0.1) solid(5.1, y);
  const Eigen::Vector2d start(1.5, 1.3);
  auto sight = [](const Eigen::Vector2d& p, double a) {  // passes above the 1 m high points
    return ExploreInput::Ray{{p.x(), p.y(), 1.5}, {p.x() + 8 * std::cos(a), p.y() + 8 * std::sin(a), 1.5}};
  };
  Explorer ex(start);
  for (int k = 0; k < 360; k += 2) {  // open space seen from the start, also through the gap
    const double a = k * M_PI / 180;
    in.rays.push_back(sight(start, a));
  }
  in.views.push_back({start, 0.0});
  ex.update(in);
  CHECK(ex.at(Eigen::Vector2d(3, 1.3)) == Explorer::kFree && ex.at(Eigen::Vector2d(5.1, 1.3)) == Explorer::kSolid &&
            ex.at(Eigen::Vector2d(7, 0.7)) == Explorer::kUnknown,
        "grid: open, solid and hidden cells");

  bool clear = true, crossed = false, done = false;
  ExploreInput::View at{start, 0};
  for (int it = 0; it < 60 && !done; ++it) {
    const ExplorePlan plan = ex.plan(at.pos, at.yaw);
    if (!plan.found) {
      done = true;
      break;
    }
    for (size_t i = 1; i < plan.path.size(); ++i) {
      const auto &a = plan.path[i - 1], &b = plan.path[i];
      clear = clear && ex.at(b) != Explorer::kSolid;
      crossed = crossed || (a.x() < 5.1 && b.x() >= 5.1 && b.y() > 2.6);
    }
    at = plan.target;
    in.views.push_back({at.pos, at.yaw, 0});
    in.views.push_back({at.pos, at.yaw, 0.5});
    for (int k = -35; k <= 35; ++k) {
      const double a = at.yaw + k * M_PI / 180;
      in.rays.push_back(sight(at.pos, a));
    }
    ex.update(in);
  }
  CHECK(clear, "planned paths never cross a solid cell");
  CHECK(crossed, "planner goes through the gap into the hidden half");
  CHECK(done, "exploration ends by itself");
}

// Eight simulated phone frames along a rack must give a growing metric map.
static void testLiveMapper() {
  SynthParams p;
  p.aisles = 1;
  p.bays = 3;
  const SynthWorld w(p);
  CameraModel cam;
  cam.id = "phone";
  cam.width = 640, cam.height = 480;
  cam.fx = cam.fy = 480;
  cam.cx = 320, cam.cy = 240;
  LiveMapper m(cam, LiveOptions());
  int after4 = 0;
  std::map<int, PoseRecord> gt, est;
  for (int i = 0; i < 8; ++i) {
    const Pose pose = Pose::fromCenter(lookRotation(1.1, 0.0), {1.0 + 0.3 * i, w.aisleY()[0], 1.5});
    gt[i].pose = pose;
    m.addFrame(w.render(cam, pose, 2.0), 0.4 * i, pose, "");
    if (i == 3) after4 = m.result().rec.numPoints();
  }
  const auto& rec = m.result().rec;
  for (int i = 0; i < 8; ++i)
    if (rec.registered[i]) est[i].pose = rec.poses[i];
  CHECK(rec.numRegistered() == 8, "live mapper registers every frame");
  CHECK(after4 > 100 && rec.numPoints() > after4, "live map grows while walking");
  CHECK(evaluatePoses(est, gt, false).ate_rmse < 0.02, "live poses stay within 2 cm");

  SfmResult res = m.result();
  const auto keep = trustedPoints(res, m.dataset());
  int far_all = 0, far_kept = 0, kept = 0, first = -1;
  for (size_t i = 0; i < keep.size(); ++i) {
    if (!res.rec.points[i].valid) continue;
    const bool far = w.distanceToSurface(res.rec.points[i].X) > 0.3;
    far_all += far, far_kept += far && keep[i], kept += keep[i];
    if (keep[i] && first < 0) first = int(i);
  }
  CHECK(kept > 100 && far_kept <= far_all / 10, "outlier removal drops points that float in the air");
  res.rec.points[first].X += Eigen::Vector3d(0.5, 0, 0);
  CHECK(!trustedPoints(res, m.dataset())[first], "a point moved off its true place is not trusted");
  CHECK(m.finalize().rec.numPoints() > 100 && m.result().rec.numPoints() > after4, "finalize keeps the live map");
}

// A walk along a rack with images on disk: focal length from the building's lines, then the dense model.
static void testFocalAndDense() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("karstos_test_" + std::to_string(std::random_device{}()));
  fs::create_directories(dir);
  SynthParams p;
  p.aisles = 1;
  p.bays = 3;
  const SynthWorld w(p);
  CameraModel cam;
  cam.id = "phone";
  cam.width = 640, cam.height = 480;
  cam.fx = cam.fy = 480;
  cam.cx = 320, cam.cy = 240;
  LiveMapper m(cam, LiveOptions());
  for (int i = 0; i < 18; ++i) {
    const Pose pose = Pose::fromCenter(lookRotation(1.0, 0.05), {0.3 + 0.25 * i, w.aisleY()[0] - 0.4, 1.5});
    const cv::Mat img = w.render(cam, pose, 2.0);
    const std::string name = std::to_string(i) + ".png";
    cv::imwrite((dir / name).string(), img);
    m.addFrame(img, 0.4 * i, pose, name);
  }
  Dataset ds = m.dataset();
  ds.root = dir.string();

  Dataset wrong = ds;
  wrong.cameras[0].fx *= 0.86, wrong.cameras[0].fy *= 0.86;
  const FocalEstimate f = calibrateFocals(wrong)[0];
  std::printf("      focal length %.1f px (true 480, started at %.1f)\n", f.focal, 0.86 * 480);
  CHECK(f.reliable && std::abs(wrong.cameras[0].fx / 480 - 1) < 0.03, "focal length from vanishing points");
  Dataset few = ds;
  few.frames.resize(3);
  CHECK(!calibrateFocals(few)[0].reliable && few.cameras[0].fx == 480, "too few images: focal length is kept");

  const auto dense = densifyPlanes(m.result(), ds);
  int near = 0;
  for (const auto& d : dense) near += w.distanceToSurface(d.X.cast<double>()) < 0.05;
  std::printf("      %zu dense points from %d sparse ones, %.0f%% within 5 cm\n", dense.size(),
              m.result().rec.numPoints(), 100.0 * near / std::max<size_t>(1, dense.size()));
  CHECK(int(dense.size()) > 2 * m.result().rec.numPoints() && near > 0.85 * dense.size(),
        "dense model is denser and lies on real surfaces");
  fs::remove_all(dir);
}

int main() {
  testFocalAndDense();
  testStraightWalkEval();
  testCollision();
  testExplorer();
  testLiveMapper();

  std::mt19937 rng(1);
  std::normal_distribution<double> n(0, 1);

  // triangulation: two cameras 1 m apart see a point 4 m ahead
  Pose a, b;
  b.t = {-1, 0, 0};
  Eigen::Vector3d X(0.3, -0.2, 4.0), Y;
  auto proj = [](const Pose& p, const Eigen::Vector3d& x) {
    Eigen::Vector3d c = p.toCamera(x);
    return Eigen::Vector2d(c.x() / c.z(), c.y() / c.z());
  };
  CHECK(triangulateDLT({a, b}, {proj(a, X), proj(b, X)}, Y) && (X - Y).norm() < 1e-9, "DLT triangulation exact");

  // umeyama recovers a random similarity
  Sim3 T;
  T.s = 2.5;
  T.R = Eigen::AngleAxisd(0.7, Eigen::Vector3d(1, 2, 3).normalized()).toRotationMatrix();
  T.t = {1, -2, 0.5};
  std::vector<Eigen::Vector3d> src, dst;
  for (int i = 0; i < 20; ++i) {
    src.push_back({n(rng), n(rng), n(rng)});
    dst.push_back(T.apply(src.back()));
  }
  Sim3 E = umeyama(src, dst, true);
  CHECK(std::abs(E.s - T.s) < 1e-9 && (E.R - T.R).norm() < 1e-9 && (E.t - T.t).norm() < 1e-9, "Umeyama sim3");

  // transformPose keeps projections consistent
  Pose p = Pose::fromCenter(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitY()).toRotationMatrix(), {0.5, 0.2, -1});
  Pose q = transformPose(p, T);
  CHECK((proj(p, X) - proj(q, T.apply(X))).norm() < 1e-9 && (q.center() - T.apply(p.center())).norm() < 1e-9,
        "transformPose");

  // Manhattan frame from noisy line normals of a rotated box world
  Eigen::Matrix3d Rw = Eigen::AngleAxisd(0.4, Eigen::Vector3d(0.2, 1, 0.3).normalized()).toRotationMatrix();
  std::vector<Eigen::Vector3d> N;
  std::vector<double> W;
  for (int i = 0; i < 600; ++i) {
    Eigen::Vector3d d = Rw.col(i % 3);
    Eigen::Vector3d rnd(n(rng), n(rng), n(rng));
    Eigen::Vector3d nn = d.cross(rnd).normalized();       // plane containing direction d
    nn = (nn + 0.003 * Eigen::Vector3d(n(rng), n(rng), n(rng))).normalized();
    N.push_back(nn);
    W.push_back(1);
  }
  for (int i = 0; i < 200; ++i) {  // clutter
    N.push_back(Eigen::Vector3d(n(rng), n(rng), n(rng)).normalized());
    W.push_back(1);
  }
  ManhattanFrame mf = estimateManhattan(N, W, 1.5, 5);
  double worst = 0;
  for (int j = 0; j < 3; ++j) {
    double best = 0;
    for (int k = 0; k < 3; ++k) best = std::max(best, std::abs(mf.D.col(j).dot(Rw.col(k))));
    worst = std::max(worst, std::acos(std::min(1.0, best)) * 180 / M_PI);
  }
  std::printf("      manhattan worst axis error %.3f deg\n", worst);
  CHECK(worst < 0.5, "Manhattan frame recovery");

  std::printf(failures ? "%d test(s) failed\n" : "all tests passed\n", failures);
  return failures ? 1 : 0;
}
