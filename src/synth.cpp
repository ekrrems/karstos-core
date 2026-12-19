#include "karstos/synth.hpp"

#include <cstdio>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <random>

#include "karstos/dataset.hpp"

namespace fs = std::filesystem;

namespace karstos {
namespace {

struct Quad {
  Eigen::Vector3d o, u, v;  // corner, full edge vectors; texture "up" is +v
  int tex = 0;
  double shade = 1.0;
  bool cull = true;  // back-face cull (closed solids)
  Eigen::Vector3d n() const { return u.cross(v).normalized(); }
  Eigen::Vector3d center() const { return o + 0.5 * u + 0.5 * v; }
};

struct Scene {
  std::vector<Quad> quads;
  std::vector<cv::Mat> tex;
  std::mt19937 rng;
  std::vector<double> face_y;    // GT rack faces (aisle-facing), y in m
  std::vector<double> levels_z;  // GT storage level surfaces, z in m
  std::vector<double> bays_x;    // GT upright positions, x in m
  double x_max = 0, y_max = 0;
  std::vector<double> aisle_y;
  std::vector<Rect2> racks;
  Rect2 walls;

  double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
  int uniInt(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

  int addTex(const cv::Mat& m) {
    tex.push_back(m);
    return static_cast<int>(tex.size()) - 1;
  }

  // Multi-scale noise texture: gives SIFT something real to lock onto.
  cv::Mat noiseTex(int w, int h, cv::Scalar base, double amp) {
    cv::Mat out(h, w, CV_8UC3, base);
    cv::Mat acc(h, w, CV_32F, cv::Scalar(0));
    for (int s : {4, 8, 16, 32}) {
      if (s > w || s > h) continue;
      cv::Mat small(std::max(2, h / s), std::max(2, w / s), CV_32F);
      cv::randn(small, 0, 1);
      cv::Mat up;
      cv::resize(small, up, cv::Size(w, h), 0, 0, cv::INTER_CUBIC);
      acc += up * (s / 32.0);
    }
    cv::Mat fine(h, w, CV_32F);
    cv::randn(fine, 0, 0.3);
    acc += fine;
    std::vector<cv::Mat> ch;
    cv::split(out, ch);
    for (auto& c : ch) {
      cv::Mat f;
      c.convertTo(f, CV_32F);
      f += acc * amp;
      f.convertTo(c, CV_8U);
    }
    cv::merge(ch, out);
    return out;
  }

  cv::Mat boxTex() {
    cv::Scalar base(uni(55, 95), uni(115, 160), uni(165, 215));
    cv::Mat t = noiseTex(128, 128, base, 18);
    // packing tape
    if (uni(0, 1) < 0.6) {
      int x = uniInt(40, 80);
      cv::rectangle(t, {x, 0}, {x + uniInt(10, 20), 127}, base * 1.15, cv::FILLED);
    }
    // shipping label with barcode and text blocks: unique per box
    int lx = uniInt(8, 50), ly = uniInt(10, 60), lw = uniInt(45, 70), lh = uniInt(35, 55);
    lw = std::min(lw, 127 - lx);
    lh = std::min(lh, 127 - ly);
    cv::rectangle(t, {lx, ly}, {lx + lw, ly + lh}, cv::Scalar(235, 235, 235), cv::FILLED);
    int x = lx + 4;
    while (x < lx + lw - 4) {
      int bw = uniInt(1, 3);
      if (uni(0, 1) < 0.55) cv::rectangle(t, {x, ly + 4}, {x + bw - 1, ly + lh / 2}, cv::Scalar(20, 20, 20), cv::FILLED);
      x += bw;
    }
    for (int r = 0; r < 3; ++r) {
      int yy = ly + lh / 2 + 5 + r * 6;
      if (yy + 3 >= ly + lh) break;
      int xx = lx + 4;
      while (xx < lx + lw - 6) {
        int ww = uniInt(3, 9);
        cv::rectangle(t, {xx, yy}, {std::min(xx + ww, lx + lw - 4), yy + 3}, cv::Scalar(40, 40, 40), cv::FILLED);
        xx += ww + uniInt(2, 5);
      }
    }
    // random logo blob
    cv::circle(t, {uniInt(10, 118), uniInt(80, 118)}, uniInt(4, 10),
               cv::Scalar(uni(0, 255), uni(0, 255), uni(0, 255)), cv::FILLED);
    return t;
  }

  void addBox(const Eigen::Vector3d& mn, const Eigen::Vector3d& mx, int tex_side, int tex_top, bool bottom = false) {
    const Eigen::Vector3d d = mx - mn;
    const Eigen::Vector3d ex(d.x(), 0, 0), ey(0, d.y(), 0), ez(0, 0, d.z());
    auto add = [&](Eigen::Vector3d o, Eigen::Vector3d u, Eigen::Vector3d v, int t) {
      Quad q;
      q.o = o;
      q.u = u;
      q.v = v;
      q.tex = t;
      quads.push_back(q);
    };
    add({mx.x(), mn.y(), mn.z()}, ey, ez, tex_side);                 // +X
    add({mn.x(), mx.y(), mn.z()}, -ey, ez, tex_side);                // -X
    add({mx.x(), mx.y(), mn.z()}, -ex, ez, tex_side);                // +Y
    add({mn.x(), mn.y(), mn.z()}, ex, ez, tex_side);                 // -Y
    add({mn.x(), mn.y(), mx.z()}, ex, ey, tex_top);                  // +Z
    if (bottom) add({mn.x(), mx.y(), mn.z()}, ex, -ey, tex_top);     // -Z
  }
};

constexpr double kWallHeight = 6.0;

void buildWarehouse(Scene& sc, const SynthParams& p) {
  const double L = p.bays * p.bay_width;
  const double d = p.rack_depth, A = p.aisle_width;
  const double H = p.levels * p.level_height + 0.3;
  sc.x_max = L;
  // rack rows: [ymin, ymax], first/last single-sided, middle double-sided
  std::vector<std::pair<double, double>> rows;
  double y = 0;
  for (int r = 0; r <= p.aisles; ++r) {
    double depth = (r == 0 || r == p.aisles) ? d : 2 * d;
    rows.push_back({y, y + depth});
    y += depth;
    if (r < p.aisles) {
      sc.aisle_y.push_back(y + A / 2);
      y += A;
    }
  }
  sc.y_max = y;

  const int t_upright = sc.addTex([&] {
    cv::Mat t = sc.noiseTex(32, 128, cv::Scalar(190, 105, 35), 6);
    for (int yy = 4; yy < 128; yy += 10) cv::rectangle(t, {12, yy}, {19, yy + 4}, cv::Scalar(30, 30, 30), cv::FILLED);
    return t;
  }());
  const int t_beam = sc.addTex(sc.noiseTex(128, 16, cv::Scalar(20, 125, 235), 6));
  const int t_pallet = sc.addTex([&] {
    cv::Mat t = sc.noiseTex(128, 32, cv::Scalar(60, 105, 140), 14);
    for (int x = 0; x < 128; x += 42) cv::rectangle(t, {x + 10, 14}, {x + 30, 31}, cv::Scalar(25, 30, 35), cv::FILLED);
    return t;
  }());

  for (int k = 0; k <= p.bays; ++k) sc.bays_x.push_back(k * p.bay_width);
  for (int l = 0; l < p.levels; ++l) sc.levels_z.push_back(l == 0 ? 0.0 : l * p.level_height + 0.12);

  const double up = 0.09;
  for (size_t r = 0; r < rows.size(); ++r) {
    const auto [y0, y1] = rows[r];
    sc.racks.push_back({-0.05, y0, L + 0.05, y1});
    if (r > 0) sc.face_y.push_back(y0);
    if (r + 1 < rows.size()) sc.face_y.push_back(y1);
    // uprights on both faces of the row (and the middle for double rows)
    std::vector<double> uy{y0, y1 - up};
    if (y1 - y0 > 1.5 * d) uy.push_back((y0 + y1) / 2 - up / 2);
    for (double xu : sc.bays_x)
      for (double yu : uy)
        sc.addBox({xu - up / 2, yu, 0}, {xu + up / 2, yu + up, H}, t_upright, t_upright);
    // beams at each level > 0 and on top
    for (int l = 1; l <= p.levels; ++l) {
      double z = l * p.level_height;
      for (int b = 0; b < p.bays; ++b) {
        double xa = b * p.bay_width + up / 2, xb = (b + 1) * p.bay_width - up / 2;
        sc.addBox({xa, y0, z}, {xb, y0 + 0.06, z + 0.12}, t_beam, t_beam);
        sc.addBox({xa, y1 - 0.06, z}, {xb, y1, z + 0.12}, t_beam, t_beam);
      }
    }
    // pallets + boxes: one storage "side" per single row, two for double rows
    std::vector<std::pair<double, double>> sides;
    if (y1 - y0 > 1.5 * d)
      sides = {{y0, (y0 + y1) / 2}, {(y0 + y1) / 2, y1}};
    else
      sides = {{y0, y1}};
    for (const auto& [sa, sb] : sides)
      for (int b = 0; b < p.bays; ++b)
        for (int l = 0; l < p.levels; ++l) {
          double z0 = sc.levels_z[l];
          int slots = 2;
          for (int s = 0; s < slots; ++s) {
            if (sc.uni(0, 1) > 0.78) continue;
            double slot_w = (p.bay_width - up) / slots;
            double xc = b * p.bay_width + up / 2 + slot_w * (s + 0.5);
            double pw = std::min(1.0, slot_w - 0.1), pd = std::min(0.9, sb - sa - 0.1);
            double yc = (sa + sb) / 2;
            Eigen::Vector3d pm(xc - pw / 2, yc - pd / 2, z0), pM(xc + pw / 2, yc + pd / 2, z0 + 0.14);
            sc.addBox(pm, pM, t_pallet, t_pallet);
            double bw = pw * sc.uni(0.75, 0.98), bd = pd * sc.uni(0.75, 0.98);
            double bh = sc.uni(0.45, p.level_height - 0.35);
            int tb = sc.addTex(sc.boxTex());
            sc.addBox({xc - bw / 2, yc - bd / 2, z0 + 0.14}, {xc + bw / 2, yc + bd / 2, z0 + 0.14 + bh}, tb, tb);
          }
        }
  }

  // floor tiles (unique stains) with yellow aisle markings
  const double m = 3.5, tile = 1.0;
  for (double x = -m; x < L + m - 1e-9; x += tile)
    for (double yy = -m; yy < sc.y_max + m - 1e-9; yy += tile) {
      cv::Mat t = sc.noiseTex(128, 128, cv::Scalar(150, 150, 145), 10);
      for (const auto& rw : rows)
        for (double edge : {rw.first - 0.15, rw.second + 0.15}) {
          if (edge >= yy && edge < yy + tile && x >= -0.5 && x < L + 0.5) {
            int py = int((1.0 - (edge - yy) / tile) * 127);
            cv::rectangle(t, {0, py - 3}, {127, py + 3}, cv::Scalar(30, 200, 230), cv::FILLED);
          }
        }
      Quad q;
      q.o = {x, yy, 0};
      q.u = {tile, 0, 0};
      q.v = {0, tile, 0};
      q.tex = sc.addTex(t);
      sc.quads.push_back(q);
    }
  // walls (inward facing), 1.5 m tiles, 6 m high
  const double wh = kWallHeight, wt = 1.5;
  auto wallTex = [&] {
    cv::Mat t = sc.noiseTex(128, 128, cv::Scalar(200, 200, 195), 8);
    if (sc.uni(0, 1) < 0.35)
      cv::rectangle(t, {sc.uniInt(5, 60), sc.uniInt(5, 60)}, {sc.uniInt(70, 120), sc.uniInt(70, 120)},
                    cv::Scalar(sc.uni(0, 200), sc.uni(0, 200), sc.uni(0, 200)), cv::FILLED);
    return t;
  };
  auto wall = [&](Eigen::Vector3d o, Eigen::Vector3d dir, double len) {
    for (double s = 0; s < len - 1e-9; s += wt)
      for (double z = 0; z < wh - 1e-9; z += wt) {
        Quad q;
        q.o = o + dir * s + Eigen::Vector3d(0, 0, z);
        q.u = dir * std::min(wt, len - s);
        q.v = {0, 0, std::min(wt, wh - z)};
        q.tex = sc.addTex(wallTex());
        q.cull = false;  // seen from inside
        sc.quads.push_back(q);
      }
  };
  const double X0 = -m, X1 = L + m, Y0 = -m, Y1 = sc.y_max + m;
  sc.walls = {X0, Y0, X1, Y1};
  wall({X0, Y0, 0}, {1, 0, 0}, X1 - X0);   // normal +Y (inward)
  wall({X1, Y1, 0}, {-1, 0, 0}, X1 - X0);  // normal -Y
  wall({X0, Y1, 0}, {0, -1, 0}, Y1 - Y0);  // normal +X
  wall({X1, Y0, 0}, {0, 1, 0}, Y1 - Y0);   // normal -X

  // simple directional light
  const Eigen::Vector3d light = Eigen::Vector3d(0.3, 0.5, 0.8).normalized();
  for (auto& q : sc.quads) q.shade = 0.6 + 0.4 * std::max(0.0, q.n().dot(light));
}

cv::Mat render(const Scene& sc, const CameraModel& cam, const Pose& pose, double noise) {
  cv::Mat img(cam.height, cam.width, CV_8UC3, cv::Scalar(70, 65, 60));
  const Eigen::Vector3d C = pose.center();
  const double near = 0.05;
  Eigen::Matrix3d K;
  K << cam.fx, 0, cam.cx, 0, cam.fy, cam.cy, 0, 0, 1;

  std::vector<std::pair<double, int>> order;
  order.reserve(sc.quads.size());
  for (int i = 0; i < (int)sc.quads.size(); ++i) {
    const Quad& q = sc.quads[i];
    Eigen::Vector3d c = q.center();
    if (q.cull && q.n().dot(C - c) <= 0) continue;
    Eigen::Vector3d cc = pose.toCamera(c);
    double rad = 0.5 * (q.u.norm() + q.v.norm());
    if (cc.z() < -rad) continue;
    order.push_back({(c - C).norm(), i});
  }
  std::sort(order.begin(), order.end(), [](auto& a, auto& b) { return a.first > b.first; });

  const cv::Rect frame(0, 0, cam.width, cam.height);
  for (const auto& [dist, idx] : order) {
    const Quad& q = sc.quads[idx];
    // corners in camera frame, clip polygon at the near plane
    Eigen::Vector3d P[4] = {pose.toCamera(q.o), pose.toCamera(q.o + q.u), pose.toCamera(q.o + q.u + q.v),
                            pose.toCamera(q.o + q.v)};
    std::vector<Eigen::Vector3d> poly;
    for (int k = 0; k < 4; ++k) {
      const Eigen::Vector3d &a = P[k], &b = P[(k + 1) % 4];
      bool ina = a.z() >= near, inb = b.z() >= near;
      if (ina) poly.push_back(a);
      if (ina != inb) {
        double t = (near - a.z()) / (b.z() - a.z());
        poly.push_back(a + t * (b - a));
      }
    }
    if (poly.size() < 3) continue;
    std::vector<cv::Point> pts;
    for (const auto& X : poly) {
      Eigen::Vector3d h = K * X;
      pts.emplace_back(int(std::lround(h.x() / h.z())), int(std::lround(h.y() / h.z())));
    }
    cv::Rect bb = cv::boundingRect(pts) & frame;
    if (bb.area() <= 0) continue;

    const cv::Mat& tex = sc.tex[q.tex];
    // homography texture(s,t) -> image; texture row 0 is the top edge (o + v)
    Eigen::Vector3d eu = q.u / tex.cols, ev = -q.v / tex.rows, o2 = q.o + q.v;
    Eigen::Matrix3d M;
    M.col(0) = pose.R * eu;
    M.col(1) = pose.R * ev;
    M.col(2) = pose.R * o2 + pose.t;
    Eigen::Matrix3d Hm = K * M;
    Eigen::Matrix3d T;
    T << 1, 0, -bb.x, 0, 1, -bb.y, 0, 0, 1;
    Hm = T * Hm;
    cv::Matx33d H(Hm(0, 0), Hm(0, 1), Hm(0, 2), Hm(1, 0), Hm(1, 1), Hm(1, 2), Hm(2, 0), Hm(2, 1), Hm(2, 2));
    cv::Mat warped;
    cv::warpPerspective(tex, warped, H, bb.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    if (q.shade != 1.0) warped.convertTo(warped, -1, q.shade);
    cv::Mat mask(bb.size(), CV_8U, cv::Scalar(0));
    for (auto& pt : pts) pt -= bb.tl();
    cv::fillConvexPoly(mask, pts, cv::Scalar(255), cv::LINE_8);
    warped.copyTo(img(bb), mask);
  }
  if (noise > 0) {
    cv::Mat n(img.size(), CV_16SC3), i16;
    cv::randn(n, 0, noise);
    img.convertTo(i16, CV_16SC3);
    i16 += n;
    i16.convertTo(img, CV_8UC3);
  }
  return img;
}

}  // namespace

Eigen::Matrix3d lookRotation(double yaw, double pitch) {
  Eigen::Vector3d f(std::cos(yaw) * std::cos(pitch), std::sin(yaw) * std::cos(pitch), std::sin(pitch));
  Eigen::Vector3d r = f.cross(Eigen::Vector3d::UnitZ()).normalized();
  Eigen::Vector3d dn = f.cross(r);
  Eigen::Matrix3d Rwc;
  Rwc.col(0) = r;
  Rwc.col(1) = dn;
  Rwc.col(2) = f;
  return Rwc;
}

struct SynthWorld::Impl {
  Scene sc;
  double rack_height = 0;
};

SynthWorld::SynthWorld(const SynthParams& p) : impl_(new Impl) {
  impl_->sc.rng.seed(p.seed);
  cv::setRNGSeed(int(p.seed));
  buildWarehouse(impl_->sc, p);
  impl_->rack_height = p.levels * p.level_height + 0.3;
}
SynthWorld::~SynthWorld() = default;

cv::Mat SynthWorld::render(const CameraModel& cam, const Pose& pose, double noise_sigma) const {
  return karstos::render(impl_->sc, cam, pose, noise_sigma);
}

bool SynthWorld::blocked(double x, double y, double radius) const {
  const Rect2& w = impl_->sc.walls;
  if (x < w.x0 + radius || x > w.x1 - radius || y < w.y0 + radius || y > w.y1 - radius) return true;
  for (const Rect2& r : impl_->sc.racks) {
    double dx = x - std::clamp(x, r.x0, r.x1), dy = y - std::clamp(y, r.y0, r.y1);
    if (dx * dx + dy * dy < radius * radius) return true;
  }
  return false;
}

const std::vector<Rect2>& SynthWorld::racks() const { return impl_->sc.racks; }
Rect2 SynthWorld::walls() const { return impl_->sc.walls; }
const std::vector<double>& SynthWorld::aisleY() const { return impl_->sc.aisle_y; }
const std::vector<double>& SynthWorld::faceY() const { return impl_->sc.face_y; }
double SynthWorld::distanceToSurface(const Eigen::Vector3d& X) const {
  double best = 1e18;
  for (const Quad& q : impl_->sc.quads) {
    const Eigen::Vector3d d = X - q.o;
    const double s = std::clamp(d.dot(q.u) / q.u.squaredNorm(), 0.0, 1.0);
    const double t = std::clamp(d.dot(q.v) / q.v.squaredNorm(), 0.0, 1.0);
    best = std::min(best, (d - s * q.u - t * q.v).squaredNorm());
  }
  return std::sqrt(best);
}
double SynthWorld::rackLength() const { return impl_->sc.x_max; }

double SynthWorld::rackHeight() const { return impl_->rack_height; }
double SynthWorld::wallHeight() const { return kWallHeight; }

Pose SynthWorld::cctvPose(int i) const {
  const std::vector<double>& ya = impl_->sc.aisle_y;
  const bool start = (i / ya.size()) % 2 == 0;
  const Eigen::Vector3d C(start ? -2.5 : impl_->sc.x_max + 2.5, ya[i % ya.size()] + 0.4, 3.6);
  return Pose::fromCenter(lookRotation(start ? 0.0 : M_PI, -0.28), C);
}

void SynthWorld::saveRacksGt(const std::string& path) const {
  const Scene& sc = impl_->sc;
  cv::FileStorage gfs(path, cv::FileStorage::WRITE);
  gfs << "face_y" << sc.face_y << "levels_z" << sc.levels_z << "bays_x" << sc.bays_x << "aisle_y" << sc.aisle_y;
}

int generateSynthWarehouse(const SynthParams& p, const std::string& out_dir) {
  fs::create_directories(out_dir + "/images");
  const SynthWorld world(p);
  const std::vector<double>& aisle_y = world.aisleY();

  // snake path through the aisles, crossing beyond the rack ends
  const double L = world.rackLength(), ext = 1.2;
  std::vector<Eigen::Vector2d> way;
  for (size_t a = 0; a < aisle_y.size(); ++a) {
    double ya = aisle_y[a];
    if (a % 2 == 0) {
      way.push_back({-ext, ya});
      way.push_back({L + ext, ya});
    } else {
      way.push_back({L + ext, ya});
      way.push_back({-ext, ya});
    }
  }
  std::vector<double> cum{0};
  for (size_t i = 1; i < way.size(); ++i) cum.push_back(cum.back() + (way[i] - way[i - 1]).norm());
  auto at = [&](double s) -> Eigen::Vector2d {
    s = std::clamp(s, 0.0, cum.back());
    for (size_t i = 1; i < way.size(); ++i)
      if (s <= cum[i] + 1e-9) {
        double t = (s - cum[i - 1]) / std::max(1e-9, cum[i] - cum[i - 1]);
        return way[i - 1] + t * (way[i] - way[i - 1]);
      }
    return way.back();
  };

  std::vector<CameraModel> cams;
  const int nm = std::max(1, p.moving_cameras);
  const double offsets[] = {55, -55, 0, 110, -110, 30, -30};
  for (int k = 0; k < nm + p.fixed_cameras; ++k) {
    CameraModel c;
    bool fixed = k >= nm;
    c.id = fixed ? "cctv" + std::to_string(k - nm) : "cam" + std::to_string(k);
    c.width = p.width;
    c.height = p.height;
    c.fx = c.fy = (fixed ? 0.65 : 0.75 + 0.06 * (k % 4)) * p.width;
    c.cx = p.width / 2.0 + (k % 3) - 1;
    c.cy = p.height / 2.0 + ((k + 1) % 3) - 1;
    cams.push_back(c);
  }
  saveCameras(out_dir + "/cameras.yaml", cams);

  std::ofstream fcsv(out_dir + "/frames.csv");
  fcsv << "frame_id,camera_id,timestamp,image,has_prior,px,py,pz,qw,qx,qy,qz\n" << std::setprecision(9);
  std::vector<PoseRecord> gt;
  std::mt19937 noise_rng(p.seed + 1);
  std::normal_distribution<double> nd(0, 1);
  std::vector<Eigen::Vector3d> drift(nm, Eigen::Vector3d::Zero());

  int fid = 0;
  auto emit = [&](int k, double ts, const Pose& pose, bool has_prior, const Eigen::Vector3d& prior_c) {
    char name[64];
    std::snprintf(name, sizeof(name), "images/%s_%05d.jpg", cams[k].id.c_str(), fid);
    cv::Mat img = world.render(cams[k], pose, p.noise_sigma);
    cv::imwrite(out_dir + "/" + name, img, {cv::IMWRITE_JPEG_QUALITY, 92});
    Eigen::Quaterniond q(pose.Rwc());
    fcsv << fid << ',' << cams[k].id << ',' << ts << ',' << name << ',' << (has_prior ? 1 : 0);
    if (has_prior)
      fcsv << ',' << prior_c.x() << ',' << prior_c.y() << ',' << prior_c.z() << ',' << q.w() << ',' << q.x() << ','
           << q.y() << ',' << q.z();
    fcsv << '\n';
    gt.push_back({fid, cams[k].id, ts, name, pose});
    ++fid;
  };

  // fixed cameras: one frame each at t=0, mounted high at aisle ends looking down the aisle
  for (int f = 0; f < p.fixed_cameras; ++f) {
    const Pose pose = world.cctvPose(f);
    emit(nm + f, 0.0, pose, false, pose.center());
  }

  const int steps = int(cum.back() / p.step) + 1;
  for (int i = 0; i < steps; ++i) {
    double s = i * p.step, ts = i / p.fps;
    Eigen::Vector2d pos = at(s), dir = at(s + 0.9) - at(s - 0.9);
    double heading = std::atan2(dir.y(), dir.x());
    for (int k = 0; k < nm; ++k) {
      double off = offsets[k % 7] * M_PI / 180.0;
      if (offsets[k % 7] == 0) off += 0.35 * std::sin(s / 2.5);
      double height = 1.35 + 0.2 * k;
      double pitch = (offsets[k % 7] == 0 ? 0.08 : -0.04);
      Eigen::Vector3d C(pos.x(), pos.y() + 0.15 * (k - (nm - 1) / 2.0), height);
      Pose pose = Pose::fromCenter(lookRotation(heading + off, pitch), C);
      drift[k] += p.prior_drift * Eigen::Vector3d(nd(noise_rng), nd(noise_rng), 0.3 * nd(noise_rng));
      emit(k, ts, pose, true, C + drift[k]);
    }
  }
  savePosesCsv(out_dir + "/gt_poses.csv", gt);

  world.saveRacksGt(out_dir + "/racks_gt.yaml");
  return fid;
}

}  // namespace karstos
