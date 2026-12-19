#include "karstos/dense.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <mutex>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <unordered_map>

#include "karstos/clean.hpp"
#include "karstos/geometry.hpp"

namespace karstos {
namespace {

int64_t cellKey(const Eigen::Vector3d& X, double size, int dx = 0, int dy = 0, int dz = 0) {
  const int64_t x = int64_t(std::floor(X.x() / size)) + dx, y = int64_t(std::floor(X.y() / size)) + dy,
                z = int64_t(std::floor(X.z() / size)) + dz;
  return (x & 0x1fffff) | (y & 0x1fffff) << 21 | (z & 0x1fffff) << 42;
}

Eigen::Matrix3d intrinsics(const CameraModel& c) {
  Eigen::Matrix3d K;
  K << c.fx, 0, c.cx, 0, c.fy, c.cy, 0, 0, 1;
  return K;
}

cv::Mat undistorted(const cv::Mat& img, const CameraModel& cam) {
  if (!cam.hasDistortion() || img.empty()) return img;
  cv::Mat out;
  cv::undistort(img, out, cam.K(), cam.dist());
  return out;
}

double viewAngleDeg(const Pose& a, const Pose& b) {
  return std::acos(std::clamp(a.R.row(2).dot(b.R.row(2)), -1.0, 1.0)) * 180 / M_PI;
}

}  // namespace

std::vector<DensePoint> densifyPlanes(const SfmResult& res, const Dataset& ds, const DenseOptions& opt) {
  const Reconstruction& rec = res.rec;
  if (!rec.has_manhattan || rec.numRegistered() < 3) return {};
  const std::vector<uint8_t> trusted = trustedPoints(res, ds);
  std::vector<int> frames;
  for (int i = 0; i < int(ds.frames.size()); ++i)
    if (rec.registered[i]) frames.push_back(i);
  std::vector<cv::Mat> gray(ds.frames.size());
  cv::parallel_for_(cv::Range(0, int(frames.size())), [&](const cv::Range& r) {
    for (int k = r.start; k < r.end; ++k) {
      const Frame& f = ds.frames[frames[k]];
      gray[frames[k]] = undistorted(cv::imread(ds.root + "/" + f.image_path, cv::IMREAD_GRAYSCALE), ds.cameraOf(f));
    }
  });
  std::vector<int> refs;
  for (int i : frames) {
    bool covered = gray[i].empty();
    for (size_t k = 0; k < refs.size() && !covered; ++k)
      covered = (rec.poses[refs[k]].center() - rec.poses[i].center()).norm() < opt.view_spacing &&
                viewAngleDeg(rec.poses[refs[k]], rec.poses[i]) < 15;
    if (!covered) refs.push_back(i);
  }

  struct Hit {
    Eigen::Vector3d X;
    cv::Vec3b bgr;
    int ref;
    float score;
  };
  std::vector<Hit> hits;
  std::mutex mtx;
  cv::parallel_for_(cv::Range(0, int(refs.size())), [&](const cv::Range& range) {
    for (int q = range.start; q < range.end; ++q) {
      const int ref = refs[q];
      const Pose& P = rec.poses[ref];
      const CameraModel& cam = ds.cameraOf(ds.frames[ref]);
      const cv::Mat& I = gray[ref];
      const cv::Mat color = undistorted(cv::imread(ds.root + "/" + ds.frames[ref].image_path), cam);

      // the three closest views that see the same thing from a usefully different place
      std::vector<std::pair<double, int>> cand;
      for (int j : frames) {
        const double b = (rec.poses[j].center() - P.center()).norm();
        if (j == ref || gray[j].empty() || b < 0.12 || b > 1.0 || viewAngleDeg(rec.poses[j], P) > 25) continue;
        cand.push_back({std::abs(b - 0.35) + viewAngleDeg(rec.poses[j], P) / 50, j});
      }
      std::sort(cand.begin(), cand.end());
      struct Other {
        Eigen::Matrix3d K, R;
        Eigen::Vector3d t;
        const cv::Mat* img;
        double baseline;
      };
      std::vector<Other> others;
      for (size_t k = 0; k < cand.size() && others.size() < 3; ++k) {
        const int j = cand[k].second;
        const Pose& Q = rec.poses[j];
        const Eigen::Matrix3d R = Q.R * P.R.transpose();
        others.push_back({intrinsics(ds.cameraOf(ds.frames[j])), R, Q.t - R * P.t, &gray[j],
                          (Q.center() - P.center()).norm()});
      }
      if (others.size() < 2) continue;

      // trusted points seen here give the planes to try
      struct Seed {
        Eigen::Vector2d uv;
        Eigen::Vector3d Xc;
      };
      const int bin = 40, bw = I.cols / bin + 1, bh = I.rows / bin + 1;
      std::vector<std::vector<Seed>> bins(bw * bh);
      for (int t : res.feats[ref].track) {
        if (t < 0 || rec.track_point[t] < 0) continue;
        const int pi = rec.track_point[t];
        if (!rec.points[pi].valid || !trusted[pi]) continue;
        const Eigen::Vector3d Xc = P.toCamera(rec.points[pi].X);
        if (Xc.z() < 0.4 || Xc.z() > 8) continue;
        const Eigen::Vector2d uv(cam.fx * Xc.x() / Xc.z() + cam.cx, cam.fy * Xc.y() / Xc.z() + cam.cy);
        const int bx = int(uv.x()) / bin, by = int(uv.y()) / bin;
        if (uv.x() >= 0 && uv.y() >= 0 && bx < bw && by < bh) bins[by * bw + bx].push_back({uv, Xc});
      }
      const Eigen::Matrix3d Kinv = intrinsics(cam).inverse();
      const Eigen::Matrix3d N = P.R * rec.manhattan.D;  // plane normals in this camera
      const int r = opt.radius, n = (2 * r + 1) * (2 * r + 1);
      std::vector<float> a(n), b(n);

      // correlation of the patch with the other views if it lies on the plane nc . X = d
      auto score = [&](int u, int v, const Eigen::Vector3d& nc, double d, float mean_a, float norm_a) {
        std::array<float, 3> s{-1, -1, -1};
        for (size_t k = 0; k < others.size(); ++k) {
          const Other& o = others[k];
          const Eigen::Matrix3d H = o.K * (o.R + o.t * nc.transpose() / d) * Kinv;
          const cv::Mat& J = *o.img;
          int m = 0;
          float sum = 0, sq = 0, ab = 0;
          bool inside = true;
          for (int dy = -r; dy <= r && inside; ++dy)
            for (int dx = -r; dx <= r; ++dx, ++m) {
              const Eigen::Vector3d p = H * Eigen::Vector3d(u + dx, v + dy, 1);
              const double x = p.x() / p.z(), y = p.y() / p.z();
              if (p.z() <= 0 || !(x >= 0 && y >= 0 && x < J.cols - 1 && y < J.rows - 1)) {
                inside = false;
                break;
              }
              const int xi = int(x), yi = int(y);
              const float fx = float(x - xi), fy = float(y - yi);
              const uchar *r0 = J.ptr<uchar>(yi) + xi, *r1 = J.ptr<uchar>(yi + 1) + xi;
              const float g = (1 - fy) * ((1 - fx) * r0[0] + fx * r0[1]) + fy * ((1 - fx) * r1[0] + fx * r1[1]);
              sum += g, sq += g * g, ab += g * (a[m] - mean_a);
            }
          if (!inside) continue;
          const float var = sq - sum * sum / n;
          if (var > 1) s[k] = ab / (norm_a * std::sqrt(var));
        }
        std::sort(s.begin(), s.end(), std::greater<float>());
        return s[1] < 0 ? -1.f : 0.5f * (s[0] + s[1]);  // the best two, so one may be occluded
      };

      std::vector<Hit> local;
      for (int v = r + 1; v < I.rows - r - 1; v += opt.step)
        for (int u = r + 1; u < I.cols - r - 1; u += opt.step) {
          float sum = 0, sq = 0;
          int m = 0;
          for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx, ++m) a[m] = I.at<uchar>(v + dy, u + dx), sum += a[m], sq += a[m] * a[m];
          const float mean = sum / n, var = sq - sum * sum / n;
          if (var / n < opt.min_texture * opt.min_texture) continue;
          std::vector<std::pair<double, const Seed*>> seeds;
          const int bx = u / bin, by = v / bin;
          for (int y = std::max(0, by - 2); y <= std::min(bh - 1, by + 2); ++y)
            for (int x = std::max(0, bx - 2); x <= std::min(bw - 1, bx + 2); ++x)
              for (const Seed& s : bins[y * bw + x]) seeds.push_back({(s.uv - Eigen::Vector2d(u, v)).squaredNorm(), &s});
          if (seeds.empty()) continue;
          const size_t ns = std::min<size_t>(6, seeds.size());
          std::partial_sort(seeds.begin(), seeds.begin() + ns, seeds.end(),
                            [](const auto& p, const auto& q) { return p.first < q.first; });
          const Eigen::Vector3d ray = Kinv * Eigen::Vector3d(u, v, 1), dir = ray.normalized();
          float best = -1;
          double best_z = 0;
          int best_j = -1;
          const float na = std::sqrt(var);
          auto attempt = [&](int j, double z) {
            if (z < 0.4 || z > 8) return;
            const Eigen::Vector3d nc = N.col(j);
            const float s = score(u, v, nc, nc.dot(ray) * z, mean, na);
            if (s > best) best = s, best_z = z, best_j = j;
          };
          for (size_t k = 0; k < ns; ++k)
            for (int j = 0; j < 3; ++j) {
              const double c = N.col(j).dot(ray);
              if (std::abs(N.col(j).dot(dir)) < 0.26) continue;  // plane seen edge-on
              attempt(j, N.col(j).dot(seeds[k].second->Xc) / c);
            }
          if (best < 0.6) continue;
          double step = 0.8 * best_z * best_z / (cam.fx * others[0].baseline);  // about 0.8 px of parallax
          for (int it = 0; it < 4; ++it, step *= 0.5) {
            const double z0 = best_z;
            const int j = best_j;
            attempt(j, z0 - step);
            attempt(j, z0 + step);
          }
          if (best < opt.min_score) continue;
          const Eigen::Vector3d X = P.R.transpose() * (ray * best_z - P.t);
          local.push_back({X, color.at<cv::Vec3b>(v, u), ref, best});
        }
      std::lock_guard<std::mutex> lk(mtx);
      hits.insert(hits.end(), local.begin(), local.end());
    }
  });
  // same result whatever order the threads finished in
  std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) {
    return a.ref != b.ref ? a.ref < b.ref : a.X.x() != b.X.x() ? a.X.x() < b.X.x() : a.X.z() < b.X.z();
  });

  // keep what at least two reference views agree on, then thin out to one point per 2.5 cm
  const double agree = 0.05, cell = 0.025;
  std::unordered_map<int64_t, std::array<int, 2>> seen;
  for (const Hit& h : hits) {
    auto [it, fresh] = seen.try_emplace(cellKey(h.X, agree), std::array<int, 2>{h.ref, -1});
    if (!fresh && it->second[0] != h.ref) it->second[1] = h.ref;
  }
  struct Sum {
    Eigen::Vector3d X = Eigen::Vector3d::Zero();
    cv::Vec3b bgr;
    float best = 0, w = 0;
  };
  std::unordered_map<int64_t, Sum> cells;
  for (const Hit& h : hits) {
    bool ok = false;
    for (int k = 0; k < 27 && !ok; ++k) {
      auto it = seen.find(cellKey(h.X, agree, k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1));
      ok = it != seen.end() && (it->second[0] != h.ref || (it->second[1] >= 0 && it->second[1] != h.ref));
    }
    if (!ok) continue;
    Sum& s = cells[cellKey(h.X, cell)];
    s.X += h.score * h.X;
    s.w += h.score;
    if (h.score > s.best) s.best = h.score, s.bgr = h.bgr;
  }
  std::vector<DensePoint> out;
  out.reserve(cells.size());
  std::unordered_map<int64_t, int> crowd;
  for (const auto& [key, s] : cells) crowd[cellKey(s.X / s.w, 0.1)]++;
  for (const auto& [key, s] : cells) {
    const Eigen::Vector3d X = s.X / s.w;
    int near = -1;  // not counting itself
    for (int k = 0; k < 27 && near < opt.min_neighbors; ++k) {
      auto it = crowd.find(cellKey(X, 0.1, k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1));
      if (it != crowd.end()) near += it->second;
    }
    if (near >= opt.min_neighbors) out.push_back({X.cast<float>(), s.bgr});
  }
  return out;
}

void exportDensePly(const std::string& path, const std::vector<DensePoint>& pts) {
  std::ofstream o(path);
  o << "ply\nformat ascii 1.0\nelement vertex " << pts.size()
    << "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty "
       "uchar blue\nend_header\n";
  for (const DensePoint& p : pts)
    o << p.X.x() << ' ' << p.X.y() << ' ' << p.X.z() << ' ' << int(p.bgr[2]) << ' ' << int(p.bgr[1]) << ' '
      << int(p.bgr[0]) << '\n';
}

}  // namespace karstos
