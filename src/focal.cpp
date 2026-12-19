#include "karstos/focal.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace karstos {
namespace {

struct Line {
  Eigen::Vector3d l;       // through both end points, principal point at the origin, px
  Eigen::Vector2d mid, u;  // midpoint and direction
  double w;
};

// Share of line length that points at one of the three vanishing points. Measured as an angle in the
// image, so the score itself does not favor long or short focal lengths.
double support(const std::vector<Line>& L, const Eigen::Matrix3d& D, double f) {
  const double thr = std::sin(1.0 * M_PI / 180);
  double s = 0;
  for (const Line& a : L) {
    double best = thr;
    for (int j = 0; j < 3; ++j) {
      const Eigen::Vector2d to(f * D(0, j) - a.mid.x() * D(2, j), f * D(1, j) - a.mid.y() * D(2, j));
      const double n = to.norm();
      if (n > 1e-9) best = std::min(best, std::abs(a.u.x() * to.y() - a.u.y() * to.x()) / n);
    }
    s += a.w * (1 - best * best / (thr * thr));
  }
  return s;
}

// Best orthogonal triad for this image at each focal length in `fs`.
void scoreImage(const std::vector<Line>& L, const std::vector<double>& fs, unsigned seed, double* out) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> pick(0, int(L.size()) - 1);
  std::vector<std::array<int, 3>> triples;
  for (int k = 0; k < 400; ++k) {
    const int a = pick(rng), b = pick(rng), c = pick(rng);
    if (a != b && b != c && a != c) triples.push_back({a, b, c});
  }
  for (size_t i = 0; i < fs.size(); ++i) {
    const Eigen::Vector3d k(fs[i], fs[i], 1);  // K^T l = normal of the plane through the line and the camera
    double best = 0;
    for (const auto& t : triples) {
      const Eigen::Vector3d n1 = k.cwiseProduct(L[t[0]].l).normalized(), n2 = k.cwiseProduct(L[t[1]].l).normalized();
      Eigen::Matrix3d D;
      D.col(0) = n1.cross(n2);
      if (D.col(0).norm() < 0.05) continue;
      D.col(0).normalize();
      D.col(1) = k.cwiseProduct(L[t[2]].l).cross(D.col(0));  // on the third line and orthogonal to the first
      if (D.col(1).norm() < 1e-9) continue;
      D.col(1).normalize();
      D.col(2) = D.col(0).cross(D.col(1));
      best = std::max(best, support(L, D, fs[i]));
    }
    out[i] = best;
  }
}

}  // namespace

FocalEstimate estimateFocal(const Dataset& ds, int cam_index, const std::vector<ImageLines>& lines) {
  FocalEstimate e;
  const CameraModel& cam = ds.cameras[cam_index];
  std::vector<std::vector<Line>> imgs;
  for (size_t i = 0; i < ds.frames.size(); ++i) {
    if (ds.frames[i].cam_index != cam_index) continue;
    std::vector<Line> L;
    for (size_t k = 0; k < lines[i].ends.size(); ++k) {
      const Eigen::Vector4d& q = lines[i].ends[k];
      const Eigen::Vector2d a(q[0] * cam.fx, q[1] * cam.fy), b(q[2] * cam.fx, q[3] * cam.fy);
      L.push_back({Eigen::Vector3d(a.x(), a.y(), 1).cross(Eigen::Vector3d(b.x(), b.y(), 1)), (a + b) / 2,
                   (b - a).normalized(), (b - a).norm()});
    }
    if (L.size() >= 12) imgs.push_back(std::move(L));
  }
  if (imgs.size() > 100) {  // evenly spread sample
    std::vector<std::vector<Line>> s;
    for (int k = 0; k < 100; ++k) s.push_back(imgs[k * imgs.size() / 100]);
    imgs.swap(s);
  }
  e.images = int(imgs.size());
  if (e.images < 8) return e;

  auto search = [&](const std::vector<double>& fs, std::vector<double> (&sum)[2]) {
    std::vector<double> all(imgs.size() * fs.size());
    cv::parallel_for_(cv::Range(0, e.images), [&](const cv::Range& r) {
      for (int i = r.start; i < r.end; ++i) scoreImage(imgs[i], fs, 100 + i, &all[i * fs.size()]);
    });
    for (auto& s : sum) s.assign(fs.size(), 0);
    for (int i = 0; i < e.images; ++i)
      for (size_t k = 0; k < fs.size(); ++k) sum[i % 2][k] += all[i * fs.size() + k];
  };
  auto peak = [](const std::vector<double>& fs, const std::vector<double>& s) {
    // parabola through the points around the maximum, in log(f)
    const int k = int(std::max_element(s.begin(), s.end()) - s.begin()), n = int(s.size());
    const int r = 3;
    if (k < r || k + r >= n) return fs[k];
    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    Eigen::Vector3d b = Eigen::Vector3d::Zero();
    for (int j = -r; j <= r; ++j) {
      const Eigen::Vector3d v(j * j, j, 1);
      A += v * v.transpose();
      b += v * s[k + j];
    }
    const Eigen::Vector3d c = A.ldlt().solve(b);
    const double x = c[0] < 0 ? std::clamp(-c[1] / (2 * c[0]), -double(r), double(r)) : 0;
    return fs[k] * std::pow(fs[1] / fs[0], x);
  };
  auto total = [](const std::vector<double> (&s)[2]) {
    std::vector<double> t(s[0]);
    for (size_t k = 0; k < t.size(); ++k) t[k] += s[1][k];
    return t;
  };

  std::vector<double> coarse, fine, sums[2];
  for (double f = 0.4 * cam.width; f < 2.2 * cam.width; f *= 1.05) coarse.push_back(f);
  search(coarse, sums);
  const std::vector<double> c = total(sums);
  // Very long focal lengths also score well when many lines are parallel in the image, so the overall
  // maximum can sit at the edge of the range. The true value is a peak that stands out on both sides.
  size_t at = 0;
  double prominence = 0;
  for (size_t k = 1; k + 1 < c.size(); ++k) {
    if (c[k] < c[k - 1] || c[k] < c[k + 1]) continue;
    double left = c[k], right = c[k];
    for (size_t i = k; i-- > 0 && c[i] <= c[k];) left = std::min(left, c[i]);
    for (size_t i = k + 1; i < c.size() && c[i] <= c[k]; ++i) right = std::min(right, c[i]);
    const double p = c[k] - std::max(left, right);
    if (p > prominence) prominence = p, at = k;
  }
  if (!at) return e;
  const double f0 = coarse[at];
  for (int k = -12; k <= 12; ++k) fine.push_back(f0 * std::pow(1.01, k));
  search(fine, sums);
  e.focal = peak(fine, total(sums));
  e.spread = std::abs(peak(fine, sums[0]) - peak(fine, sums[1])) / e.focal;
  e.reliable = prominence > 0.02 * c[at] && e.spread < 0.04;
  return e;
}

std::vector<FocalEstimate> calibrateFocals(Dataset& ds) {
  const std::vector<ImageLines> lines = detectLines(ds, LineOptions());
  std::vector<FocalEstimate> out;
  for (size_t c = 0; c < ds.cameras.size(); ++c) {
    out.push_back(estimateFocal(ds, int(c), lines));
    if (!out.back().reliable) continue;
    CameraModel& cam = ds.cameras[c];
    cam.fy *= out.back().focal / cam.fx;
    cam.fx = out.back().focal;
  }
  return out;
}

}  // namespace karstos
