#include "karstos/manhattan.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <random>

#include "karstos/geometry.hpp"

namespace karstos {

ImageLines detectImageLines(const cv::Mat& gray, const CameraModel& cam, const LineOptions& opt) {
  cv::Mat blur, edges;
  cv::GaussianBlur(gray, blur, cv::Size(3, 3), 0);
  cv::Canny(blur, edges, 60, 160);
  std::vector<cv::Vec4i> segs;
  cv::HoughLinesP(edges, segs, 1, CV_PI / 360, 40, opt.min_length_px, 3);
  std::sort(segs.begin(), segs.end(), [](const cv::Vec4i& a, const cv::Vec4i& b) {
    return std::hypot(a[2] - a[0], a[3] - a[1]) > std::hypot(b[2] - b[0], b[3] - b[1]);
  });
  cv::Mat edge_map = edges;
  ImageLines L;
  for (const auto& s : segs) {
    if ((int)L.n_cam.size() >= opt.max_lines) break;
    // Hough quantizes the angle (0.5 deg); refit the segment to its edge pixels for sub-pixel accuracy
    cv::Point2f p0(s[0], s[1]), p1(s[2], s[3]);
    cv::Point2f dir = p1 - p0;
    float len = std::hypot(dir.x, dir.y);
    dir *= 1.f / len;
    cv::Point2f nrm(-dir.y, dir.x);
    std::vector<cv::Point2f> support;
    for (float t = 0; t <= len; t += 1.f)
      for (int o = -2; o <= 2; ++o) {
        cv::Point2f q = p0 + dir * t + nrm * float(o);
        int x = int(std::lround(q.x)), y = int(std::lround(q.y));
        if (x >= 0 && y >= 0 && x < edge_map.cols && y < edge_map.rows && edge_map.at<uchar>(y, x))
          support.emplace_back(float(x), float(y));
      }
    if (support.size() < 0.6 * len) continue;
    cv::Vec4f fl;
    cv::fitLine(support, fl, cv::DIST_HUBER, 0, 0.01, 0.01);
    cv::Point2f d2(fl[0], fl[1]), c2(fl[2], fl[3]);
    float ta = (p0 - c2).dot(d2), tb = (p1 - c2).dot(d2);
    cv::Point2f a2 = c2 + d2 * ta, b2 = c2 + d2 * tb;
    Eigen::Vector2d a = normalizePixel(cam, {double(a2.x), double(a2.y)});
    Eigen::Vector2d b = normalizePixel(cam, {double(b2.x), double(b2.y)});
    Eigen::Vector3d n = Eigen::Vector3d(a.x(), a.y(), 1).cross(Eigen::Vector3d(b.x(), b.y(), 1));
    if (n.norm() < 1e-9) continue;
    L.n_cam.push_back(n.normalized());
    L.ends.push_back({a.x(), a.y(), b.x(), b.y()});
    L.length_px.push_back(std::hypot(s[2] - s[0], s[3] - s[1]));
  }
  return L;
}

std::vector<ImageLines> detectLines(const Dataset& ds, const LineOptions& opt) {
  std::vector<ImageLines> out(ds.frames.size());
  cv::parallel_for_(cv::Range(0, int(ds.frames.size())), [&](const cv::Range& r) {
    for (int i = r.start; i < r.end; ++i) {
      const Frame& f = ds.frames[i];
      cv::Mat gray = cv::imread(ds.root + "/" + f.image_path, cv::IMREAD_GRAYSCALE);
      if (!gray.empty()) out[i] = detectImageLines(gray, ds.cameraOf(f), opt);
    }
  });
  return out;
}

namespace {
Eigen::Vector3d smallestEigvec(const Eigen::Matrix3d& M) {
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(M);
  return es.eigenvectors().col(0).normalized();
}
Eigen::Matrix3d orthonormalize(const Eigen::Matrix3d& D) {
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(D, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
  if (R.determinant() < 0) R.col(2) *= -1;
  return R;
}
}  // namespace

ManhattanFrame estimateManhattan(const std::vector<Eigen::Vector3d>& N, const std::vector<double>& w,
                                 double thresh_deg, unsigned seed) {
  ManhattanFrame mf;
  mf.total = int(N.size());
  if (N.size() < 10) return mf;
  const double thr = std::sin(thresh_deg * M_PI / 180.0);
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> pick(0, int(N.size()) - 1);
  auto score = [&](const Eigen::Vector3d& d) {
    double s = 0;
    for (size_t k = 0; k < N.size(); ++k)
      if (std::abs(N[k].dot(d)) < thr) s += w[k];
    return s;
  };
  // 1) first direction from pairs of normals
  Eigen::Vector3d d1 = Eigen::Vector3d::UnitZ();
  double best = -1;
  for (int it = 0; it < 1500; ++it) {
    Eigen::Vector3d c = N[pick(rng)].cross(N[pick(rng)]);
    if (c.norm() < 0.2) continue;
    c.normalize();
    double s = score(c);
    if (s > best) best = s, d1 = c;
  }
  // 2) second direction orthogonal to the first
  Eigen::Vector3d d2 = d1.unitOrthogonal();
  best = -1;
  for (int it = 0; it < 1500; ++it) {
    const Eigen::Vector3d& n = N[pick(rng)];
    if (std::abs(n.dot(d1)) < thr) continue;  // belongs to d1
    Eigen::Vector3d c = n.cross(d1);
    if (c.norm() < 0.2) continue;
    c.normalize();
    double s = score(c);
    if (s > best) best = s, d2 = c;
  }
  Eigen::Matrix3d D;
  D.col(0) = d1;
  D.col(1) = (d2 - d2.dot(d1) * d1).normalized();
  D.col(2) = D.col(0).cross(D.col(1));
  // 3) joint refinement: assign, re-fit each direction, re-orthonormalize
  for (int it = 0; it < 5; ++it) {
    Eigen::Matrix3d M[3] = {Eigen::Matrix3d::Zero(), Eigen::Matrix3d::Zero(), Eigen::Matrix3d::Zero()};
    int cnt[3] = {0, 0, 0};
    for (size_t k = 0; k < N.size(); ++k) {
      int bi = -1;
      double bv = thr;
      for (int j = 0; j < 3; ++j) {
        double v = std::abs(N[k].dot(D.col(j)));
        if (v < bv) bv = v, bi = j;
      }
      if (bi < 0) continue;
      M[bi] += w[k] * N[k] * N[k].transpose();
      cnt[bi]++;
    }
    Eigen::Matrix3d Dn = D;
    for (int j = 0; j < 3; ++j)
      if (cnt[j] >= 3) {
        Eigen::Vector3d v = smallestEigvec(M[j]);
        Dn.col(j) = v.dot(D.col(j)) < 0 ? -v : v;
      }
    D = orthonormalize(Dn);
  }
  mf.D = D;
  for (size_t k = 0; k < N.size(); ++k)
    for (int j = 0; j < 3; ++j)
      if (std::abs(N[k].dot(D.col(j))) < thr) {
        mf.inliers++;
        break;
      }
  return mf;
}

int assignDirection(const ManhattanFrame& mf, const Eigen::Vector3d& n, double thresh_deg) {
  const double thr = std::sin(thresh_deg * M_PI / 180.0);
  int bi = -1;
  double bv = thr;
  int count_close = 0;
  for (int j = 0; j < 3; ++j) {
    double v = std::abs(n.dot(mf.D.col(j)));
    if (v < thr) count_close++;
    if (v < bv) bv = v, bi = j;
  }
  // a normal orthogonal to two directions is ambiguous (line through a vanishing point pair): skip
  return count_close == 1 ? bi : -1;
}

}  // namespace karstos
