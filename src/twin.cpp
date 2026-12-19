#include "karstos/twin.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "karstos/dataset.hpp"

namespace karstos {
namespace {

const cv::Scalar kCamColors[] = {{60, 60, 255}, {60, 200, 60}, {255, 140, 40}, {0, 200, 255},
                                 {200, 60, 200}, {255, 255, 0}, {128, 128, 255}};

double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  size_t k = std::min(v.size() - 1, size_t(p * (v.size() - 1)));
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

std::vector<double> peaks1D(const std::vector<double>& vals, double lo, double hi, double bin, double min_sep,
                            double rel_thresh) {
  int nb = std::max(1, int((hi - lo) / bin));
  std::vector<double> h(nb, 0), s(nb, 0);
  for (double v : vals) {
    int b = int((v - lo) / bin);
    if (b >= 0 && b < nb) h[b] += 1;
  }
  const double k[5] = {1, 2, 3, 2, 1};
  for (int i = 0; i < nb; ++i)
    for (int j = -2; j <= 2; ++j)
      if (i + j >= 0 && i + j < nb) s[i] += k[j + 2] * h[i + j];
  double mx = *std::max_element(s.begin(), s.end());
  std::vector<std::pair<double, int>> cand;
  for (int i = 1; i + 1 < nb; ++i)
    if (s[i] >= s[i - 1] && s[i] >= s[i + 1] && s[i] > rel_thresh * mx) cand.push_back({s[i], i});
  std::sort(cand.rbegin(), cand.rend());
  std::vector<double> out;
  for (auto [val, i] : cand) {
    double c = lo + (i + 0.5) * bin;
    bool ok = true;
    for (double o : out)
      if (std::abs(o - c) < min_sep) ok = false;
    if (ok) out.push_back(c);
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace

std::vector<Eigen::Vector3d> validPoints(const Reconstruction& rec, const std::vector<uint8_t>* keep) {
  std::vector<Eigen::Vector3d> pts;
  for (size_t i = 0; i < rec.points.size(); ++i)
    if (rec.points[i].valid && (!keep || (*keep)[i])) pts.push_back(rec.points[i].X);
  return pts;
}

RackModel analyzeRacks(const std::vector<Eigen::Vector3d>& pts, double min_sep, double floor_cut) {
  RackModel rm;
  if (pts.size() < 100) return rm;
  std::vector<double> xs, ys, zs;
  for (const auto& p : pts) {
    xs.push_back(p.x());
    ys.push_back(p.y());
    zs.push_back(p.z());
  }
  double y0 = percentile(ys, 0.01), y1 = percentile(ys, 0.99);
  double z1 = percentile(zs, 0.99);
  rm.x_min = percentile(xs, 0.05);
  rm.x_max = percentile(xs, 0.95);
  // rack faces: vertical structure above the floor piles up at a few across-aisle positions
  std::vector<double> yv;
  for (const auto& p : pts)
    if (p.z() > floor_cut && p.z() < z1) yv.push_back(p.y());
  rm.faces_y = peaks1D(yv, y0, y1, min_sep / 16, min_sep, 0.25);
  // aisles: gaps between consecutive candidate faces that are (nearly) empty
  std::vector<double> cand = rm.faces_y, faces;
  for (size_t i = 0; i + 1 < cand.size(); ++i) {
    double a = cand[i], b = cand[i + 1];
    int inside = 0;
    for (double y : yv)
      if (y > a + 0.2 * (b - a) && y < b - 0.2 * (b - a)) inside++;
    if (inside < 0.02 * yv.size() && (b - a) > 1.5 * min_sep) {
      rm.aisles_y.push_back(0.5 * (a + b));
      faces.push_back(a);
      faces.push_back(b);
    }
  }
  if (!faces.empty()) rm.faces_y = faces;  // keep only aisle-facing faces
  // storage levels: the empty band between box tops and the next beam shows up as a valley in the
  // height histogram of face points; the level surface is where density rises again above it
  std::vector<double> zv;
  for (const auto& p : pts)
    for (double f : rm.faces_y)
      if (std::abs(p.y() - f) < 0.5 * min_sep) {
        zv.push_back(p.z());
        break;
      }
  if (zv.size() > 200) {
    const double bin = min_sep / 16, lo = percentile(zv, 0.005), hi = percentile(zv, 0.995);
    int nb = std::max(8, int((hi - lo) / bin));
    std::vector<double> h(nb, 0), sm(nb, 0);
    for (double z : zv) {
      int b = int((z - lo) / bin);
      if (b >= 0 && b < nb) h[b]++;
    }
    for (int i = 0; i < nb; ++i)
      for (int j = -2; j <= 2; ++j)
        if (i + j >= 0 && i + j < nb) sm[i] += (3 - std::abs(j)) * h[i + j];
    double mx = *std::max_element(sm.begin(), sm.end());
    rm.levels_z.push_back(lo);  // ground level
    int i = 0;
    while (i < nb) {
      // descend into a valley
      if (sm[i] < 0.15 * mx && i > 0) {
        int v = i;
        while (v + 1 < nb && sm[v + 1] <= sm[v]) v++;
        int pk = v, reach = std::min(nb - 1, v + int(1.2 * min_sep / bin));
        for (int k = v; k <= reach; ++k)
          if (sm[k] > sm[pk]) pk = k;
        double thr = sm[v] + 0.15 * (sm[pk] - sm[v]);
        int r = v;
        while (r < pk && sm[r] < thr) r++;
        double z = lo + r * bin;
        if (sm[pk] > 0.08 * mx && sm[pk] > 4 * sm[v] && z - rm.levels_z.back() > min_sep) rm.levels_z.push_back(z);
        i = pk + 1;
        continue;
      }
      i++;
    }
  }
  return rm;
}

void exportPly(const std::string& path, const SfmResult& res, const Dataset& ds, const std::vector<uint8_t>* keep) {
  const auto& rec = res.rec;
  std::ofstream out(path);
  int npts = int(validPoints(rec, keep).size()), ncam = rec.numRegistered();
  out << "ply\nformat ascii 1.0\nelement vertex " << npts + ncam
      << "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty "
         "uchar blue\nend_header\n";
  for (size_t i = 0; i < rec.points.size(); ++i) {
    const Point3D& P = rec.points[i];
    if (P.valid && (!keep || (*keep)[i]))
      out << float(P.X.x()) << ' ' << float(P.X.y()) << ' ' << float(P.X.z()) << ' ' << int(P.color[2]) << ' '
          << int(P.color[1]) << ' ' << int(P.color[0]) << '\n';
  }
  for (int img : rec.reg_order) {
    Eigen::Vector3d C = rec.poses[img].center();
    cv::Scalar c = kCamColors[ds.frames[img].cam_index % 7];
    out << float(C.x()) << ' ' << float(C.y()) << ' ' << float(C.z()) << ' ' << int(c[2]) << ' ' << int(c[1]) << ' '
        << int(c[0]) << '\n';
  }
}

void exportPoses(const std::string& path, const SfmResult& res, const Dataset& ds) {
  std::vector<PoseRecord> recs;
  for (size_t i = 0; i < ds.frames.size(); ++i) {
    if (!res.rec.registered[i]) continue;
    const Frame& f = ds.frames[i];
    recs.push_back({f.id, f.camera_id, f.timestamp, f.image_path, res.rec.poses[i]});
  }
  std::sort(recs.begin(), recs.end(), [](auto& a, auto& b) { return a.frame_id < b.frame_id; });
  savePosesCsv(path, recs);
}

void exportViews(const std::string& prefix, const SfmResult& res, const Dataset& ds, const RackModel& racks,
                 const std::vector<uint8_t>* keep) {
  auto pts = validPoints(res.rec, keep);
  if (pts.empty()) return;
  std::vector<double> xs, ys, zs;
  for (auto& p : pts) xs.push_back(p.x()), ys.push_back(p.y()), zs.push_back(p.z());
  for (int img : res.rec.reg_order) {
    auto C = res.rec.poses[img].center();
    xs.push_back(C.x()), ys.push_back(C.y());
  }
  double x0 = percentile(xs, 0.005), x1 = percentile(xs, 0.995), y0 = percentile(ys, 0.005),
         y1 = percentile(ys, 0.995), z0 = percentile(zs, 0.005), z1 = percentile(zs, 0.995);
  auto draw = [&](const std::string& file, bool top) {
    double a0 = x0, a1 = x1, b0 = top ? y0 : z0, b1 = top ? y1 : z1;
    double pad = 0.05 * std::max(a1 - a0, b1 - b0);
    a0 -= pad, a1 += pad, b0 -= pad, b1 += pad;
    double s = 1100.0 / std::max(a1 - a0, b1 - b0);
    int W = int((a1 - a0) * s) + 1, H = int((b1 - b0) * s) + 1;
    cv::Mat img(H, W, CV_8UC3, cv::Scalar(25, 25, 25));
    auto px = [&](double a, double b) { return cv::Point(int((a - a0) * s), int(H - 1 - (b - b0) * s)); };
    cv::Mat val(1, 1, CV_8U), col;
    // depth-sorted so the upper structure stays visible in the top view
    std::vector<size_t> order(pts.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(),
              [&](size_t i, size_t j) { return top ? pts[i].z() < pts[j].z() : pts[i].y() > pts[j].y(); });
    for (size_t i : order) {
      const auto& p = pts[i];
      double t = std::clamp((p.z() - z0) / std::max(1e-9, z1 - z0), 0.0, 1.0);
      val.at<uchar>(0) = uchar(t * 255);
      cv::applyColorMap(val, col, cv::COLORMAP_TURBO);
      cv::Vec3b c = col.at<cv::Vec3b>(0);
      cv::circle(img, px(p.x(), top ? p.y() : p.z()), 1, cv::Scalar(c[0], c[1], c[2]), cv::FILLED);
    }
    if (top) {
      for (double f : racks.faces_y)
        cv::line(img, px(racks.x_min, f), px(racks.x_max, f), cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
      for (double a : racks.aisles_y)
        cv::line(img, px(racks.x_min, a), px(racks.x_max, a), cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
    } else {
      for (double l : racks.levels_z)
        cv::line(img, px(a0, l), px(a1, l), cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
    for (int k : res.rec.reg_order) {
      auto C = res.rec.poses[k].center();
      cv::circle(img, px(C.x(), top ? C.y() : C.z()), 3, kCamColors[ds.frames[k].cam_index % 7], cv::FILLED,
                 cv::LINE_AA);
    }
    std::string title = top ? "Karstos digital twin - top view (X along aisle)" : "side view (X vs Z)";
    cv::putText(img, title, {12, 26}, cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(235, 235, 235), 1, cv::LINE_AA);
    int ly = 50;
    for (size_t c = 0; c < ds.cameras.size(); ++c, ly += 22) {
      cv::circle(img, {20, ly - 5}, 6, kCamColors[c % 7], cv::FILLED, cv::LINE_AA);
      int n = 0, tot = 0;
      for (size_t i = 0; i < ds.frames.size(); ++i)
        if (ds.frames[i].cam_index == int(c)) tot++, n += res.rec.registered[i];
      std::string label = ds.cameras[c].id + "  " + std::to_string(n) + "/" + std::to_string(tot) + " frames";
      cv::putText(img, label, {34, ly}, cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(220, 220, 220), 1, cv::LINE_AA);
    }
    cv::imwrite(file, img);
  };
  draw(prefix + "_topdown.png", true);
  draw(prefix + "_side.png", false);
}

void exportTwinYaml(const std::string& path, const SfmResult& res, const Dataset& ds, const RackModel& racks) {
  cv::FileStorage fs(path, cv::FileStorage::WRITE);
  fs << "frame" << res.frame_note;
  fs << "frames_total" << int(ds.frames.size()) << "frames_registered" << res.rec.numRegistered();
  fs << "points" << res.rec.numPoints() << "mean_reprojection_px" << res.mean_reproj_px;
  fs << "manhattan" << res.rec.has_manhattan << "metric_prior_aligned" << res.rec.prior_aligned;
  fs << "timing_s" << "{" << "features" << res.seconds_features << "matching" << res.seconds_matching << "mapping"
     << res.seconds_mapping << "}";
  fs << "racks" << "{" << "faces_y" << racks.faces_y << "aisles_y" << racks.aisles_y << "levels_z" << racks.levels_z
     << "x_min" << racks.x_min << "x_max" << racks.x_max << "}";
  fs << "cameras" << "[";
  for (size_t c = 0; c < ds.cameras.size(); ++c) {
    int n = 0, tot = 0;
    for (size_t i = 0; i < ds.frames.size(); ++i)
      if (ds.frames[i].cam_index == int(c)) tot++, n += res.rec.registered[i];
    fs << "{" << "id" << ds.cameras[c].id << "registered" << n << "total" << tot << "}";
  }
  fs << "]";
}

}  // namespace karstos
