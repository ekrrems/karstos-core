#include "karstos/report.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

#include "karstos/clean.hpp"
#include "karstos/dataset.hpp"
#include "karstos/eval.hpp"
#include "karstos/twin.hpp"

namespace fs = std::filesystem;

namespace karstos {

std::vector<DensePoint> exportAll(const std::string& out, const SfmResult& res, const Dataset& ds,
                                  const std::string& data_dir, const ExportOptions& opt) {
  const bool clean = opt.clean;
  const bool metric = res.rec.prior_aligned;
  auto pts = validPoints(res.rec);
  // without priors the scale is arbitrary: express separations relative to camera height spread
  double unit = 1.0;
  if (!metric) {
    double zc = 0;
    for (int img : res.rec.reg_order) zc += res.rec.poses[img].center().z();
    unit = std::max(1e-6, zc / res.rec.numRegistered() / 1.5);  // assume ~1.5 m handheld height
  }
  RackModel racks = analyzeRacks(pts, 0.8 * unit, 0.25 * unit);

  exportPoses(out + "/poses.csv", res, ds);
  std::vector<uint8_t> trusted;
  if (clean) {
    trusted = trustedPoints(res, ds, {}, unit);
    exportPly(out + "/twin_points_all.ply", res, ds);
  }
  const std::vector<uint8_t>* keep = clean ? &trusted : nullptr;
  exportPly(out + "/twin_points.ply", res, ds, keep);
  exportViews(out + "/twin", res, ds, racks, keep);
  std::vector<DensePoint> dense;
  if (opt.dense) {
    Dataset images = ds;
    images.root = data_dir;
    dense = densifyPlanes(res, images);
    if (!dense.empty()) exportDensePly(out + "/twin_dense.ply", dense);
  }
  exportTwinYaml(out + "/twin.yaml", res, ds, racks);

  std::ofstream rep(out + "/report.txt");
  auto both = [&](const char* fmt, auto... v) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), fmt, v...);
    std::printf("%s", buf);
    rep << buf;
  };
  both("%s", "\n=== Karstos twin report ===\n");
  both("frame: %s\n", res.frame_note.c_str());
  both("registered %d/%zu frames, %d points, mean reprojection %.2f px\n", res.rec.numRegistered(), ds.frames.size(),
       res.rec.numPoints(), res.mean_reproj_px);
  if (clean)
    both("outlier removal: %zu points kept, %zu left out\n", validPoints(res.rec, keep).size(),
         size_t(res.rec.numPoints()) - validPoints(res.rec, keep).size());
  if (opt.dense) both("dense model: %zu points on planes\n", dense.size());
  both("manhattan constraint: %s, VIO priors: %s\n", res.rec.has_manhattan ? "on" : "off",
       res.rec.prior_aligned ? "aligned (metric)" : "off");
  both("rack faces: %zu, aisles: %zu, levels: %zu\n", racks.faces_y.size(), racks.aisles_y.size(),
       racks.levels_z.size());
  both("time: features %.1fs, matching %.1fs, mapping %.1fs\n", res.seconds_features, res.seconds_matching,
       res.seconds_mapping);

  const std::string gt_path = data_dir + "/gt_poses.csv";
  if (fs::exists(gt_path)) {
    auto gt = loadPosesCsv(gt_path);
    auto est = loadPosesCsv(out + "/poses.csv");
    PoseEval e = evaluatePoses(est, gt, true);
    both("%s", "\n--- ground truth check ---\n");
    both("camera position error (ATE, sim3-aligned): RMSE %.3f m, median %.3f m, max %.3f m over %d frames\n",
         e.ate_rmse, e.ate_median, e.ate_max, e.n);
    both("camera rotation error: mean %.2f deg, max %.2f deg\n", e.rot_mean_deg, e.rot_max_deg);
    if (metric) {
      PoseEval m = evaluatePoses(est, gt, false);
      both("metric check (rigid only, no rescale): RMSE %.3f m, median %.3f m, sim3 scale would be %.3f\n", m.ate_rmse,
           m.ate_median, e.scale);
      both("raw VIO prior alone: RMSE %.3f m\n", priorRmse(ds, gt));
    }
    // racks measured in the GT frame
    std::vector<Eigen::Vector3d> gpts;
    for (auto& p : pts) gpts.push_back(e.est_to_gt.apply(p));
    RackModel grm = analyzeRacks(gpts, 0.8, 0.25);
    RackEval re = evaluateRacks(grm, data_dir + "/racks_gt.yaml");
    if (re.gt_faces)
      both("rack faces found: %d/%d (mean error %.3f m), storage levels found: %d/%d\n", re.found_faces, re.gt_faces,
           re.face_err_mean, re.found_levels, re.gt_levels);
  }
  return dense;
}

}  // namespace karstos
