// Build the warehouse digital twin from a multi-camera dataset.
#include <cstdio>
#include <filesystem>

#include "args.hpp"
#include "karstos/dataset.hpp"
#include "karstos/focal.hpp"
#include "karstos/report.hpp"
#include "karstos/sfm.hpp"

namespace fs = std::filesystem;
using namespace karstos;

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (a.has("help") || !a.has("data") || !a.has("out")) {
    std::printf(
        "usage: karstos_map --data DATASET_DIR --out OUT_DIR [options]\n"
        "  --no-manhattan        disable the vanishing-point / line rotation constraint\n"
        "  --no-priors           ignore VIO/ARKit pose priors in frames.csv\n"
        "  --prior-sigma 0.15    prior std dev in meters\n"
        "  --manhattan-weight 0.5  strength of the line/vanishing-point residual\n"
        "  --features 1500       SIFT features per image\n"
        "  --window 1.6          match frames within this many seconds\n"
        "  --exhaustive          match all image pairs (unordered photos)\n"
        "  --clean               leave untrusted points out of twin_points.ply (all: twin_points_all.ply)\n"
        "  --dense               also write twin_dense.ply: racks and boxes filled in as planes\n"
        "  --auto-focal          estimate each camera's focal length from the building's lines (uncalibrated video)\n"
        "  --quiet\n");
    return a.has("help") ? 0 : 1;
  }
  const std::string out = a.str("out");
  fs::create_directories(out);
  Dataset ds = loadDataset(a.str("data"));
  std::printf("dataset: %zu frames, %zu cameras\n", ds.frames.size(), ds.cameras.size());

  if (a.has("auto-focal")) {
    const std::vector<CameraModel> before = ds.cameras;
    const std::vector<FocalEstimate> est = calibrateFocals(ds);
    for (size_t c = 0; c < est.size(); ++c) {
      if (est[c].reliable)
        std::printf("focal length %s: %.1f -> %.1f px (from %d images)\n", ds.cameras[c].id.c_str(), before[c].fx,
                    ds.cameras[c].fx, est[c].images);
      else
        std::printf("focal length %s: kept %.1f px, no reliable estimate (%d usable images)\n",
                    ds.cameras[c].id.c_str(), before[c].fx, est[c].images);
    }
  }

  SfmOptions opt;
  opt.use_manhattan = !a.has("no-manhattan");
  opt.use_priors = !a.has("no-priors");
  opt.ba.prior_sigma = a.f("prior-sigma", opt.ba.prior_sigma);
  opt.ba.manhattan_weight = a.f("manhattan-weight", opt.ba.manhattan_weight);
  opt.features.max_features = a.i("features", opt.features.max_features);
  opt.features.pair_window_s = a.f("window", opt.features.pair_window_s);
  opt.features.exhaustive = a.has("exhaustive");
  opt.verbose = !a.has("quiet");

  SfmResult res = runSfm(ds, opt);
  if (res.rec.numRegistered() < 2) {
    std::printf("reconstruction failed\n");
    return 2;
  }
  exportAll(out, res, ds, a.str("data"), {a.has("clean"), a.has("dense")});
  std::printf("\noutputs in %s: poses.csv twin_points.ply twin_topdown.png twin_side.png twin.yaml report.txt\n",
              out.c_str());
  return 0;
}
