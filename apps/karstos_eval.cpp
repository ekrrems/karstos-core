// Compare an estimated trajectory with ground truth (both in the Karstos poses.csv format).
#include <cstdio>

#include "args.hpp"
#include "karstos/eval.hpp"

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (!a.has("gt") || !a.has("est")) {
    std::printf("usage: karstos_eval --gt gt_poses.csv --est poses.csv [--rigid]\n");
    return 1;
  }
  auto gt = karstos::loadPosesCsv(a.str("gt"));
  auto est = karstos::loadPosesCsv(a.str("est"));
  auto e = karstos::evaluatePoses(est, gt, !a.has("rigid"));
  std::printf("frames %d  ATE RMSE %.4f  max %.4f  rot mean %.3f deg  max %.3f deg  scale %.4f\n", e.n, e.ate_rmse,
              e.ate_max, e.rot_mean_deg, e.rot_max_deg, e.scale);
  return 0;
}
