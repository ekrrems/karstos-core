#include "karstos/sfm.hpp"

#include <chrono>
#include <cstdio>

#include "mapper.hpp"

namespace karstos {
namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

}  // namespace

SfmResult runSfm(const Dataset& ds, const SfmOptions& opt) {
  SfmResult res;
  auto t0 = Clock::now();
  res.feats = extractFeatures(ds, opt.features);
  if (opt.use_manhattan) res.lines = detectLines(ds, opt.lines);
  res.seconds_features = since(t0);
  if (opt.verbose) std::printf("[features] %zu frames in %.1fs\n", ds.frames.size(), res.seconds_features);

  t0 = Clock::now();
  auto pairs = selectPairs(ds, opt.features);
  auto matches = matchPairs(ds, res.feats, pairs, opt.features);
  res.tracks = buildTracks(res.feats, matches);
  res.num_pairs = int(matches.size());
  res.seconds_matching = since(t0);
  if (opt.verbose)
    std::printf("[matching] %zu candidate pairs -> %zu verified, %zu tracks in %.1fs\n", pairs.size(), matches.size(),
                res.tracks.size(), res.seconds_matching);

  t0 = Clock::now();
  detail::Mapper m(ds, opt, res);
  m.run(matches);
  res.seconds_mapping = since(t0);
  res.mean_reproj_px = meanReprojectionError(m.ctx, res.rec);
  if (opt.verbose) std::printf("[mapping] %.1fs, mean reprojection %.2f px\n", res.seconds_mapping, res.mean_reproj_px);
  return res;
}

}  // namespace karstos
