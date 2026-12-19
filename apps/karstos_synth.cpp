// Generate a synthetic multi-camera warehouse dataset with ground truth.
#include <cstdio>

#include "args.hpp"
#include "karstos/synth.hpp"

int main(int argc, char** argv) {
  Args a(argc, argv);
  if (a.has("help") || !a.has("out")) {
    std::printf(
        "usage: karstos_synth --out DIR [--cameras 3] [--cctv 0] [--aisles 2] [--bays 6] [--levels 3]\n"
        "                     [--step 0.5] [--drift 0.01] [--width 640 --height 480] [--seed 7]\n");
    return a.has("help") ? 0 : 1;
  }
  karstos::SynthParams p;
  p.moving_cameras = a.i("cameras", p.moving_cameras);
  p.fixed_cameras = a.i("cctv", p.fixed_cameras);
  p.aisles = a.i("aisles", p.aisles);
  p.bays = a.i("bays", p.bays);
  p.levels = a.i("levels", p.levels);
  p.step = a.f("step", p.step);
  p.prior_drift = a.f("drift", p.prior_drift);
  p.width = a.i("width", p.width);
  p.height = a.i("height", p.height);
  p.seed = unsigned(a.i("seed", int(p.seed)));
  int n = karstos::generateSynthWarehouse(p, a.str("out"));
  std::printf("wrote %d frames from %d moving + %d fixed cameras to %s\n", n, p.moving_cameras, p.fixed_cameras,
              a.str("out").c_str());
  return 0;
}
