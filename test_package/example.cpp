// Consumer smoke test: link the packaged library and run one geometry routine.
#include <cstdio>

#include "karstos/geometry.hpp"

int main() {
  std::vector<Eigen::Vector3d> a{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, b;
  for (auto& p : a) b.push_back(2.0 * p + Eigen::Vector3d(1, 2, 3));
  karstos::Sim3 T = karstos::umeyama(a, b, true);
  std::printf("karstos-core package works: scale %.3f\n", T.s);
  return (T.s > 1.99 && T.s < 2.01) ? 0 : 1;
}
