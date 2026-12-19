#include "karstos/explore.hpp"

#include <algorithm>
#include <cmath>
#include <queue>

namespace karstos {
namespace {
constexpr int kRays = 90;  // headings tested around a candidate viewpoint
double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }
}  // namespace

Explorer::Explorer(const Eigen::Vector2d& start, const ExploreOptions& opt)
    : opt_(opt), n_(int(2 * opt.half_extent / opt.cell)), org_(start.array() - opt.half_extent) {
  grid_.assign(size_t(n_) * n_, kUnknown);
  looked_.assign(grid_.size(), 0);
  stamp_.assign(grid_.size(), 0);
  count_.assign(grid_.size(), 0);
  edge_.assign(grid_.size(), 0);
  scanned_.assign(grid_.size(), 0);
}

bool Explorer::index(const Eigen::Vector2d& p, int& x, int& y) const {
  x = int(std::floor((p.x() - org_.x()) / opt_.cell));
  y = int(std::floor((p.y() - org_.y()) / opt_.cell));
  return x >= 0 && y >= 0 && x < n_ && y < n_;
}

Explorer::Cell Explorer::at(const Eigen::Vector2d& p) const {
  int x, y;
  return index(p, x, y) ? at(x, y) : kUnknown;
}

// Visit the cells along a ray; stops at the range, the grid border or when visit returns false.
template <typename F>
void Explorer::cast(const Eigen::Vector2d& p, double yaw, double range, F&& visit) const {
  const double step = 0.5 * opt_.cell;
  const Eigen::Vector2d d(std::cos(yaw) * step, std::sin(yaw) * step);
  Eigen::Vector2d q = p;
  int last = -1;
  for (double s = 0; s <= range; s += step, q += d) {
    int x, y;
    if (!index(q, x, y)) return;
    const int c = y * n_ + x;
    if (c == last) continue;
    last = c;
    if (!visit(c, s)) return;
  }
}

void Explorer::update(const ExploreInput& in) {
  std::fill(grid_.begin(), grid_.end(), uint8_t(kUnknown));
  std::fill(looked_.begin(), looked_.end(), uint8_t(0));
  std::fill(scanned_.begin(), scanned_.end(), uint8_t(0));
  std::fill(count_.begin(), count_.end(), uint8_t(0));
  int x, y;
  auto walk = [&](const ExploreInput::Ray& ray, auto&& visit) {
    const Eigen::Vector3d d = ray.to - ray.from;
    const double full = d.head<2>().norm(), len = std::min(full - opt_.cell, 8.0);
    if (len > 0)
      cast(ray.from.head<2>(), std::atan2(d.y(), d.x()), len,
           [&](int c, double s) { return visit(c, ray.from.z() + d.z() * s / full); });
  };
  auto heightBit = [](double z) { return uint32_t(1) << std::clamp(int(z / 0.2), 0, 31); };
  // solids: at least two mapped points in the cell, and few sightlines passing through at the height of
  // those points. Bad points in an aisle get cleared; a beam seen over and under stays.
  std::vector<uint32_t> heights(grid_.size(), 0);
  for (const auto& p : in.solids)
    if (index(p.head<2>(), x, y)) {
      const int c = y * n_ + x;
      if (count_[c] < 255) count_[c]++;
      heights[c] |= heightBit(p.z());
    }
  std::vector<uint16_t> crossed(grid_.size(), 0);
  for (const auto& ray : in.rays)
    walk(ray, [&](int c, double z) {
      if ((heights[c] & heightBit(z)) && crossed[c] < 65535) crossed[c]++;
      return true;
    });
  for (size_t c = 0; c < count_.size(); ++c)
    if (count_[c] >= 2 && crossed[c] <= 10 * count_[c]) grid_[c] = kSolid;
  // sparse points leave holes in walls: close gaps the body could not pass through anyway
  const int gap = int(2 * opt_.body_radius / opt_.cell);
  const std::vector<uint8_t> mapped = grid_;
  for (int cy = gap + 1; cy < n_ - gap - 1; ++cy)
    for (int cx = gap + 1; cx < n_ - gap - 1; ++cx) {
      const int c = cy * n_ + cx;
      if (mapped[c] != kSolid) continue;
      for (int step : {1, n_, n_ + 1, n_ - 1})
        for (int k = 2; k <= gap + 1; ++k)
          if (mapped[c + k * step] == kSolid) {
            for (int i = 1; i < k; ++i) grid_[c + i * step] = kSolid;
            break;
          }
    }
  const int r = int(std::ceil(0.25 / opt_.cell));
  for (const auto& v : in.views)
    if (index(v.pos, x, y))
      for (int j = -r; j <= r; ++j)
        for (int i = -r; i <= r; ++i)
          if (x + i >= 0 && y + j >= 0 && x + i < n_ && y + j < n_ && std::hypot(i, j) * opt_.cell <= 0.25)
            grid_[(y + j) * n_ + x + i] = kFree;  // the phone was here
  for (const auto& b : in.bumps)  // a short piece of wall across the direction of travel
    for (double s = -0.3; s <= 0.31; s += 0.1)
      if (index(b.pos + s * Eigen::Vector2d(-std::sin(b.yaw), std::cos(b.yaw)), x, y)) grid_[y * n_ + x] = kSolid;

  std::fill(crossed.begin(), crossed.end(), uint16_t(0));
  for (const auto& ray : in.rays)
    walk(ray, [&](int c, double) {
      if (grid_[c] == kSolid) return false;
      if (crossed[c] < 65535) crossed[c]++;
      return true;
    });
  for (size_t c = 0; c < crossed.size(); ++c)
    if (crossed[c] >= 2) grid_[c] = kFree;  // one ray alone may belong to a bad point
  const double deg = M_PI / 180;
  auto look = [&](const ExploreInput::View& v, double solid_range, int tilt_bits) {
    const double fov = opt_.fov_deg * M_PI / 180;
    ++stamp_id_;
    for (int k = 0; k <= 40; ++k)
      cast(v.pos, v.yaw - fov / 2 + fov * k / 40, opt_.look_range, [&](int c, double s) {
        const bool solid = grid_[c] == kSolid;
        if (stamp_[c] != stamp_id_ && (!solid || s <= solid_range)) {
          stamp_[c] = stamp_id_;
          if (looked_[c] < 255) looked_[c]++;
          if (solid) scanned_[c] |= uint8_t(tilt_bits);
        }
        return !solid;
      });
  };
  for (const auto& v : in.views) look(v, opt_.scan_range, (v.pitch < 10 * deg ? 1 : 0) | (v.pitch > 20 * deg ? 2 : 0));
  // fill pinholes between rays: looked at several times and mostly surrounded by open space
  const std::vector<uint8_t> before = grid_;
  for (int cy = 1; cy < n_ - 1; ++cy)
    for (int cx = 1; cx < n_ - 1; ++cx) {
      const int c = cy * n_ + cx;
      if (before[c] != kUnknown || looked_[c] < 3) continue;
      int open = 0;
      for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) open += before[c + j * n_ + i] == kFree;
      if (open >= 4) grid_[c] = kFree;
    }
  for (const auto& v : in.given_up) look(v, opt_.scan_range, 3);
  edge_ = nearSolid(opt_.body_radius);
}

std::vector<uint8_t> Explorer::nearSolid(double radius) const {
  std::vector<uint8_t> m(grid_.size(), 0);
  const int r = int(std::ceil(radius / opt_.cell));
  for (int y = r; y < n_ - r; ++y)
    for (int x = r; x < n_ - r; ++x)
      if (grid_[y * n_ + x] == kSolid)
        for (int j = -r; j <= r; ++j)
          for (int i = -r; i <= r; ++i)
            if (std::hypot(i, j) * opt_.cell <= radius) m[(y + j) * n_ + x + i] = 1;
  return m;
}

double Explorer::seenArea() const {
  size_t k = 0;
  for (size_t c = 0; c < grid_.size(); ++c) k += grid_[c] == kFree && looked_[c];
  return double(k) * opt_.cell * opt_.cell;
}

void Explorer::rayGains(const Eigen::Vector2d& p, std::vector<double>& gains) {
  gains.assign(kRays, 0);
  ++stamp_id_;
  for (int k = 0; k < kRays; ++k)
    cast(p, 2 * M_PI * k / kRays, opt_.look_range, [&](int c, double s) {
      const bool solid = grid_[c] == kSolid;
      // unmapped space right beside a wall is a hole in the sparse wall, not a way through
      if (grid_[c] == kUnknown && edge_[c]) return false;
      if (!done(c) && stamp_[c] != stamp_id_) {
        if (!solid) gains[k] += 1;
        if (solid && s <= opt_.scan_range)
          gains[k] += 1 + opt_.solid_gain * std::min(1.0, double(count_[c]) / opt_.dense_points);
        stamp_[c] = stamp_id_;
      }
      return !solid;
    });
}

double Explorer::bestView(const Eigen::Vector2d& p, double prefer_yaw, double turn_cost, double& yaw) {
  std::vector<double> g;
  rayGains(p, g);
  const int half = int(opt_.fov_deg / 360 * kRays / 2);
  double best = -1e9, gain = 0;
  for (int k = 0; k < kRays; ++k) {
    double s = 0;
    for (int j = -half; j <= half; ++j) s += g[(k + j + kRays) % kRays];
    const double h = 2 * M_PI * k / kRays;
    const double score = s - turn_cost * std::abs(wrap(h - prefer_yaw));
    if (score > best) best = score, gain = s, yaw = wrap(h);
  }
  return gain;
}

double Explorer::gainAt(const Eigen::Vector2d& p, double yaw) {
  std::vector<double> g;
  rayGains(p, g);
  double s = 0;
  for (int k = 0; k < kRays; ++k)
    if (std::abs(wrap(2 * M_PI * k / kRays - yaw)) <= opt_.fov_deg * M_PI / 360) s += g[k];
  return s;
}

ExplorePlan Explorer::plan(const Eigen::Vector2d& pos, double yaw) {
  ExplorePlan out;
  int sx, sy;
  if (!index(pos, sx, sy)) return out;
  auto center = [&](int c) {
    return Eigen::Vector2d(org_.x() + (c % n_ + 0.5) * opt_.cell, org_.y() + (c / n_ + 0.5) * opt_.cell);
  };
  const std::vector<uint8_t> tight = nearSolid(opt_.clearance);
  std::vector<uint8_t> closed = edge_;  // cells the body cannot enter
  auto open = [&](int c) {
    if (grid_[c] != kFree) return false;
    return !closed[c] || (center(c) - pos).norm() < 0.5;  // always allow backing out of a tight spot
  };

  // walking distance to every reachable cell
  std::vector<float> dist(grid_.size(), 1e9f);
  std::vector<int> prev(grid_.size(), -1);
  using Node = std::pair<float, int>;
  std::priority_queue<Node, std::vector<Node>, std::greater<Node>> pq;
  const int s0 = sy * n_ + sx;
  dist[s0] = 0;
  pq.push({0.f, s0});
  std::vector<int> reach;
  auto flood = [&] {
    while (!pq.empty()) {
      auto [d, c] = pq.top();
      pq.pop();
      if (d > dist[c]) continue;
      reach.push_back(c);
      const int x = c % n_, y = c / n_;
      if (x < 1 || y < 1 || x >= n_ - 1 || y >= n_ - 1) continue;
      for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
          const int e = c + j * n_ + i;
          if (e == c || !open(e)) continue;
          if (i && j && (!open(c + i) || !open(c + j * n_))) continue;  // no corner cutting
          const float nd = d + float(std::hypot(i, j) * opt_.cell * (tight[e] ? 2.5 : 1.0));
          if (nd < dist[e]) {
            dist[e] = nd;
            prev[e] = c;
            pq.push({nd, e});
          }
        }
    }
  };
  flood();
  // boxed in by bump marks or bad points: squeeze through narrower gaps rather than calling it finished
  const size_t open_cells = size_t(std::count(grid_.begin(), grid_.end(), uint8_t(kFree)));
  for (double radius : {0.2, 0.0}) {
    if (reach.size() > open_cells / 3) break;
    closed = nearSolid(radius);
    std::fill(dist.begin(), dist.end(), 1e9f);
    std::fill(prev.begin(), prev.end(), -1);
    reach.clear();
    dist[s0] = 0;
    pq.push({0.f, s0});
    flood();
  }

  // keep going to the current target while it is still worth it, to avoid dithering
  int goal = -1;
  int tx, ty;
  if (has_target_ && index(target_.pos, tx, ty) && dist[ty * n_ + tx] < 1e8) {
    const double g = gainAt(target_.pos, target_.yaw);
    if (g >= opt_.min_gain) goal = ty * n_ + tx, out.gain = g;
  }
  if (goal < 0) {
    double best = 0;
    for (int c : reach) {
      const int x = c % n_, y = c / n_;
      if (c != s0 && (x % 2 || y % 2)) continue;
      double h = 0;
      const double g = bestView(center(c), yaw, 1.0, h);
      if (g < opt_.min_gain) continue;
      const double score = g / (1.5 + dist[c] + 0.4 * std::abs(wrap(h - yaw)));
      if (score > best && g >= opt_.min_rate * dist[c]) best = score, goal = c, out.gain = g, target_ = {center(c), h};
    }
  }
  has_target_ = goal >= 0;
  if (goal < 0) return out;

  out.found = true;
  out.target = target_;
  for (int c = goal; c >= 0 && c != s0; c = prev[c]) out.path.push_back(center(c));
  out.path.push_back(pos);
  std::reverse(out.path.begin(), out.path.end());

  // while walking, look at whatever is still unseen next to the path
  out.look_yaw = target_.yaw;
  if (dist[goal] > 0.6) {
    const Eigen::Vector2d ahead = out.path[std::min<size_t>(out.path.size() - 1, 3)];
    double h = yaw;
    if (bestView(ahead, yaw, 6.0, h) >= 5) {
      out.look_yaw = h;
    } else {
      const Eigen::Vector2d d = out.path[std::min<size_t>(out.path.size() - 1, 6)] - pos;
      out.look_yaw = std::atan2(d.y(), d.x());
    }
  }
  return out;
}

}  // namespace karstos
