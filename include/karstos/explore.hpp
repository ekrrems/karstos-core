#pragma once
// Top-down grid from the phone's own map, and a planner for the next best view.
#include <Eigen/Core>
#include <cstdint>
#include <vector>

namespace karstos {

struct ExploreOptions {
	double cell = 0.2;          // m
	double half_extent = 40;    // m around the start
	double body_radius = 0.35;  // m kept free around obstacles
	double clearance = 0.9;     // m, preferred distance to obstacles
	double look_range = 5.0;    // m, open space counts as seen up to here
	double scan_range = 2.5;    // m, surfaces count as scanned up to here
	double fov_deg = 62;        // a bit less than the camera, so borders overlap
	double solid_gain = 8;      // worth of an unscanned rack cell, in floor cells
	int dense_points = 12;      // mapped points that make a cell full; plain walls have fewer
	double min_gain = 40;       // stop when no view reveals more
	double min_rate = 2;        // ... or is not worth the walk (gain per meter)
};

struct ExploreInput {
	struct View {
		Eigen::Vector2d pos;
		double yaw;
		double pitch = 0;
	};
	struct Ray {                   // the space between camera and point is open
		Eigen::Vector3d from, to;  // z = height above the floor
	};
	std::vector<Eigen::Vector3d> solids;  // mapped points of walls and racks
	std::vector<Ray> rays;
	std::vector<View> views;     // registered camera poses
	std::vector<View> bumps;     // where the phone was stopped, and its direction
	std::vector<View> given_up;  // blank walls and targets already visited
};

struct ExplorePlan {
	bool found = false;
	std::vector<Eigen::Vector2d> path;  // from the phone to the target
	ExploreInput::View target{{0, 0}, 0};
	double look_yaw = 0;  // where to look while walking
	double gain = 0;
};

class Explorer {
public:
	enum Cell : uint8_t { kUnknown = 0,
		kFree = 1,
		kSolid = 2 };

	Explorer(const Eigen::Vector2d& start, const ExploreOptions& opt = {});
	void update(const ExploreInput& in);
	ExplorePlan plan(const Eigen::Vector2d& pos, double yaw);

	int size() const { return n_; }
	double cellSize() const { return opt_.cell; }
	Eigen::Vector2d origin() const { return org_; }
	Cell at(int x, int y) const { return Cell(grid_[y * n_ + x]); }
	bool looked(int x, int y) const { return done(y * n_ + x); }
	Cell at(const Eigen::Vector2d& p) const;
	double seenArea() const;  // m^2 of open floor seen so far

private:
	// racks need a level and an upward look, plain walls only one
	bool done(int c) const {
		if (grid_[c] != kSolid) return looked_[c] > 0;
		return scanned_[c] == 3 || (scanned_[c] && count_[c] < opt_.dense_points);
	}
	std::vector<uint8_t> nearSolid(double radius) const;
	bool index(const Eigen::Vector2d& p, int& x, int& y) const;
	template <typename F>
	void cast(const Eigen::Vector2d& p, double yaw, double range, F&& visit) const;
	// Best heading at p and how many unseen cells it reveals.
	double bestView(const Eigen::Vector2d& p, double prefer_yaw, double turn_cost, double& yaw);
	double gainAt(const Eigen::Vector2d& p, double yaw);
	void rayGains(const Eigen::Vector2d& p, std::vector<double>& gains);

	ExploreOptions opt_;
	int n_;
	Eigen::Vector2d org_;
	std::vector<uint8_t> grid_, looked_;
	std::vector<uint8_t> count_;    // mapped points per cell
	std::vector<uint8_t> edge_;     // within body radius of something solid
	std::vector<uint8_t> scanned_;  // solid cells: bit 0 seen level, bit 1 seen looking up
	std::vector<int> stamp_;
	int stamp_id_ = 0;
	bool has_target_ = false;
	ExploreInput::View target_{{0, 0}, 0};
};

}  // namespace karstos
