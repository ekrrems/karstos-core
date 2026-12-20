#pragma once
// Synthetic warehouse with racks, labeled boxes, walking cameras and optional fixed ones.
// Writes a dataset plus ground truth (gt_poses.csv, racks_gt.yaml).
#include <memory>
#include <string>
#include <vector>

#include "karstos/types.hpp"

namespace karstos {

struct SynthParams {
	int moving_cameras = 3;  // walking the aisles
	int fixed_cameras = 0;   // at the aisle ends
	int aisles = 2;
	int bays = 6;               // per rack row
	int levels = 3;             // including the floor
	double bay_width = 2.7;     // m
	double rack_depth = 1.1;    // m (one-sided row)
	double aisle_width = 3.2;   // m
	double level_height = 1.4;  // m
	double step = 0.5;          // m walked between frames
	double fps = 2.0;
	int width = 640, height = 480;
	double prior_drift = 0.01;  // m of simulated VIO drift per frame
	double noise_sigma = 2.0;   // gray levels
	unsigned seed = 7;
};

struct Rect2 {
	double x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

// The simulated building.
class SynthWorld {
public:
	explicit SynthWorld(const SynthParams& p);
	~SynthWorld();
	cv::Mat render(const CameraModel& cam, const Pose& pose, double noise_sigma) const;
	bool blocked(double x, double y, double radius) const;  // inside a rack row or beyond the walls
	const std::vector<Rect2>& racks() const;                // footprint of each rack row
	Rect2 walls() const;
	const std::vector<double>& aisleY() const;
	const std::vector<double>& faceY() const;                  // y of the true rack faces
	double distanceToSurface(const Eigen::Vector3d& X) const;  // m to the nearest real surface
	double rackLength() const;                                 // racks start at x = 0
	double rackHeight() const;
	double wallHeight() const;
	Pose cctvPose(int i) const;  // near aisle ends first, then far ends
	void saveRacksGt(const std::string& path) const;

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

// Camera orientation (world_from_camera) with a level horizon.
Eigen::Matrix3d lookRotation(double yaw, double pitch);

// Returns the number of frames written.
int generateSynthWarehouse(const SynthParams& p, const std::string& out_dir);

}  // namespace karstos
