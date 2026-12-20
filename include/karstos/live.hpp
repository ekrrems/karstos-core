#pragma once
// Live mapping: the map grows with every posed image, using the same steps as the batch pipeline.
// The first VIO poses define the world frame, so the map is metric from the start.
#include <memory>
#include <string>

#include "karstos/sfm.hpp"

namespace karstos {

struct LiveOptions {
	SfmOptions sfm;
	int recent = 5;                // previous keyframes that are always matched
	int nearby = 7;                // plus the closest earlier ones looking the same way
	double nearby_radius = 3.0;    // m
	double nearby_angle_deg = 50;  // between optical axes
	int min_support = 25;          // shared points needed to start a map
	int min_link_matches = 40;     // matches that tie a frame to the map when PnP has too few points
	double max_pnp_shift = 0.08;   // m, a PnP pose further from VIO is wrong (look-alike racks)
	double max_pnp_turn_deg = 2.0;
	// VIO drift allowed on return, per sqrt(m) walked since then
	double loop_shift = 0.03;
};

struct LiveUpdate {
	bool registered = false;
	bool from_prior = false;  // placed from VIO and matches, PnP had too few points
	int matched_frames = 0;
	double seconds = 0;
};

class LiveMapper {
public:
	LiveMapper(const CameraModel& cam, const LiveOptions& opt);
	~LiveMapper();

	// image_path is only recorded, nothing is read from disk.
	LiveUpdate addFrame(const cv::Mat& bgr, double timestamp, const Pose& vio, const std::string& image_path);

	const SfmResult& result() const;
	const Dataset& dataset() const;

	// Camera pose in the map for the current VIO pose.
	Pose correct(const Pose& vio) const;

	// Final adjustment on a copy, in the warehouse frame. Mapping can continue.
	SfmResult finalize() const;

private:
	struct Impl;
	std::unique_ptr<Impl> impl_;
};

}  // namespace karstos
