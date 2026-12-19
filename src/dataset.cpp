#include "karstos/dataset.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace karstos {

static std::vector<std::string> splitCsv(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, ',')) out.push_back(item);
  return out;
}

std::vector<CameraModel> loadCameras(const std::string& path) {
  cv::FileStorage fs(path, cv::FileStorage::READ);
  if (!fs.isOpened()) throw std::runtime_error("cannot open " + path);
  std::vector<CameraModel> cams;
  for (const auto& n : fs["cameras"]) {
    CameraModel c;
    c.id = (std::string)n["id"];
    c.width = (int)n["width"];
    c.height = (int)n["height"];
    c.fx = (double)n["fx"];
    c.fy = (double)n["fy"];
    c.cx = (double)n["cx"];
    c.cy = (double)n["cy"];
    if (!n["k1"].empty()) c.k1 = (double)n["k1"];
    if (!n["k2"].empty()) c.k2 = (double)n["k2"];
    if (!n["p1"].empty()) c.p1 = (double)n["p1"];
    if (!n["p2"].empty()) c.p2 = (double)n["p2"];
    if (!n["k3"].empty()) c.k3 = (double)n["k3"];
    cams.push_back(c);
  }
  return cams;
}

void saveCameras(const std::string& path, const std::vector<CameraModel>& cams) {
  cv::FileStorage fs(path, cv::FileStorage::WRITE);
  fs << "cameras" << "[";
  for (const auto& c : cams) {
    fs << "{" << "id" << c.id << "width" << c.width << "height" << c.height << "fx" << c.fx << "fy" << c.fy
       << "cx" << c.cx << "cy" << c.cy << "k1" << c.k1 << "k2" << c.k2 << "p1" << c.p1 << "p2" << c.p2
       << "k3" << c.k3 << "}";
  }
  fs << "]";
}

static Pose poseFromRecord(double px, double py, double pz, double qw, double qx, double qy, double qz) {
  Eigen::Quaterniond q(qw, qx, qy, qz);
  q.normalize();
  return Pose::fromCenter(q.toRotationMatrix(), Eigen::Vector3d(px, py, pz));
}

Dataset loadDataset(const std::string& root) {
  Dataset ds;
  ds.root = root;
  ds.cameras = loadCameras(root + "/cameras.yaml");
  std::ifstream in(root + "/frames.csv");
  if (!in) throw std::runtime_error("cannot open " + root + "/frames.csv");
  std::string line;
  std::getline(in, line);  // header
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto c = splitCsv(line);
    if (c.size() < 4) continue;
    Frame f;
    f.id = std::stoi(c[0]);
    f.camera_id = c[1];
    f.timestamp = std::stod(c[2]);
    f.image_path = c[3];
    f.cam_index = ds.cameraIndex(f.camera_id);
    if (f.cam_index < 0) throw std::runtime_error("unknown camera id " + f.camera_id);
    if (c.size() >= 12 && c[4] == "1") {
      f.has_prior = true;
      f.prior = poseFromRecord(std::stod(c[5]), std::stod(c[6]), std::stod(c[7]), std::stod(c[8]), std::stod(c[9]),
                               std::stod(c[10]), std::stod(c[11]));
    }
    ds.frames.push_back(f);
  }
  return ds;
}

void savePosesCsv(const std::string& path, const std::vector<PoseRecord>& recs) {
  std::ofstream out(path);
  out << "frame_id,camera_id,timestamp,image,has_prior,px,py,pz,qw,qx,qy,qz\n";
  out << std::setprecision(9);
  for (const auto& r : recs) {
    Eigen::Vector3d C = r.pose.center();
    Eigen::Quaterniond q(r.pose.Rwc());
    out << r.frame_id << ',' << r.camera_id << ',' << r.timestamp << ',' << r.image << ",1," << C.x() << ','
        << C.y() << ',' << C.z() << ',' << q.w() << ',' << q.x() << ',' << q.y() << ',' << q.z() << '\n';
  }
}

std::map<int, PoseRecord> loadPosesCsv(const std::string& path) {
  std::map<int, PoseRecord> out;
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open " + path);
  std::string line;
  std::getline(in, line);
  while (std::getline(in, line)) {
    auto c = splitCsv(line);
    if (c.size() < 12 || c[4] != "1") continue;
    PoseRecord r;
    r.frame_id = std::stoi(c[0]);
    r.camera_id = c[1];
    r.timestamp = std::stod(c[2]);
    r.image = c[3];
    r.pose = poseFromRecord(std::stod(c[5]), std::stod(c[6]), std::stod(c[7]), std::stod(c[8]), std::stod(c[9]),
                            std::stod(c[10]), std::stod(c[11]));
    out[r.frame_id] = r;
  }
  return out;
}

}  // namespace karstos
