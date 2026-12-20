"""Metric 3D points from one calibrated fixed camera.

Depth Anything V2 Small (Apache 2.0) gives depth without scale. The calibration says how far every floor pixel is,
so the floor, which every camera sees, fixes the scale."""
import cv2
import numpy as np
import onnxruntime as ort

from segment import to_input


class Calibration:
    def __init__(self, sensor):
        self.K = np.array(sensor["intrinsicMatrix"])
        E = np.array(sensor["extrinsicMatrix"])
        self.R, self.t = E[:, :3], E[:, 3]
        self.center = -self.R.T @ self.t

    def rays(self, w, h):
        """World direction of every pixel, per meter of depth."""
        u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        k = self.K
        return np.stack([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], -1) @ self.R

    def project(self, X):
        c = X @ self.R.T + self.t
        z = np.where(c[:, 2] > 0.1, c[:, 2], np.nan)
        return self.K[0, 0] * c[:, 0] / z + self.K[0, 2], self.K[1, 1] * c[:, 1] / z + self.K[1, 2], z


def relative_depth(model, img, threads=4):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = threads
    net = ort.InferenceSession(str(model), opt, providers=["CPUExecutionProvider"])
    h, w = img.shape[:2]
    d = net.run(None, {net.get_inputs()[0].name: to_input(img, 1036, 588)})[0].squeeze()
    return cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def metric_depth(rel, cal, floor_seed):
    """Fits 1 / depth = a * rel + b on the floor. floor_seed marks pixels known to be bare floor.
    Returns depth, world points, the floor pixels used and the median floor height error in meters."""
    h, w = rel.shape
    ray = cal.rays(w, h)
    with np.errstate(divide="ignore", invalid="ignore"):
        to_floor = np.where(ray[..., 2] < -0.02, -cal.center[2] / ray[..., 2], np.nan)
    use = floor_seed & np.isfinite(to_floor)
    for _ in range(5):
        a, b = np.linalg.lstsq(np.c_[rel[use], np.ones(use.sum())], 1 / to_floor[use], rcond=None)[0]
        use = np.isfinite(to_floor) & (np.abs((a * rel + b) * to_floor - 1) < 0.04)
    depth = 1 / np.maximum(a * rel + b, 1e-3)
    points = cal.center + depth[..., None] * ray
    return depth, points, use, float(np.median(np.abs(points[use][:, 2])))
