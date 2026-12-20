"""Find people in CCTV images with YOLOX (Apache 2.0)."""
import cv2
import numpy as np
import onnxruntime as ort

SIZE = 640
PERSON = 0  # COCO class


class PeopleDetector:
    def __init__(self, model_path, threads=4):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        self.net = ort.InferenceSession(str(model_path), opt, providers=["CPUExecutionProvider"])
        grids, strides = [], []
        for s in (8, 16, 32):
            n = SIZE // s
            y, x = np.mgrid[:n, :n]
            grids.append(np.stack([x, y], -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grid, self.stride = np.concatenate(grids), np.concatenate(strides)

    def _run(self, img):
        h, w = img.shape[:2]
        r = SIZE / max(h, w)
        pad = np.full((SIZE, SIZE, 3), 114, np.uint8)
        small = cv2.resize(img, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
        pad[: small.shape[0], : small.shape[1]] = small
        out = self.net.run(None, {self.net.get_inputs()[0].name: pad.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        score = out[:, 4] * out[:, 5 + PERSON]
        keep = score > 0.05
        c = (out[keep, :2] + self.grid[keep]) * self.stride[keep] / r
        s = np.exp(out[keep, 2:4]) * self.stride[keep] / r
        return np.concatenate([c - s / 2, c + s / 2, score[keep, None]], 1)

    def __call__(self, img, min_score=0.2):
        """Boxes x0, y0, x1, y1, score. Looks at the whole image and at enlarged parts, for people far away."""
        h, w = img.shape[:2]
        parts = [(0, 0, w, h)]
        tw, th = int(w * 0.4), int(h * 0.6)
        parts += [(x, y, x + tw, y + th) for x in np.linspace(0, w - tw, 3).astype(int) for y in (0, h - th)]
        found = []
        for x0, y0, x1, y1 in parts:
            b = self._run(img[y0:y1, x0:x1])
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            found.append(b)
        b = np.concatenate(found)
        b = b[b[:, 4] >= min_score]
        if not len(b):
            return b
        xywh = np.concatenate([b[:, :2], b[:, 2:4] - b[:, :2]], 1)
        # generous overlap limit: a box too many only blurs a little more
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), b[:, 4].tolist(), min_score, 0.6)
        return b[np.array(idx).reshape(-1)]
