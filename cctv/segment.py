"""Outlines of people and goods with SAM 2.1 (Apache 2.0), started from a box and optional points."""
import cv2
import numpy as np
import onnxruntime as ort

MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def to_input(img, w, h):
    rgb = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) / np.float32(255)
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


class Segmenter:
    def __init__(self, models, threads=4):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        load = lambda name: ort.InferenceSession(f"{models}/sam2/{name}.onnx", opt, providers=["CPUExecutionProvider"])
        self.encoder, self.decoder = load("vision_encoder"), load("prompt_encoder_mask_decoder")

    def look(self, img):
        self.h, self.w = img.shape[:2]
        self.seen = {f"image_embeddings.{i}": e
                     for i, e in enumerate(self.encoder.run(None, {"pixel_values": to_input(img, 1024, 1024)}))}

    def masks(self, boxes, points=None):
        """One mask per box. points (one box only): pixels that certainly belong to the object."""
        return [options[int(score.argmax())] for score, options in self.options(boxes, points)]

    def options(self, boxes, points=None):
        """Per box the model's own scores and its three suggestions (part, whole, whole with surroundings)."""
        k = np.array([1024 / self.w, 1024 / self.h], np.float32)
        p = np.zeros((1, 1, 0, 2), np.float32) if points is None else (np.float32(points) * k)[None, None]
        iou, masks, _ = self.decoder.run(None, {
            **self.seen, "input_points": p, "input_labels": np.ones(p.shape[:3], np.int64),
            "input_boxes": (np.float32(boxes).reshape(-1, 2, 2) * k).reshape(1, -1, 4)})
        return [(s, [cv2.resize(o, (self.w, self.h), interpolation=cv2.INTER_LINEAR) > 0 for o in m])
                for s, m in zip(iou[0], masks[0])]
