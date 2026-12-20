"""Judge whether a marked storage location holds goods, with CLIP (MIT) and plain-language descriptions."""
import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

# What each kind of location looks like with and without goods. Floors need their own words: with the rack
# descriptions, bare floor was once called "full".
GOODS = {
    "rack": ["cardboard boxes on a pallet", "goods stored on a warehouse shelf", "a wrapped pallet of boxes",
             "stacked boxes", "cardboard boxes", "a pallet wrapped in plastic film"],
    "floor": ["cardboard boxes on a pallet", "a pallet standing on the floor", "a wrapped pallet on the floor",
              "goods on the floor"],
}
NOTHING = {
    "rack": ["an empty warehouse shelf", "an empty pallet rack with nothing on it",
             "bare metal rack beams and wire decking"],
    "floor": ["an empty concrete floor", "a bare warehouse floor", "clean grey concrete"],
}
# (empty up to, full from): in between the answer is "check". Set on Warehouse_026 itself, so treat them as a
# starting point for other sites. Floor: 12 bare patches scored -4.8 to -0.4, 8 with goods 5.4 to 9.9.
# Rack: no slot there is completely empty, so "empty" was only tried on 4 small pieces of bare shelf.
LIMITS = {"rack": (-0.7, 0.8), "floor": (1.5, 3.5)}
MEAN, STD = np.array([0.48145466, 0.4578275, 0.40821073]), np.array([0.26862954, 0.26130258, 0.27577711])


class OccupancyJudge:
    def __init__(self, models, threads=4, words=None):
        """words: {kind: (phrases for, phrases against)}; storage locations if left out."""
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        load = lambda name: ort.InferenceSession(f"{models}/{name}", opt, providers=["CPUExecutionProvider"])
        self.vision = load("clip_vision_model.onnx")
        text, tok = load("clip_text_model.onnx"), Tokenizer.from_file(f"{models}/clip_tokenizer.json")

        def describe(phrases):
            e = [text.run(None, {"input_ids": np.array([tok.encode(p).ids], np.int64)})[0][0] for p in phrases]
            m = np.mean([x / np.linalg.norm(x) for x in e], 0)
            return m / np.linalg.norm(m)

        words = words or {k: (GOODS[k], NOTHING[k]) for k in GOODS}
        self.words = {k: (describe(a), describe(b)) for k, (a, b) in words.items()}

    def score(self, img, outline, kind):
        """> 0 looks like goods, < 0 looks bare."""
        p = np.array(outline)
        h, w = img.shape[:2]
        x0, y0 = np.maximum(p.min(0), 0)
        x1, y1 = np.minimum(p.max(0), [w, h])
        crop = img[y0:y1, x0:x1].copy()
        mask = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(mask, [p - [x0, y0]], 255)
        fill = crop[mask > 0].mean(0)
        crop[mask == 0] = fill  # neighbors must not count
        n = max(crop.shape[:2])
        square = np.full((n, n, 3), fill, np.uint8)
        oy, ox = (n - crop.shape[0]) // 2, (n - crop.shape[1]) // 2
        square[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
        a = cv2.cvtColor(cv2.resize(square, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) / 255.0
        a = ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        e = self.vision.run(None, {"pixel_values": a})[0][0]
        e /= np.linalg.norm(e)
        goods, nothing = self.words[kind]
        return float(100 * (e @ goods - e @ nothing))


def status(score, kind):
    empty_to, full_from = LIMITS[kind]
    return "full" if score >= full_from else "empty" if score <= empty_to else "check"
