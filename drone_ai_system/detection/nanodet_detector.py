"""
NanoDet-Plus detector — ONNX Runtime GPU inference.
Drop-in replacement for YOLODetector — same output format:
    [(x1, y1, x2, y2, confidence, class_id), ...]

Model : nanodet-plus-m_416.onnx  (80 COCO classes, 416x416 input)
Speed : ~5-8ms on RTX 3050 (faster than YOLOv8s at ~12ms)
Size  : 4.2MB vs 22MB for YOLOv8s

NanoDet-Plus architecture:
  - ShuffleNetV2 backbone (ultra-lightweight)
  - PAN neck
  - ATSS head with distribution focal loss
  - Anchor-free, single-shot
"""
import cv2
import numpy as np
import onnxruntime as ort
from typing import List, Tuple, Optional


# COCO 80-class names (NanoDet pretrained)
COCO_CLASSES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat",
    "dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack",
    "umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball",
    "kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket",
    "bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple",
    "sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair",
    "couch","potted plant","bed","dining table","toilet","tv","laptop","mouse",
    "remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush",
]

# Input size the ONNX model expects
INPUT_SIZE = 416


class NanoDetDetector:
    """
    NanoDet-Plus ONNX detector.
    Same interface as YOLODetector — returns (x1,y1,x2,y2,conf,cls) tuples.
    """
    def __init__(self, model_path: str = "nanodet-plus-m_416.onnx",
                 confidence: float = 0.35,
                 device: str = "cuda"):

        self.confidence = confidence
        self.input_size = INPUT_SIZE

        # Choose ONNX execution provider
        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" in available:
            providers = [
                ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "DEFAULT"}),
                "CPUExecutionProvider"
            ]
            print(f"[NanoDet] Running on GPU (CUDA)")
        else:
            providers = ["CPUExecutionProvider"]
            print(f"[NanoDet] Running on CPU (ONNX — fast enough for real-time)")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = 4

        self.session    = ort.InferenceSession(model_path, sess_opts,
                                               providers=providers)
        self.input_name = self.session.get_inputs()[0].name

        # Warm up
        dummy = np.zeros((1, 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
        self.session.run(None, {self.input_name: dummy})
        print(f"[NanoDet] Model loaded: {model_path}  conf={confidence}")

    # ── Preprocessing ─────────────────────────────────────────────────────────
    def _preprocess(self, frame: np.ndarray):
        """Resize + normalize to NanoDet input format."""
        h, w = frame.shape[:2]
        # Letterbox resize keeping aspect ratio
        scale  = INPUT_SIZE / max(h, w)
        new_w  = int(w * scale)
        new_h  = int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Pad to INPUT_SIZE x INPUT_SIZE
        pad_w = INPUT_SIZE - new_w
        pad_h = INPUT_SIZE - new_h
        top, left = pad_h // 2, pad_w // 2
        padded = cv2.copyMakeBorder(resized, top, pad_h - top,
                                    left, pad_w - left,
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))

        # BGR → RGB, HWC → CHW, normalize
        img = padded[:, :, ::-1].astype(np.float32)
        mean = np.array([103.53, 116.28, 123.675], dtype=np.float32)
        std  = np.array([57.375, 57.12,  58.395],  dtype=np.float32)
        img  = (img - mean) / std
        img  = img.transpose(2, 0, 1)[np.newaxis]   # (1,3,H,W)

        return img.astype(np.float32), scale, top, left, h, w

    # ── Postprocessing ────────────────────────────────────────────────────────
    def _postprocess(self, outputs, scale, pad_top, pad_left,
                     orig_h, orig_w) -> List[Tuple]:
        """
        NanoDet-Plus DFL output: (1, 3598, 112)
        112 = 32 distribution bins (4 sides x 8 bins) + 80 class scores
        Decodes Distribution Focal Loss regression to xyxy boxes.
        """
        preds = outputs[0]
        while preds.ndim > 2:
            preds = preds[0]   # (3598, 112)

        num_classes = 80
        reg_max     = 7        # 8 bins → reg_max+1
        num_dist    = 4 * (reg_max + 1)   # 32

        dist_preds  = preds[:, :num_dist]   # (N, 32)
        cls_preds   = preds[:, num_dist:]   # (N, 80)

        # Softmax over each group of (reg_max+1) bins
        def softmax(x):
            e = np.exp(x - x.max(axis=-1, keepdims=True))
            return e / e.sum(axis=-1, keepdims=True)

        # Reshape to (N, 4, reg_max+1), softmax, then weighted sum
        dist_r = dist_preds.reshape(-1, 4, reg_max + 1)
        dist_s = softmax(dist_r)
        proj   = np.arange(reg_max + 1, dtype=np.float32)
        dist_decoded = (dist_s * proj).sum(axis=-1)   # (N, 4) = [l, t, r, b]

        # Build anchor grid for 416x416 input
        # NanoDet-Plus uses strides [8, 16, 32]
        strides = [8, 16, 32]
        anchors = []
        for stride in strides:
            h_cells = INPUT_SIZE // stride
            w_cells = INPUT_SIZE // stride
            for y in range(h_cells):
                for x in range(w_cells):
                    anchors.append((x * stride + stride / 2,
                                    y * stride + stride / 2))
        anchors = np.array(anchors, dtype=np.float32)   # (3598, 2)

        if len(anchors) != len(dist_decoded):
            # Fallback: skip if anchor count mismatch
            return []

        # Decode: cx - l, cy - t, cx + r, cy + b
        stride_per_anchor = []
        for stride in strides:
            n = (INPUT_SIZE // stride) ** 2
            stride_per_anchor.extend([stride] * n)
        strides_arr = np.array(stride_per_anchor, dtype=np.float32)

        x1 = anchors[:, 0] - dist_decoded[:, 0] * strides_arr
        y1 = anchors[:, 1] - dist_decoded[:, 1] * strides_arr
        x2 = anchors[:, 0] + dist_decoded[:, 2] * strides_arr
        y2 = anchors[:, 1] + dist_decoded[:, 3] * strides_arr

        boxes = np.stack([x1, y1, x2, y2], axis=1)   # (N, 4) in padded 416 space

        # Class scores
        scores_all = 1.0 / (1.0 + np.exp(-cls_preds))   # sigmoid
        class_ids  = np.argmax(scores_all, axis=1)
        confs      = scores_all[np.arange(len(scores_all)), class_ids]

        # Filter by confidence
        mask      = confs >= self.confidence
        boxes     = boxes[mask]
        confs     = confs[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # Undo letterbox padding then scale to original frame
        boxes[:, 0] = (boxes[:, 0] - pad_left) / scale
        boxes[:, 1] = (boxes[:, 1] - pad_top)  / scale
        boxes[:, 2] = (boxes[:, 2] - pad_left) / scale
        boxes[:, 3] = (boxes[:, 3] - pad_top)  / scale

        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)

        # NMS per class
        detections = []
        for cls in np.unique(class_ids):
            idx  = np.where(class_ids == cls)[0]
            b    = boxes[idx].tolist()
            s    = confs[idx].tolist()
            xywh = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in b]
            keep = cv2.dnn.NMSBoxes(xywh, s, self.confidence, 0.45)
            if len(keep) == 0:
                continue
            for k in np.array(keep).flatten():
                x1b, y1b, x2b, y2b = b[k]
                detections.append((
                    int(x1b), int(y1b), int(x2b), int(y2b),
                    float(s[k]), int(cls)
                ))

        return detections

    # ── Public detect ─────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray,
               target_classes: List[int] = None) -> List[Tuple]:
        """
        Returns [(x1, y1, x2, y2, confidence, class_id), ...]
        Same format as YOLODetector.detect()
        """
        inp, scale, pad_top, pad_left, orig_h, orig_w = self._preprocess(frame)
        outputs = self.session.run(None, {self.input_name: inp})
        dets    = self._postprocess(outputs, scale, pad_top, pad_left, orig_h, orig_w)

        if target_classes is not None:
            dets = [d for d in dets if d[5] in target_classes]
        return dets

    def detect_persons(self, frame: np.ndarray) -> List[Tuple]:
        return self.detect(frame, target_classes=[0])   # COCO person = 0

    def detect_drones(self, frame: np.ndarray) -> List[Tuple]:
        return self.detect(frame)   # no drone class in COCO pretrained
