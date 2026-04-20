"""Face Embedder - ArcFace ONNX"""
import os, io, zipfile, warnings, urllib.request
import numpy as np
import cv2
import onnxruntime as ort
from typing import Optional

_MODEL_DIR  = os.path.join(os.path.dirname(__file__), "..", "..", "data", "face_models")
_ZIP_URL    = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip"
_ONNX_PATH  = os.path.join(_MODEL_DIR, "w600k_mbf.onnx")
_INPUT_SIZE = 112
_EMB_DIM    = 512

def _download_arcface() -> bool:
    os.makedirs(_MODEL_DIR, exist_ok=True)
    if os.path.exists(_ONNX_PATH) and os.path.getsize(_ONNX_PATH) > 100_000:
        return True
    print("[FaceEmbedder] Downloading ArcFace buffalo_sc (~14 MB) ...")
    try:
        req = urllib.request.Request(_ZIP_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            onnx_files = [n for n in zf.namelist() if n.endswith(".onnx")]
            if not onnx_files:
                return False
            target = next((f for f in onnx_files if "mbf" in f or "rec" in f), onnx_files[0])
            with zf.open(target) as src, open(_ONNX_PATH, "wb") as dst:
                dst.write(src.read())
        return os.path.getsize(_ONNX_PATH) > 100_000
    except Exception as e:
        print(f"[FaceEmbedder] Download failed: {e}")
        return False

def _preprocess(face_bgr: np.ndarray) -> np.ndarray:
    img = cv2.resize(face_bgr, (_INPUT_SIZE, _INPUT_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    img = (img - 127.5) / 127.5
    return np.expand_dims(img.transpose(2, 0, 1), axis=0)

class FaceEmbedder:
    """ArcFace ONNX embedder producing 512-d L2-normalised embeddings."""

    def __init__(self, device: str = "cpu"):
        self._session    = None
        self._input_name = None
        self._mode       = "none"
        self._emb_dim    = _EMB_DIM
        self._init(device)

    def _init(self, device: str):
        if _download_arcface():
            try:
                providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                             if device == "cuda" else ["CPUExecutionProvider"])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._session = ort.InferenceSession(_ONNX_PATH, providers=providers)
                self._input_name = self._session.get_inputs()[0].name
                self._mode = "arcface"
                print(f"[FaceEmbedder] ArcFace MobileFaceNet ready (512-d, {device})")
                return
            except Exception as e:
                print(f"[FaceEmbedder] ArcFace load failed: {e}")
        self._init_fallback(device)

    def _init_fallback(self, device: str):
        try:
            import torch, torch.nn as nn
            import torchvision.models as models, torchvision.transforms as T
            self._device   = torch.device("cuda" if device=="cuda" and torch.cuda.is_available() else "cpu")
            backbone       = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            self._features = backbone.features.to(self._device)
            self._pool     = nn.AdaptiveAvgPool2d(1).to(self._device)
            self._proj     = nn.Linear(1280, 512, bias=False).to(self._device)
            for m in [self._features, self._pool, self._proj]: m.eval()
            self._transform = T.Compose([T.ToPILImage(), T.Resize((112,112)), T.ToTensor(),
                                         T.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])])
            self._mode = "mobilenet_fallback"
            self._emb_dim = 512
            print("[FaceEmbedder] Fallback: MobileNetV2 512-d")
        except Exception as e:
            print(f"[FaceEmbedder] All embedders failed: {e}")

    def embed(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        if face_bgr is None or face_bgr.size == 0 or face_bgr.shape[0] < 10 or face_bgr.shape[1] < 10:
            return None
        if self._mode == "arcface":
            return self._embed_arcface(face_bgr)
        if self._mode == "mobilenet_fallback":
            return self._embed_mobilenet(face_bgr)
        return None

    def embed_batch(self, faces: list) -> list:
        return [self.embed(f) for f in faces]

    @property
    def embedding_dim(self) -> int:
        return self._emb_dim

    @property
    def mode(self) -> str:
        return self._mode

    def _embed_arcface(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        try:
            out = self._session.run(None, {self._input_name: _preprocess(face_bgr)})[0]
            emb = out[0].astype(np.float32)
            norm = np.linalg.norm(emb)
            return emb / norm if norm > 1e-6 else emb
        except Exception as e:
            print(f"[FaceEmbedder] inference error: {e}")
            return None

    def _embed_mobilenet(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        try:
            import torch
            t = self._transform(face_bgr[:,:,::-1].copy()).unsqueeze(0).to(self._device)
            with torch.no_grad():
                x = self._pool(self._features(t)).flatten(1)
                e = torch.nn.functional.normalize(self._proj(x), p=2, dim=1)
            return e.squeeze(0).cpu().numpy().astype(np.float32)
        except Exception as e:
            print(f"[FaceEmbedder] MobileNet error: {e}")
            return None
