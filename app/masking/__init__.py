from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from . import pipeline


# 응답에 쓰는 가린 영역 종류 (내부 탐지 종류 → 공개 이름)
PUBLIC_KINDS = {
    "qr": "qr",
    "face": "face",
    "pii_text": "text",
    "id_card_text": "text",
    "card": "card",
    "card_region": "card",
}


@dataclass
class MaskResult:
    image: np.ndarray            # 가린 BGR 이미지
    regions: list[dict]          # [{"type": "card", "box": [x1, y1, x2, y2]}, ...]


class Masker:
    """OCR·얼굴 모델은 첫 요청 때 한 번만 불러오고, 마스킹은 한 번에 하나씩 처리한다.
    (CPU 코어가 적은 서버에서 동시에 돌리면 서로 밀쳐 모두 느려지고, 얼굴 탐지기는 스레드 안전하지 않음)"""

    def __init__(self, threads: int | None = None, model_dir: Path | None = None):
        self.threads = threads  # None이면 ONNX Runtime 기본값
        self.model_dir = model_dir or Path(__file__).resolve().parent / "models"
        self.lock = Lock()
        self.ocr = None
        self.face_detector = None

    def load(self):
        with self.lock:
            self._load()

    def _load(self):
        if self.ocr is None:
            self.ocr = pipeline.load_ocr(self.threads)
        if self.face_detector is None:
            self.face_detector = pipeline.load_face_detector(self.model_dir)

    def mask(self, bgr: np.ndarray) -> MaskResult:
        with self.lock:
            self._load()
            out, detections = pipeline.mask_image(bgr, self.ocr, self.face_detector)
        regions = [{"type": PUBLIC_KINDS[d.kind], "box": d.box} for d in detections if d.kind in PUBLIC_KINDS]
        return MaskResult(image=out, regions=regions)


def encode_jpeg(bgr: np.ndarray, quality: int, max_bytes: int) -> bytes:
    """JPEG로 저장하되 max_bytes를 넘으면 품질을 낮추고, 그래도 넘으면 해상도를 15%씩 줄인다.
    (모자이크한 부분은 단순해서 보통 첫 시도에 끝남. 백엔드가 이미지를 1MB 컬럼에 저장해서 넘으면 저장 실패)"""
    qualities = [quality] + [q for q in (85, 80, 75, 70) if q < quality]
    image = bgr
    while True:
        for q in qualities:
            ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, q])
            if not ok:
                raise RuntimeError("JPEG encoding failed")
            if buf.size <= max_bytes:
                return buf.tobytes()
        h, w = image.shape[:2]
        if min(h, w) <= 64:
            raise RuntimeError("JPEG could not fit the size limit")
        image = cv2.resize(image, (max(1, int(w * 0.85)), max(1, int(h * 0.85))), interpolation=cv2.INTER_AREA)
