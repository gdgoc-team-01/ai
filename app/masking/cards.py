"""
사진에서 카드·신분증 모양(모서리가 둥근 직사각형, 가로세로비 약 1.59)을 찾는 모듈

find_cards(img) -> [Card(quad=4점 좌표(원본 기준), score=...)]
warp_card(img, card) -> 반듯하게 편 카드 이미지 + 되돌리기용 변환행렬
"""

from dataclasses import dataclass

import cv2
import numpy as np

CARD_RATIO = 85.6 / 54.0   # 신용카드·신분증 규격(ISO/IEC 7810 ID-1)
WORK_SIDE = 1000           # 탐지용으로 줄일 크기


@dataclass
class Card:
    quad: np.ndarray   # (4,2) float32, 원본 좌표, 좌상-우상-우하-좌하 순서
    ratio: float       # 긴 변 / 짧은 변
    area_frac: float   # 사진 대비 면적
    rect_fill: float   # 윤곽 면적 / 최소외접사각형 면적 (직사각형다움)


def _order_quad(pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def _iou_quad(a, b, shape):
    ma = np.zeros(shape, np.uint8); mb = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(ma, a.astype(np.int32), 1); cv2.fillConvexPoly(mb, b.astype(np.int32), 1)
    inter = np.logical_and(ma, mb).sum(); union = np.logical_or(ma, mb).sum()
    return inter / union if union else 0.0


def _fill_holes(mask):
    """닫힌 테두리 안쪽을 채워서 윤곽선이 아니라 면으로 만듦"""
    h, w = mask.shape
    flood = mask.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 255)
    return mask | cv2.bitwise_not(flood)


def _background_maps(bgr):
    """사진 가장자리 색을 배경으로 보고, 배경과 색이 다른 덩어리를 찾음 (책상·매트 위에 물건을 놓고 찍은 사진용)"""
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(4, min(h, w) // 25)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    maps = []
    _, otsu = cv2.threshold(dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maps.append(cv2.morphologyEx(cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, k, iterations=3), cv2.MORPH_OPEN, k))
    for t in (25, 45):  # 흰 카드-흰 책상처럼 차이가 작은 경우용 낮은 기준
        _, m = cv2.threshold(dist, t, 255, cv2.THRESH_BINARY)
        maps.append(cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=3), cv2.MORPH_OPEN, k))
    cut = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    maps += [cv2.morphologyEx(m, cv2.MORPH_OPEN, cut) for m in list(maps)]  # 얇게 이어진 그림자 끊기
    return maps


def _edge_maps(gray):
    """조명·배경이 제각각이라 엣지 맵을 몇 가지 만들어서 후보를 모음"""
    blur = cv2.bilateralFilter(gray, 9, 50, 50)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    maps = []
    big = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    for lo, hi in ((30, 90), (60, 160)):
        e = cv2.Canny(blur, lo, hi)
        maps.append(cv2.morphologyEx(cv2.dilate(e, k), cv2.MORPH_CLOSE, k, iterations=2))
        closed = cv2.morphologyEx(cv2.dilate(e, k), cv2.MORPH_CLOSE, big, iterations=2)  # 끊긴 테두리 잇기
        maps.append(_fill_holes(closed))
    # 밝은 카드 vs 어두운 배경 / 그 반대
    th = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 51, -5)
    maps.append(cv2.morphologyEx(th, cv2.MORPH_OPEN, k, iterations=2))
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maps += [otsu, 255 - otsu]
    return maps


def find_cards(img, min_area=0.01, max_area=0.7, ratio_range=(1.35, 1.85), min_fill=0.85):
    h, w = img.shape[:2]
    s = min(1.0, WORK_SIDE / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sh, sw = gray.shape
    total = sh * sw

    cands = []
    for m in _edge_maps(gray) + _background_maps(small):
        contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if not (min_area * total <= area <= max_area * total):
                continue
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
            if min(rw, rh) < 1:
                continue
            ratio = max(rw, rh) / min(rw, rh)
            fill = area / (rw * rh)
            if not (ratio_range[0] <= ratio <= ratio_range[1]) or fill < min_fill:
                continue
            box = cv2.boxPoints(((cx, cy), (rw, rh), ang))
            # 사진 테두리 전체를 카드로 잡는 경우 제외
            if (box[:, 0].min() < 2 and box[:, 0].max() > sw - 3) and (box[:, 1].min() < 2 and box[:, 1].max() > sh - 3):
                continue
            cands.append(Card(_order_quad(box / s), ratio, area / total, fill))

    # 같은 카드가 여러 엣지 맵에서 중복으로 나오면 하나만 (직사각형다운 것 우선)
    cands.sort(key=lambda c: (-c.rect_fill, abs(c.ratio - CARD_RATIO)))
    kept = []
    for c in cands:
        if all(_iou_quad(c.quad * s, k.quad * s, (sh, sw)) < 0.5 for k in kept):
            kept.append(c)
    return kept


def warp_card(img, card, out_w=856):
    """카드를 반듯한 가로 직사각형으로 폄. 돌려받은 M_inv로 결과 좌표를 원본으로 되돌릴 수 있음"""
    q = card.quad
    top, left = np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])
    if left > top:  # 세로로 누운 카드는 가로로 눕혀서 폄
        q = np.roll(q, -1, axis=0)
    out_h = int(round(out_w / CARD_RATIO))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (out_w, out_h)), np.linalg.inv(M)
