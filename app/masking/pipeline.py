"""습득물 사진 민감정보 마스킹 파이프라인.

탐지 대상
  1. QR 코드: OpenCV QR 탐지 → 평균색으로 덮음
  2. 얼굴: OpenCV YuNet → 굵은 모자이크
  3. 카드·신분증 모양: 반듯하게 펴서 OCR, 개인정보가 나오면 카드 전체 모자이크
  4. 글자: RapidOCR(PP-OCRv5 한국어) + 정규식·키워드 규칙
     - 주민번호·전화·카드번호·학번·이메일은 사진 어디에 있든 가림
     - 신분증 단어가 보이면 그 근처 글자만 가림 (지갑 각인·봉투 로고 같은 다른 물건 글자는 살림)
  5. 카드·신분증 영역: 신분증 글자·카드 정보·결제카드 단서 글자를 씨앗으로 GrabCut으로 카드 표면을 찾아 통째로 가림
     → 카드사·브랜드 글자 자리만 원본으로 되돌림

실험 기록: 경찰청 습득물 사진 18장 기준 (masking-ocr-benchmark, 2026-11-28 최종 설정)
"""

import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import cards

YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

# ---------------------------------------------------------------------------
# 설정 (실험으로 고른 값)
# ---------------------------------------------------------------------------

OCR_MAX_SIDE = 2400       # 전체 사진 OCR 입력 긴 변. 1600 → 2400에서 면허증 세로 이름 +1, 로고 오인 해소
CARD_WARP_W = 1200        # 카드 모양을 펼 때 가로 픽셀
FACE_MAX_SIDE = 960       # 원본 그대로 넣으면 가죽·천 무늬를 얼굴로 착각해서 줄인 뒤 탐지

ID_NEAR_GAP = 5.0         # 신분증 단어에서 이어 붙일 최대 간격 (글자 높이 배수). 같은 신분증 4.2h / 지갑 각인 5.8h
REGION_REACH = 10.0       # 카드 영역을 찾을 범위 (씨앗 글자 높이 배수)
REGION_WORK_SIDE = 384    # 영역 찾기용 축소 크기. 256은 카드 영역이 작아져 번호가 다시 보임, 512는 느림
GC_ITERS = 2              # GrabCut 반복 횟수
GC_SEED = 0               # GrabCut 무작위 시드 고정 → 같은 사진은 항상 같은 결과
REGION_MAX_FRAC = 0.30    # 찾은 영역이 사진 넓이의 이 비율을 넘으면 배경까지 번진 걸로 보고 글자 단위 가리기만 유지

# 텍스트 안의 개인정보 패턴 (공백·하이픈 섞여도 잡히도록)
PII_PATTERNS = {
    "rrn": re.compile(r"\d{6}\s*-?\s*[1-8]\d{6}"),                     # 주민·외국인등록번호
    "phone": re.compile(r"01[016789]\s*-?\s*\d{3,4}\s*-?\s*\d{4}"),    # 휴대폰
    "card_number": re.compile(r"\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}"),
    "student_id": re.compile(r"(?<!\d)20\d{8}(?!\d)"),                  # 학번 (20XXXXXXXX, 10자리)
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
}

# 이 단어가 보이면 신분증/학생증으로 보고 근처 글자를 가림
ID_CARD_KEYWORDS = [
    "학생증", "주민등록증", "운전면허", "자동차운전면허증", "외국인등록증", "신분증",
    "경북대", "경북대학교", "KYUNGPOOK", "KNU", "STUDENT", "IDENTITY", "ID CARD",
    "모바일공학", "학과", "학번", "성명", "생년월일",
    "면허", "1종보통", "2종보통", "1종대형", "2종소형", "종보통", "중보통",  # 면허증 (OCR이 종->중으로 자주 읽음)
]
ID_KEYS = [k.upper().replace(" ", "") for k in ID_CARD_KEYWORDS]

# 이 글자가 보이면 결제카드로 보고, 카드에 찍힌 영문 이름·유효기간·CVC도 가림
CARD_KEYWORDS = ["CARD", "카드", "VALID", "THRU", "CVC", "VISA", "MASTERCARD", "SIGNATURE"]
CARD_PATTERNS = {
    "card_holder": re.compile(r"^[A-Z]{2,12}(\s[A-Z]{2,12}){1,2}$"),   # 영문 대문자 이름 (JUNG MIN SU)
    "card_expiry": re.compile(r"(?<!\d)(0[1-9]|1[0-2])\s*/\s*\d{2}(?!\d)"),  # 02/31
    "card_cvc": re.compile(r"^\d{3}$"),
}
# 영문 대문자 이름 규칙에 걸리지만 이름이 아닌 단어 (하나라도 들어 있으면 이름으로 보지 않음)
CARD_WORDS = set("""CARD CARDS CHECK CREDIT DEBIT BANK KOREA POST BUS SUBWAY BICYCLE CLIMATE TRANSPORT TRANSIT
VISA MASTER MASTERCARD PLATINUM SIGNATURE GOLD SILVER MEMBER MEMBERS FRIENDS POCKET PAY POINT POINTS VALID THRU
FROM MONTH YEAR AUTHORIZED ONE ALL PASS CU EXPRESS CITY SEOUL TMONEY CASH GIFT HOTEL KEY WORLD CHINA OF THE AND
MOBILE PLUS SHINHAN SAMSUNG HYUNDAI LOTTE WOORI HANA NH KB IBK BC DBS KAKAO KAKAOBANK TOSS BANKING SMART SAVE
YOUTH STUDENT UNIVERSITY KNU MY ON WAY GOOD LIFE FAMILY HAPPY LOVE BLACK WHITE BLUE RED NEW""".split())
CARD_STOPWORDS = {"KOREA POST", "VALID THRU", "SAMSUNG CARD", "KB CARD", "CHECK CARD", "AUTHORIZED SIGNATURE",
                  "MASTER CARD", "BC CARD", "SHINHAN CARD", "HYUNDAI CARD", "LOTTE CARD", "WOORI CARD"}

# 카드 영역 씨앗이 되는 개인정보 종류
REGION_SEED_KINDS = {"card_number", "card_holder", "card_expiry", "card_cvc", "rrn", "student_id"}
# 결제카드에만 나오는 단어: 개인정보를 못 읽어도 이 글자가 보이면 카드 영역을 통째로 가림
# (SAMSUNG·KAKAO처럼 폰 등 다른 물건에도 쓰이는 브랜드는 일부러 뺌)
PAY_SEED_WORDS = [w.upper() for w in """VISA MASTERCARD AMEX AMERICANEXPRESS JCB UNIONPAY 银联 DINERS
CARD 카드 BANK 은행 银行 CHECK 체크 CREDIT 신용 DEBIT PLATINUM SIGNATURE VALIDTHRU TMONEY 티머니 CASHBEE 캐시비 기후동행""".split()]
# 카드 영역을 가린 뒤 원본으로 되돌릴 카드사·브랜드 단어 (분실자가 "국민카드"처럼 알아보도록)
BRAND_WORDS = [w.upper() for w in """KB 국민 SHINHAN 신한 SAMSUNG 삼성 HYUNDAI 현대 LOTTE 롯데 WOORI 우리 HANA 하나 NH 농협 IBK 기업은행
BC 비씨 DBS CITI 씨티 KAKAO 카카오 TOSS 토스 KBANK 케이뱅크 KOREAPOST 우체국 POST 招商 银行 银联 UNIONPAY
VISA MASTERCARD MASTER AMEX AMERICANEXPRESS JCB DINERS SIGNATURE PLATINUM CHECK 체크 CREDIT 신용 CARD 카드
TMONEY 티머니 기후동행 CASHBEE 캐시비 BANK""".split()]


@dataclass
class Detection:
    kind: str           # qr / face / pii_text / id_card_text / card / card_region / brand_kept / pay_seed
    box: list           # [x1, y1, x2, y2]
    detail: str = ""    # 어떤 규칙에 걸렸는지 (실제 개인정보 값은 저장하지 않음)
    poly: list | None = None  # card, card_region일 때 다각형 꼭짓점


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------

def load_face_detector(model_dir: Path):
    path = model_dir / YUNET_FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(YUNET_URL, tmp)
        tmp.replace(path)
    return cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.6)


def load_ocr(threads: int | None):
    """threads: OCR 계산 스레드 수. None이면 ONNX Runtime 기본값(보통 물리 코어 수).
    Docker 등으로 CPU가 제한된 서버에서는 기본값이 컴퓨터 전체 코어 수만큼 스레드를 만들어 서로 밀쳐 3배 이상 느려지므로
    서버 vCPU 수로 지정해야 함. 반대로 논리 코어 수(하이퍼스레딩 포함)까지 늘리면 노트북에서 약 1.6배 느려짐"""
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    params = {
        "Rec.lang_type": LangRec.KOREAN,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Global.log_level": "warning",
        "Global.max_side_len": OCR_MAX_SIDE,
    }
    if threads:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
    return RapidOCR(params=params)


# ---------------------------------------------------------------------------
# 탐지
# ---------------------------------------------------------------------------

def _clip_box(x1, y1, x2, y2, w, h, pad=0):
    return [max(0, int(x1 - pad)), max(0, int(y1 - pad)),
            min(w, int(x2 + pad)), min(h, int(y2 + pad))]


def detect_qr(img) -> list[Detection]:
    h, w = img.shape[:2]
    found = []
    detectors = [cv2.QRCodeDetector()]
    if hasattr(cv2, "QRCodeDetectorAruco"):
        detectors.append(cv2.QRCodeDetectorAruco())
    for det in detectors:
        ok, points = det.detectMulti(img)
        if ok and points is not None:
            for quad in points:
                xs, ys = quad[:, 0], quad[:, 1]
                pad = 0.1 * max(xs.max() - xs.min(), ys.max() - ys.min())
                found.append(Detection("qr", _clip_box(xs.min(), ys.min(), xs.max(), ys.max(), w, h, pad)))
        if found:
            break
    return found


def detect_faces(img, face_detector) -> list[Detection]:
    h, w = img.shape[:2]
    s = min(1.0, FACE_MAX_SIDE / max(h, w))
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    face_detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = face_detector.detect(small)
    found = []
    if faces is not None:
        for f in faces:
            x, y, fw, fh = (v / s for v in f[:4])  # 원본 좌표로 되돌림
            found.append(Detection("face", _clip_box(x, y, x + fw, y + fh, w, h, pad=0.15 * max(fw, fh))))
    return found


def run_ocr(img, ocr, max_side=None) -> list[tuple[str, list]]:
    """사진을 줄여서 한 번 읽고 [(텍스트, 원본 좌표 박스), ...] 반환 (0/180도 판별은 RapidOCR 내장)"""
    H, W = img.shape[:2]
    sc = min(1.0, (max_side or OCR_MAX_SIDE) / max(H, W))
    if sc < 1:
        img = cv2.resize(img, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    res = ocr(img)
    if res.boxes is None or res.txts is None:
        return []
    lines = []
    for pts, text in zip(res.boxes, res.txts):
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        box = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
        lines.append((text, [int(v / sc) for v in box]))
    return lines


def _box_gap(a, b):
    """두 박스 사이 최단 거리 (겹치면 0)"""
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return (dx * dx + dy * dy) ** 0.5


def _text_h(box):
    return max(1, min(box[2] - box[0], box[3] - box[1]))  # 세로 글자도 있어서 짧은 변을 글자 높이로 봄


def _id_card_lines(lines, kw_idx):
    """신분증 단어 줄에서 시작해, 이미 고른 줄과 가까운 줄을 차례로 이어 붙임.
    신분증 글자는 촘촘하게 모여 있어서 카드 전체로 번지지만, 떨어진 다른 물건(지갑 각인, 봉투 로고)의 글자는 끊김"""
    heights = sorted(_text_h(lines[i][1]) for i in kw_idx)
    limit = ID_NEAR_GAP * heights[len(heights) // 2]
    picked, frontier = set(kw_idx), list(kw_idx)
    while frontier:
        i = frontier.pop()
        for j, (_, b) in enumerate(lines):
            if j not in picked and _box_gap(lines[i][1], b) <= limit:
                picked.add(j)
                frontier.append(j)
    return picked


def classify_text_lines(lines, w, h, whole_card=False) -> list[Detection]:
    """OCR 줄들을 보고 개인정보 줄 / 신분증 글자 줄을 마스킹 대상으로 고름.
    whole_card=True는 편 카드 안의 글자(전부 같은 카드)라서 신분증 단어가 있으면 모든 줄을 고름"""
    joined = " ".join(t for t, _ in lines).upper().replace(" ", "")
    is_id_card = any(k in joined for k in ID_KEYS)
    is_pay_card = any(k in joined for k in CARD_KEYWORDS) or any(PII_PATTERNS["card_number"].search(t) for t, _ in lines)
    has_cvc_word = "CVC" in joined or "CVV" in joined  # 3자리 숫자는 흔해서 CVC 글자가 보일 때만 CVC로 판단
    id_idx = set(range(len(lines)))
    if is_id_card and not whole_card:
        kw_idx = [i for i, (t, _) in enumerate(lines) if any(k in t.upper().replace(" ", "") for k in ID_KEYS)]
        # 단어가 줄 경계에 걸쳐 나뉘어 읽힌 경우엔 어느 줄인지 몰라서 전체로
        id_idx = _id_card_lines(lines, kw_idx) if kw_idx else id_idx

    found = []
    for i, (text, box) in enumerate(lines):
        hits = [name for name, pat in PII_PATTERNS.items() if pat.search(text)]
        tokens = set(text.strip().upper().split())
        if is_pay_card and text.strip().upper() not in CARD_STOPWORDS and not (tokens & CARD_WORDS):
            hits += [name for name, pat in CARD_PATTERNS.items()
                     if pat.search(text.strip()) and (name != "card_cvc" or has_cvc_word)]
        if hits:
            found.append(Detection("pii_text", _clip_box(*box, w, h, pad=4), ",".join(hits)))
        elif is_id_card and i in id_idx:
            found.append(Detection("id_card_text", _clip_box(*box, w, h, pad=4), "id_card_keyword"))
    return found


def detect_sensitive_cards(img, ocr) -> list[Detection]:
    """카드 모양을 찾아 반듯하게 편 뒤 OCR. 개인정보·신분증 단어가 나오면 카드 전체를 가림"""
    found = []
    for card in cards.find_cards(img):
        warped, _ = cards.warp_card(img, card, out_w=CARD_WARP_W)
        wh, ww = warped.shape[:2]
        lines = run_ocr(warped, ocr, max_side=max(CARD_WARP_W, OCR_MAX_SIDE))
        hits = classify_text_lines(lines, ww, wh, whole_card=True)
        if hits:
            q = card.quad
            found.append(Detection("card", _clip_box(q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max(), *img.shape[1::-1]),
                                   ",".join(sorted({d.detail for d in hits})), q.round().astype(int).tolist()))
    return found


def is_pay_seed(text):
    t = text.upper().replace(" ", "")
    return any(w in t for w in PAY_SEED_WORDS)


def is_brand_line(text):
    """카드사·브랜드 글자 줄인지 (숫자가 3개 이상 섞이면 카드번호 일부일 수 있어서 아님)"""
    t = text.upper().replace(" ", "")
    if sum(c.isdigit() for c in t) >= 3:
        return False
    return any(w in t for w in BRAND_WORDS)


def _region_seed_groups(dets):
    """신분증 글자 / 카드 정보 / 결제카드 단서 글자를 가까운 것끼리 묶음 (한 묶음 = 카드 한 장으로 가정)"""
    seeds = [d.box for d in dets
             if d.kind in ("id_card_text", "pay_seed")
             or (d.kind == "pii_text" and set(d.detail.split(",")) & REGION_SEED_KINDS)]
    groups, left = [], list(range(len(seeds)))
    while left:
        g = [left.pop(0)]
        frontier = list(g)
        while frontier:
            a = frontier.pop()
            for j in left[:]:
                if _box_gap(seeds[a], seeds[j]) <= ID_NEAR_GAP * max(_text_h(seeds[a]), _text_h(seeds[j])):
                    left.remove(j)
                    g.append(j)
                    frontier.append(j)
        groups.append([seeds[k] for k in g])
    return groups


def _grabcut(crop, seeds, h_small):
    m = np.full(crop.shape[:2], cv2.GC_PR_BGD, np.uint8)
    for x1, y1, x2, y2 in seeds:  # 씨앗 주변은 아마 카드, 씨앗 자체는 확실히 카드
        e = int(2 * h_small)
        m[max(0, y1 - e):y2 + e, max(0, x1 - e):x2 + e] = cv2.GC_PR_FGD
    for x1, y1, x2, y2 in seeds:
        m[y1:y2, x1:x2] = cv2.GC_FGD
    m[:2, :] = m[-2:, :] = cv2.GC_BGD  # 잘라낸 범위 가장자리는 배경
    m[:, :2] = m[:, -2:] = cv2.GC_BGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(GC_SEED)  # GrabCut 초기화가 무작위라서 고정 안 하면 앞에 처리한 사진에 따라 결과가 달라짐
    cv2.grabCut(crop, m, None, bgd, fgd, GC_ITERS, cv2.GC_INIT_WITH_MASK)
    return np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)


def detect_card_regions(img, dets) -> list[Detection]:
    H, W = img.shape[:2]
    found = []
    for seeds in _region_seed_groups(dets):
        h = float(np.median([_text_h(b) for b in seeds]))
        x1, y1, x2, y2 = _clip_box(min(b[0] for b in seeds), min(b[1] for b in seeds),
                                   max(b[2] for b in seeds), max(b[3] for b in seeds), W, H, pad=REGION_REACH * h)
        crop = img[y1:y2, x1:x2]
        s = min(1.0, REGION_WORK_SIDE / max(crop.shape[:2]))
        small = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
        sb = [[int((b[0] - x1) * s), int((b[1] - y1) * s), int((b[2] - x1) * s), int((b[3] - y1) * s)] for b in seeds]
        fg = _grabcut(small, sb, h * s)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        # 씨앗과 이어진 덩어리만 남김 (멀리 떨어진 비슷한 색 영역은 다른 물건)
        _, lab = cv2.connectedComponents(fg)
        keep = {int(v) for b in sb for v in np.unique(lab[b[1]:b[3], b[0]:b[2]]) if v}
        fg = np.isin(lab, list(keep)).astype(np.uint8) * 255 if keep else fg
        pts = cv2.findNonZero(fg)
        if pts is None:
            continue
        hull = (cv2.convexHull(pts).reshape(-1, 2) / s + [x1, y1]).astype(np.float32)
        if cv2.contourArea(hull) > REGION_MAX_FRAC * W * H:
            continue
        hull = hull.round().astype(int)
        found.append(Detection("card_region", _clip_box(hull[:, 0].min(), hull[:, 1].min(), hull[:, 0].max(), hull[:, 1].max(), W, H),
                               "grabcut", hull.tolist()))
    return found


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def brand_keeps(lines, text_dets, regions, w, h) -> list[Detection]:
    """카드 영역 안에 있는 카드사·브랜드 글자 줄. 개인정보로 가린 줄과 조금이라도 겹치면 되돌리지 않음"""
    private = [d.box for d in text_dets]
    polys = [np.asarray(r.poly, dtype=np.float32) for r in regions]
    keeps = []
    for text, b in lines:
        if not is_brand_line(text):
            continue
        box = _clip_box(*b, w, h, pad=4)
        center = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        if not any(cv2.pointPolygonTest(p, center, False) >= 0 for p in polys):
            continue
        if any(_overlap(box, pb) for pb in private):
            continue
        keeps.append(Detection("brand_kept", box, "brand"))
    return keeps


# ---------------------------------------------------------------------------
# 가리기
# ---------------------------------------------------------------------------

def pixelate(img, box):
    """블록 크기를 짧은 변의 1/3로 잡아 글자·얼굴이 복원되지 않을 만큼 굵게 모자이크"""
    x1, y1, x2, y2 = box
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return
    bw, bh = x2 - x1, y2 - y1
    block = max(4, min(bw, bh) // 3)
    small = cv2.resize(roi, (max(1, bw // block), max(1, bh // block)), interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_NEAREST)


def pixelate_poly(img, poly):
    """기울어진 카드 모양 그대로 모자이크"""
    poly = np.asarray(poly, dtype=np.int32)
    h, w = img.shape[:2]
    x1, y1 = max(0, poly[:, 0].min()), max(0, poly[:, 1].min())
    x2, y2 = min(w, poly[:, 0].max()), min(h, poly[:, 1].max())
    if x2 <= x1 or y2 <= y1:
        return
    tmp = img.copy()
    bw, bh = x2 - x1, y2 - y1
    block = max(8, min(bw, bh) // 12)
    small = cv2.resize(tmp[y1:y2, x1:x2], (max(1, bw // block), max(1, bh // block)), interpolation=cv2.INTER_AREA)
    tmp[y1:y2, x1:x2] = cv2.resize(small, (bw, bh), interpolation=cv2.INTER_NEAREST)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, poly, 255)
    img[mask > 0] = tmp[mask > 0]


def fill(img, box):
    """QR은 모자이크해도 패턴이 남을 수 있어 평균색으로 완전히 덮음"""
    x1, y1, x2, y2 = box
    roi = img[y1:y2, x1:x2]
    if roi.size:
        img[y1:y2, x1:x2] = roi.reshape(-1, roi.shape[2]).mean(axis=0).astype(img.dtype)


def draw(img, detections):
    out = img.copy()
    for d in detections:
        if d.kind == "brand_kept":
            continue
        if d.kind in ("card", "card_region"):
            pixelate_poly(out, d.poly)
        else:
            (fill if d.kind == "qr" else pixelate)(out, d.box)
    for d in detections:  # 카드 영역으로 가린 곳 중 카드사·브랜드 글자 자리만 원본으로 되돌림
        if d.kind == "brand_kept":
            x1, y1, x2, y2 = d.box
            out[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    return out


def mask_image(img, ocr, face_detector) -> tuple[np.ndarray, list[Detection]]:
    """BGR 이미지 → (가린 BGR 이미지, 탐지 목록)"""
    h, w = img.shape[:2]
    detections = detect_qr(img)
    detections += detect_faces(img, face_detector)
    card_dets = detect_sensitive_cards(img, ocr)
    detections += card_dets
    # 카드로 이미 통째로 가린 곳의 글자는 빼고 나머지 사진을 읽음
    polys = [np.asarray(d.poly, dtype=np.float32) for d in card_dets]
    lines = [(t, b) for t, b in run_ocr(img, ocr)
             if not any(cv2.pointPolygonTest(p, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), False) >= 0 for p in polys)]
    text_dets = classify_text_lines(lines, w, h)
    detections += text_dets
    # 결제카드 단서 글자도 씨앗으로 (결과 목록에는 넣지 않음. 영역 찾기에만 씀)
    pay = [Detection("pay_seed", _clip_box(*b, w, h, pad=4), "pay") for t, b in lines if is_pay_seed(t)]
    regions = detect_card_regions(img, text_dets + pay)
    detections += regions
    if regions:
        detections += brand_keeps(lines, text_dets, regions, w, h)
    return draw(img, detections), detections
