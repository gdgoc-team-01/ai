"""마스킹 규칙 테스트 (OCR·얼굴 모델 없이 가짜 OCR 결과로 확인)"""

from types import SimpleNamespace
from unittest import TestCase

import cv2
import numpy as np

from app.masking import pipeline as p


def kinds(dets):
    return [d.kind for d in dets]


class TextRuleTests(TestCase):
    def test_id_keyword_masks_only_nearby_lines(self):
        # 글자 높이 20px. 같은 신분증 줄은 3h 아래, 다른 물건(지갑 각인)은 8h 아래
        lines = [("주민등록증", [100, 100, 300, 120]),
                 ("홍길동", [100, 180, 200, 200]),
                 ("Matin Kim", [100, 360, 300, 380])]
        dets = p.classify_text_lines(lines, 1000, 1000)
        self.assertEqual(kinds(dets), ["id_card_text", "id_card_text"])
        self.assertTrue(all(d.box[1] < 300 for d in dets))

    def test_whole_card_masks_every_line(self):
        lines = [("주민등록증", [100, 100, 300, 120]), ("Matin Kim", [100, 360, 300, 380])]
        self.assertEqual(len(p.classify_text_lines(lines, 1000, 1000, whole_card=True)), 2)

    def test_pattern_pii_masked_anywhere(self):
        lines = [("연락주세요 010-1234-5678", [10, 900, 400, 930])]
        dets = p.classify_text_lines(lines, 1000, 1000)
        self.assertEqual(kinds(dets), ["pii_text"])
        self.assertIn("phone", dets[0].detail)

    def test_card_holder_and_cvc_rules(self):
        lines = [("VISA", [0, 0, 50, 20]), ("JUNG MIN SU", [0, 40, 200, 60]), ("123", [0, 80, 40, 100])]
        dets = p.classify_text_lines(lines, 1000, 1000)
        self.assertEqual([d.detail for d in dets], ["card_holder"])  # CVC 글자가 없으면 3자리 숫자는 안 가림
        lines.append(("CVC", [60, 80, 100, 100]))
        self.assertIn("card_cvc", {d.detail for d in p.classify_text_lines(lines, 1000, 1000)})

    def test_brand_and_pay_seed_words(self):
        for text in ("VISA Platinum", "BANK OF CHINA", "KB국민카드", "티머니"):
            self.assertTrue(p.is_pay_seed(text), text)
        for text in ("SAMSUNG", "Galaxy", "JUNG MUNCHAE"):
            self.assertFalse(p.is_pay_seed(text), text)
        self.assertTrue(p.is_brand_line("KB국민카드"))
        self.assertFalse(p.is_brand_line("KB 4114 7104"))  # 숫자가 섞이면 카드번호일 수 있어서 되돌리지 않음


def card_photo():
    """회색 바닥 위 흰 카드, 카드 위에 어두운 글자 두 줄"""
    img = np.full((1200, 1600, 3), (90, 100, 110), np.uint8)
    cv2.rectangle(img, (500, 300), (1100, 680), (235, 235, 230), -1)
    for y in (380, 460):
        cv2.rectangle(img, (560, y), (900, y + 40), (40, 40, 40), -1)
    return img


class CardRegionTests(TestCase):
    def setUp(self):
        self.img = card_photo()
        self.seeds = [p.Detection("id_card_text", [556, 376, 904, 424]), p.Detection("pay_seed", [556, 456, 904, 504])]

    def test_region_covers_card_without_spreading(self):
        regions = p.detect_card_regions(self.img, self.seeds)
        self.assertEqual(len(regions), 1)
        area = np.zeros(self.img.shape[:2], np.uint8)
        cv2.fillConvexPoly(area, np.asarray(regions[0].poly, np.int32), 1)
        card = np.zeros_like(area)
        card[300:681, 500:1101] = 1
        self.assertGreater((area & card).sum() / card.sum(), 0.9)
        self.assertLess((area & (1 - card)).sum() / area.sum(), 0.15)

    def test_same_photo_same_region(self):
        first = p.detect_card_regions(self.img, self.seeds)
        cv2.randu(np.zeros((50, 50)), 0, 1)  # 다른 사진 처리로 OpenCV 무작위 상태가 바뀐 상황 흉내
        self.assertEqual(first[0].poly, p.detect_card_regions(self.img, self.seeds)[0].poly)

    def test_unrelated_pii_is_not_a_seed(self):
        self.assertEqual(p.detect_card_regions(self.img, [p.Detection("pii_text", [556, 376, 904, 424], "phone")]), [])


class FakeOcr:
    """전체 사진 크기로 들어올 때만 정해둔 글자를 돌려주는 가짜 OCR"""

    def __init__(self, shape, lines):
        self.shape, self.lines = shape, lines

    def __call__(self, img):
        if img.shape[:2] != self.shape:
            return SimpleNamespace(boxes=None, txts=None)
        boxes = [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for _, (x1, y1, x2, y2) in self.lines]
        return SimpleNamespace(boxes=boxes, txts=[t for t, _ in self.lines])


class NoFaces:
    def setInputSize(self, size):
        pass

    def detect(self, img):
        return 1, None


class MaskImageTests(TestCase):
    def test_card_masked_and_brand_restored(self):
        img = card_photo()
        ocr = FakeOcr(img.shape[:2], [("VISA", [960, 600, 1080, 650]), ("JUNG MIN SU", [560, 380, 900, 420])])
        out, dets = p.mask_image(img, ocr, NoFaces())
        self.assertIn("card_region", kinds(dets))
        self.assertIn("brand_kept", kinds(dets))
        self.assertFalse(np.array_equal(out[380:420, 560:900], img[380:420, 560:900]))  # 이름 자리는 가려짐
        keep = next(d.box for d in dets if d.kind == "brand_kept")
        x1, y1, x2, y2 = keep
        self.assertTrue(np.array_equal(out[y1:y2, x1:x2], img[y1:y2, x1:x2]))  # 브랜드 자리는 원본

    def test_plain_photo_untouched(self):
        img = np.full((600, 800, 3), 128, np.uint8)
        out, dets = p.mask_image(img, FakeOcr(img.shape[:2], [("우산", [10, 10, 60, 30])]), NoFaces())
        self.assertEqual(dets, [])
        self.assertTrue(np.array_equal(out, img))
