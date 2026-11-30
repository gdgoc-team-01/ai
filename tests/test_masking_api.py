"""/ai/mask API 테스트 (마스킹 모델은 가짜로 대체)"""

from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from app.config import Settings
from app.main import app
from app.masking import MaskResult, encode_jpeg


def jpeg(size=(4, 2), orientation=None):
    with BytesIO() as buf, Image.new("RGB", size, "red") as im:
        exif = Image.Exif()
        if orientation:
            exif[0x0112] = orientation
        exif[0x010F] = "PhoneMaker"  # 결과에 남으면 안 되는 원본 메타데이터
        im.save(buf, "JPEG", exif=exif)
        return buf.getvalue()


def noise(h, w):
    return np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)


class MaskApiTests(TestCase):
    def setUp(self):
        self.settings = Settings(_env_file=None, gemini_api_key=SecretStr("test"), max_image_bytes=1024 * 1024)
        self.enterContext(patch("app.main.Settings", return_value=self.settings))
        self.enterContext(patch("app.gemini.genai.Client"))
        self.enterContext(patch("app.main.Encoder"))
        masker = self.enterContext(patch("app.main.Masker")).return_value
        self.seen = []

        def fake_mask(bgr):
            self.seen.append(bgr.shape)
            return MaskResult(image=bgr.copy(), regions=[{"type": "card", "box": [0, 0, 1, 1]}])
        masker.mask.side_effect = fake_mask
        self.masker = masker
        self.client = self.enterContext(TestClient(app))

    def post(self, data, name="photo.jpg"):
        return self.client.post("/ai/mask", files={"image": (name, data, "image/jpeg")})

    def test_returns_masked_jpeg_file(self):
        response = self.post(jpeg())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        with Image.open(BytesIO(response.content)) as out:
            self.assertEqual(out.format, "JPEG")
            self.assertEqual(out.size, (4, 2))
            self.assertEqual(dict(out.getexif()), {})  # 원본 EXIF 제거

    def test_phone_rotation_applied_before_masking(self):
        response = self.post(jpeg(size=(4, 2), orientation=6))  # 90도 돌려서 봐야 하는 사진
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.seen[-1][:2], (4, 2))  # 세운 뒤 높이 4, 너비 2로 마스킹
        with Image.open(BytesIO(response.content)) as out:
            self.assertEqual(out.size, (2, 4))

    def test_result_fits_size_limit(self):
        self.settings.mask_max_bytes = 200_000
        self.masker.mask.side_effect = lambda bgr: MaskResult(image=noise(1500, 1500), regions=[])
        response = self.post(jpeg())
        self.assertEqual(response.status_code, 200, response.text)
        self.assertLessEqual(len(response.content), 200_000)

    def test_invalid_image(self):
        self.assertEqual(self.post(b"not an image").status_code, 415)
        self.masker.mask.assert_not_called()

    def test_exactly_one_image(self):
        response = self.client.post("/ai/mask", files=[("image", ("a.jpg", jpeg(), "image/jpeg")),
                                                        ("image", ("b.jpg", jpeg(), "image/jpeg"))])
        self.assertEqual(response.status_code, 422)

    def test_masking_error_reported(self):
        self.masker.mask.side_effect = RuntimeError("ocr crashed")
        client = TestClient(app, raise_server_exceptions=False)
        with client, self.assertLogs("uvicorn.error", level="ERROR"):
            response = client.post("/ai/mask", files={"image": ("photo.jpg", jpeg(), "image/jpeg")})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Masking failed"})

    def test_response_is_masker_output(self):
        self.masker.mask.side_effect = lambda bgr: MaskResult(image=np.zeros((2, 4, 3), np.uint8), regions=[])
        with Image.open(BytesIO(self.post(jpeg()).content)) as out:
            self.assertLess(np.asarray(out).mean(), 10)  # 가짜 마스커가 돌려준(검게 칠한) 이미지가 그대로 응답됨


class EncodeJpegTests(TestCase):
    def test_small_image_keeps_quality_and_size(self):
        img = np.full((300, 400, 3), 128, np.uint8)
        data = encode_jpeg(img, 90, 1_048_576)
        with Image.open(BytesIO(data)) as out:
            self.assertEqual(out.size, (400, 300))

    def test_lowers_quality_then_resolution(self):
        img = noise(2000, 2000)  # 노이즈는 JPEG로 잘 안 줄어서 해상도까지 줄여야 함
        data = encode_jpeg(img, 90, 300_000)
        self.assertLessEqual(len(data), 300_000)
        with Image.open(BytesIO(data)) as out:
            self.assertLess(out.size[0], 2000)
            self.assertEqual(out.size[0], out.size[1])  # 비율 유지
