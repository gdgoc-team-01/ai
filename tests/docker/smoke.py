"""Exercise the running local Compose fixture with generated data only."""
import argparse
from io import BytesIO
from math import isclose, sqrt

import cv2
import httpx
import numpy as np
from PIL import Image


def smoke(url, live):
    qr = cv2.QRCodeEncoder_create().encode("gdgoc-docker-test")
    qr = cv2.copyMakeBorder(qr, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    qr = cv2.resize(qr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    ok, png = cv2.imencode(".png", qr)
    assert ok and cv2.QRCodeDetector().detectAndDecode(qr)[0] == "gdgoc-docker-test"
    with httpx.Client(base_url=url, timeout=240) as client:
        def post(path, **kwargs):
            response = client.post("/ai/" + path, **kwargs)
            response.raise_for_status()
            print(path, response.status_code, flush=True)
            return response

        masked = post("mask", files={"image": ("test.png", png.tobytes(), "image/png")})
        assert masked.headers["content-type"] == "image/jpeg"
        with Image.open(BytesIO(masked.content)) as image:
            assert image.format == "JPEG" and image.size == qr.shape[::-1]
            assert not cv2.QRCodeDetector().detectAndDecode(np.asarray(image.convert("L")))[0]
        photo = {"image": ("masked.jpg", masked.content, "image/jpeg")}
        lost = {"item_name": "검은색 가죽 지갑", "description": "지폐와 카드를 넣는 검은색 반지갑"}
        embed_l = post("embed/lost", json=lost).json()
        embed_f = post("embed/found", files=photo).json()
        if live:
            assert embed_l["category"] == "WALLET", embed_l["category"]
        for result in (embed_l, embed_f):
            vector = result["embedding"]
            assert len(vector) == 768 and isclose(sum(x*x for x in vector), 1, abs_tol=1e-5)
            print("embedding", len(vector), "category", result["category"])

        start = "2026-12-01T12:00:00+09:00"
        end = "2026-12-01T13:00:00+09:00"
        l = post("match/lost", json=dict(lost, last_seen_at=start, noticed_missing_at=end,
                                         location={"x": 10, "y": 20})).json()
        f = post("match/found", files=photo, data=dict(item_name="테스트 물품",
                 found_at="2026-12-01T12:30:00+09:00", location_x=10, location_y=20)).json()
        for response, post_id, embedding in [(l, 101, embed_l), (f, 102, embed_f)]:
            rows = response["matches"]
            assert [row["post_id"] for row in rows] == [post_id]
            cosine = sum(embedding["embedding"]) / sqrt(768)
            assert isclose(rows[0]["score"], .94 * (1 + cosine) / 2 + .06, abs_tol=1e-5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--live", action="store_true", help="Also require a real WALLET classification")
    args = parser.parse_args()
    smoke(args.url, args.live)
