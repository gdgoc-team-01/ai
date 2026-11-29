import base64
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, Depends, Form, HTTPException, Request, UploadFile

from .embeddings import Encoder
from .repository import find_matches
from .schemas import Embedded, ItemName, KstMinute, LostMatch, LostText, MapX, MapY, Masked, Matches
from .uploads import decode_image, single_image


router = APIRouter(prefix="/ai")
ImageFile = Annotated[UploadFile, Depends(single_image)]


def encoder(request: Request) -> Encoder:
    if request.app.state.encoder is None:
        raise HTTPException(503, "AI service temporarily unavailable")
    return request.app.state.encoder


@router.post("/embed/lost")
def embed_lost(body: LostText, request: Request) -> Embedded:
    vector = encoder(request).text(body.item_name, body.description)
    category = request.app.state.gemini.classify_lost_text(body.item_name, body.description)
    return Embedded(embedding=vector, category=category)


@router.post("/embed/found")
def embed_found(image: ImageFile, request: Request) -> Embedded:
    with decode_image(image, request.app.state.settings) as rgb:
        vector = encoder(request).image(rgb)
        category = request.app.state.gemini.classify_found_image(rgb)
    return Embedded(embedding=vector, category=category)


@router.post("/match/lost")
def match_lost(body: LostMatch, request: Request) -> Matches:
    item = embed_lost(body, request)
    return Matches(matches=find_matches(
        request.app.state.settings, "FOUND", item.embedding, item.category,
        x=body.location.x, y=body.location.y,
        last_seen_at=body.last_seen_at, noticed_missing_at=body.noticed_missing_at,
    ))


@router.post("/match/found")
def match_found(
    request: Request,
    image: ImageFile,
    item_name: Annotated[ItemName, Form()],
    found_at: Annotated[KstMinute, Form()],
    location_x: Annotated[MapX, Form()],
    location_y: Annotated[MapY, Form()],
    description: Annotated[str | None, Form()] = None,
) -> Matches:
    item = embed_found(image, request)
    return Matches(matches=find_matches(
        request.app.state.settings, "LOST", item.embedding, item.category,
        x=location_x, y=location_y, found_at=found_at,
    ))


@router.post("/mask")
def mask(image: ImageFile, request: Request) -> Masked:
    settings = request.app.state.settings
    with decode_image(image, settings, upright=True) as rgb:
        bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    result = request.app.state.masker.mask(bgr)
    # 새로 인코딩하므로 원본 EXIF(촬영 위치 등)는 결과에 남지 않음
    ok, jpeg = cv2.imencode(".jpg", result.image, [cv2.IMWRITE_JPEG_QUALITY, settings.mask_jpeg_quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    height, width = result.image.shape[:2]
    return Masked(image=base64.b64encode(jpeg.tobytes()).decode("ascii"), width=width, height=height,
                  regions=result.regions)
