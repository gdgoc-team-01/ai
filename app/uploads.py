from typing import Annotated

from fastapi import File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from PIL import Image, ImageOps

from .config import Settings


async def single_image(request: Request, image: Annotated[UploadFile, File()]) -> UploadFile:
    form = await request.form()
    if len(form.getlist("image")) != 1:
        raise RequestValidationError([{
            "type": "value_error",
            "loc": ("body", "image"),
            "msg": "Exactly one image is required",
            "input": None,
        }])
    return image


def decode_image(upload: UploadFile, settings: Settings, upright: bool = False) -> Image.Image:
    if settings.max_image_bytes is not None and upload.size is not None:
        if upload.size > settings.max_image_bytes:
            raise HTTPException(413, "Image file too large")
    try:
        with Image.open(upload.file) as source:
            allowed = settings.allowed_image_formats
            if allowed is not None and source.format not in allowed:
                raise HTTPException(415, "Unsupported image format")
            if upright:  # 휴대폰 사진의 EXIF 회전 정보대로 세워서, 결과 좌표·이미지가 화면에 보이는 방향과 맞도록
                with ImageOps.exif_transpose(source) as turned:
                    return turned.convert("RGB")
            return source.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Image dimensions too large") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise HTTPException(415, "Unsupported or invalid image") from exc

