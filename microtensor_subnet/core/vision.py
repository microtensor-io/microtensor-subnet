from __future__ import annotations

import base64
import binascii
import hashlib
import struct
from collections.abc import Mapping, Sequence
from typing import Any, Final

IMAGE_MARK: Final[str] = "<|vision_start|><|image_pad|><|vision_end|>"
PNG_SIGNATURE: Final[bytes] = b"\x89PNG\r\n\x1a\n"
JPEG_SIGNATURE: Final[bytes] = b"\xff\xd8\xff"
DATA_PREFIX: Final[str] = "data:"
RAW_TEMPLATE: Final[str] = (
    "{%- for message in messages -%}"
    "{%- if message['content'] is string -%}{{ message['content'] }}"
    "{%- else -%}{%- for part in message['content'] -%}"
    "{%- if part['type'] == 'text' -%}{{ part['text'] }}"
    "{%- else -%}" + IMAGE_MARK + "{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{%- endfor -%}"
)
CHAT_PATH: Final[str] = "/v1/chat/completions"


class VisionError(ValueError):
    pass


def modality_of(definition: Mapping[str, Any]) -> str:
    return str(definition.get("modality") or "text")


def is_vision(definition: Mapping[str, Any]) -> bool:
    return modality_of(definition) == "vision"


def image_bytes(value: str) -> bytes:
    text = value.strip()
    if text.startswith(DATA_PREFIX):
        text = text.split(",", 1)[1] if "," in text else ""
    try:
        return base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VisionError("an image is not valid base64") from exc


def image_sha256(value: str) -> str:
    return hashlib.sha256(image_bytes(value)).hexdigest()


def media_type(body: bytes) -> str:
    if body.startswith(PNG_SIGNATURE):
        return "image/png"
    if body.startswith(JPEG_SIGNATURE):
        return "image/jpeg"
    raise VisionError("an image is neither PNG nor JPEG")


def png_size(body: bytes) -> tuple[int, int]:
    if not body.startswith(PNG_SIGNATURE) or body[12:16] != b"IHDR" or len(body) < 24:
        raise VisionError("a page image is not a PNG")
    width, height = struct.unpack(">II", body[16:24])
    return int(width), int(height)


def within(body: bytes, max_long_side: int, max_pixels: int) -> str:
    try:
        width, height = png_size(body)
    except VisionError as exc:
        return str(exc)
    if max_long_side and max(width, height) > max_long_side:
        return f"a page image is {max(width, height)} px on its long side, over {max_long_side}"
    if max_pixels and width * height > max_pixels:
        return f"a page image has {width * height} pixels, over {max_pixels}"
    return ""


def marks(prompt: str) -> int:
    return prompt.count(IMAGE_MARK)


def content_parts(prompt: str, images: Sequence[str]) -> list[dict[str, Any]]:
    pieces = prompt.split(IMAGE_MARK)
    if len(pieces) - 1 != len(images):
        raise VisionError(
            f"the prompt holds {len(pieces) - 1} image marks for {len(images)} images"
        )
    parts: list[dict[str, Any]] = []
    for index, piece in enumerate(pieces):
        if piece:
            parts.append({"type": "text", "text": piece})
        if index < len(images):
            body = image_bytes(images[index])
            url = f"{DATA_PREFIX}{media_type(body)};base64,{base64.b64encode(body).decode()}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def chat_body(prompt: str, images: Sequence[str], params: Mapping[str, Any]) -> dict[str, Any]:
    body = {
        key: value for key, value in params.items() if key not in ("prompt", "images", "logprobs")
    }
    body["messages"] = [{"role": "user", "content": content_parts(prompt, images)}]
    body["chat_template"] = RAW_TEMPLATE
    body["add_generation_prompt"] = False
    body["continue_final_message"] = False
    if params.get("logprobs"):
        body["logprobs"] = True
        body["top_logprobs"] = 0
    return body


def images_per_call(definition: Mapping[str, Any]) -> int:
    if not is_vision(definition):
        return 0
    envelope = definition.get("envelope") or {}
    limits = envelope.get("limits") if isinstance(envelope, Mapping) else None
    image = limits.get("image") if isinstance(limits, Mapping) else None
    found = image.get("pages_per_call") if isinstance(image, Mapping) else None
    return int(found or 1)


def call_images(prompt: str, task: Mapping[str, Any], shas: Sequence[str]) -> tuple[str, ...]:
    if not marks(prompt):
        return ()
    by_sha: dict[str, str] = {}
    for image in task_images(task):
        try:
            by_sha[image_sha256(image)] = image
        except VisionError:
            continue
    found = tuple(by_sha[sha] for sha in shas if sha in by_sha)
    if len(found) != marks(prompt) or len(found) != len(shas):
        raise VisionError("the call's images are not the task's pages")
    return found


def task_images(task: Mapping[str, Any]) -> list[str]:
    found: list[str] = []
    image = task.get("image")
    if isinstance(image, str) and image:
        found.append(image)
    for page in task.get("pages") or []:
        if isinstance(page, Mapping) and isinstance(page.get("image"), str):
            found.append(str(page["image"]))
    return found


def task_image_shas(task: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    for image in task_images(task):
        try:
            found.add(image_sha256(image))
        except VisionError:
            continue
    return found


def page_count(task: Mapping[str, Any]) -> int:
    pages = task.get("pages")
    if isinstance(pages, list):
        return len(pages)
    return 1 if task.get("image") else 0
