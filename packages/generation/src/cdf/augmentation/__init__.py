# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate one clip with an OpenAI-compatible synchronous video endpoint."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import json
from typing import Any, TypeVar

import requests

Upload = tuple[str, bytes, str]
T = TypeVar("T")


def form_value(value: Any) -> str:
    return json.dumps(value) if isinstance(value, (dict, list, bool)) else str(value)


@dataclass
class VideoRequest:
    """One generation submission to a full endpoint URL. Media is caller-owned."""

    url: str
    prompt: str
    model: str | None = None
    parameters: Mapping[str, Any] = field(default_factory=dict)
    reference: Upload | None = None
    control_reference: Upload | None = None
    input_field: str = "input_reference"

    def multipart(self) -> dict[str, Any]:
        fields = {"prompt": self.prompt} if self.prompt else {}
        for key, value in self.parameters.items():
            if value is not None:
                fields[key] = form_value(value)
        if self.model:
            fields.setdefault("model", self.model)
        files = {}
        if self.reference is not None:
            files[self.input_field] = self.reference
        if self.control_reference is not None:
            files["control_reference"] = self.control_reference
            fields["control_type"] = "wsm"
        if files:
            return {"data": fields, "files": files}
        return {"files": [(key, (None, value)) for key, value in fields.items()]}

    def submit(
        self, post: Callable[..., T], *, headers: Mapping[str, str], timeout: float
    ) -> T:
        """Submit once using the caller's HTTP transport and response lifecycle."""
        return post(
            self.url,
            headers={"Accept": "video/mp4", **headers},
            timeout=timeout,
            **self.multipart(),
        )


def generate_video(
    request: VideoRequest, *, timeout: float = 900, api_key: str | None = None
) -> bytes:
    """Return video bytes from a synchronous endpoint. HTTP and decoding errors propagate."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with request.submit(requests.post, headers=headers, timeout=timeout) as response:
        response.raise_for_status()
        if response.status_code == 202:
            raise ValueError("Expected a completed synchronous video response")
        content = decode_video(response)
        if not content:
            raise ValueError("Empty or undecodable video response")
        return content


def decode_video(resp: requests.Response) -> bytes | None:
    """Extract the video bytes from a ``/v1/videos/sync`` response.

    The proven Cosmos3 contract returns the **raw MP4 bytes** with a
    ``video/*`` (or ``octet-stream``) content type. As a fallback for sibling
    servers that wrap the result, a JSON body is parsed for a base64 field
    (``b64_video`` / ``video`` / ``b64_json`` / ``data[0].b64_json``).
    """
    ctype = (resp.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        try:
            data = resp.json()
        except ValueError:
            return resp.content or None
        return _decode_json_video(data)
    # Raw bytes (video/mp4, application/octet-stream, or unlabeled).
    return resp.content or None


def _decode_json_video(data: Any) -> bytes | None:
    """Pull base64 video bytes out of a JSON envelope (fallback path)."""

    if not isinstance(data, dict):
        return None
    # OpenAI images-style nesting: {"data": [{"b64_json": ...}]}.
    items = data.get("data")
    if isinstance(items, list) and items and isinstance(items[0], dict):
        b64 = items[0].get("b64_json") or items[0].get("base64")
        if isinstance(b64, str) and b64:
            return base64.b64decode(b64)
    for key in ("b64_video", "video", "b64_json", "base64"):
        b64 = data.get(key)
        if isinstance(b64, str) and b64:
            return base64.b64decode(b64)
    return None
