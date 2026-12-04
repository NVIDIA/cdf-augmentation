# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI **synchronous** video adapter — contract ``openai.video.sync``.

The synchronous video contract (``POST /v1/videos/sync`` → MP4 bytes in one
response). For the *asynchronous* create→poll→download contract (Veo / Sora),
see :class:`OpenAIVideoAsyncAdapter` (``openai.video.async``).

The contract for image-to-video / text-to-video servers such as
``nvidia/Cosmos3-Super-Image2Video`` (vLLM-served, OpenAI ``/v1/videos`` family)
differs from the JSON ``/v1/infer`` NIM in **both** directions:

  * **Request** is ``multipart/form-data``, not JSON. The first-frame image is a
    *file* part (``input_reference``); every generation knob is a *form field*
    (``prompt``, ``size``, ``num_frames``, ...); and nested structures
    (``extra_params``) are sent as a **JSON string** form field. Cosmos3 WSM
    transfer adds a second file part (``control_reference``) and the form field
    ``control_type=wsm``.
  * **Response** is the **raw MP4 bytes** (``Accept: video/mp4``), not a JSON
    envelope with base64.

As with :class:`NIMAdapter`, the adapter imposes no body structure beyond what it
must place itself: the config's ``parameters`` are forwarded verbatim as form
fields (so a new model's own knob — ``flow_shift``, ``fps``, ... — is a config
entry, not code), and any dict/list value is JSON-encoded to the string the
multipart contract requires. The only things the adapter supplies are the input
image (the ``input_reference`` file part) and decoding the response (raw bytes,
with a JSON-envelope fallback).

Reference::

    POST {url}/v1/videos/sync          (multipart/form-data, Accept: video/mp4)
      file: input_reference=<first frame image>
      file: control_reference=<optional WSM control video>
      form: prompt, negative_prompt, size, num_frames, fps,
            control_type='wsm',
            num_inference_steps, guidance_scale, flow_shift,
            extra_params='{"guardrails": true, ...}'   # JSON string
      -> raw MP4 bytes
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional
from urllib.parse import quote

import requests

from cdf.augmentation import VideoRequest, decode_video

from .base import (
    BaseAdapter,
    Result,
    control_media,
    primary_media,
    strip_url_credentials,
)
from .nim import _is_nvcf_url, _nvcf_poll_seconds, _nvcf_status_base_url

# Video generation blocks until the MP4 is ready; default well above the generic
# request timeout (a 189-frame / 50-step clip is minutes, not seconds).
VIDEO_DEFAULT_TIMEOUT = 900.0

# Default multipart route and field/header names for the OpenAI ``/v1/videos``
# family. Each is overridable on the endpoint for a sibling server that renames
# them, without a code change.
DEFAULT_ROUTE = "/v1/videos/sync"
DEFAULT_FILE_FIELD = "input_reference"
DEFAULT_CONTROL_FILE_FIELD = "control_reference"
DEFAULT_CONTROL_TYPE_FIELD = "control_type"
DEFAULT_ACCEPT = "video/mp4"


class OpenAIVideoSyncAdapter(BaseAdapter):
    """Synchronous video contract: multipart ``POST /v1/videos/sync`` -> MP4 bytes."""

    def __init__(self, endpoint, logger):
        super().__init__(endpoint, logger)
        # Video generation is slow; prefer the video default over the short
        # generic one unless the endpoint declares an explicit timeout.
        if getattr(endpoint, "timeout", None) is None:
            self.timeout = VIDEO_DEFAULT_TIMEOUT
        # Defensive getattr so a duck-typed endpoint may override any of these
        # without requiring a schema field.
        self.route = getattr(endpoint, "route", None) or DEFAULT_ROUTE
        self.file_field = getattr(endpoint, "input_field", None) or DEFAULT_FILE_FIELD
        self.accept = getattr(endpoint, "accept", None) or DEFAULT_ACCEPT
        # Tolerate an OpenAI-style base URL ending in ``/v1`` so we don't build a
        # doubled ``/v1/v1`` when the route already carries the ``/v1`` prefix.
        base = self.url
        if self.route.startswith("/v1") and base.endswith("/v1"):
            base = base[:-3]
        self.gen_url = f"{base}{self.route}"
        self.is_nvcf = _is_nvcf_url(self.gen_url)
        self.nvcf_poll_seconds = _nvcf_poll_seconds() if self.is_nvcf else None
        self.request_url = strip_url_credentials(self.gen_url)
        self.logger.info(
            "OpenAIVideoSyncAdapter ready: %s model=%s (timeout %.0fs)",
            self.gen_url,
            self.model,
            self.timeout,
        )

    def invoke(self, payload: Dict[str, Any]) -> Result:
        params = dict(payload.get("params") or {})
        controls = dict(control_media(payload))
        wsm = controls.pop("wsm", None)

        # Preserve the existing path-based behavior for control types other than
        # WSM. WSM uses vllm-omni's request-scoped multipart upload below, so the
        # client and generation server do not need a shared filesystem.
        # Fold each remaining control input into
        # ``extra_params.<modality> = {"control_path": <path>}``, without
        # overriding a modality the config already set (e.g. ``edge: true`` to
        # auto-compute).
        if controls:
            extra = dict(params.get("extra_params") or {})
            for name, item in controls.items():
                if name not in extra and item.get("path"):
                    extra[name] = {"control_path": item["path"]}
            params["extra_params"] = extra

        primary = primary_media(payload)
        request = VideoRequest(
            url=self.gen_url,
            prompt=payload.get("prompt") or "",
            model=self.model,
            parameters=params,
            reference=_upload(primary, "input.png", "image/png"),
            control_reference=_upload(wsm, "wsm.mp4", "video/mp4"),
            input_field=self.file_field,
        )

        headers = {"Accept": self.accept}
        if self.is_nvcf:
            headers["NVCF-POLL-SECONDS"] = str(
                min(self.nvcf_poll_seconds, max(1, int(self.timeout) - 1))
            )
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        deadline = time.monotonic() + self.timeout
        resp = request.submit(requests.post, headers=headers, timeout=self.timeout)
        nvcf_request_id = None
        if self.is_nvcf and resp.status_code == 202:
            resp, nvcf_request_id = self._poll_nvcf(resp, headers, deadline)
        if not resp.ok:
            # raise_for_status() drops the response body, but that body holds the
            # real reason (a 422 field error, a guardrail rejection, ...).
            # Surface it so the pipeline log shows the cause directly.
            detail = (resp.text or "").strip()
            raise requests.HTTPError(
                f"video NIM {self.gen_url} returned HTTP {resp.status_code}: "
                f"{detail[:2000] if detail else '<empty response body>'}",
                response=resp,
            )

        media_bytes = decode_video(resp)
        if not media_bytes:
            ctype = resp.headers.get("content-type", "?")
            raise ValueError(
                f"OpenAIVideoSyncAdapter: empty/undecodable response from {self.gen_url} "
                f"(content-type={ctype}, {len(resp.content)} bytes)"
            )
        # Recorded only now: a 200 with an undecodable body still fails the call.
        self.record_request(request.multipart())
        request_id = nvcf_request_id or resp.headers.get("x-request-id")
        return Result(media_bytes=media_bytes, request_id=request_id)

    def _poll_nvcf(self, response, headers, deadline: float):
        request_id = response.headers.get("NVCF-REQID")
        if not request_id:
            raise ValueError("NVCF returned HTTP 202 without an NVCF-REQID")

        status_url = (
            _nvcf_status_base_url().rstrip("/") + "/" + quote(str(request_id), safe="")
        )
        self.logger.info("NVCF request accepted request_id=%s; polling", request_id)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise requests.Timeout(
                    f"NVCF request {request_id} did not complete within "
                    f"{self.timeout:.0f}s"
                )
            poll_headers = dict(headers)
            poll_headers["NVCF-POLL-SECONDS"] = str(
                min(self.nvcf_poll_seconds, max(1, int(remaining) - 1))
            )
            response = requests.get(status_url, headers=poll_headers, timeout=remaining)
            if response.status_code != 202:
                self.logger.info(
                    "NVCF request finished request_id=%s status=%s",
                    request_id,
                    response.status_code,
                )
                return response, str(request_id)
            time.sleep(1)


def _upload(media, filename, mime):
    if media is None:
        return None
    return (
        _basename(media.get("path")) or filename,
        media["bytes"],
        media.get("mime", mime),
    )


def _basename(path: Optional[str]) -> Optional[str]:
    """Return the final path component (the upload filename), or ``None``."""
    if not path:
        return None
    return path.replace("\\", "/").rstrip("/").split("/")[-1] or None
