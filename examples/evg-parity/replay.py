# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local deterministic model responses for the EVG compatibility example."""

from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Thread

HERE = Path(__file__).resolve().parent


class Endpoint(BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/v1/chat/completions":
            answer = json.dumps(
                {
                    "id": "chat-1",
                    "model": "replay",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Hold the blue frame steady.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode()
            mime = "application/json"
        elif self.path == "/v1/videos/sync":
            message = BytesParser(policy=policy.default).parsebytes(
                f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + body
            )
            fields = {
                part.get_param("name", header="content-disposition"): part.get_payload(
                    decode=True
                )
                for part in message.iter_parts()
            }
            expected = {
                "prompt": b"Hold the blue frame steady.",
                "seed": b"42",
                "model": b"your-image-to-video-model",
                "input_reference": (HERE / "seed.png").read_bytes(),
            }
            if fields != expected:
                self.send_error(422, "Unexpected generation inputs")
                return
            answer = (HERE / "replay.mp4").read_bytes()
            mime = "video/mp4"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(answer)))
        self.send_header("x-request-id", "evg-42")
        self.end_headers()
        self.wfile.write(answer)


if __name__ == "__main__":
    with (
        ThreadingHTTPServer(("127.0.0.1", 8000), Endpoint) as chat,
        ThreadingHTTPServer(("127.0.0.1", 8001), Endpoint) as video,
    ):
        Thread(target=chat.serve_forever, daemon=True).start()
        video.serve_forever()
