# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from cdf.augmentation import VideoRequest, generate_video

image = Path("seed.png")
clip = generate_video(
    VideoRequest(
        url="http://localhost:8001/v1/videos/sync",
        prompt="Hold the blue frame steady.",
        model="your-image-to-video-model",
        parameters={"seed": 42},
        reference=(image.name, image.read_bytes(), "image/png"),
    ),
    timeout=600,
)
Path("library.mp4").write_bytes(clip)
