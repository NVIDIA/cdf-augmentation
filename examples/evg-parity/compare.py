# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the baseline and candidate output directories from config.yaml."""

import json
import sys
from pathlib import Path

baseline, candidate = map(Path, sys.argv[1:])
assert (
    {p.name for p in baseline.iterdir()}
    == {p.name for p in candidate.iterdir()}
    == {"clip.mp4", "prompt.txt", "metadata.json"}
)
for name in ("clip.mp4", "prompt.txt"):
    assert (baseline / name).read_bytes() == (candidate / name).read_bytes(), name


def metadata(directory):
    record = json.loads((directory / "metadata.json").read_bytes())
    for endpoint in record["endpoints"]:
        assert endpoint.pop("duration_seconds") >= 0
    return record


assert metadata(baseline) == metadata(candidate)
