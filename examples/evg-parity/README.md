# EVG image-to-video compatibility example

The example submits a 32×32 PNG, a fixed prompt and seed 42 to a local replay of the synchronous video endpoint. The replay rejects changes to the uploaded bytes, prompt, model or seed. It returns a fixed two-frame VP9 clip so that changes to request construction or artifact handling can be tested independently of model sampling.

From this directory, start `python replay.py` in one terminal. It binds the two localhost ports used by the CDF EVG cookbook, 8000 for chat and 8001 for video. In another terminal, build the candidate wheel and install it in a new environment outside the checkout:

```bash
case_dir="$PWD"
run_dir="$(mktemp -d)"
uv build --wheel ../../packages/generation --out-dir "$run_dir/wheels"
uv venv "$run_dir/env"
uv pip install --python "$run_dir/env/bin/python" "$run_dir"/wheels/*.whl
cp seed.png config.yaml "$run_dir/"
cd "$run_dir"
"$run_dir/env/bin/python" -I "$case_dir/library.py"
cmp library.mp4 "$case_dir/baseline/clip.mp4"
```

The [Python example](library.py) calls `cdf.augmentation.generate_video` with a full endpoint URL and a filename, bytes and MIME type for the upload. It returns video bytes. HTTP errors and decoding failures propagate to the caller. Callers that manage streaming, request IDs or hosted job polling can use `VideoRequest.submit` with their own transport.

Run the same input through the release image, or set `image` to the candidate built from the repo Dockerfile:

```bash
image=nvcr.io/nvidia/cdf-augmentation:1.2.0
mkdir -p output
docker run --rm --network host --user "$(id -u):$(id -g)" \
  -e UV_PROJECT=/workspace -v "$PWD:/case" -w /case "$image" --config config.yaml
python "$case_dir/compare.py" "$case_dir/baseline" output
```

The saved baseline came from release image digest `sha256:96d3d1ab45f04d3163bb31a36e3e5d406d0623d03a5d165590c3751943fc085a`. Compare file names, caption and video bytes, and all metadata fields exactly. Check that the measured duration is nonnegative on each run. The SHA-256 of the 894-byte clip is `f0dba0d497be49fb4f39da1cea1aa0b58c0c1a4ed532e8ba44e9fb1926568ab2`.

The container entry point loads YAML with OmegaConf, resolves the endpoint through the generation factory and calls the executor. The executor reads media through multi-storage-client, calls the adapter and writes the returned bytes. The CLI writes the caption and metadata, including the actual submitted form and media digest. The sync adapter defaults to a 900-second timeout, uses the configured model when present, and JSON-encodes nested form values. The example sets 600 seconds to match CDF. The wheel needs Python 3.11+ and requests. Storage, FFmpeg, PyAV and OpenCV remain in the pipeline runtime.
