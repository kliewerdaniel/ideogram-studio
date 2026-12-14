# Ideogram Studio

A local, browser-based image generation and editing studio running
**Ideogram 4.6 dev** (MLX 4-bit) on Apple Silicon through **mflux**.

Write a prompt, drop in reference images, get a 1024px image back — entirely on
your own machine. Nothing leaves it.

![Ideogram 4.6 dev MLX 4-bit](https://huggingface.co/Ouinche/Ideogram-4.6-dev-MLX-4bit/resolve/main/assets/showcase/hero-ideogram46-mlx-4bit.jpg)

## Write-up

A detailed blog post — the build story, the reference-editing path, real example
outputs, and exact reproduction steps — is in [BLOG.md](BLOG.md), and published
live at [the site](https://danielkliewer.com/blog/2026-12-14-ideogram-4-6-apple-silicon-mflux-reference-editing).

## Why this build and not a release

Ideogram 4.6 is not in an mflux release. The implementation lives on the
`ideogram-4.6` branch of `felix-ab/mflux` (commit `9bd12ded5edc438676453c09a48f152ed20a82b1`),
and the weights are a community 4-bit conversion of
`ideogram-ai/Ideogram-4.6-dev`:

| | CUDA / diffusers | **MLX / mflux (this repo)** |
|---|---|---|
| Runs on Apple Silicon | no | **yes** |
| Weights on disk | ~19.4 GB bf16 | **9.66 GB (Q4 affine g64)** |
| Backend | PyTorch + CUDA | **MLX + Metal** |
| Text/layout + reference editing | yes | **yes** |

This is **not an official Ideogram release**, is **not affiliated with Ideogram**, and
is **not a parity-validated conversion**. Treat output as a strong community port,
not a certified one.

## Which mflux build is actually used

Generation runs on **`.venv-db`**, installed with the **vendored mflux build that
ships in this repo** at `packaging/vendor/mflux-src` (the DiffusionBear vendored
source; `pip install --no-deps packaging/vendor/mflux-src`). It ships the working
`ideogram4`/`ideogram46` and handles this checkpoint's packed embeddings. The
`felix-ab/mflux@ideogram-4.6` branch is **not** used — it produces blank images
for this checkpoint (a 1/8-wide embedding, 512 instead of 4096). `start.sh` runs
on `.venv-db`, verifies the vendored `ideogram4` tree, and exits with an explicit
message if it is missing. Reference editing (`img2img`/`edit`) additionally uses
`backend/staged_mflux.py` — the `Ideogram46Adapter`, vendored from DiffusionBear
(MIT) — because the vendored txt2img `generate_image` path does not expose
reference conditioning.

## Requirements

- Apple Silicon Mac, macOS 14+
- ~15 GB free disk (9.7 GB weights + headroom)
- Python 3.13
- No `uv` required — plain `pip` in a venv is fine

## Install

```bash
cd ideogram-studio

/opt/homebrew/bin/python3.13 -m venv .venv-db
.venv-db/bin/pip install --upgrade pip
.venv-db/bin/pip install fastapi uvicorn python-multipart huggingface_hub
.venv-db/bin/pip install --no-deps packaging/vendor/mflux-src
```

> **Use `.venv-db` with the vendored mflux build — not `.venv`.** `.venv` has the
> `felix-ab/mflux@ideogram-4.6` branch, which produces blank images for this
> checkpoint. The vendored build (the source that ships the working
> `ideogram4`/`ideogram46` and handles packed embeddings) is what must be present
> in `.venv-db` (vendored in this repo at `packaging/vendor/mflux-src`);
> `start.sh` runs on `.venv-db` and verifies the vendored `ideogram4` tree before
> serving, exiting with an explicit message if it is missing. If you rebuild the
> venv, install the vendored mflux build, not the `felix-ab` branch.

Then fetch the weights (~9.0 GB, image-model component only, one time):

```bash
./scripts/fetch_weights.sh
```

The script checks free space, downloads with the Xet transfer backend, and removes
empty `*.incomplete` chunk husks `huggingface_hub` leaves behind.

**Verify the download before first use.** A truncated shard fails later at
model-load time with a misleading `FileNotFoundError: No safetensors files found in
.../<component>` — which reads like a bad path rather than a bad download:

```bash
.venv-db/bin/python scripts/verify_weights.py
```

## Run

```bash
./start.sh          # → http://127.0.0.1:8787
```

The model loads lazily on the first generate (9.66 GB, ~1–3 min depending on the
machine). Generation is serialized — one job at a time, because Metal is a single
GPU. Check `GET /api/status` before relaunching: a background server can survive
into the next turn with the model already resident, and restarting throws away the
load.

## Modes

| Mode | What it does | Notes |
| --- | --- | --- |
| **Text → Image** | Prompt only | Dimensions are multiples of 16; defaults to the reference-free square |
| **Image → Image** | Source image + prompt | Restyle/relight the whole frame; no strength knob |
| **Reference edit** | 1–N reference images + instruction | First image is the edit source; the rest are additional references |

There is **no inpaint mode**. This checkpoint path has no mask input, so a mask
upload would silently do nothing — the UI and API reject the concept instead. For
a localized change, describe it for the whole frame, or composite in post.

Reference order is significant: the **first** image is the edit source; the rest
are additional references. Multi-reference editing is wired but not
quality-benchmarked by the converter — treat 2+ references as experimental and
check the first frame.

`snapback` (default on) diff-snaps the result toward the first reference. Keep it
on for fidelity; turn it off for heavy restaging, or it will resist the change.

## Workflows

The right-hand panel stores named workflows — mode, prompt, seed, steps, snapback
and resolution. They persist in `workflows/*.json` across restarts. Three are
seeded:

- **Sketch to photorealistic** — the headline edit: sketch in, photo out.
- **Style transfer (keep composition)** — repaint in a style, hold the framing.
- **Object swap (whole frame)** — replace an object and name what must stay;
  no mask exists, so the prompt carries the preservation.

## Layout

```
ideogram-studio/
├── start.sh                 # launcher
├── LICENSE                  # MIT — code only
├── NOTICE                   # third-party licenses (weights are Ideogram 4.6 non-commercial)
├── scripts/
│   ├── fetch_weights.sh     # download the ~9.7 GB weights
│   └── verify_weights.py    # byte-verify against the HF tree API
├── packaging/
│   └── vendor/
│       └── mflux-src/       # vendored mflux build (DiffusionBear) that runs this checkpoint
├── docs/
│   └── images/              # example outputs referenced by BLOG.md (PNG + metadata sidecar)
├── backend/
│   ├── app.py               # FastAPI routes
│   ├── engine.py            # mflux wrapper: model cache, jobs, phases (t2i direct, edits via staged adapter)
│   ├── staged_mflux.py      # vendored DiffusionBear (MIT) Ideogram46Adapter for reference editing
│   └── ui.html              # the browser UI (one file, no build step)
├── workflows/               # saved workflows (JSON)
│
# --- gitignored: fetched or generated at runtime ---
├── models/                  # weights — gitignored, fetched by script
├── outputs/                 # generated PNGs + sidecar metadata — gitignored
├── uploads/                 # reference images you drop in — gitignored
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/status` | model state, presets, recent jobs |
| `POST` | `/api/generate` | multipart: `mode`, `prompt`, `seed`, `steps`, `snapback`, `width`, `height`, `output_resolution`, `low_ram`, plus `images` |
| `GET` | `/api/jobs/{id}` | poll a job (phase, progress, result) |
| `GET` | `/api/images` · `/api/images/{name}` | gallery + PNG |
| `GET`/`POST`/`DELETE` | `/api/workflows[/{id}]` | saved workflows |

Generate:

```bash
curl -s -X POST http://127.0.0.1:8787/api/generate \
  -F mode=edit \
  -F "prompt=Replace the background behind the man. Keep him exactly as he is." \
  -F seed=42 -F steps=12 -F snapback=true -F output_resolution=1024 \
  -F "images=@/path/to/source.jpg"
```

Field rules that bite:

- The upload field is **`images`**, not `images[]`.
- Reference modes validate at worker time, after `job_id` is returned — poll
  before declaring success.
- **`guidance`, `negative_prompt`, `strength` and `mask` do not exist on this
  path.** The model is guidance-free and has no mask input. Do not put them in
  workflows; they create the illusion of controls that do nothing.
- `width`/`height` must be multiples of **16** (not 32) and are checked at submit
  time in the app, so a bad size returns 400 instead of failing a batch of ten
  inside the worker.

## Performance

Measure on your machine; do not quote a number you have not seen. The first job
includes the ~9.7 GB weight load; later jobs reuse the resident model. Time scales
with pixel count and step count (10 vs 12).

A job sitting at ~0% CPU with a flat progress bar for over a minute is
**thrashing swap**, not computing — close other apps, or tick **Low RAM mode**,
and retry.

## License

**The code is MIT.** The **model weights are not MIT** and are not distributed
here. They are governed by the **Ideogram 4.6 Non-Commercial Model Agreement**:
non-commercial use, and commercial use under the agreement's revenue threshold
(under US$1M annual revenue including affiliates). Offering the model as an API or
hosting service requires a separate agreement. Read it before redistributing
weights or shipping a product. See `NOTICE` for attribution. `mflux` is Apache-2.0.

## Credits

Weights: [Ouinche/Ideogram-4.6-dev-MLX-4bit](https://huggingface.co/Ouinche/Ideogram-4.6-dev-MLX-4bit)
(a community conversion of [ideogram-ai/Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)),
quantized directly from BF16 to MLX Q4 affine g64.

Runtime: [mflux](https://github.com/felix-ab/mflux) `ideogram-4.6` branch
(upstream [mflux-community/mflux](https://github.com/mflux-community/mflux), Apache-2.0).

## Known quirks of this setup

- **Reference edits use a resident staged adapter; t2i stays on the direct model.**
  `img2img` / `edit` runs the staged `Ideogram46Adapter` in `keep_resident` mode, so
  after the first edit its text encoder / DiT / VAE stay loaded and consecutive
  edits skip the reload. Modes are single-slot: switching to `t2i` (or back) evicts
  the other backend, so only one full model is resident at a time and the first job
  of a new mode is cold (the reload is fast afterwards — the OS page cache holds
  the weights). Measured on this machine (512x512 / 8 steps, seed 42): t2i ≈ 25 s
  warm; a one-reference edit ≈ 31 s warm (resident) vs ≈ 33 s with a fresh adapter
  per call. The first edit after a cold start / mode switch pays component load.
  In-process the resident edit is ~20% faster than a cold adapter load; wall-clock
  is dominated by the 8-step denoise at 512 (~31 s), not the reload.
- **The vendored build handles this checkpoint without the felix-ab workarounds.**
  Packed 4-bit embeddings and the `low_memory` text-encoder path that broke the
  `felix-ab` branch are not a problem on the vendored build in `.venv-db`, and that
  branch is not used — so the packing-repair / low_memory-off hacks from the old
  branch are not applied here. If a future switch back to the felix-ab branch,
  re-read those notes; the failure is a 1/8-wide embedding (512 instead of 4096),
  not a bad prompt.
- **There is no guidance / negative / strength / mask on this path.** The model is
  guidance-free and has no mask input, and the engine rejects `inpaint` instead of
  silently ignoring it. The staged adapter likewise takes no strength/mask.
- **A job at ~0% CPU with a flat bar for over a minute is swap thrashing**, not
  computing — close other apps, or tick Low RAM mode, and retry.
