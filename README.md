# Viral Clip Forge

[![Browser Demo](https://img.shields.io/badge/Browser%20Demo-GitHub%20Pages-blue)](https://aryann-4.github.io/viral-clipper/)
[![Legacy Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aryann-4/viral-clipper/blob/main/Viral_Clipper_Demo.ipynb)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Aryann-4/viral-clipper?quickstart=1)
[![Example Output](https://img.shields.io/badge/Example-Output%20Video-blue)](docs/demo.mp4)
[![GitHub](https://img.shields.io/badge/GitHub-Aryann--4%2Fviral--clipper-black)](https://github.com/Aryann-4/viral-clipper)

A fully local, free, open-source alternative to OpusClip for turning one long
video into several captioned, vertical 9:16 highlights.

## 🚀 Browser Demo (no Colab, no backend)

**Open the browser app:** <https://aryann-4.github.io/viral-clipper/>

This is a single static GitHub Pages site. Upload a video and the whole pipeline
runs in your browser with WebAssembly — there is no Gradio server, no Colab
notebook, no account, and no paid API.

- **First run downloads** the FFmpeg core (~31 MB, vendored in this repo) and a
  Whisper model (from Hugging Face). Both are cached by the browser afterward.
- **After the first load**, the FFmpeg core, Transformers.js script, and cached
  model are stored in the browser cache, so repeat runs usually work offline.
- **Browser MVP scope:** English speech, `tiny.en`/`base.en` Whisper, 30/45/60
  second targets, 1–3 clips, center-crop reframing, burned captions with
  active-word highlighting, and local scoring. Files above 600 MB are rejected
  with a friendly message.
- **Not in the browser MVP:** face-aware crop, non-English models, Ollama
  reranking, and editable ASS/JSON downloads. Use the local Python app below
  for those.

**Example output:** [docs/demo.mp4](docs/demo.mp4) — a rendered 9:16 clip with
reframing, burned-in captions, and active-word highlighting.

The legacy paths still work if you want the full Python feature set:

- **[Legacy Google Colab notebook](https://colab.research.google.com/github/Aryann-4/viral-clipper/blob/main/Viral_Clipper_Demo.ipynb)** — run the cells, wait for a temporary Gradio URL, then upload a video. Requires a Google account.
- **[GitHub Codespaces](https://codespaces.new/Aryann-4/viral-clipper?quickstart=1)** — full dev environment in the browser; follow the setup below and bind to `0.0.0.0`. Requires a GitHub account.

### Full local Python app

When you want every feature, run the script locally:

- **faster-whisper** (`base` or `small`) for word-level speech transcription
- **FFmpeg / FFprobe** for probing, trimming, reframing, encoding, and burning captions
- **OpenCV Haar cascades** for optional face-aware horizontal reframing
- **Full, split, and viral-template layouts** — streamer webcam on top,
  gameplay below, or a styled Short with a headline, big quote, and branding
- **Automatic camera punch-ins** planned from audio energy and visual motion
- **YouTube Shorts titles, descriptions, and hashtags** generated locally for
  every clip
- **Scheduled automation** that renders one Short per source and uploads it as a
  private YouTube draft for your review
- **ASS subtitles** with short phrases, bold outlines, and an active-word highlight
- **NumPy** audio-energy analysis plus a transparent transcript scoring heuristic
- **Optional Ollama** local LLM reranking (disabled by default)
- **Gradio** local browser UI and a scriptable CLI

Neither the browser app nor the Python app uses paid APIs, accounts, tokens, or
subscriptions. The optional Colab/Codespaces environments require a Google or
GitHub account. The first Whisper run in either app downloads a free model from
Hugging Face once; after that it can run offline locally.

## ▶️ YouTube links (local app only)

Paste a YouTube URL instead of a file — the full video is **not** downloaded to
your disk. The app uses the free `yt-dlp` package to resolve a direct stream,
extracts only the audio needed for transcription, and asks FFmpeg to fetch just
the selected video ranges when rendering each clip.

```bash
python app.py --cli --youtube "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3
# --input also accepts a YouTube URL
python app.py --cli --input "https://youtu.be/VIDEO_ID" --duration 45 --clips 2
```

In the Gradio UI, open the **▶️ YouTube URL** tab under **"1. Choose your
source"**, paste the link, and press **Find & render highlights**. The URL takes
precedence over a local path or uploaded file.

Notes:

- Requires `yt-dlp` (included in `requirements.txt`) and internet access.
- Prefers the original/default audio track, so YouTube auto-dubs do not change
  the transcript language.
- Only the audio track (a few MB) and small frame samples are written to a
  temporary directory, which is deleted after the run. No video file is saved.
- Audio is fetched in 1 MB chunks via yt-dlp to avoid YouTube's per-connection
  throttle, which can otherwise reduce a long download to ~30–80 KB/s even on a
  fast connection.
- Single finished videos only; playlists and live streams are rejected with a
  clear message.
- Only public videos your network can reach are supported. Respect YouTube's
  terms of service and local laws.
- The browser-only GitHub Pages app cannot do this: browsers cannot read
  YouTube streams directly because of CORS. Use the local Python app.

## 🤖 Automated Shorts (scheduled draft uploads)

`automation.py` turns the pipeline into a hands-off batch job:

1. Watches `automation/inbox/` for new videos and `automation/queue.txt` for
   YouTube URLs or local paths.
2. Renders **one best Short per source** with your configured layout, camera
   moves, and captions.
3. Writes a title, description, tags, and hashtags for each clip.
4. Uploads the finished MP4 to YouTube as a **private draft** using the official
   YouTube Data API (free quota, your own OAuth credentials).
5. Writes `automation/REVIEW.html` and `automation/REVIEW.md` with draft links,
   YouTube Studio edit links, and copy-ready descriptions.

**It does not publish publicly by default.** You review each draft in YouTube
Studio and publish it yourself. Set `"privacy_status": "unlisted"` if you want a
shareable review link; only `"public"` makes an upload live immediately.

### 1. Install the optional upload dependencies

Rendering and metadata work without these; only draft uploads need them.
Activate the **same virtual environment you use to run the app** first:

```bash
cd viral-clipper
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-automation.txt
```

If you use a different environment (for example `~/clipper-venv`), activate that
one instead, or call its interpreter directly:

```bash
~/clipper-venv/bin/python -m pip install -r requirements-automation.txt
~/clipper-venv/bin/python automation.py --check
```

Do **not** install into Debian/Ubuntu system Python. It is externally managed
(PEP 668) and will refuse with `error: externally-managed-environment`.

### 2. Create free YouTube OAuth credentials

1. Open the [Google Cloud Console](https://console.cloud.google.com/) and create
   a project.
2. Enable **YouTube Data API v3** under **APIs & Services → Library**.
3. Configure the **OAuth consent screen** as *External*, and add your own Google
   account as a **test user**.
4. Under **Credentials → Create credentials → OAuth client ID**, choose
   **Desktop app**, then download the JSON.
5. Save it as `automation/client_secret.json`.

This is a one-time setup and does not require a paid Google Cloud plan.

> **Testing-mode tokens:** while the OAuth app is in *Testing* status, Google
> expires refresh tokens after 7 days. If uploads suddenly fail with an auth
> error, run `python automation.py --auth` again. For a personal channel you can
> also set the app to *In production* (an unverified app shows a warning, but is
> fine for your own account).

### 3. Configure the automation

```bash
cp automation.example.json automation.json
```

Edit `automation.json`:

| Key | Meaning | Default |
|---|---|---|
| `inbox` | Folder scanned for new video files | `automation/inbox` |
| `queue_file` | One YouTube URL or local path per line; `#` comments allowed | `automation/queue.txt` |
| `output_dir` | Ready-to-review packages | `automation/ready` |
| `layout` | `full`, `split`, or `template` | `template` |
| `fallback_layout` | Used when no streamer webcam is found | `full` |
| `duration` | Target Short length in seconds | `45` |
| `camera` | `auto` punch-ins or `off` | `auto` |
| `youtube.enabled` | Upload drafts automatically | `true` |
| `youtube.privacy_status` | `private`, `unlisted`, or `public` | `private` |
| `youtube.category_id` | YouTube category, or `auto` to infer gaming/fitness/food | `auto` |
| `min_age_seconds` | Ignore files still being copied | `30` |
| `max_attempts` | Upload retries before manual intervention | `2` |

Paths are resolved relative to `automation.json`.

### 4. Connect your channel once

```bash
python automation.py --auth
```

A browser window opens for Google sign-in. The refresh token is saved to
`automation/token.json` (chmod 600 when possible). Both `automation.json`,
`automation/`, and the token are git-ignored — never commit them.

### 5. Add source videos and run

```bash
# Drop your own long-form videos here, or add links to the queue:
cp ~/Videos/my_stream.mp4 automation/inbox/
echo "https://www.youtube.com/watch?v=VIDEO_ID" >> automation/queue.txt

python automation.py --check      # validate FFmpeg, config, and OAuth files
python automation.py --run        # render + upload private drafts
```

Useful variants:

```bash
# Render packages without uploading (review them first)
python automation.py --no-upload --run

# A later --run with youtube.enabled=true uploads already-rendered packages
python automation.py --run

python automation.py --status     # status of every source
python automation.py --review     # regenerate REVIEW.md / REVIEW.html
```

Each source gets one folder under `automation/ready/`:

```
automation/ready/20261215-083034_my-stream/
├── ..._clip01_....mp4          # 1080×1920 Short
├── ..._clip01_....ass          # editable captions
├── ..._clip01_....youtube.txt  # title, description, hashtags
├── ..._manifest.json           # scores, shots, transcript, metadata
└── upload.json                 # upload request/result/verification
```

Processed sources are fingerprinted in `automation/state.json`, so the scheduled
job will not render or upload the same file twice. Failed uploads are retried
without re-rendering; failed renders retry up to `max_attempts`.

### 6. Schedule it

Run a batch every few hours with cron:

```cron
0 */6 * * * cd /path/to/viral-clipper && .venv/bin/python automation.py --run >> automation/cron.log 2>&1
```

Or run it daily at 9am:

```cron
0 9 * * * cd /path/to/viral-clipper && .venv/bin/python automation.py --run >> automation/cron.log 2>&1
```

Check `automation/REVIEW.html` after each run, watch the private drafts, and
publish the ones you like.

### Quota and rights limits

- Uploading costs **1,600 quota units** per video. The free default quota is
  **10,000 units/day**, so expect roughly **6 uploads per day** unless you request
  a free quota increase in Google Cloud.
- Process only videos you own or have explicit rights to reuse. Re-uploading
  other creators' content can lead to copyright claims or channel strikes.
- The YouTube API has no true “draft” state; an uploaded `private` video is the
  equivalent. It is visible to you in YouTube Studio and can be deleted before
  publishing.
- The automation uses your OAuth token only for uploads and verification. It does
  not read your channel, change existing videos, or publish anything.
- `automation/client_secret.json`, `automation/token.json`, rendered packages,
  and `automation/state.json` are git-ignored. Never share or commit them.

---

## Directory structure

```
viral-clipper/
├── app.py                      # Complete CLI + Gradio UI + processing pipeline
├── automation.py               # Scheduled batch: render, metadata, draft uploads
├── automation.example.json     # Automation config template
├── requirements.txt            # Python dependencies (all free/open source)
├── requirements-automation.txt # Optional YouTube upload dependencies
├── Viral_Clipper_Demo.ipynb    # Legacy/optional Colab notebook
├── README.md
├── .gitignore
├── tests/                      # Offline regression tests
├── docs/                       # Browser-only GitHub Pages site
│   ├── index.html              # Interactive browser app UI
│   ├── app.js                  # Browser runtime: WASM FFmpeg + Transformers.js
│   ├── core.js                 # Pure JS scoring, selection, ASS caption builder
│   ├── demo.mp4                # Example rendered output clip
│   └── vendor/ffmpeg/          # Vendored ffmpeg.wasm core, worker and font
└── output_clips/               # Generated MP4 clips, ASS captions, JSON manifest
    └── .gitkeep
```

At runtime the following local cache/output locations are also used:

```
~/.cache/viral-clipper/whisper/   # faster-whisper model cache
output_clips/                     # clips, captions, metadata and manifest
automation/inbox/                 # drop source videos here
automation/ready/                 # Short packages + upload.json
automation/REVIEW.html            # draft review page
automation/state.json             # processed-source tracking
```

## Tests

```bash
python -m unittest discover -s tests
```

The tests are offline: they cover split/template crops, stable webcam
detection, camera shot planning, payoff scoring, YouTube metadata generation,
YouTube URL/stream selection, and the scheduled automation config/state/review
helpers without contacting YouTube.

---

## Requirements

### Browser app

A modern Chromium/Firefox/Safari browser with WebAssembly and Web Workers, plus
internet access on first load for the Whisper model. No Python, FFmpeg install,
Colab, or account is needed.

### Full local Python app

- Python **3.10+** (3.11 or 3.12 is the safest choice)
- FFmpeg **5.0+** with `libass` and `libx264`
- `yt-dlp` (installed by `pip install -r requirements.txt`) for YouTube URLs
- A CUDA GPU is optional. CPU-only operation is fully supported and automatic.

Check your FFmpeg build includes the subtitle renderer:

```bash
ffmpeg -hide_banner -filters | grep -E " ass | subtitles "
```

You should see both `ass` and `subtitles`. If not, install a standard/full
FFmpeg build from your OS package manager.

---

## Installation

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y ffmpeg python3 python3-venv python3-pip
cd viral-clipper
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### macOS (Homebrew)

```bash
brew install ffmpeg python@3.12
cd viral-clipper
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
winget install Gyan.FFmpeg
winget install Python.Python.3.12
cd viral-clipper
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

Verify the installation:

```bash
ffmpeg -version
ffprobe -version
python -c "import faster_whisper, gradio, cv2, numpy; print('Python dependencies ready')"
```

---

## Launch the local web UI

```bash
cd viral-clipper
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python app.py
```

Open <http://127.0.0.1:7860> if the browser does not open automatically.

Useful UI/launch options:

```bash
python app.py --host 127.0.0.1 --port 7861 --no-browser
python app.py --ffmpeg /usr/local/bin/ffmpeg --ffprobe /usr/local/bin/ffprobe
```

In GitHub Codespaces, install the system tool first and bind to all interfaces:

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
pip install -r requirements.txt
python app.py --host 0.0.0.0 --no-browser
```

Then forward port `7860` in the Codespaces Ports panel.

The UI lets you:

1. Upload an MP4/MKV/MOV/WebM, paste a local path, or paste a YouTube URL.
2. Pick a 30, 45, or 60 second target and 1–5 clips.
3. Choose a layout: full frame, split (streamer top / gameplay bottom), or the
   viral template with headline, big quote, and optional brand overlay.
4. Keep camera moves on **Auto** for planned punch-ins, or turn them off for a
   steady frame.
5. Toggle burned-in captions, and optionally enable local Ollama reranking
   under **Advanced settings**.
6. Preview clips in the gallery, read the score/transcript details, and copy
   ready-to-paste YouTube metadata from the **YouTube metadata** tab.
7. Download clips, captions, `.youtube.txt` metadata, and the manifest from the
   files list.

---

## Command-line usage

```bash
# Basic: three ~45-second clips using the base Whisper model
python app.py --cli --input /path/to/podcast.mp4 --duration 45 --clips 3

# Faster CPU run with the smaller model and no face tracking
python app.py --cli \
  --input /path/to/video.mkv \
  --duration 30 \
  --clips 5 \
  --model base \
  --device cpu \
  --crop center

# Higher-accuracy transcription
python app.py --cli --input talk.mp4 --duration 60 --clips 3 --model small

# From a YouTube link (no full video file is saved)
python app.py --cli --youtube "https://www.youtube.com/watch?v=VIDEO_ID" --clips 3

# Gaming Shorts layout: streamer webcam on top, gameplay below
python app.py --cli \
  --youtube "https://www.youtube.com/watch?v=VIDEO_ID" \
  --layout split \
  --clips 3

# Split layout with a manual webcam crop (normalized x,y,w,h)
python app.py --cli \
  --input stream.mp4 \
  --layout split \
  --facecam-crop 0.70,0.55,0.28,0.40 \
  --clips 3

# Styled viral template (headline + big quote + optional brand)
python app.py --cli \
  --input stream.mp4 \
  --layout template \
  --headline "Kai tells fugitives to shoot" \
  --quote "SHOOT AND SHOOT YOURSELVES!" \
  --brand-image ./brand.png \
  --clips 3

# Auto camera moves: hook push-in + beat-synced punch-ins
python app.py --cli \
  --input stream.mp4 \
  --layout template \
  --camera auto \
  --clips 3

# Disable camera moves for a steady frame
python app.py --cli --input stream.mp4 --camera off --clips 3

# Optional local LLM reranking
ollama serve
ollama pull llama3.2
python app.py --cli \
  --input talk.mp4 \
  --duration 45 \
  --clips 3 \
  --ollama-model llama3.2

# Custom paths and output folder
python app.py --cli \
  --input ./videos/interview.mp4 \
  --duration 30 \
  --clips 3 \
  --crop face \
  --ffmpeg /usr/bin/ffmpeg \
  --ffprobe /usr/bin/ffprobe \
  --output-dir ./output_clips
```

The CLI prints progress and a JSON summary containing every output path, score,
score breakdown, transcript snippet, and the manifest location.

### CLI reference

| Option | Description | Default |
|---|---|---|
| `--cli` | Run the pipeline instead of the UI | UI |
| `--input PATH_OR_URL` | Local video file or YouTube URL (required with `--cli`) | — |
| `--youtube URL` | YouTube URL alias for `--input` | — |
| `--duration {30,45,60}` | Target highlight length | `45` |
| `--clips N` | Number of highlights (1–5) | `3` |
| `--model {base,small}` | faster-whisper model | `base` |
| `--language CODE` | Force a language, e.g. `en`, `hi`, `es`; omit to auto-detect | auto |
| `--crop {face,center}` | Reframing strategy | `face` |
| `--layout {full,split,template}` | Full-frame, split, or styled viral template | `full` |
| `--camera {auto,off}` | Auto punch-ins/push-ins from beats, or a steady frame | `auto` |
| `--facecam-crop X,Y,W,H` | Manual streamer webcam crop for split/template, normalized 0–1 | auto-detect |
| `--headline TEXT` | Template headline at seam | auto |
| `--quote TEXT` | Template big quote | auto |
| `--brand-image PATH` | Template bottom-right brand image | none |
| `--brand-width N` | Brand width as frame fraction (0.05–0.9) | `0.40` |
| `--no-captions` | Do not burn captions | captions on |
| `--device {auto,cpu,cuda}` | Whisper device | `auto` |
| `--compute-type TYPE` | `auto`, `int8`, `float16`, `int8_float16`, `float32` | `auto` |
| `--ollama-model NAME` | Enable local Ollama reranking | off |
| `--ollama-url URL` | Local Ollama URL (localhost only) | `http://127.0.0.1:11434` |
| `--output-dir PATH` | Output folder | `./output_clips` |
| `--ffmpeg PATH` | Custom FFmpeg binary | PATH |
| `--ffprobe PATH` | Custom FFprobe binary | PATH |
| `--host`, `--port` | UI bind address and port | `127.0.0.1`, `7860` |
| `--no-browser` | Do not auto-open a browser | off |
| `--share` | Create a temporary public Gradio URL (for Colab/Kaggle) | off |
| `--verbose` | Debug logging | off |

---

## Output

Each run writes directly into the chosen output folder (default
`output_clips/`):

```
output_clips/
├── myvideo_20261126-071500-a1b2c3_clip01_0032s_0076s.mp4
├── myvideo_20261126-071500-a1b2c3_clip01_0032s_0076s.ass
├── myvideo_20261126-071500-a1b2c3_clip01_0032s_0076s.youtube.txt
├── myvideo_20261126-071500-a1b2c3_clip02_0104s_0149s.mp4
├── myvideo_20261126-071500-a1b2c3_clip02_0104s_0149s.ass
├── myvideo_20261126-071500-a1b2c3_clip02_0104s_0149s.youtube.txt
└── myvideo_20261126-071500-a1b2c3_manifest.json
```

- **MP4**: H.264/AAC, 1080×1920, 30 fps, fast-start enabled for social uploads.
- **ASS**: editable captions, useful for revisions or other editors.
- **`.youtube.txt`**: title, alternate titles, description, hashtags, and tags
  for that clip, ready to paste into YouTube Shorts.
- **JSON**: source metadata, settings, Whisper backend/language, sentence units,
  per-clip scores and breakdowns (including the payoff position), face-tracking
  status, the planned camera `shots`, the generated `youtube` metadata, and
  warnings.

All clips are non-overlapping and start/end on sentence or clause boundaries,
with a small amount of padding so speech is not clipped.

### YouTube Shorts titles & descriptions

Every clip gets metadata generated locally from its own transcript — no paid
API, account, or network request. Each result includes:

- a **title** (roughly 40–72 characters, with a niche emoji when one fits)
- up to two **alternate titles** for A/B testing
- a **description** with a two-sentence summary, a retention hook, a
  layout-aware call to action, and hashtags
- **hashtags** and comma-separated **tags**, biased toward the detected niche
  (gaming titles, GTA/Valorant/Fortnite, cooking, fitness, lifestyle, and so on)

The same text is written to `<clip>.youtube.txt`, exposed in the UI's
**YouTube metadata** tab, and stored under each clip's `youtube` key in the
manifest.

---

## How highlights are selected

The pipeline does not rely on a black-box service. Each candidate receives a
transparent 0–100 score built from:

| Signal | What it measures |
|---|---|
| **Hook** | Questions, direct address, numbers, curiosity/emotion words in the opening |
| **Audio energy** | Mean and peak RMS energy from a 50 ms envelope, normalized to the source |
| **Payoff** | Whether the loudest beat lands after the opening and before the clip ends |
| **Keywords** | Density of high-value/emotion vocabulary |
| **Pace** | Words per minute near an engaging short-form range |
| **Clarity** | Penalizes filler-word density |
| **Completeness** | Ends on a complete sentence, not mid-thought |
| **Length** | Closeness to the requested 30/45/60 seconds |

Candidate windows are built from sentence units (with long monologues split at
pauses/clauses), then greedily selected highest-score-first with a 1.5-second
non-overlap gap. If fewer non-overlapping clips fit than requested, the app
warns you rather than silently reusing footage.

Optional Ollama reranking sends only the shortlisted transcript text to a
**local** model and blends its score 65/35 with the deterministic score. If
Ollama is unavailable the app logs a warning and continues with heuristics.

The **payoff** signal measures where the loudest moment falls inside a candidate.
Clips that open with a hook and then build to a peak score higher than clips that
peak in the first second or trail off. Combined with the existing energy and hook
weights, this keeps selected windows centred on the moment that made the source
worth clipping.

---

## Camera moves and shot planning

The default `--camera auto` reflects what performs in gaming and lifestyle
Shorts: a tight opening, a push-in on each strong beat, and a wide release
before the next beat. For every rendered clip the app:

1. Samples visual motion at 4 fps (cuts, whips, fast gameplay raise it).
2. Finds loudness peaks and hook/emotion words in the transcript.
3. Cuts the clip into 2.2–4 s camera beats, snapping boundaries to nearby
   motion/audio/word peaks.
4. Assigns each beat a zoom target: a tight hook push-in, alternating push-ins
   and releases on high-energy beats, and a settle back to 1.0× so the ending
   loops cleanly. Split/template layouts use the same plan with a smaller
   amplitude so the bands stay readable.
5. Renders the moves with FFmpeg `zoompan` over a 1.5× upscale for smooth,
   jitter-free punch-ins.

Use `--camera off` to keep a steady frame. The chosen beats and zoom values are
written to the manifest under each clip's `shots` array, so you can see exactly
what the planner did.

---

## Reframing and captions

- Sources are scaled with aspect-ratio preservation to cover 1080×1920 and
  center-cropped vertically.
- In **Face-aware** mode, frames are sampled at 2 fps, the dominant frontal face
  is detected with OpenCV, the path is median-smoothed and EMA-smoothed, and
  FFmpeg uses a piecewise-linear crop expression for horizontal tracking. If no
  reliable face is found, it falls back to a stable center crop.
- Vertical sources narrower than 9:16 are center-cropped vertically.
- **Split layout** (`--layout split`) mirrors gaming Shorts: the streamer webcam
  fills the top 920 px and the full gameplay frame fills the bottom 1000 px of
  the 1080×1920 canvas. The webcam region is detected automatically by tracking
  the face that stays in a stable screen position across frames (webcam
  overlays are fixed; in-game faces move). If detection fails or picks the
  wrong area, pass a manual normalized crop with `--facecam-crop x,y,w,h` (or
  the matching field in the UI). Captions straddle the seam between the two
  bands.
  - **Viral template** (`--layout template`) follows the reference style: a
    smaller streamer band on top, a headline at the seam, a big
    white/yellow/cyan quote in the gameplay area, a small live subtitle on the
    bottom-left, and an optional brand image on the bottom-right. Pass
    `--headline`, `--quote`, and `--brand-image` to control it, or leave them
    blank to auto-generate from the clip transcript.
- Captions are generated as ASS at 1080×1920 with a bold font, thick black
  outline, bottom-center safe-zone margin, short phrases (up to 4 words / 20
  characters / 2.8 s), and the currently spoken word highlighted in yellow.
- The transcript is escaped before writing ASS so braces cannot inject styling.
- Captions are burned with FFmpeg's `ass`/libass filter.

Change the caption font with an environment variable:

```bash
VIRAL_CLIPPER_FONT="DejaVu Sans" python app.py
```

---

## CPU / GPU behavior

- `--device auto` queries CTranslate2 for CUDA devices.
- With CUDA: `float16` is used.
- Without CUDA: **CPU int8** is selected automatically.
- If a CUDA model load fails (for example missing cuDNN), the app retries with
  CPU int8 and records a warning in the manifest.
- Video encoding always uses the broadly compatible `libx264` CPU encoder, so
  the app works on any machine even when NVENC is unavailable.

Rendering is the slowest step on CPU. Use `base`, fewer clips, or a shorter target
first to validate quality.

---

## Error handling

The app fails with actionable messages for:

- Missing or invalid FFmpeg/FFprobe binaries, with install commands
- Unreadable/corrupted containers (FFprobe validation)
- Videos with no video stream, no audio stream, silent audio, or no speech
- FFmpeg build lacking `libass`
- Failed/partial renders (truncated files are removed; center-crop fallback if
  only the dynamic face crop fails)
- Unwritable output directories
- Failed first-time model downloads or incompatible compute types
- Unreachable Ollama server/model (non-fatal warning)
- Partial job failures (newly generated files from the failed job are cleaned up)

---

## Troubleshooting

**`FFmpeg/FFprobe was not found`**  
Install FFmpeg and confirm both binaries are on `PATH`. On Windows, reopen the
terminal after `winget install`.

**Captions are missing / `ass` filter error**  
Your FFmpeg build lacks libass. Install the distro `ffmpeg` package or a full
build from <https://ffmpeg.org/download.html>.

**First transcription is slow or fails**  
The first run downloads the model into `~/.cache/viral-clipper/whisper/`.
Confirm internet access and disk space. Subsequent runs use the cache.

**CUDA errors**  
The app automatically falls back to CPU. Force it with `--device cpu` to skip
the initial GPU attempt.

**Face tracking misses the subject**  
Haar cascades work best with a clear, front-facing face. Use `--crop center` for
screen recordings, gameplay, or non-human subjects.

**Split layout says it could not detect the streamer webcam**  
Auto-detection needs a visible frontal face. Find the webcam's position in the
source and pass it as normalized `x,y,w,h` coordinates, for example
`--facecam-crop 0.70,0.55,0.28,0.40`. In the UI, use the **Streamer webcam crop**
field. Values are fractions of the source width/height, with `0,0` at the
top-left.

**`error: externally-managed-environment` when installing**

You ran system `pip` instead of the project virtualenv. Activate it first
(`source .venv/bin/activate`) or use its interpreter directly
(`.venv/bin/python -m pip install ...`). Do not use `--break-system-packages`.

**YouTube link fails**  
Update yt-dlp with `pip install -U yt-dlp`. Live streams, playlists, private or
region-blocked videos are not supported. If YouTube blocks the network, try a
different connection or use a local file instead.

**Port already in use**  
`python app.py --port 7861`

**No public Gradio URL with `--share`**
The local server still works; the public `gradio.live` link needs outbound
access to Gradio's tunnel service. Retry the Colab cell or use the forwarded
Codespaces port instead.

**Out of memory**  
Use `--model base`, close other GPU apps, or force `--device cpu`. Rendering
itself uses modest memory at 1080×1920.

---

## Privacy

- The browser app reads your video from your device and never uploads it. Only
  the Whisper model files are fetched from the CDN on first use.
- Local Python: uploaded/local videos are read directly from disk and never
  uploaded; Whisper inference is local.
- YouTube mode contacts YouTube/yt-dlp to resolve the stream and fetches audio
  plus the selected video ranges. No full video is written to disk, and no
  account or paid API is used.
- Gradio binds locally by default (`share=False`); the legacy Colab notebook
  explicitly opts into a temporary public link with `--share`. Analytics/telemetry are disabled.
- Model downloads touch Hugging Face only on first use.
- Ollama reranking is optional, restricted to localhost URLs, and never
  required.
- All generated files remain in your chosen output folder.
