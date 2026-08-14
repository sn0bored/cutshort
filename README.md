# cutshort

Turn long video into captioned vertical shorts. One Python file on top of
ffmpeg and whisper.cpp. No cloud, no API keys, no watermark, no subscription.
Free forever.

![demo](docs/demo.gif)

Every "AI shorts" SaaS is the same four steps in a trench coat: download the
video, transcribe it, cut the good part, burn captions over a 9:16 reframe.
Those steps have been free and local for years — the tools just never came
glued together. This is the glue. I ran a nightly content pipeline on this
exact engine for months, rendering hundreds of shorts; this is that engine
with the branding pulled out.

The one thing it deliberately does **not** do is pick your moments. Run
`transcript`, read it (or hand it to whatever LLM you like), choose the
timestamps, write a spec. The tool renders; it doesn't taste. That split is
why there's no API key: judgment stays with you, machinery stays local.

## What it does

- **fetch** — download any yt-dlp-supported URL (or normalize a local file),
  preferring h264 ≤1080p for fast decode
- **transcribe** — whisper.cpp → `words.json` with word-level timings, cached
  by content hash so re-runs are free
- **transcript** — timestamped text, the input to your clip-picking
- **cut** — trim, reframe to 1080×1920 (`crop` / `blur` letterbox / `fit`),
  and burn word-synced captions: phrase mode keeps a line on screen while the
  highlight moves word to word — with none of the per-word flashing cheap
  caption tools have (events are contiguous, fades only at line entry/exit)
- **splice** — concat heterogeneous clips cleanly (re-encode, uniform fps)
- **card / hook** — title cards, and a Ken-Burns "living picture" hook with
  a text scrim over any still image
- **music** — a bed under the voice, sidechain-ducked, with `slowed` / `lofi`
  / `cinematic` FX presets
- **build** — one JSON spec → a finished short: cuts (with per-cut speaker
  chips), a sticker hook over the first cut, an outro, music

## Install

```bash
brew install yt-dlp whisper-cpp ffmpeg
mkdir -p ~/.cache/whisper && curl -Lo ~/.cache/whisper/ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin
```

The script itself is stdlib-only Python 3.9+ (PIL is used opportunistically
for exact text measurement if you have it; a heuristic covers you if not).

**Caption burning needs an ffmpeg built with libass.** Some slim builds ship
without it — cutshort probes your installed ffmpegs and picks one that has the
`ass` filter, or tells you plainly when none does (`CUTSHORT_FFMPEG` overrides).

## Use

```bash
# 1. get the video and its word-level transcript
python3 cutshort.py fetch "https://youtube.com/watch?v=..." --workdir work
python3 cutshort.py transcribe work/VIDEO.mp4 --lang en
python3 cutshort.py transcript work/VIDEO.<hash>.words.json

# 2. read the transcript, pick your moment, cut it
python3 cutshort.py cut work/VIDEO.mp4 --start 1:54.1 --end 2:03 \
  --captions work/VIDEO.<hash>.words.json --out short.mp4

# or: several cuts, chips, sticker, outro, music — one spec, one command
python3 cutshort.py build spec.json --out short.mp4
```

A spec is plain JSON — only `cuts` is required:

```json
{
  "slug": "my-short",
  "sticker": "One quest. One dragon.",
  "cuts": [
    {"source": "work/VIDEO.mp4", "captions": "work/VIDEO.<hash>.words.json",
     "start": 114.1, "end": 123.0, "reframe": "crop", "name": "The Shaman"},
    {"source": "work/VIDEO.mp4", "captions": "work/VIDEO.<hash>.words.json",
     "start": 150.9, "end": 155.3, "name": "Sintel"}
  ],
  "outro_text": "Cut with cutshort",
  "outro_sub": "free and local",
  "music": "bed.mp3"
}
```

Useful knobs: `--caption-mode word` (one big word at a time),
`--reframe blur` (blurred letterbox — keeps wide shots whole), `--crop-x`
(nudge the crop window off-center), `--fx slowed` (slowed+reverb music bed),
`CUTSHORT_HIGHLIGHT` / `CUTSHORT_FONT` env for caption color and font.

## Honest limits

- Whisper hallucinates over long music-only stretches (the same line looping
  in the transcript is the tell). Harmless — you're picking speech moments
  anyway — but don't trust timestamps inside instrumental sections.
- The `crop` reframe is a fixed center(±offset) window, not face tracking.
  For centered talking heads that's exactly right; for walk-and-talk footage
  use `--reframe blur`.
- Local transcription speed is your machine's. A 15-minute video takes a few
  minutes on Apple Silicon with the large-v3-turbo model.

## Demo footage

The demo GIF uses [Sintel](https://durian.blender.org) © Blender Foundation,
CC-BY 3.0.

## License

MIT. Do whatever you want with it.

---

Built by [Lanier](https://lanierdev.com), an applied AI studio. More free
tools at [lanierdev.com/tools](https://lanierdev.com/tools).
