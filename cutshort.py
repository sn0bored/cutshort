#!/usr/bin/env python3
"""
cutshort — turn long video into captioned vertical shorts.

A dependency-light engine: Python stdlib + ffmpeg/ffprobe, yt-dlp for URLs,
whisper.cpp for word-level captions. No cloud, no API keys, no watermark.

Subcommands
-----------
  fetch       Download a URL (or normalize a local file) into the work dir.
  transcribe  whisper-cli -> words.json (word-level timings, cached by hash).
  transcript  Print a timestamped, human-readable transcript for clip-finding.
  cut         Trim [start,end], reframe to vertical, burn captions -> one short.
  splice      Concatenate several (possibly heterogeneous) clips into one short.
  card        Render a full-frame title/outro card.
  hook        Animate a still image into a moving hook (Ken Burns + text).
  music       Mix a music bed under a video, ducked beneath the voice.
  build       JSON spec -> one finished short: cuts + overlays + outro + music.
  probe       ffprobe summary of a media file.

Everything is keyed off a work dir (default: alongside the source).
Transcription is cached by source content hash so re-running is cheap.

Picking the segments is deliberately YOUR job (or your favorite LLM's): run
`transcript`, choose the moments, write them into a spec or pass --start/--end.
The tool renders; it doesn't taste.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# ------------------------------------------------------------------ config

def _pick_ffmpeg():
    """Prefer an ffmpeg built WITH libass — caption burning needs the `ass`
    filter, and some slim builds (e.g. Homebrew's default bottle on some
    setups) ship without it. CUTSHORT_FFMPEG overrides everything."""
    override = os.environ.get("CUTSHORT_FFMPEG")
    if override:
        return override
    cands = [shutil.which("ffmpeg"), "/usr/local/bin/ffmpeg",
             "/opt/homebrew/bin/ffmpeg", "/usr/bin/ffmpeg"]
    seen, best = set(), None
    for c in cands:
        if not c or c in seen or not Path(c).exists():
            continue
        seen.add(c)
        if best is None:
            best = c
        r = subprocess.run([c, "-hide_banner", "-filters"],
                           capture_output=True, text=True)
        if " ass " in r.stdout:
            return c
    return best or "ffmpeg"


FFMPEG = _pick_ffmpeg()
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def need_ass():
    r = subprocess.run([FFMPEG, "-hide_banner", "-filters"],
                       capture_output=True, text=True)
    if " ass " not in r.stdout:
        raise SystemExit(
            f"{FFMPEG} was built without libass — captions need the `ass` "
            "filter. Install a full ffmpeg build (e.g. `brew install ffmpeg` "
            "from homebrew-ffmpeg/ffmpeg with --with-libass, or your distro's "
            "full package) or point CUTSHORT_FFMPEG at one.")
YTDLP = shutil.which("yt-dlp") or "yt-dlp"
WHISPER = shutil.which("whisper-cli") or "whisper-cli"
WHISPER_MODEL = os.path.expanduser(
    os.environ.get("WHISPER_MODEL", "~/.cache/whisper/ggml-large-v3-turbo.bin"))

# Vertical canvas (1080x1920, 9:16) is the only target. Fixed fps keeps splices uniform.
W, H, FPS = 1080, 1920, 30

# Caption font is an installed FAMILY NAME (libass resolves it); card/overlay text
# needs an actual font FILE for drawtext. Override via env for non-mac systems.
CAPTION_FONT = os.environ.get("CUTSHORT_FONT", "Arial Black")
_FONT_CANDIDATES = [
    os.environ.get("CUTSHORT_FONT_FILE", ""),
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
]
FONT_FILE = next((f for f in _FONT_CANDIDATES if f and Path(f).exists()), None)

# ASS colours are &HAABBGGRR (alpha, blue, green, red).
COL_WHITE = "&H00FFFFFF"
COL_BLACK = "&H00000000"
COL_HIGHLIGHT = os.environ.get("CUTSHORT_HIGHLIGHT", "&H0000F0FF")  # warm yellow

CARD_BG = os.environ.get("CUTSHORT_CARD_BG", "0x1B1B2A")   # near-black indigo
STICKER_BG = os.environ.get("CUTSHORT_STICKER_BG", "0xC9302E")  # red pill


def log(*a):
    print("[cutshort]", *a, file=sys.stderr, flush=True)


def run(cmd, **kw):
    log("$", " ".join(shlex.quote(str(c)) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, **kw)


def run_quiet(cmd):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True)


def need_font():
    if FONT_FILE is None:
        raise SystemExit(
            "no usable font file found — set CUTSHORT_FONT_FILE to a .ttf path")


# ------------------------------------------------------------------ probe


def ffprobe_json(path):
    out = run_quiet([FFPROBE, "-v", "error", "-print_format", "json",
                     "-show_format", "-show_streams", str(path)])
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {out.stderr.strip()}")
    return json.loads(out.stdout)


def media_summary(path):
    info = ffprobe_json(path)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(info.get("format", {}).get("duration", 0) or 0)
    s = {"path": str(path), "duration": round(dur, 2)}
    if v:
        s["video"] = {"w": v.get("width"), "h": v.get("height"),
                      "codec": v.get("codec_name"),
                      "fps": _fps(v.get("avg_frame_rate", "0/0"))}
    if a:
        s["audio"] = {"codec": a.get("codec_name"),
                      "sample_rate": a.get("sample_rate"),
                      "channels": a.get("channels")}
    return s


def _fps(rate):
    try:
        n, d = rate.split("/")
        return round(int(n) / int(d), 2) if int(d) else 0
    except Exception:
        return 0


# ------------------------------------------------------------------ fetch


def cmd_fetch(args):
    workdir = Path(args.workdir).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    src = args.source

    if re.match(r"https?://", src):
        out_tmpl = str(workdir / "%(id)s.%(ext)s")
        # Prefer h264 (avc1) — far faster to decode than av1 on older ffmpeg, and
        # universally compatible. Fall back to any <=1080p mp4, then anything.
        fmt = ("bestvideo[height<=1080][vcodec^=avc1]+bestaudio[ext=m4a]/"
               "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/"
               "best[height<=1080][ext=mp4]/best")
        run([YTDLP, "-f", fmt, "--merge-output-format", "mp4",
             "--no-playlist", "-o", out_tmpl, src])
        mp4s = sorted(workdir.glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if not mp4s:
            raise RuntimeError("yt-dlp produced no mp4")
        path = mp4s[-1]
        meta = run_quiet([YTDLP, "--no-playlist", "--skip-download", "--print",
                          "%(title)s\t%(id)s\t%(duration)s\t%(uploader)s\t%(webpage_url)s",
                          src])
        if meta.returncode == 0 and meta.stdout.strip():
            title, vid, dur, uploader, url = (meta.stdout.strip().split("\t") + [""] * 5)[:5]
            (workdir / f"{path.stem}.meta.json").write_text(json.dumps(
                {"title": title, "id": vid, "duration": dur,
                 "uploader": uploader, "url": url}, indent=2))
    else:
        srcp = Path(src).expanduser()
        if not srcp.exists():
            raise SystemExit(f"source not found: {src}")
        path = workdir / srcp.name
        if not path.exists():
            shutil.copy2(srcp, path)

    print(json.dumps(media_summary(path), indent=2))
    return path


# ------------------------------------------------------------------ transcribe


def _src_hash(path):
    h = hashlib.sha1()
    st = Path(path).stat()
    h.update(str(st.st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 20))  # first 1MB is plenty to key on
    return h.hexdigest()[:12]


def cmd_transcribe(args):
    src = Path(args.source).expanduser()
    workdir = Path(args.workdir).expanduser() if args.workdir else src.parent
    workdir.mkdir(parents=True, exist_ok=True)
    key = _src_hash(src)
    words_path = workdir / f"{src.stem}.{key}.words.json"

    if words_path.exists() and not args.force:
        log("transcript cached:", words_path)
        print(words_path)
        return words_path

    if not Path(WHISPER_MODEL).exists():
        raise SystemExit(
            f"whisper model not found at {WHISPER_MODEL}\n"
            "Download one:\n  mkdir -p ~/.cache/whisper && curl -Lo "
            "~/.cache/whisper/ggml-large-v3-turbo.bin https://huggingface.co/"
            "ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin\n"
            "or point $WHISPER_MODEL at yours.")

    wav = workdir / f"{src.stem}.{key}.16k.wav"
    if not wav.exists():
        run([FFMPEG, "-y", "-i", str(src), "-vn", "-ar", "16000", "-ac", "1",
             "-c:a", "pcm_s16le", str(wav)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    prefix = workdir / f"{src.stem}.{key}.whisper"
    run([WHISPER, "-m", WHISPER_MODEL, "-f", str(wav),
         "-l", args.lang or "auto", "-oj", "-ojf", "-of", str(prefix),
         "-t", str(args.threads), "-pp"],
        stdout=subprocess.DEVNULL)
    full = json.loads(Path(f"{prefix}.json").read_text())

    words, segments = _parse_whisper(full)
    out = {"source": str(src), "language": full.get("result", {}).get("language"),
           "segments": segments, "words": words}
    words_path.write_text(json.dumps(out, indent=2))
    if not args.keep_wav:
        wav.unlink(missing_ok=True)
    log(f"{len(words)} words / {len(segments)} segments ->", words_path)
    print(words_path)
    return words_path


_SPECIAL = re.compile(r"^\[_")


def _parse_whisper(full):
    """Flatten whisper-cli full JSON -> word list + segment list (times in seconds)."""
    words, segments = [], []
    for seg in full.get("transcription", []):
        so = seg.get("offsets", {})
        segments.append({"start": round(so.get("from", 0) / 1000, 3),
                         "end": round(so.get("to", 0) / 1000, 3),
                         "text": seg.get("text", "").strip()})
        cur = None
        for tok in seg.get("tokens", []):
            txt = tok.get("text", "")
            if _SPECIAL.match(txt.strip()):
                continue
            off = tok.get("offsets", {})
            t0, t1 = off.get("from", 0) / 1000, off.get("to", 0) / 1000
            leading_space = txt.startswith(" ")
            clean = txt.strip()
            if not clean:
                continue
            is_punct = bool(re.match(r"^[^\w]+$", clean))
            if cur is None or (leading_space and not is_punct):
                cur = {"word": clean, "start": round(t0, 3), "end": round(t1, 3)}
                words.append(cur)
            else:
                # subword continuation or attached punctuation
                cur["word"] += clean
                cur["end"] = round(t1, 3)
    return words, segments


def cmd_transcript(args):
    data = json.loads(Path(args.words).expanduser().read_text())
    for seg in data["segments"]:
        print(f"[{_ts(seg['start'])} -> {_ts(seg['end'])}] {seg['text']}")


def _ts(sec):
    sec = float(sec)
    m, s = divmod(sec, 60)
    h, m = divmod(int(m), 60)
    if h:
        return f"{h:02d}:{int(m):02d}:{s:06.3f}"
    return f"{int(m):02d}:{s:06.3f}"


# ------------------------------------------------------------------ captions (ASS)


def _ass_time(sec):
    if sec < 0:
        sec = 0
    cs = int(round(sec * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(t):
    return t.replace("{", "(").replace("}", ")").replace("\\", "/")


def build_ass(words, clip_start, clip_end, out_path,
              mode="phrase", per_line=3, fontsize=92, marginv=560):
    """
    Build an ASS caption file for the window [clip_start, clip_end], times
    shifted to 0. mode='word' shows one big word at a time; mode='phrase'
    shows ~per_line words and highlights the active one.
    """
    win = [w for w in words if w["end"] > clip_start and w["start"] < clip_end]
    style = (f"Style: Pop,{CAPTION_FONT},{fontsize},{COL_WHITE},{COL_HIGHLIGHT},"
             f"{COL_BLACK},&H64000000,1,0,0,0,100,100,0,0,1,5,3,2,90,90,{marginv},1")
    head = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
         "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
         "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
         "MarginL, MarginR, MarginV, Encoding"),
        style, "",
        "[Events]",
        ("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
         "Effect, Text"),
    ]
    events = []
    pos = f"{W // 2},{H - marginv}"
    # Auto-shrink any line that would overflow the frame. Heavy caps advance
    # ~0.62*fontsize/char; pin to one spot via \pos (\pos also exempts the event
    # from libass collision avoidance, which would otherwise bump overlapping
    # per-word events to the TOP of the frame).
    max_w = W - 90

    def fit_fs(plain):
        est = max(1, len(plain)) * fontsize * 0.62
        return fontsize if est <= max_w else max(56, int(fontsize * max_w / est))

    def dialogue(t0, t1, text, plain, fade=(50, 40)):
        t0 = max(0, t0 - clip_start)
        t1 = max(t0 + 0.05, t1 - clip_start)
        fi, fo = fade
        fad = (r"\fad(" + str(int(fi)) + "," + str(int(fo)) + ")") if (fi or fo) else ""
        tag = (r"{\an2\pos(" + pos + r")\fs" + str(fit_fs(plain)) + fad + r"}")
        events.append(f"Dialogue: 0,{_ass_time(t0)},{_ass_time(t1)},Pop,,0,0,0,,"
                      + tag + text)

    if mode == "word":
        # one big word at a time; events are contiguous (each holds until the next
        # word starts) so the caption never blinks off in a between-word gap.
        for idx, w in enumerate(win):
            up = _ass_escape(w["word"]).upper()
            t1 = win[idx + 1]["start"] if idx + 1 < len(win) else w["end"]
            dialogue(w["start"], t1, up, up)
    else:
        # Group into lines of per_line words. The LINE stays up continuously while
        # the highlight moves word to word. Two things stop it from flashing:
        #   (1) events are CONTIGUOUS — each active-word event runs until the NEXT
        #       word starts, so there's no gap where the line blinks off;
        #   (2) the fade is only at the line's ENTRY and EXIT, never per word.
        #       A per-word fade re-fades the whole caption at every word boundary
        #       — that's the flashing every cheap caption tool has.
        for i in range(0, len(win), per_line):
            group = win[i:i + per_line]
            n = len(group)
            toks = [_ass_escape(g["word"]).upper() for g in group]
            plain = " ".join(toks)  # width basis (no colour tags), constant per line
            for j in range(n):
                parts = [(r"{\c" + COL_HIGHLIGHT + r"}" + t + r"{\c" + COL_WHITE + "}")
                         if k == j else t for k, t in enumerate(toks)]
                t0 = group[j]["start"]
                t1 = group[j + 1]["start"] if j + 1 < n else group[j]["end"]
                fade = (50 if j == 0 else 0, 40 if j == n - 1 else 0)
                dialogue(t0, t1, " ".join(parts), plain, fade=fade)

    out_path = Path(out_path)
    out_path.write_text("\n".join(head + events) + "\n")
    return out_path


# ------------------------------------------------------------------ vertical reframe


def vertical_filter(mode, crop_x=0):
    """Return the ffmpeg filtergraph that maps [0:v] -> a W×H frame labelled [v]."""
    if mode == "blur":
        return (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},gblur=sigma=24[bgb];"
            f"[fg]scale={W}:{H}:force_original_aspect_ratio=decrease[fgs];"
            f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,fps={FPS}[v]"
        )
    if mode == "fit":
        return (
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,"
            f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,fps={FPS}[v]"
        )
    # default: cover-crop (best for centered talking heads)
    off = f"+{crop_x}" if crop_x >= 0 else f"{crop_x}"
    return (
        f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
        f"crop={W}:{H}:(in_w-{W})/2{off}:0,fps={FPS}[v]"
    )


# ------------------------------------------------------------------ cut


def encode_args(out):
    return ["-c:v", "libx264", "-preset", "medium", "-crf", "19",
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", str(out)]


def cmd_cut(args):
    src = Path(args.source).expanduser()
    start, end = parse_time(args.start), parse_time(args.end)
    if end <= start:
        raise SystemExit("end must be after start")
    dur = end - start
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    vf = vertical_filter(args.reframe, args.crop_x)
    filter_chain = vf

    if args.captions:
        need_ass()
        data = json.loads(Path(args.captions).expanduser().read_text())
        ass_path = out.with_suffix(".ass")
        build_ass(data["words"], start, end, ass_path,
                  mode=args.caption_mode, per_line=args.per_line,
                  fontsize=args.font_size, marginv=args.caption_y)
        # ass filter must run after the frame is at final WxH. The explicit
        # filename= form parses on both the old (4.x) and rewritten (7+)
        # filtergraph parsers; the bare quoted shorthand does not.
        esc = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        filter_chain = vf.replace("[v]", "[vpre]") + f";[vpre]ass=filename='{esc}'[v]"

    cmd = [FFMPEG, "-y", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
           "-filter_complex", filter_chain, "-map", "[v]", "-map", "0:a?"]
    cmd += encode_args(out)
    run(cmd, stdout=subprocess.DEVNULL)
    log("cut ->", out, f"({dur:.1f}s, reframe={args.reframe}, captions={bool(args.captions)})")
    print(json.dumps(media_summary(out), indent=2))
    return out


# ------------------------------------------------------------------ cards & overlays


def _wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= width or not cur:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _dt_escape(t):
    return (t.replace("\\", "\\\\").replace(":", "\\:")
            .replace("'", "’").replace("%", "\\%"))


# Title-safe text width: centered text wider than the frame bleeds off BOTH
# edges, and platforms crop the sides further. Keep ~8% margin each side.
SAFE_TEXT_W = int(W * 0.84)


def _line_px(line, fontsize):
    """Rendered pixel width of an UPPERCASED line. PIL is accurate for wide caps
    (W/M); falls back to a per-char heuristic if PIL is unavailable."""
    try:
        from PIL import ImageFont
        return ImageFont.truetype(FONT_FILE, fontsize).getbbox(line.upper())[2]
    except Exception:
        return int(len(line) * fontsize * 0.66)


def _fit_fontsize(lines, fontsize, max_w=SAFE_TEXT_W, min_fs=46):
    widest = max((_line_px(ln, fontsize) for ln in lines), default=0)
    if not widest or widest <= max_w:
        return fontsize
    return max(min_fs, int(fontsize * max_w / widest))


def _line_drawtexts(lines, fontsize, color, y0, border=True):
    line_h = int(fontsize * 1.18)
    out = []
    for i, ln in enumerate(lines):
        y = y0 + i * line_h
        d = (f"drawtext=fontfile='{FONT_FILE}':text='{_dt_escape(ln.upper())}':"
             f"fontcolor={color}:fontsize={fontsize}:x=(w-text_w)/2:y={y}")
        if border:
            d += ":borderw=5:bordercolor=black@0.65"
        out.append(d)
    return out


def cmd_card(args):
    need_font()
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    title_lines = _wrap(args.text, args.wrap)
    fs = _fit_fontsize(title_lines, args.font_size)
    line_h = int(fs * 1.18)
    sub_lines = _wrap(args.subtext, int(args.wrap * 1.6)) if args.subtext else []
    sub_fs = _fit_fontsize(sub_lines, int(fs * 0.5)) if sub_lines else int(fs * 0.5)
    title_h = len(title_lines) * line_h
    sub_h = len(sub_lines) * int(sub_fs * 1.25)
    gap = 90 if sub_lines else 0
    block_h = title_h + gap + sub_h
    y0 = int(H / 2 - block_h / 2)

    filters = _line_drawtexts(title_lines, fs, args.fg, y0)
    if sub_lines:
        filters += _line_drawtexts(sub_lines, sub_fs, args.subcolor,
                                   y0 + title_h + gap)
    vf = ",".join(filters)

    cmd = [FFMPEG, "-y",
           "-f", "lavfi", "-i", f"color=c={args.bg}:s={W}x{H}:d={args.duration}:r={FPS}",
           "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
           "-vf", vf, "-shortest"]
    cmd += encode_args(out)
    run(cmd, stdout=subprocess.DEVNULL)
    log("card ->", out, f"({args.duration}s)")
    print(json.dumps(media_summary(out), indent=2))
    return out


# ------------------------------------------------------------------ hook


def _scrim(top=960, max_a=0.55, bands=8):
    """Fake a bottom gradient scrim (no `gradients` source on old ffmpeg) by
    stacking translucent boxes from `top` down — keeps hook text legible over
    busy imagery."""
    boxes, band_h = [], (H - top) // bands + 2
    for i in range(bands):
        y = top + i * ((H - top) // bands)
        a = 0.10 + (max_a - 0.10) * (i / (bands - 1))
        boxes.append(f"drawbox=x=0:y={y}:w={W}:h={band_h}:color=black@{a:.2f}:t=fill")
    return ",".join(boxes)


def cmd_hook(args):
    """Animate a still into a moving hook (slow push-in + subtle sway — a
    'living picture'), with a scrim + hook text. Or burn the same text over a
    pre-animated background video."""
    need_font()
    video = Path(args.video).expanduser() if args.video else None
    img = Path(args.image).expanduser() if args.image else None
    if video is not None:
        if not video.exists():
            raise SystemExit(f"hook video not found: {video}")
    elif img is None or not img.exists():
        raise SystemExit(f"image not found: {img}")
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = args.duration
    frames = max(1, int(round(dur * FPS)))

    title_lines = _wrap(args.text, args.wrap)
    fs = _fit_fontsize(title_lines, args.font_size)
    line_h = int(fs * 1.18)
    sub_lines = _wrap(args.subtext, int(args.wrap * 1.6)) if args.subtext else []
    sub_fs = _fit_fontsize(sub_lines, int(fs * 0.5)) if sub_lines else int(fs * 0.5)
    title_h = len(title_lines) * line_h
    gap = 70 if sub_lines else 0
    sub_line_h = int(sub_fs * 1.25)
    block_h = title_h + gap + len(sub_lines) * sub_line_h
    y0 = int(args.text_y - block_h / 2)
    texts = _line_drawtexts(title_lines, fs, args.fg, y0)
    if sub_lines:
        texts += _line_drawtexts(sub_lines, sub_fs, args.subcolor,
                                 y0 + title_h + gap)

    if video is not None:
        motion = (
            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},setsar=1,fps={FPS},trim=0:{dur},setpts=PTS-STARTPTS"
        )
        src = ["-i", str(video)]
    else:
        # oversample so the push-in stays sharp, then Ken-Burns zoompan + gentle sway
        ow, oh = int(W * 1.5), int(H * 1.5)
        motion = (
            f"[0:v]scale={ow}:{oh}:force_original_aspect_ratio=increase,"
            f"crop={ow}:{oh},setsar=1,"
            f"zoompan=z='min(zoom+0.0015,1.12)':d={frames}:"
            f"x='iw/2-(iw/zoom/2)+sin(on/45)*14':y='ih/2-(ih/zoom/2)':"
            f"s={W}x{H}:fps={FPS}"
        )
        src = ["-i", str(img)]
    graph = ",".join([motion, _scrim()] + texts) + "[v]"

    cmd = [FFMPEG, "-y", *src,
           "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
           "-filter_complex", graph, "-map", "[v]", "-map", "1:a", "-shortest"]
    cmd += encode_args(out)
    run(cmd, stdout=subprocess.DEVNULL)
    log("hook ->", out, f"({dur}s, {(video or img).name})")
    print(json.dumps(media_summary(out), indent=2))
    return out


# ------------------------------------------------------------------ splice


def cmd_splice(args):
    clips = [Path(c).expanduser() for c in args.clips]
    for c in clips:
        if not c.exists():
            raise SystemExit(f"clip not found: {c}")
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)

    # Re-encode through the concat filter so heterogeneous inputs (different
    # res / fps / sample rate) line up cleanly.
    inputs = []
    for c in clips:
        inputs += ["-i", str(c)]
    n = len(clips)
    parts = []
    for i in range(n):
        parts.append(
            f"[{i}:v]scale={W}:{H}:force_original_aspect_ratio=increase,"
            f"crop={W}:{H},fps={FPS},setsar=1[v{i}];"
            f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo[a{i}];"
        )
    concat_in = "".join(f"[v{i}][a{i}]" for i in range(n))
    graph = "".join(parts) + f"{concat_in}concat=n={n}:v=1:a=1[v][a]"
    cmd = [FFMPEG, "-y"] + inputs + ["-filter_complex", graph,
                                     "-map", "[v]", "-map", "[a]"]
    cmd += encode_args(out)
    run(cmd, stdout=subprocess.DEVNULL)
    log("spliced", n, "clips ->", out)
    print(json.dumps(media_summary(out), indent=2))
    return out


# ------------------------------------------------------------------ music


def _music_fx(preset):
    """Audio-FX chains for the music bed. 'slowed' is the slowed+reverb
    aesthetic; asetrate drops pitch+speed together like a record played slow,
    aecho fakes a hall, lowpass warms it. asetrate takes a literal int on old
    ffmpeg (no arithmetic), so rates are precomputed."""
    if preset == "slowed":      # 44100*0.86 = 37926
        return ("aresample=44100,asetrate=37926,aresample=44100,"
                "aecho=0.8:0.7:55|75:0.35|0.22,lowpass=f=3600")
    if preset == "lofi":        # 44100*0.93 = 41013
        return ("aresample=44100,asetrate=41013,aresample=44100,"
                "lowpass=f=2800,tremolo=f=4:d=0.12")
    if preset == "cinematic":   # subtle: gentle hall + warmth, no detune
        return "aecho=0.85:0.75:50|85:0.22|0.15,highpass=f=55,lowpass=f=11000"
    return "anull"


def cmd_music(args):
    video = Path(args.video).expanduser()
    music = Path(args.music).expanduser()
    if not video.exists() or not music.exists():
        raise SystemExit("video or music not found")
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    dur = media_summary(video)["duration"]
    fout = max(0.1, dur - args.fade)
    fx = _music_fx(args.fx)

    # aformat with an explicit stereo layout is required or sidechaincompress
    # errors with "No channel layout for input".
    afmt = "aformat=sample_rates=48000:channel_layouts=stereo"
    bed = (f"[1:a]{fx},{afmt},atrim=0:{dur:.3f},"
           f"afade=t=in:st=0:d={args.fade_in},afade=t=out:st={fout:.3f}:d={args.fade},"
           f"volume={args.gain}[bed]")
    # amix on old ffmpeg has no 'normalize' and halves each input, so post-amix
    # volume=2 restores the voice to full and leaves the bed at its set gain.
    if args.duck:
        graph = (bed + f";[0:a]{afmt},asplit=2[k][v1];"
                 "[bed][k]sidechaincompress=threshold=0.04:ratio=6:attack=20:"
                 "release=350[bd];"
                 "[v1][bd]amix=inputs=2,volume=2,alimiter=limit=0.95[aout]")
    else:
        graph = (bed + f";[0:a]{afmt}[v1];"
                 "[v1][bed]amix=inputs=2,volume=2,alimiter=limit=0.95[aout]")

    # No -stream_loop: it reinits the filtergraph at the loop point and crashes
    # ffmpeg 4.x. Pick a track longer than the short, or accept the bed ending
    # early. -ss before the music input skips a slow intro so the bed hits right
    # away. -dn + -map_metadata -1: stray data/timecode streams can leak a wrong
    # container duration that platforms then display; drop them here.
    cmd = [FFMPEG, "-y", "-i", str(video),
           "-ss", f"{args.music_start:.3f}", "-i", str(music),
           "-filter_complex", graph, "-map", "0:v", "-map", "[aout]",
           "-dn", "-map_metadata", "-1",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
           "-movflags", "+faststart", str(out)]
    run(cmd, stdout=subprocess.DEVNULL)
    log("music ->", out, f"(fx={args.fx}, gain={args.gain}, duck={args.duck})")
    print(json.dumps(media_summary(out), indent=2))
    return out


# ------------------------------------------------------------------ build (spec -> short)


def _chip_drawtext(text, y=250, hold=1.7, fade=0.4, fontsize=44):
    """Speaker name chip: a dark pill that holds then fades. Held only ~2s
    because the point is attribution, not a lower third."""
    end = hold + fade
    return (f"drawtext=fontfile='{FONT_FILE}':text='{_dt_escape(text)}':"
            f"fontsize={fontsize}:fontcolor=white:box=1:boxcolor=black@0.55:"
            f"boxborderw=22:x=(w-text_w)/2:y={y}:"
            f"alpha='if(lt(t,{hold}),1,max(0,({end}-t)/{fade}))':enable='lt(t,{end})'")


def _sticker_drawtext(text, y=400, hold=2.0, fade=0.4, fontsize=64):
    """The hook, as a sticker burned over MOVING video — never a silent title
    card. The first speaker is already talking underneath it."""
    end = hold + fade
    return (f"drawtext=fontfile='{FONT_FILE}':text='{_dt_escape(text.upper())}':"
            f"fontsize={fontsize}:fontcolor=white:box=1:boxcolor={STICKER_BG}@0.92:"
            f"boxborderw=26:x=(w-text_w)/2:y={y}:"
            f"alpha='if(lt(t,{hold}),1,max(0,({end}-t)/{fade}))':enable='lt(t,{end})'")


def _self(*subargs):
    """Run another cutshort subcommand as a subprocess, so build reuses the
    exact tested code paths. Substep stdout (its JSON) is discarded."""
    cmd = [sys.executable, str(Path(__file__).resolve())] + [str(a) for a in subargs]
    log("· step:", subargs[0])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def cmd_build(args):
    """Build ONE finished short from a JSON spec.

    Spec shape (only "cuts" is required):
      {
        "slug": "my-short",
        "sticker": "TEXT BURNED OVER CUT ONE",
        "cuts": [
          {"source": "talk.mp4", "captions": "talk.<hash>.words.json",
           "start": 137.1, "end": 143.4, "reframe": "crop", "name": "Jane Doe"},
          ...
        ],
        "outro_text": "Big closing line",
        "outro_sub": "smaller line under it",
        "outro_image": "art.png",          // omit -> plain color card
        "music": "bed.mp3"                  // omit -> no music
      }
    """
    spec = json.loads(Path(args.spec).expanduser().read_text())
    slug = spec.get("slug") or Path(args.spec).stem
    cuts = spec.get("cuts") or []
    if not cuts:
        raise SystemExit("spec has no cuts")
    out = Path(args.out).expanduser() if args.out else Path(f"{slug}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    tmp = Path(tempfile.mkdtemp(prefix="cutshort_"))
    parts = []
    for i, c in enumerate(cuts):
        raw = tmp / f"raw{i}.mp4"
        ct = ["cut", c["source"], "--start", c["start"], "--end", c["end"],
              "--out", raw, "--reframe", c.get("reframe", "crop")]
        if c.get("crop_x"):
            ct += ["--crop-x", c["crop_x"]]
        if c.get("captions"):
            ct += ["--captions", c["captions"], "--caption-mode", args.caption_mode,
                   "--caption-y", args.caption_y]
        _self(*ct)

        # Overlays: name chip on every cut; the sticker rides over cut ONE only.
        vf = []
        if c.get("name"):
            need_font()
            vf.append(_chip_drawtext(c["name"]))
        if i == 0 and spec.get("sticker"):
            need_font()
            vf.append(_sticker_drawtext(spec["sticker"]))
        dst = tmp / f"cut{i}.mp4"
        if vf:
            run([FFMPEG, "-y", "-v", "error", "-i", str(raw), "-vf", ",".join(vf)]
                + encode_args(dst))
        else:
            shutil.copy2(raw, dst)
        parts.append(dst)

    if spec.get("outro_text"):
        outro = tmp / "outro.mp4"
        if spec.get("outro_image"):
            o = ["hook", "--image", spec["outro_image"], "--text", spec["outro_text"],
                 "--out", outro, "--duration", args.outro_dur]
        else:
            o = ["card", "--text", spec["outro_text"], "--out", outro,
                 "--duration", args.outro_dur]
        if spec.get("outro_sub"):
            o += ["--subtext", spec["outro_sub"]]
        _self(*o)
        parts.append(outro)

    spliced = tmp / "spliced.mp4"
    if len(parts) > 1:
        _self("splice", *parts, "--out", spliced)
    else:
        shutil.copy2(parts[0], spliced)

    if spec.get("music"):
        _self("music", spliced, "--music", spec["music"], "--out", out,
              "--fx", args.fx, "--gain", args.gain,
              "--music-start", args.music_start)
    else:
        shutil.copy2(spliced, out)

    if not args.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    log("built ->", out, f"({len(cuts)} cuts)")
    print(json.dumps({"slug": slug, "cuts": len(cuts), **media_summary(out)}, indent=2))
    return out


# ------------------------------------------------------------------ helpers


def parse_time(t):
    """Accept seconds (12.5) or mm:ss(.ms) or hh:mm:ss(.ms)."""
    t = str(t).strip()
    if ":" not in t:
        return float(t)
    parts = [float(p) for p in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts[-3], parts[-2], parts[-1]
    return h * 3600 + m * 60 + s


def cmd_probe(args):
    print(json.dumps(media_summary(Path(args.source).expanduser()), indent=2))


# ------------------------------------------------------------------ cli


def main():
    p = argparse.ArgumentParser(prog="cutshort",
                                description="long video -> captioned vertical shorts")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download a URL or normalize a local file")
    f.add_argument("source")
    f.add_argument("--workdir", required=True)
    f.set_defaults(func=cmd_fetch)

    t = sub.add_parser("transcribe", help="whisper -> words.json")
    t.add_argument("source")
    t.add_argument("--workdir", default=None)
    t.add_argument("--lang", default=None, help="language code or 'auto'")
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--force", action="store_true")
    t.add_argument("--keep-wav", dest="keep_wav", action="store_true")
    t.set_defaults(func=cmd_transcribe)

    tr = sub.add_parser("transcript", help="print timestamped transcript")
    tr.add_argument("words")
    tr.set_defaults(func=cmd_transcript)

    c = sub.add_parser("cut", help="trim + reframe + caption -> one short")
    c.add_argument("source")
    c.add_argument("--start", required=True)
    c.add_argument("--end", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--reframe", choices=["crop", "blur", "fit"], default="crop")
    c.add_argument("--crop-x", type=int, default=0, help="horizontal crop offset px")
    c.add_argument("--captions", default=None, help="words.json to burn captions from")
    c.add_argument("--caption-mode", choices=["word", "phrase"], default="phrase")
    c.add_argument("--per-line", dest="per_line", type=int, default=3,
                   help="words per caption line (phrase mode)")
    c.add_argument("--font-size", type=int, default=92)
    c.add_argument("--caption-y", type=int, default=560,
                   help="caption MarginV (px from bottom)")
    c.set_defaults(func=cmd_cut)

    cd = sub.add_parser("card", help="render a title/outro card (1080x1920)")
    cd.add_argument("--text", required=True, help="big headline")
    cd.add_argument("--subtext", default=None)
    cd.add_argument("--out", required=True)
    cd.add_argument("--duration", type=float, default=2.5)
    cd.add_argument("--bg", default=CARD_BG, help="hex color e.g. 0x1B1B2A")
    cd.add_argument("--fg", default="white")
    cd.add_argument("--subcolor", default="0xF0D000")
    cd.add_argument("--font-size", type=int, default=110)
    cd.add_argument("--wrap", type=int, default=14, help="chars per title line")
    cd.set_defaults(func=cmd_card)

    ha = sub.add_parser("hook", help="animate a still image into a moving hook")
    ha.add_argument("--image", default=None, help="background still (omit if --video)")
    ha.add_argument("--video", default=None,
                    help="pre-animated background loop (text burned on top)")
    ha.add_argument("--text", required=True, help="hook headline")
    ha.add_argument("--subtext", default=None)
    ha.add_argument("--out", required=True)
    ha.add_argument("--duration", type=float, default=2.5)
    ha.add_argument("--font-size", type=int, default=92)
    ha.add_argument("--wrap", type=int, default=16)
    ha.add_argument("--text-y", dest="text_y", type=int, default=1340,
                    help="vertical center of the text block (px)")
    ha.add_argument("--fg", default="white")
    ha.add_argument("--subcolor", default="0xF0D000")
    ha.set_defaults(func=cmd_hook)

    s = sub.add_parser("splice", help="concat clips into one short")
    s.add_argument("clips", nargs="+")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_splice)

    m = sub.add_parser("music", help="mix a music bed under a video (ducked)")
    m.add_argument("video")
    m.add_argument("--music", required=True, help="music file (mp3/wav)")
    m.add_argument("--out", required=True)
    m.add_argument("--fx", choices=["slowed", "lofi", "cinematic", "none"],
                   default="cinematic")
    m.add_argument("--gain", type=float, default=0.19,
                   help="bed volume (0-1); low enough to sit as background")
    m.add_argument("--music-start", dest="music_start", type=float, default=0.0,
                   help="seconds into the track to start (skip a slow intro)")
    m.add_argument("--fade-in", dest="fade_in", type=float, default=0.4)
    m.add_argument("--fade", type=float, default=1.5, help="fade-out seconds")
    m.add_argument("--no-duck", dest="duck", action="store_false", default=True,
                   help="disable ducking the music under the voice")
    m.set_defaults(func=cmd_music)

    b = sub.add_parser("build", help="JSON spec -> one finished short")
    b.add_argument("spec", help="path to the spec JSON (see `build --help` docstring)")
    b.add_argument("--out", default=None, help="default: <slug>.mp4")
    b.add_argument("--caption-mode", dest="caption_mode",
                   choices=["word", "phrase"], default="phrase")
    b.add_argument("--caption-y", dest="caption_y", type=int, default=420)
    b.add_argument("--outro-dur", dest="outro_dur", type=float, default=2.8)
    b.add_argument("--fx", choices=["slowed", "lofi", "cinematic", "none"],
                   default="cinematic")
    b.add_argument("--gain", type=float, default=0.19)
    b.add_argument("--music-start", dest="music_start", type=float, default=0.0)
    b.add_argument("--keep", action="store_true", help="keep temp intermediates")
    b.set_defaults(func=cmd_build)

    pr = sub.add_parser("probe", help="ffprobe summary")
    pr.add_argument("source")
    pr.set_defaults(func=cmd_probe)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
