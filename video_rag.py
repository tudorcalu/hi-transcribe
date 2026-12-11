#!/usr/bin/env python3
"""Multimodal video-to-transcript ingestion and strictly grounded OpenAI Vector Store RAG.

Pipeline overview:
1. Discovers video files (.mp4/.mov/.mkv/.webm) and .srt subtitle files in a directory,
   matching videos to their subtitles (including suffixed filenames like *_CAP1_SUB5.mp4)
   and preserving unmatched .srt files as subtitle-only documents.
2. Uses .srt subtitles directly as lossless timestamped text (not burned into pixels).
3. Extracts video frames at adaptive irregular intervals (FFmpeg scene changes + subtitle
   cue midpoints + deterministic jitter fallback) and base64-encodes them as JPEG images.
4. Extracts audio tracks as compact MP3, base64-encodes them, runs FFmpeg volumedetect
   silence detection (skipping silent tracks cleanly), and transcribes non-silent speech
   via OpenAI Audio Transcriptions.
5. Synthesizes unified timestamped Markdown transcripts via OpenAI Responses API VLM
   (default: gpt-6.1-terra) and uploads all transcripts to an OpenAI Hosted Vector Store.
6. Answers queries strictly from the Vector Store transcripts via file_search with
   multi-layer grounding enforcement (forced file_search, score threshold, strict system
   instructions, and deterministic programmatic refusal when no chunks match).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv
from openai import OpenAI

import vs_metadata as vsm

DEFAULT_VIDEOS_DIR = Path("/home/tudor/Documents/hana/t3/HI6000SeriesVideos")
DEFAULT_OUTPUT_DIR = Path("/home/tudor/Documents/hana/t3/output")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
REFUSAL_MESSAGE = "I cannot answer this based on the provided video transcripts."

VLM_TRANSCRIPT_INSTRUCTIONS = """\
You are a technical documentation analyst creating an accurate, searchable video transcript \
for Hanna Instruments equipment videos (or general instructional videos).

You will be given:
1. Official timestamped subtitle cues (if available) as exact text.
2. Speech-to-text audio transcript (if the audio track is non-silent).
3. Video frames extracted at irregular timestamps, each labeled with its [MM:SS] timestamp.

Write a structured Markdown transcript with these exact sections:
## Summary
2-4 factual sentences summarizing what procedure or topic this video covers.

## Chronological Multimodal Timeline
For each timestamped segment or extracted frame, combine the exact subtitle/audio instructions \
with concrete visual details observed directly in the frames (e.g., solution/buffer labels such \
as pH 7.01 or pH 4.01, cables, ports, tools, accessories, on-screen UI text/buttons, physical actions).

Strict rules:
- Report ONLY facts directly visible in the provided frames or explicitly stated in the provided \
subtitles/audio transcript.
- Never invent specifications, part numbers, menu names, or steps that are not visible or stated.
- Preserve exact technical terms, model numbers, and readings shown on labels or screens.
- Reference timestamps in [MM:SS] format throughout.
"""

STRICT_QA_INSTRUCTIONS = f"""\
You are a strictly grounded Q&A assistant that answers questions EXCLUSIVELY from the documents \
(video transcripts, audio transcripts, subtitles, and technical manuals) retrieved via the \
`file_search` tool.

NON-NEGOTIABLE RULES:
1. You MUST base every single factual claim strictly on the text returned by `file_search`.
2. You are FORBIDDEN from using your own pretraining, world knowledge, assumptions, or \
general knowledge about Hanna Instruments or any other subject to fill gaps.
3. If the retrieved document excerpts do not explicitly contain the answer to the user's \
question (or only partially mention the topic without answering what was asked), respond ONLY \
with this exact sentence and nothing else:
{REFUSAL_MESSAGE}
4. When the retrieved documents DO answer the question, give a concise, accurate answer and \
include inline citations referencing the source filename (and timestamp or section when available, \
for example: [HI6000_Device_Setup.md @ 01:31] or [MAN6000_SW2.0_02_26.pdf]).
"""


@dataclass
class SubtitleCue:
    index: int
    start_sec: float
    end_sec: float
    text: str

    @property
    def midpoint_sec(self) -> float:
        return (self.start_sec + self.end_sec) / 2.0


@dataclass
class VideoAsset:
    stem: str
    video_path: Path
    srt_path: Path | None


@dataclass
class EncodedFrame:
    timestamp_sec: float
    timestamp_label: str
    mime_type: str
    base64_data: str
    size_bytes: int


@dataclass
class EncodedAudio:
    has_audio: bool
    is_silent: bool
    max_volume_db: float | None
    mean_volume_db: float | None
    mime_type: str | None
    base64_data: str | None
    size_bytes: int
    sha256: str | None


@dataclass
class SourceChunk:
    filename: str
    score: float
    text: str
    file_id: str | None = None


@dataclass
class QueryResult:
    answer: str
    grounded: bool
    sources: list[SourceChunk]
    citations: list[str]


# ---------------------------------------------------------------------------
# Formatting & SRT Parsing Helpers
# ---------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS if >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _parse_srt_time(raw: str) -> float:
    """Convert 'HH:MM:SS,mmm' (or '.' milliseconds) to float seconds."""
    match = re.match(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})", raw.strip())
    if not match:
        raise ValueError(f"Invalid SRT timestamp: {raw!r}")
    hours, minutes, secs, ms_str = match.groups()
    ms = int(ms_str.ljust(3, "0"))
    return int(hours) * 3600 + int(minutes) * 60 + int(secs) + ms / 1000.0


def parse_srt(srt_path: Path) -> list[SubtitleCue]:
    """Parse an .srt subtitle file directly into lossless timestamped cues."""
    content = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    content = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not content:
        return []

    cues: list[SubtitleCue] = []
    blocks = re.split(r"\n\s*\n", content)
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if len(lines) < 2:
            continue

        # Handle blocks with or without a leading numeric sequence line.
        if "-->" in lines[0]:
            idx = len(cues) + 1
            time_line = lines[0]
            text_lines = lines[1:]
        elif len(lines) >= 3 and "-->" in lines[1]:
            try:
                idx = int(lines[0])
            except ValueError:
                idx = len(cues) + 1
            time_line = lines[1]
            text_lines = lines[2:]
        else:
            continue

        parts = time_line.split("-->")
        if len(parts) != 2:
            continue
        start_sec = _parse_srt_time(parts[0])
        end_sec = _parse_srt_time(parts[1])
        text = " ".join(text_lines).strip()
        if text:
            cues.append(SubtitleCue(index=idx, start_sec=start_sec, end_sec=end_sec, text=text))

    return cues


def normalize_media_stem(path: Path) -> str:
    """Normalize a video or subtitle stem for robust matching (strips .en/.ro etc.)."""
    stem = path.stem
    stem = re.sub(r"\.[a-z]{2,3}$", "", stem, flags=re.IGNORECASE)
    return stem.strip().lower()


def discover_assets(videos_dir: Path) -> tuple[list[VideoAsset], list[Path]]:
    """Discover videos and subtitles, matching pairs and returning subtitle-only .srt files."""
    videos = sorted(
        p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    srts = sorted(p for p in videos_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".srt")

    srt_index: dict[str, Path] = {normalize_media_stem(s): s for s in srts}
    matched_srts: set[Path] = set()
    video_assets: list[VideoAsset] = []

    for video_path in videos:
        v_norm = normalize_media_stem(video_path)
        matched: Path | None = None

        # 1. Exact normalized stem match
        if v_norm in srt_index:
            matched = srt_index[v_norm]
        else:
            # 2. Longest boundary-aligned prefix match (handles e.g. HI6221_Unboxing_CAP1_SUB5.mp4)
            candidates = [
                (len(s_norm), s_path)
                for s_norm, s_path in srt_index.items()
                if v_norm.startswith(s_norm + "_")
                or v_norm.startswith(s_norm + "-")
                or s_norm.startswith(v_norm + "_")
                or s_norm.startswith(v_norm + "-")
            ]
            if candidates:
                candidates.sort(key=lambda item: item[0], reverse=True)
                matched = candidates[0][1]

        if matched is not None:
            matched_srts.add(matched)
        video_assets.append(VideoAsset(stem=video_path.stem, video_path=video_path, srt_path=matched))

    orphan_srts = [s for s in srts if s not in matched_srts]
    return video_assets, orphan_srts


# ---------------------------------------------------------------------------
# FFmpeg / FFprobe Media Inspection, Irregular Frame Extraction & Encodings
# ---------------------------------------------------------------------------


def _run_cmd(cmd: list[str], *, capture_bytes: bool = False) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        text=not capture_bytes,
    )


def probe_video_metadata(video_path: Path) -> tuple[float, bool]:
    """Return (duration_seconds, has_audio_stream) via ffprobe."""
    proc = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(video_path),
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {video_path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    duration = float(data.get("format", {}).get("duration", 0.0))
    streams = data.get("streams", [])
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return duration, has_audio


def detect_scene_changes(
    video_path: Path,
    *,
    scene_threshold: float = 0.25,
    probe_fps: float = 2.0,
) -> list[float]:
    """Detect naturally irregular visual scene transitions using FFmpeg."""
    vf = f"fps={probe_fps},scale=320:-2,select='gt(scene,{scene_threshold})',showinfo"
    proc = _run_cmd(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-an",
            "-sn",
            "-dn",
            "-f",
            "null",
            "-",
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg scene detection failed for {video_path}: {proc.stderr[-400:]}")

    timestamps = [
        float(match) for match in re.findall(r"pts_time:\s*([0-9]+(?:\.[0-9]+)?)", proc.stderr)
    ]
    return sorted(set(timestamps))


def select_irregular_timestamps(
    duration: float,
    scene_timestamps: Iterable[float],
    subtitle_cues: Iterable[SubtitleCue],
    *,
    max_frames: int = 16,
    min_gap_sec: float = 2.0,
    seed: int = 42,
) -> list[float]:
    """Combine scene changes and subtitle midpoints into deduplicated irregular timestamps."""
    if duration <= 0.0 or max_frames <= 0:
        return []

    max_ts = max(0.0, duration - 0.15)
    start_anchor = min(0.5, max_ts)
    end_anchor = max(0.0, duration - min(1.0, duration * 0.05))

    # Build prioritized candidate pool: (timestamp, priority) — higher priority kept when deduplicating.
    candidates: list[tuple[float, int]] = [
        (start_anchor, 3),
        (min(end_anchor, max_ts), 3),
    ]
    for cue in subtitle_cues:
        ts = min(max(cue.midpoint_sec, 0.0), max_ts)
        candidates.append((ts, 2))
    for ts in scene_timestamps:
        clamped = min(max(ts, 0.0), max_ts)
        candidates.append((clamped, 1))

    # Sort by time, then deduplicate timestamps closer than min_gap_sec keeping higher priority.
    candidates.sort(key=lambda item: (item[0], -item[1]))
    deduped: list[tuple[float, int]] = []
    for ts, prio in candidates:
        if not deduped:
            deduped.append((ts, prio))
            continue
        prev_ts, prev_prio = deduped[-1]
        if ts - prev_ts < min_gap_sec:
            if prio > prev_prio:
                deduped[-1] = (ts, prio)
        else:
            deduped.append((ts, prio))

    # If a video has no subtitles and very few scene changes (e.g., static talking-head video),
    # add deterministic jittered irregular timestamps so visual coverage remains informative.
    target_min = min(max_frames, max(3, int(duration // 12) + 2))
    if len(deduped) < target_min and duration > 3.0:
        rng = random.Random(seed)
        needed = target_min - len(deduped)
        base_step = duration / (needed + 1)
        extras: list[float] = []
        for i in range(1, needed + 1):
            jitter = rng.uniform(-0.35, 0.35) * base_step
            ts = min(max(i * base_step + jitter, 0.2), max_ts)
            extras.append(ts)
        for ts in sorted(extras):
            if all(abs(ts - existing) >= min_gap_sec * 0.75 for existing, _ in deduped):
                deduped.append((ts, 0))
        deduped.sort(key=lambda item: item[0])

    # Cap to max_frames while preserving first, last, and well-spread intermediate timestamps.
    if len(deduped) > max_frames:
        if max_frames == 1:
            return [round(deduped[0][0], 2)]
        chosen_indices = {0, len(deduped) - 1}
        remaining_slots = max_frames - 2
        if remaining_slots > 0:
            inner = deduped[1:-1]
            step = len(inner) / remaining_slots
            for slot in range(remaining_slots):
                bucket_start = int(slot * step)
                bucket_end = max(bucket_start + 1, int((slot + 1) * step))
                bucket = list(range(bucket_start, min(bucket_end, len(inner))))
                # Pick highest-priority candidate in each temporal bucket.
                best_local = max(bucket, key=lambda idx: inner[idx][1])
                chosen_indices.add(best_local + 1)
        deduped = [deduped[i] for i in sorted(chosen_indices)]

    return [round(ts, 2) for ts, _ in deduped]


def extract_and_encode_frames(
    video_path: Path,
    timestamps: Iterable[float],
    *,
    max_width: int = 1024,
    jpeg_quality: int = 4,
) -> list[EncodedFrame]:
    """Extract frames at the given timestamps using FFmpeg and base64-encode them as JPEG."""
    encoded_frames: list[EncodedFrame] = []
    for ts in timestamps:
        jpeg_bytes = _extract_single_frame_jpeg(
            video_path, ts, max_width=max_width, jpeg_quality=jpeg_quality
        )
        if not jpeg_bytes and ts > 0.5:
            # Fallback slightly earlier if seeking right near EOF produced 0 bytes.
            jpeg_bytes = _extract_single_frame_jpeg(
                video_path, max(0.0, ts - 0.5), max_width=max_width, jpeg_quality=jpeg_quality
            )
        if not jpeg_bytes:
            continue

        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        encoded_frames.append(
            EncodedFrame(
                timestamp_sec=ts,
                timestamp_label=format_timestamp(ts),
                mime_type="image/jpeg",
                base64_data=b64,
                size_bytes=len(jpeg_bytes),
            )
        )
    return encoded_frames


def _extract_single_frame_jpeg(
    video_path: Path, timestamp_sec: float, *, max_width: int, jpeg_quality: int
) -> bytes:
    proc = _run_cmd(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{timestamp_sec:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            f"scale='min({max_width},iw)':-2",
            "-q:v",
            str(jpeg_quality),
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "pipe:1",
        ],
        capture_bytes=True,
    )
    if proc.returncode != 0:
        return b""
    return bytes(proc.stdout)


def extract_and_encode_audio(
    video_path: Path,
    *,
    has_audio: bool,
    silence_threshold_db: float = -60.0,
) -> tuple[EncodedAudio, bytes]:
    """Extract mono 16kHz MP3 audio, detect silence, and base64-encode the audio stream."""
    if not has_audio:
        return (
            EncodedAudio(
                has_audio=False,
                is_silent=True,
                max_volume_db=None,
                mean_volume_db=None,
                mime_type=None,
                base64_data=None,
                size_bytes=0,
                sha256=None,
            ),
            b"",
        )

    vol_proc = _run_cmd(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-af",
            "volumedetect",
            "-vn",
            "-sn",
            "-dn",
            "-f",
            "null",
            "-",
        ]
    )
    max_match = re.search(r"max_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", vol_proc.stderr)
    mean_match = re.search(r"mean_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", vol_proc.stderr)
    max_db = float(max_match.group(1)) if max_match else None
    mean_db = float(mean_match.group(1)) if mean_match else None
    is_silent = max_db is None or max_db <= silence_threshold_db

    mp3_proc = _run_cmd(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            "-f",
            "mp3",
            "pipe:1",
        ],
        capture_bytes=True,
    )
    if mp3_proc.returncode != 0:
        raise RuntimeError(f"FFmpeg audio extraction failed for {video_path}")

    audio_bytes = bytes(mp3_proc.stdout)
    b64_audio = base64.b64encode(audio_bytes).decode("ascii")
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()

    return (
        EncodedAudio(
            has_audio=True,
            is_silent=is_silent,
            max_volume_db=max_db,
            mean_volume_db=mean_db,
            mime_type="audio/mpeg",
            base64_data=b64_audio,
            size_bytes=len(audio_bytes),
            sha256=audio_hash,
        ),
        audio_bytes,
    )


# ---------------------------------------------------------------------------
# OpenAI Audio Transcription, VLM Transcript Generation & Vector Store Upload
# ---------------------------------------------------------------------------


def _is_reasoning_model(model: str) -> bool:
    lower = model.lower()
    return lower.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def transcribe_audio_bytes(
    client: OpenAI,
    audio_bytes: bytes,
    filename: str,
    *,
    model: str = "gpt-transcribe",
) -> str:
    """Transcribe non-silent MP3 audio bytes using OpenAI Audio Transcriptions API."""
    response = client.audio.transcriptions.create(
        model=model,
        file=(filename, audio_bytes, "audio/mpeg"),
    )
    text = getattr(response, "text", None)
    if text is None and isinstance(response, str):
        text = response
    return (text or "").strip()


def format_subtitle_cues_markdown(cues: list[SubtitleCue]) -> str:
    if not cues:
        return "_No external `.srt` subtitles found for this video._"
    lines = [
        f"- `[{format_timestamp(c.start_sec)} - {format_timestamp(c.end_sec)}]` {c.text}"
        for c in cues
    ]
    return "\n".join(lines)


def generate_video_transcript(
    client: OpenAI,
    asset: VideoAsset,
    *,
    duration_sec: float,
    frames: list[EncodedFrame],
    cues: list[SubtitleCue],
    audio: EncodedAudio,
    audio_transcript: str,
    vlm_model: str = "gpt-6.1-terra",
    image_detail: str = "auto",
    reasoning_effort: str = "low",
) -> str:
    """Generate a rich, timestamped Markdown transcript from frames + subtitles + audio."""
    srt_block = format_subtitle_cues_markdown(cues)
    audio_block = (
        audio_transcript
        if audio_transcript
        else (
            f"Silent audio track (max_volume={audio.max_volume_db} dB)."
            if audio.has_audio
            else "Video has no audio stream."
        )
    )

    content: list[dict[str, Any]] = [
        {
            "type": "input_text",
            "text": (
                f"Video filename: {asset.video_path.name}\n"
                f"Category folder: {asset.video_path.parent.name}\n"
                f"Duration: {format_timestamp(duration_sec)} ({duration_sec:.1f}s)\n"
                f"Subtitle file: {asset.srt_path.name if asset.srt_path else 'None'}\n\n"
                f"### Official Subtitles (exact .srt text):\n{srt_block}\n\n"
                f"### Audio Speech Transcript:\n{audio_block}\n\n"
                f"### Extracted Irregular Video Frames ({len(frames)} frames):"
            ),
        }
    ]

    for frame in frames:
        content.append(
            {"type": "input_text", "text": f"Frame at [{frame.timestamp_label}] ({frame.timestamp_sec:.2f}s):"}
        )
        content.append(
            {
                "type": "input_image",
                "image_url": f"data:{frame.mime_type};base64,{frame.base64_data}",
                "detail": image_detail,
            }
        )

    kwargs: dict[str, Any] = {
        "model": vlm_model,
        "instructions": VLM_TRANSCRIPT_INSTRUCTIONS,
        "input": [{"role": "user", "content": content}],
    }
    if _is_reasoning_model(vlm_model):
        kwargs["reasoning"] = {"effort": reasoning_effort}

    response = client.responses.create(**kwargs)
    vlm_body = (response.output_text or "").strip()

    frame_ts_list = ", ".join(f"[{f.timestamp_label}]" for f in frames) or "None"
    audio_status = (
        f"silent (max {audio.max_volume_db} dB, encoded {audio.size_bytes} bytes)"
        if audio.has_audio and audio.is_silent
        else (
            f"transcribed (max {audio.max_volume_db} dB, encoded {audio.size_bytes} bytes)"
            if audio.has_audio
            else "no audio stream"
        )
    )

    sections = [
        f"# Video Transcript: {asset.stem}",
        "",
        "## Metadata",
        f"- **Source Type**: Multimodal Video + Subtitles"
        if asset.srt_path
        else "- **Source Type**: Multimodal Video (no external subtitle file)",
        f"- **Video File**: `{asset.video_path.name}`",
        f"- **Category**: `{asset.video_path.parent.name}`",
        f"- **Subtitle File**: `{asset.srt_path.name}`" if asset.srt_path else "- **Subtitle File**: None",
        f"- **Duration**: `{format_timestamp(duration_sec)}` ({duration_sec:.1f}s)",
        f"- **Audio Status**: {audio_status}",
        f"- **Extracted Irregular Frame Timestamps ({len(frames)})**: {frame_ts_list}",
        f"- **VLM Model**: `{vlm_model}`",
        "",
        vlm_body,
        "",
        "## Verbatim Subtitles (.srt)",
        srt_block,
    ]
    if audio_transcript:
        sections.extend(["", "## Verbatim Audio Speech Transcript", audio_transcript])

    return "\n".join(sections).strip() + "\n"


def format_subtitle_only_transcript(srt_path: Path, cues: list[SubtitleCue]) -> str:
    """Format an unmatched .srt file as a clearly tagged subtitle-only Markdown transcript."""
    stem = normalize_media_stem(srt_path).upper()
    display_name = re.sub(r"\.[a-z]{2,3}$", "", srt_path.stem, flags=re.IGNORECASE)
    duration_sec = cues[-1].end_sec if cues else 0.0
    srt_block = format_subtitle_cues_markdown(cues)

    return (
        f"# Subtitle-Only Transcript: {display_name}\n\n"
        f"## Metadata\n"
        f"- **Source Type**: Subtitle-Only (no matching video file present in folder)\n"
        f"- **Subtitle File**: `{srt_path.name}`\n"
        f"- **Normalized Key**: `{stem}`\n"
        f"- **Subtitle Span**: `00:00` to `{format_timestamp(duration_sec)}`\n"
        f"- **Cue Count**: {len(cues)}\n\n"
        f"## Verbatim Subtitles (.srt)\n"
        f"{srt_block}\n"
    )


def upload_transcripts_to_vector_store(
    client: OpenAI,
    transcript_items: list[vsm.UploadSpec] | list[Path],
    *,
    vector_store_name: str = "HI6000_Series_Video_Transcripts",
    vector_store_id: str | None = None,
    skip_existing: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Create (or reuse) an OpenAI Hosted Vector Store and upload transcript files with metadata."""
    if not transcript_items:
        raise ValueError("No transcript files found to upload.")

    specs: list[vsm.UploadSpec] = []
    for item in transcript_items:
        if isinstance(item, vsm.UploadSpec):
            specs.append(item)
        else:
            inferred_type = "text" if item.name.lower().endswith("_subtitle_only.md") else "video"
            specs.append(
                vsm.UploadSpec(
                    file_path=item,
                    source_type=inferred_type,
                    source_file=item.name,
                    category=item.parent.name,
                    transcript_file=item.name,
                )
            )

    return vsm.upload_specs_to_vector_store(
        client,
        specs,
        vector_store_name=vector_store_name,
        vector_store_id=vector_store_id,
        skip_existing=skip_existing,
    )


# ---------------------------------------------------------------------------
# Strictly Grounded Query Execution
# ---------------------------------------------------------------------------


def _extract_file_search_results(response: Any) -> list[SourceChunk]:
    """Extract retrieved file_search chunks from Responses API output items."""
    chunks: list[SourceChunk] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "file_search_call":
            continue
        for res in getattr(item, "results", None) or []:
            filename = getattr(res, "filename", None) or "unknown"
            score = float(getattr(res, "score", 0.0) or 0.0)
            text = (getattr(res, "text", None) or "").strip()
            file_id = getattr(res, "file_id", None)
            chunks.append(SourceChunk(filename=filename, score=score, text=text, file_id=file_id))
    return chunks


def _extract_file_citations(response: Any) -> list[str]:
    """Extract unique cited filenames from message output annotations."""
    citations: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for content_part in getattr(item, "content", None) or []:
            for ann in getattr(content_part, "annotations", None) or []:
                if getattr(ann, "type", None) == "file_citation":
                    fname = getattr(ann, "filename", None) or getattr(ann, "file_id", None)
                    if fname and fname not in citations:
                        citations.append(str(fname))
    return citations


def answer_query(
    client: OpenAI,
    question: str,
    *,
    vector_store_id: str,
    model: str = "gpt-6.1-terra",
    source_type: str = "all",
    root_dir: str | None = None,
    directory: str | None = None,
    subdirectory: str | None = None,
    relative_dir: str | None = None,
    extra_filters: dict[str, str] | None = None,
    max_results: int = 8,
    score_threshold: float = 0.25,
    reasoning_effort: str = "low",
) -> QueryResult:
    """Query the OpenAI Vector Store with strict transcript-only grounding enforcement."""
    file_search_tool: dict[str, Any] = {
        "type": "file_search",
        "vector_store_ids": [vector_store_id],
        "max_num_results": max_results,
        "ranking_options": {
            "ranker": "auto",
            "score_threshold": score_threshold,
        },
    }
    metadata_filter = vsm.build_metadata_filter(
        source_type=source_type,
        root_dir=root_dir,
        directory=directory,
        subdirectory=subdirectory,
        relative_dir=relative_dir,
        extra_filters=extra_filters,
    )
    if metadata_filter is not None:
        file_search_tool["filters"] = metadata_filter

    kwargs: dict[str, Any] = {
        "model": model,
        "instructions": STRICT_QA_INSTRUCTIONS,
        "input": question,
        "tools": [file_search_tool],
        "tool_choice": {"type": "file_search"},
        "include": ["file_search_call.results"],
    }
    if _is_reasoning_model(model):
        kwargs["reasoning"] = {"effort": reasoning_effort}

    response = client.responses.create(**kwargs)
    sources = _extract_file_search_results(response)
    citations = _extract_file_citations(response)

    # Hard programmatic grounding guard: if no transcript chunks passed the score threshold,
    # refuse deterministically so pretraining memory can never leak through.
    qualifying = [s for s in sources if s.score >= score_threshold and s.text]
    if not qualifying:
        return QueryResult(
            answer=REFUSAL_MESSAGE,
            grounded=False,
            sources=sources,
            citations=[],
        )

    answer_text = (getattr(response, "output_text", None) or "").strip()
    if not answer_text:
        return QueryResult(
            answer=REFUSAL_MESSAGE,
            grounded=False,
            sources=qualifying,
            citations=citations,
        )

    is_refusal = answer_text.strip() == REFUSAL_MESSAGE
    return QueryResult(
        answer=answer_text,
        grounded=not is_refusal,
        sources=qualifying,
        citations=citations,
    )


# ---------------------------------------------------------------------------
# CLI Orchestration
# ---------------------------------------------------------------------------


def _save_encoding_manifest(
    encodings_dir: Path,
    asset: VideoAsset,
    duration_sec: float,
    frames: list[EncodedFrame],
    audio: EncodedAudio,
) -> Path:
    encodings_dir.mkdir(parents=True, exist_ok=True)
    out_path = encodings_dir / f"{asset.stem}.json"
    payload = {
        "video_file": str(asset.video_path),
        "subtitle_file": str(asset.srt_path) if asset.srt_path else None,
        "duration_sec": round(duration_sec, 3),
        "frame_count": len(frames),
        "frames": [asdict(f) for f in frames],
        "audio": asdict(audio),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def _load_state(output_dir: Path) -> dict[str, Any]:
    state_path = output_dir / "state.json"
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {}


def _save_state(output_dir: Path, state: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "state.json"
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state_path


def _require_openai_client(api_key_env: str = "OPENAI_API_KEY", project: str | None = None) -> OpenAI:
    return vsm.create_openai_client(api_key_env=api_key_env, project=project)


def cmd_ingest(args: argparse.Namespace) -> int:
    videos_dir = Path(args.videos_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    transcripts_dir = output_dir / "transcripts"
    encodings_dir = output_dir / "encodings"
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    if not videos_dir.exists():
        raise SystemExit(f"Error: videos directory does not exist: {videos_dir}")

    video_assets, orphan_srts = discover_assets(videos_dir)
    excludes = list(args.exclude or ())
    if excludes:
        video_assets = [
            a for a in video_assets if not vsm.matches_any_exclude(a.video_path, excludes, base_dir=videos_dir)
        ]
        orphan_srts = [
            s for s in orphan_srts if not vsm.matches_any_exclude(s, excludes, base_dir=videos_dir)
        ]
    if args.limit is not None:
        video_assets = video_assets[: args.limit]

    print(
        f"Discovered {len(video_assets)} video(s) and {len(orphan_srts)} subtitle-only .srt file(s) "
        f"in {videos_dir}"
    )

    client = None if args.dry_run else _require_openai_client(args.api_key_env, args.project)
    upload_specs: list[vsm.UploadSpec] = []

    for idx, asset in enumerate(video_assets, start=1):
        transcript_path = transcripts_dir / f"{asset.stem}.md"
        path_attrs = vsm.extract_path_attributes(asset.video_path, base_dir=videos_dir)
        print(
            f"\n[{idx}/{len(video_assets)}] Processing video: {asset.video_path.name} "
            f"(subtitle: {asset.srt_path.name if asset.srt_path else 'none'})"
        )

        if transcript_path.exists() and not args.force and not args.dry_run:
            print(f"  -> Cached transcript exists ({transcript_path.name}); skipping (use --force to regenerate).")
            upload_specs.append(
                vsm.UploadSpec(
                    file_path=transcript_path,
                    source_type="video",
                    source_file=asset.video_path.name,
                    transcript_file=transcript_path.name,
                    **path_attrs,
                )
            )
            continue

        cues = parse_srt(asset.srt_path) if asset.srt_path else []
        duration_sec, has_audio = probe_video_metadata(asset.video_path)
        scene_ts = detect_scene_changes(asset.video_path, scene_threshold=args.scene_threshold)
        timestamps = select_irregular_timestamps(
            duration_sec,
            scene_ts,
            cues,
            max_frames=args.max_frames,
            min_gap_sec=args.min_gap_sec,
        )
        frames = extract_and_encode_frames(asset.video_path, timestamps)
        audio, audio_bytes = extract_and_encode_audio(
            asset.video_path,
            has_audio=has_audio,
            silence_threshold_db=args.silence_threshold_db,
        )

        print(
            f"  -> Duration: {format_timestamp(duration_sec)} | Subtitle cues: {len(cues)} | "
            f"Scene changes: {len(scene_ts)} | Encoded frames: {len(frames)}"
        )
        print(
            f"  -> Audio: has_audio={audio.has_audio}, is_silent={audio.is_silent}, "
            f"max_vol={audio.max_volume_db} dB, encoded={audio.size_bytes} bytes"
        )

        if args.save_encodings:
            enc_path = _save_encoding_manifest(encodings_dir, asset, duration_sec, frames, audio)
            print(f"  -> Saved base64 frame & audio encodings: {enc_path}")

        if args.dry_run:
            print(f"  -> [dry-run] Skipping OpenAI transcription, VLM synthesis, and Vector Store upload.")
            continue

        assert client is not None
        audio_transcript = ""
        if audio.has_audio and not audio.is_silent and audio_bytes:
            print(f"  -> Transcribing non-silent audio with {args.transcribe_model}...")
            audio_transcript = transcribe_audio_bytes(
                client,
                audio_bytes,
                filename=f"{asset.stem}.mp3",
                model=args.transcribe_model,
            )
        elif audio.has_audio and audio.is_silent:
            print("  -> Audio track is silent; skipping speech-to-text API call.")

        print(f"  -> Generating multimodal transcript with {args.model}...")
        markdown = generate_video_transcript(
            client,
            asset,
            duration_sec=duration_sec,
            frames=frames,
            cues=cues,
            audio=audio,
            audio_transcript=audio_transcript,
            vlm_model=args.model,
            image_detail=args.image_detail,
            reasoning_effort=args.reasoning_effort,
        )
        transcript_path.write_text(markdown, encoding="utf-8")
        upload_specs.append(
            vsm.UploadSpec(
                file_path=transcript_path,
                source_type="video",
                source_file=asset.video_path.name,
                transcript_file=transcript_path.name,
                **path_attrs,
            )
        )
        print(f"  -> Wrote transcript: {transcript_path}")

    if not args.skip_orphan_subtitles:
        for srt_path in orphan_srts:
            display_stem = re.sub(r"\.[a-z]{2,3}$", "", srt_path.stem, flags=re.IGNORECASE)
            transcript_path = transcripts_dir / f"{display_stem}_subtitle_only.md"
            cues = parse_srt(srt_path)
            markdown = format_subtitle_only_transcript(srt_path, cues)
            if not args.dry_run:
                transcript_path.write_text(markdown, encoding="utf-8")
                srt_path_attrs = vsm.extract_path_attributes(srt_path, base_dir=videos_dir)
                upload_specs.append(
                    vsm.UploadSpec(
                        file_path=transcript_path,
                        source_type="text",
                        source_file=srt_path.name,
                        transcript_file=transcript_path.name,
                        **srt_path_attrs,
                    )
                )
            print(
                f"[subtitle-only] {srt_path.name} ({len(cues)} cues) -> "
                f"{'[dry-run] ' if args.dry_run else ''}{transcript_path.name}"
            )

    if args.dry_run:
        print("\nDry run complete (no OpenAI API calls were made).")
        return 0

    assert client is not None
    existing_state = vsm.load_state(output_dir, state_file=args.state_file)
    vs_id = args.vector_store_id or existing_state.get("vector_store_id")
    if args.new_vector_store:
        vs_id = None

    print(
        f"\nUploading {len(upload_specs)} transcript(s) with directory & source_type metadata to OpenAI Vector Store "
        f"({vs_id or f'new: {args.vector_store_name}'})..."
    )
    vs_id, records = upload_transcripts_to_vector_store(
        client,
        upload_specs,
        vector_store_name=args.vector_store_name,
        vector_store_id=vs_id,
        skip_existing=args.skip_existing,
    )
    print(f"Vector Store ID: {vs_id}")
    for rec in records:
        print(f"  -> {rec['filename']} (file_id={rec['file_id']}, status={rec['status']}, attrs={rec['attributes']})")

    uploaded_only = [r for r in records if r.get("status") != "skipped_existing"]
    merged_state = vsm.merge_uploaded_file_records(
        existing_state,
        vector_store_id=vs_id,
        vector_store_name=existing_state.get("vector_store_name") or args.vector_store_name,
        uploaded_records=uploaded_only,
        extra_fields={
            "vlm_model": args.model,
            "transcribe_model": args.transcribe_model,
            "api_key_env": args.api_key_env,
        },
    )
    state_path = vsm.save_state(output_dir, merged_state, state_file=args.state_file)
    print(f"Saved pipeline state to {state_path}")
    return 0


def _print_query_result(result: QueryResult, *, show_sources: bool) -> None:
    print("\n=== Answer ===")
    print(result.answer)
    if result.citations:
        print(f"\nCitations: {', '.join(result.citations)}")
    if show_sources:
        print(f"\n=== Retrieved Transcript Chunks ({len(result.sources)}) ===")
        if not result.sources:
            print("(No chunks passed the relevance score threshold.)")
        for idx, src in enumerate(result.sources, start=1):
            snippet = " ".join(src.text.split())
            if len(snippet) > 260:
                snippet = snippet[:257] + "..."
            print(f"{idx}. [{src.filename}] (score={src.score:.3f}): {snippet}")


def cmd_query(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    state = vsm.load_state(output_dir, state_file=args.state_file)
    vector_store_id = args.vector_store_id or state.get("vector_store_id")
    if not vector_store_id:
        raise SystemExit(
            "Error: No vector_store_id provided and none found in state file. "
            "Run `ingest` first or pass `--vector-store-id vs_...`."
        )

    client = _require_openai_client(args.api_key_env, args.project)
    extra_filters = vsm.parse_key_value_pairs(args.filter)

    if args.question:
        result = answer_query(
            client,
            args.question,
            vector_store_id=vector_store_id,
            model=args.model,
            source_type=args.source_type,
            root_dir=args.root_dir,
            directory=args.directory,
            subdirectory=args.subdirectory,
            relative_dir=args.relative_dir,
            extra_filters=extra_filters,
            max_results=args.max_results,
            score_threshold=args.score_threshold,
            reasoning_effort=args.reasoning_effort,
        )
        _print_query_result(result, show_sources=args.show_sources)
        return 0

    print(
        f"Interactive Transcript Q&A (model={args.model}, vector_store={vector_store_id}, "
        f"source_type={args.source_type}, root_dir={args.root_dir or 'any'}, "
        f"directory={args.directory or 'any'}, subdirectory={args.subdirectory or 'any'}, "
        f"extra_filters={extra_filters or 'none'})"
    )
    print("Type your question and press Enter (type 'exit' or 'quit' to stop).")
    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            return 0
        result = answer_query(
            client,
            question,
            vector_store_id=vector_store_id,
            model=args.model,
            source_type=args.source_type,
            root_dir=args.root_dir,
            directory=args.directory,
            subdirectory=args.subdirectory,
            relative_dir=args.relative_dir,
            extra_filters=extra_filters,
            max_results=args.max_results,
            score_threshold=args.score_threshold,
            reasoning_effort=args.reasoning_effort,
        )
        _print_query_result(result, show_sources=args.show_sources)


def build_parser() -> argparse.ArgumentParser:
    default_vlm = os.environ.get("OPENAI_VLM_MODEL", "gpt-6.1-terra")
    default_qa = os.environ.get("OPENAI_QA_MODEL", "gpt-6.1-terra")
    default_transcribe = os.environ.get("OPENAI_TRANSCRIBE_MODEL", "gpt-transcribe")

    parser = argparse.ArgumentParser(
        description="Extract irregular video frames + audio encodings + .srt subtitles, "
        "generate OpenAI multimodal transcripts, upload to OpenAI Vector Store, "
        "and run strictly grounded transcript-only Q&A."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Encode videos, generate transcripts, and upload to Vector Store.")
    ingest_p.add_argument("--videos-dir", type=Path, default=DEFAULT_VIDEOS_DIR)
    ingest_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ingest_p.add_argument("--state-file", type=Path, default=None, help="Optional isolated state JSON path")
    ingest_p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the OpenAI API key")
    ingest_p.add_argument("--project", default=None, help="Optional OpenAI-Project ID header (for user/org keys)")
    ingest_p.add_argument("--exclude", action="append", default=[], help="Glob pattern to exclude (repeatable)")
    ingest_p.add_argument("--skip-existing", action="store_true", default=False, help="Skip files already in Vector Store")
    ingest_p.add_argument("--model", default=default_vlm, help=f"OpenAI VLM model (default: {default_vlm})")
    ingest_p.add_argument(
        "--transcribe-model",
        default=default_transcribe,
        help=f"OpenAI STT model for non-silent audio (default: {default_transcribe})",
    )
    ingest_p.add_argument("--max-frames", type=int, default=16, help="Max irregular frames per video (default: 16)")
    ingest_p.add_argument("--min-gap-sec", type=float, default=2.0, help="Min gap between selected frames in seconds")
    ingest_p.add_argument("--scene-threshold", type=float, default=0.25, help="FFmpeg scene-change threshold (0..1)")
    ingest_p.add_argument("--silence-threshold-db", type=float, default=-60.0, help="Silence threshold in dB")
    ingest_p.add_argument("--image-detail", choices=["low", "auto", "high"], default="auto")
    ingest_p.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"], default="low")
    ingest_p.add_argument("--vector-store-name", default="HI6000_Series_Video_Transcripts")
    ingest_p.add_argument("--vector-store-id", default=None, help="Existing OpenAI Vector Store ID to append to")
    ingest_p.add_argument("--new-vector-store", action="store_true", help="Always create a new Vector Store")
    ingest_p.add_argument("--limit", type=int, default=None, help="Limit number of videos processed (for smoke tests)")
    ingest_p.add_argument("--skip-orphan-subtitles", action="store_true", help="Skip .srt files without a matching video")
    ingest_p.add_argument("--force", action="store_true", help="Regenerate cached transcripts")
    ingest_p.add_argument("--no-save-encodings", dest="save_encodings", action="store_false", default=True)
    ingest_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run discovery, frame/audio extraction and base64 encoding locally without OpenAI API calls",
    )
    ingest_p.set_defaults(func=cmd_ingest)

    query_p = sub.add_parser("query", help="Ask strictly grounded questions against the Vector Store transcripts.")
    query_p.add_argument("-q", "--question", default=None, help="Single question (omit for interactive REPL)")
    query_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    query_p.add_argument("--state-file", type=Path, default=None, help="Optional isolated state JSON path")
    query_p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the OpenAI API key")
    query_p.add_argument("--project", default=None, help="Optional OpenAI-Project ID header (for user/org keys)")
    query_p.add_argument("--vector-store-id", default=None, help="OpenAI Vector Store ID (defaults to state file)")
    query_p.add_argument("--model", default=default_qa, help=f"OpenAI QA model (default: {default_qa})")
    query_p.add_argument(
        "--source-type",
        default="all",
        help="Filter by Vector Store metadata source_type: all, video, audio, text, or comma-separated (default: all)",
    )
    query_p.add_argument("--root-dir", default=None, help="Filter by top-level root_dir (e.g., HI6000SeriesManuals)")
    query_p.add_argument("--directory", default=None, help="Filter by first-level directory (e.g., Multiparameter)")
    query_p.add_argument("--subdirectory", default=None, help="Filter by second-level subdirectory (e.g., EU_RED)")
    query_p.add_argument("--relative-dir", default=None, help="Filter by relative_dir (e.g., MonoParameter/EU_RED)")
    query_p.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Extra metadata filter as key=value (repeatable, e.g. --filter tag=joke)",
    )
    query_p.add_argument("--max-results", type=int, default=8, help="Max file_search chunks to retrieve")
    query_p.add_argument("--score-threshold", type=float, default=0.25, help="Min relevance score (0..1)")
    query_p.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"], default="low")
    query_p.add_argument("--show-sources", action="store_true", help="Print retrieved transcript snippets and scores")
    query_p.set_defaults(func=cmd_query)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
