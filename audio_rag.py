#!/usr/bin/env python3
"""Audio encoding, chunked transcription, structured Markdown generation, and grounded OpenAI RAG.

Pipeline overview:
1. Discovers standalone audio files (.mp3/.wav/.m4a/.ogg/.flac/.aac/.opus/.webm/.wma)
   from a directory or single file path, plus optional matching .srt sidecar files.
2. Inspects audio metadata with ffprobe and runs FFmpeg volumedetect silence detection.
3. Normalizes audio into speech-optimized mono 16 kHz MP3, automatically splitting long
   recordings into safe chunks (default 600s), and base64-encodes every chunk (saved to
   output/audio_encodings/<stem>.json).
4. Transcribes non-silent chunks via OpenAI Audio Transcriptions (default: gpt-transcribe)
   with cross-chunk continuity prompts, skipping silent recordings cleanly.
5. Enriches transcripts with a strictly factual Summary and Key Topics section via OpenAI
   Responses API (default: gpt-6.1-terra) while preserving the full verbatim transcript.
6. Uploads transcripts to your OpenAI Hosted Vector Store with standardized metadata
   attributes (source_type="audio", source_file, category, transcript_file) and merges
   records non-destructively into output/state.json.
7. Answers user queries strictly from the Vector Store via file_search with optional
   --source-type filtering ("all", "audio", "video", "text", or comma-separated) and
   multi-layer grounding enforcement.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

import vs_metadata as vsm

DEFAULT_AUDIO_DIR = Path("/home/tudor/Documents/hana/t3/audio")
DEFAULT_OUTPUT_DIR = Path("/home/tudor/Documents/hana/t3/output")
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".webm", ".wma"}
REFUSAL_MESSAGE = "I cannot answer this based on the provided transcripts."

AUDIO_SUMMARY_INSTRUCTIONS = """\
You are a technical documentation analyst creating a clean, searchable summary of an audio \
transcript for vector search retrieval.

Write ONLY these two Markdown sections:
## Summary
2-4 concise, factual sentences summarizing what was spoken in the recording.

## Key Topics & Facts
Concise bullet points listing concrete facts, names, dates, numbers, steps, or decisions \
explicitly stated in the transcript.

Strict rules:
- Report ONLY facts explicitly stated in the provided audio transcript (or provided sidecar subtitles).
- Never invent details, speakers, background context, or specifications that were not spoken.
- Preserve exact terminology, names, numbers, and segment timestamps when present.
"""

STRICT_QA_INSTRUCTIONS = f"""\
You are a strictly grounded Q&A assistant that answers questions EXCLUSIVELY from the documents \
(audio transcripts, video transcripts, subtitles, and technical manuals) retrieved via the \
`file_search` tool.

NON-NEGOTIABLE RULES:
1. You MUST base every single factual claim strictly on the text returned by `file_search`.
2. You are FORBIDDEN from using your own pretraining, world knowledge, assumptions, or \
general knowledge to fill gaps.
3. If the retrieved document excerpts do not explicitly contain the answer to the user's \
question (or only partially mention the topic without answering what was asked), respond ONLY \
with this exact sentence and nothing else:
{REFUSAL_MESSAGE}
4. When the retrieved documents DO answer the question, give a concise, accurate answer and \
include inline citations referencing the source filename (and timestamp or section when available, \
for example: [recording.md @ 00:00 - 10:00] or [MAN6000_SW2.0_02_26.pdf]).
"""


@dataclass
class AudioAsset:
    stem: str
    audio_path: Path
    srt_path: Path | None


@dataclass
class AudioMetadata:
    duration_sec: float
    codec_name: str
    sample_rate_hz: int | None
    channels: int | None
    bit_rate: int | None
    file_size_bytes: int


@dataclass
class AudioVolumeStats:
    is_silent: bool
    max_volume_db: float | None
    mean_volume_db: float | None


@dataclass
class EncodedAudioChunk:
    index: int
    start_sec: float
    end_sec: float
    start_label: str
    end_label: str
    mime_type: str
    size_bytes: int
    sha256: str
    base64_data: str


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
# Formatting & Discovery Helpers
# ---------------------------------------------------------------------------


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS (or HH:MM:SS if >= 1 hour)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def normalize_stem(path: Path) -> str:
    stem = re.sub(r"\.[a-z]{2,3}$", "", path.stem, flags=re.IGNORECASE)
    return stem.strip().lower()


def discover_audio_assets(input_path: Path) -> list[AudioAsset]:
    """Discover standalone audio files from a directory or a single audio file path."""
    if input_path.is_file():
        if input_path.suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio file extension: {input_path.suffix} "
                f"(supported: {', '.join(sorted(AUDIO_EXTENSIONS))})"
            )
        audio_files = [input_path]
        srt_files = sorted(
            p for p in input_path.parent.glob("*.srt") if p.is_file()
        )
    else:
        audio_files = sorted(
            p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
        )
        srt_files = sorted(
            p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() == ".srt"
        )

    srt_index = {normalize_stem(s): s for s in srt_files}
    assets: list[AudioAsset] = []
    for audio_path in audio_files:
        norm = normalize_stem(audio_path)
        matched_srt = srt_index.get(norm)
        if matched_srt is None:
            candidates = [
                (len(s_norm), s_path)
                for s_norm, s_path in srt_index.items()
                if norm.startswith(s_norm + "_")
                or norm.startswith(s_norm + "-")
                or s_norm.startswith(norm + "_")
                or s_norm.startswith(norm + "-")
            ]
            if candidates:
                candidates.sort(key=lambda item: item[0], reverse=True)
                matched_srt = candidates[0][1]

        assets.append(AudioAsset(stem=audio_path.stem, audio_path=audio_path, srt_path=matched_srt))

    return assets


def read_sidecar_srt_text(srt_path: Path | None) -> str:
    """Read optional sidecar .srt file into compact timestamped lines."""
    if srt_path is None or not srt_path.exists():
        return ""
    raw = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return ""
    lines: list[str] = []
    for block in re.split(r"\n\s*\n", raw):
        parts = [line.strip() for line in block.split("\n") if line.strip()]
        if len(parts) >= 3 and "-->" in parts[1]:
            lines.append(f"- `{parts[1]}` {' '.join(parts[2:])}")
        elif len(parts) >= 2 and "-->" in parts[0]:
            lines.append(f"- `{parts[0]}` {' '.join(parts[1:])}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# FFmpeg / FFprobe Audio Inspection, Silence Detection & Chunked Encoding
# ---------------------------------------------------------------------------


def _run_cmd(cmd: list[str], *, capture_bytes: bool = False) -> subprocess.CompletedProcess[Any]:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        text=not capture_bytes,
    )


def probe_audio_metadata(audio_path: Path) -> AudioMetadata:
    """Extract duration, codec, sample rate, channel count, and bit rate via ffprobe."""
    proc = _run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "format=duration,bit_rate:stream=codec_name,sample_rate,channels,bit_rate,duration",
            "-of",
            "json",
            str(audio_path),
        ]
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {audio_path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError(f"No audio stream found in {audio_path}")

    stream = streams[0]
    fmt = data.get("format") or {}
    duration_raw = fmt.get("duration") or stream.get("duration") or 0.0
    bit_rate_raw = stream.get("bit_rate") or fmt.get("bit_rate")
    sample_rate_raw = stream.get("sample_rate")
    channels_raw = stream.get("channels")

    return AudioMetadata(
        duration_sec=float(duration_raw),
        codec_name=str(stream.get("codec_name") or "unknown"),
        sample_rate_hz=int(sample_rate_raw) if sample_rate_raw is not None else None,
        channels=int(channels_raw) if channels_raw is not None else None,
        bit_rate=int(bit_rate_raw) if bit_rate_raw is not None else None,
        file_size_bytes=audio_path.stat().st_size,
    )


def detect_audio_volume(
    audio_path: Path,
    *,
    silence_threshold_db: float = -60.0,
) -> AudioVolumeStats:
    """Measure peak and mean volume via FFmpeg volumedetect."""
    proc = _run_cmd(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(audio_path),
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
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg volumedetect failed for {audio_path}: {proc.stderr[-300:]}")

    max_match = re.search(r"max_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", proc.stderr)
    mean_match = re.search(r"mean_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", proc.stderr)
    max_db = float(max_match.group(1)) if max_match else None
    mean_db = float(mean_match.group(1)) if mean_match else None
    is_silent = max_db is None or max_db <= silence_threshold_db
    return AudioVolumeStats(is_silent=is_silent, max_volume_db=max_db, mean_volume_db=mean_db)


def plan_audio_chunks(duration_sec: float, *, chunk_seconds: float = 600.0) -> list[tuple[float, float]]:
    """Split a duration into contiguous (start_sec, end_sec) segments for safe encoding/STT."""
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be positive.")
    if duration_sec <= 0.0:
        return [(0.0, 0.0)]
    if duration_sec <= chunk_seconds:
        return [(0.0, round(duration_sec, 3))]

    windows: list[tuple[float, float]] = []
    start = 0.0
    while start < duration_sec - 1e-6:
        end = min(duration_sec, start + chunk_seconds)
        windows.append((round(start, 3), round(end, 3)))
        start = end
    return windows


def encode_audio_chunks(
    audio_path: Path,
    duration_sec: float,
    *,
    chunk_seconds: float = 600.0,
    bitrate: str = "64k",
    sample_rate: int = 16000,
) -> tuple[list[EncodedAudioChunk], list[bytes]]:
    """Normalize audio to mono 16kHz MP3 chunks and base64-encode every chunk."""
    windows = plan_audio_chunks(duration_sec, chunk_seconds=chunk_seconds)
    encoded_chunks: list[EncodedAudioChunk] = []
    raw_buffers: list[bytes] = []

    for idx, (start_sec, end_sec) in enumerate(windows, start=1):
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(audio_path),
        ]
        if end_sec > start_sec:
            cmd.extend(["-t", f"{(end_sec - start_sec):.3f}"])
        cmd.extend(
            [
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-b:a",
                bitrate,
                "-f",
                "mp3",
                "pipe:1",
            ]
        )
        proc = _run_cmd(cmd, capture_bytes=True)
        if proc.returncode != 0 or not proc.stdout:
            raise RuntimeError(f"FFmpeg MP3 chunk encoding failed for {audio_path} chunk {idx}")

        mp3_bytes = bytes(proc.stdout)
        encoded_chunks.append(
            EncodedAudioChunk(
                index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                start_label=format_timestamp(start_sec),
                end_label=format_timestamp(end_sec),
                mime_type="audio/mpeg",
                size_bytes=len(mp3_bytes),
                sha256=hashlib.sha256(mp3_bytes).hexdigest(),
                base64_data=base64.b64encode(mp3_bytes).decode("ascii"),
            )
        )
        raw_buffers.append(mp3_bytes)

    return encoded_chunks, raw_buffers


# ---------------------------------------------------------------------------
# OpenAI Speech Transcription, Summary Enrichment & Grounded Querying
# ---------------------------------------------------------------------------


def _is_reasoning_model(model: str) -> bool:
    return model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def transcribe_chunks(
    client: OpenAI,
    chunks: list[EncodedAudioChunk],
    raw_buffers: list[bytes],
    *,
    stem: str,
    model: str = "gpt-transcribe",
    language: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Transcribe one or more MP3 chunks with cross-chunk continuity prompts."""
    segments: list[dict[str, Any]] = []
    previous_tail = ""

    for chunk, mp3_bytes in zip(chunks, raw_buffers):
        chunk_filename = (
            f"{stem}.mp3" if len(chunks) == 1 else f"{stem}_part{chunk.index:02d}.mp3"
        )
        kwargs: dict[str, Any] = {
            "model": model,
            "file": (chunk_filename, mp3_bytes, "audio/mpeg"),
        }
        if language:
            kwargs["language"] = language
        if previous_tail:
            kwargs["prompt"] = previous_tail

        response = client.audio.transcriptions.create(**kwargs)
        text = getattr(response, "text", None)
        if text is None and isinstance(response, str):
            text = response
        clean_text = (text or "").strip()

        segments.append(
            {
                "index": chunk.index,
                "start_label": chunk.start_label,
                "end_label": chunk.end_label,
                "text": clean_text,
            }
        )
        if clean_text:
            previous_tail = clean_text[-200:]

    if len(segments) == 1:
        combined = segments[0]["text"]
    else:
        combined = "\n\n".join(
            f"[{seg['start_label']} - {seg['end_label']}]\n{seg['text']}"
            for seg in segments
            if seg["text"]
        )

    return combined.strip(), segments


def summarize_audio_transcript(
    client: OpenAI,
    asset: AudioAsset,
    metadata: AudioMetadata,
    verbatim_transcript: str,
    *,
    sidecar_srt_text: str = "",
    model: str = "gpt-6.1-terra",
    reasoning_effort: str = "low",
) -> str:
    """Generate factual Summary & Key Topics Markdown sections via OpenAI Responses API."""
    prompt_parts = [
        f"Audio file: {asset.audio_path.name}",
        f"Category folder: {asset.audio_path.parent.name}",
        f"Duration: {format_timestamp(metadata.duration_sec)} ({metadata.duration_sec:.1f}s)",
        "",
        "### Verbatim Audio Transcript:",
        verbatim_transcript or "(empty transcript)",
    ]
    if sidecar_srt_text:
        prompt_parts.extend(["", "### Sidecar Subtitles (.srt):", sidecar_srt_text])

    kwargs: dict[str, Any] = {
        "model": model,
        "instructions": AUDIO_SUMMARY_INSTRUCTIONS,
        "input": "\n".join(prompt_parts),
    }
    if _is_reasoning_model(model):
        kwargs["reasoning"] = {"effort": reasoning_effort}

    response = client.responses.create(**kwargs)
    return (getattr(response, "output_text", None) or "").strip()


def build_audio_transcript_markdown(
    asset: AudioAsset,
    metadata: AudioMetadata,
    volume: AudioVolumeStats,
    chunks: list[EncodedAudioChunk],
    *,
    verbatim_transcript: str,
    summary_markdown: str,
    sidecar_srt_text: str,
    transcribe_model: str,
    summary_model: str | None,
) -> str:
    """Assemble the complete Markdown transcript document uploaded to the Vector Store."""
    total_encoded_bytes = sum(c.size_bytes for c in chunks)
    audio_status = (
        f"silent (max {volume.max_volume_db} dB, encoded {total_encoded_bytes} bytes across {len(chunks)} chunk(s))"
        if volume.is_silent
        else f"transcribed (max {volume.max_volume_db} dB, encoded {total_encoded_bytes} bytes across {len(chunks)} chunk(s))"
    )
    chunk_spans = ", ".join(f"[{c.start_label}-{c.end_label}]" for c in chunks)

    sections = [
        f"# Audio Transcript: {asset.stem}",
        "",
        "## Metadata",
        "- **Source Type**: Audio",
        f"- **Audio File**: `{asset.audio_path.name}`",
        f"- **Category**: `{asset.audio_path.parent.name}`",
        f"- **Sidecar Subtitle File**: `{asset.srt_path.name}`" if asset.srt_path else "- **Sidecar Subtitle File**: None",
        f"- **Duration**: `{format_timestamp(metadata.duration_sec)}` ({metadata.duration_sec:.1f}s)",
        f"- **Original Format**: codec=`{metadata.codec_name}`, sample_rate=`{metadata.sample_rate_hz}` Hz, channels=`{metadata.channels}`",
        f"- **Audio Status**: {audio_status}",
        f"- **Encoded Chunk Spans ({len(chunks)})**: {chunk_spans}",
        f"- **Transcribe Model**: `{transcribe_model}`",
        f"- **Summary Model**: `{summary_model}`" if summary_model else "- **Summary Model**: None (verbatim only)",
        "",
    ]

    if summary_markdown:
        sections.extend([summary_markdown, ""])
    elif volume.is_silent:
        sections.extend(
            [
                "## Summary",
                f"This audio recording (`{asset.audio_path.name}`) is silent (peak volume {volume.max_volume_db} dB) and contains no spoken transcript.",
                "",
            ]
        )

    if sidecar_srt_text:
        sections.extend(["## Verbatim Sidecar Subtitles (.srt)", sidecar_srt_text, ""])

    sections.extend(
        [
            "## Verbatim Audio Transcript",
            verbatim_transcript if verbatim_transcript else "_No spoken audio detected._",
        ]
    )
    return "\n".join(sections).strip() + "\n"


def _extract_file_search_results(response: Any) -> list[SourceChunk]:
    chunks: list[SourceChunk] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "file_search_call":
            continue
        for res in getattr(item, "results", None) or []:
            chunks.append(
                SourceChunk(
                    filename=getattr(res, "filename", None) or "unknown",
                    score=float(getattr(res, "score", 0.0) or 0.0),
                    text=(getattr(res, "text", None) or "").strip(),
                    file_id=getattr(res, "file_id", None),
                )
            )
    return chunks


def _extract_file_citations(response: Any) -> list[str]:
    citations: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for content_part in getattr(item, "content", None) or []:
            for ann in getattr(content_part, "annotations", None) or []:
                if getattr(ann, "type", None) == "file_citation":
                    fname = getattr(ann, "filename", None) or getattr(ann, "file_id", None)
                    if fname and str(fname) not in citations:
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
    """Query the OpenAI Vector Store with strict transcript-only grounding and optional metadata filtering."""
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
    asset: AudioAsset,
    metadata: AudioMetadata,
    volume: AudioVolumeStats,
    chunks: list[EncodedAudioChunk],
) -> Path:
    encodings_dir.mkdir(parents=True, exist_ok=True)
    out_path = encodings_dir / f"{asset.stem}.json"
    payload = {
        "source_type": "audio",
        "audio_file": str(asset.audio_path),
        "sidecar_subtitle_file": str(asset.srt_path) if asset.srt_path else None,
        "metadata": asdict(metadata),
        "volume": asdict(volume),
        "chunk_count": len(chunks),
        "chunks": [asdict(c) for c in chunks],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def _require_openai_client(api_key_env: str = "OPENAI_API_KEY", project: str | None = None) -> OpenAI:
    return vsm.create_openai_client(api_key_env=api_key_env, project=project)


def cmd_ingest(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    transcripts_dir = output_dir / "audio_transcripts"
    encodings_dir = output_dir / "audio_encodings"

    if not input_path.exists():
        raise SystemExit(f"Error: audio input path does not exist: {input_path}")

    assets = discover_audio_assets(input_path)
    if args.limit is not None:
        assets = assets[: args.limit]
    if not assets:
        raise SystemExit(f"Error: no supported audio files found in {input_path}")

    base_dir = input_path if input_path.is_dir() else input_path.parent
    print(f"Discovered {len(assets)} audio file(s) from {input_path}")
    client = None if args.dry_run else _require_openai_client(args.api_key_env, args.project)
    upload_specs: list[vsm.UploadSpec] = []

    if not args.dry_run:
        transcripts_dir.mkdir(parents=True, exist_ok=True)

    for idx, asset in enumerate(assets, start=1):
        transcript_path = transcripts_dir / f"{asset.stem}.md"
        path_attrs = vsm.extract_path_attributes(asset.audio_path, base_dir=base_dir)
        if args.category:
            path_attrs["category"] = args.category
        print(
            f"\n[{idx}/{len(assets)}] Processing audio: {asset.audio_path.name} "
            f"(sidecar srt: {asset.srt_path.name if asset.srt_path else 'none'})"
        )

        if transcript_path.exists() and not args.force and not args.dry_run:
            print(f"  -> Cached transcript exists ({transcript_path.name}); skipping (use --force to regenerate).")
            upload_specs.append(
                vsm.UploadSpec(
                    file_path=transcript_path,
                    source_type=args.source_type,
                    source_file=asset.audio_path.name,
                    transcript_file=transcript_path.name,
                    **path_attrs,
                )
            )
            continue

        metadata = probe_audio_metadata(asset.audio_path)
        volume = detect_audio_volume(asset.audio_path, silence_threshold_db=args.silence_threshold_db)
        chunks, raw_buffers = encode_audio_chunks(
            asset.audio_path,
            metadata.duration_sec,
            chunk_seconds=args.chunk_seconds,
            bitrate=args.bitrate,
        )
        sidecar_text = read_sidecar_srt_text(asset.srt_path)

        total_bytes = sum(c.size_bytes for c in chunks)
        print(
            f"  -> Duration: {format_timestamp(metadata.duration_sec)} | Codec: {metadata.codec_name} | "
            f"Chunks: {len(chunks)} ({total_bytes} bytes encoded MP3)"
        )
        print(
            f"  -> Volume: is_silent={volume.is_silent}, max_vol={volume.max_volume_db} dB, "
            f"mean_vol={volume.mean_volume_db} dB"
        )

        if args.save_encodings:
            enc_path = _save_encoding_manifest(encodings_dir, asset, metadata, volume, chunks)
            print(f"  -> Saved base64 audio encoding manifest: {enc_path}")

        if args.dry_run:
            preview_attrs = vsm.build_file_attributes(
                source_type=args.source_type,
                source_file=asset.audio_path.name,
                transcript_file=transcript_path.name,
                **path_attrs,
            )
            print(f"  -> [dry-run] Planned Vector Store metadata: {preview_attrs}")
            print("  -> [dry-run] Skipping OpenAI transcription, summary, and Vector Store upload.")
            continue

        assert client is not None
        verbatim_transcript = ""
        if not volume.is_silent:
            print(f"  -> Transcribing {len(chunks)} chunk(s) with {args.transcribe_model}...")
            verbatim_transcript, _ = transcribe_chunks(
                client,
                chunks,
                raw_buffers,
                stem=asset.stem,
                model=args.transcribe_model,
                language=args.language,
            )
        else:
            print("  -> Audio file is silent; skipping speech-to-text API call.")

        summary_md = ""
        used_summary_model: str | None = None
        if not args.no_summary and (verbatim_transcript or sidecar_text):
            print(f"  -> Generating Summary & Key Topics with {args.model}...")
            summary_md = summarize_audio_transcript(
                client,
                asset,
                metadata,
                verbatim_transcript,
                sidecar_srt_text=sidecar_text,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
            )
            used_summary_model = args.model

        markdown = build_audio_transcript_markdown(
            asset,
            metadata,
            volume,
            chunks,
            verbatim_transcript=verbatim_transcript,
            summary_markdown=summary_md,
            sidecar_srt_text=sidecar_text,
            transcribe_model=args.transcribe_model,
            summary_model=used_summary_model,
        )
        transcript_path.write_text(markdown, encoding="utf-8")
        print(f"  -> Wrote transcript: {transcript_path}")

        upload_specs.append(
            vsm.UploadSpec(
                file_path=transcript_path,
                source_type=args.source_type,
                source_file=asset.audio_path.name,
                transcript_file=transcript_path.name,
                **path_attrs,
            )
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
        f"\nUploading {len(upload_specs)} audio transcript(s) with metadata "
        f"(source_type={args.source_type!r}) to OpenAI Vector Store "
        f"({vs_id or f'new: {args.vector_store_name}'})..."
    )
    vs_id, records = vsm.upload_specs_to_vector_store(
        client,
        upload_specs,
        vector_store_name=args.vector_store_name,
        vector_store_id=vs_id,
        skip_existing=args.skip_existing,
    )
    for rec in records:
        print(f"  -> {rec['filename']} (file_id={rec['file_id']}, status={rec['status']}, attrs={rec['attributes']})")

    uploaded_only = [r for r in records if r.get("status") != "skipped_existing"]
    merged_state = vsm.merge_uploaded_file_records(
        existing_state,
        vector_store_id=vs_id,
        vector_store_name=existing_state.get("vector_store_name") or args.vector_store_name,
        uploaded_records=uploaded_only,
        extra_fields={
            "audio_summary_model": args.model,
            "transcribe_model": args.transcribe_model,
            "api_key_env": args.api_key_env,
        },
    )
    state_path = vsm.save_state(output_dir, merged_state, state_file=args.state_file)
    print(f"Vector Store ID: {vs_id}\nUpdated pipeline state: {state_path}")
    return 0


def _print_query_result(result: QueryResult, *, show_sources: bool) -> None:
    print("\n=== Answer ===")
    print(result.answer)
    if result.citations:
        print(f"\nCitations: {', '.join(result.citations)}")
    if show_sources:
        print(f"\n=== Retrieved Transcript Chunks ({len(result.sources)}) ===")
        if not result.sources:
            print("(No chunks passed the relevance score threshold / metadata filter.)")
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
    default_qa = os.environ.get("OPENAI_QA_MODEL", "gpt-6.1-terra")
    default_transcribe = os.environ.get("OPENAI_TRANSCRIBE_MODEL", "gpt-transcribe")

    parser = argparse.ArgumentParser(
        description="Normalize and base64-encode audio files, transcribe with OpenAI, "
        "upload transcripts with source_type metadata to an OpenAI Vector Store, "
        "and run strictly grounded filtered Q&A."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest_p = sub.add_parser("ingest", help="Encode audio files, generate transcripts, and upload with metadata.")
    ingest_p.add_argument(
        "--input",
        "--audio-dir",
        dest="input",
        type=Path,
        default=DEFAULT_AUDIO_DIR,
        help=f"Audio directory or single audio file path (default: {DEFAULT_AUDIO_DIR})",
    )
    ingest_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    ingest_p.add_argument("--state-file", type=Path, default=None, help="Optional isolated state JSON path")
    ingest_p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the OpenAI API key")
    ingest_p.add_argument("--project", default=None, help="Optional OpenAI-Project ID header (for user/org keys)")
    ingest_p.add_argument("--skip-existing", action="store_true", default=False, help="Skip files already in Vector Store")
    ingest_p.add_argument("--model", default=default_qa, help=f"OpenAI summary model (default: {default_qa})")
    ingest_p.add_argument(
        "--transcribe-model",
        default=default_transcribe,
        help=f"OpenAI STT model (default: {default_transcribe})",
    )
    ingest_p.add_argument("--language", default=None, help="Optional ISO-639-1 language hint (e.g., en, ro)")
    ingest_p.add_argument("--chunk-seconds", type=float, default=600.0, help="Max chunk duration in seconds (default: 600)")
    ingest_p.add_argument("--bitrate", default="64k", help="Normalized MP3 bitrate (default: 64k)")
    ingest_p.add_argument("--silence-threshold-db", type=float, default=-60.0, help="Silence threshold in dB")
    ingest_p.add_argument("--reasoning-effort", choices=["minimal", "low", "medium", "high"], default="low")
    ingest_p.add_argument("--no-summary", action="store_true", help="Skip LLM Summary/Key Topics generation (verbatim only)")
    ingest_p.add_argument("--source-type", default="audio", help="Vector Store metadata source_type (default: audio)")
    ingest_p.add_argument("--category", default=None, help="Optional metadata category override (defaults to parent folder)")
    ingest_p.add_argument("--vector-store-name", default="HI6000_Series_Video_Transcripts")
    ingest_p.add_argument("--vector-store-id", default=None, help="Existing OpenAI Vector Store ID (defaults to state.json)")
    ingest_p.add_argument("--new-vector-store", action="store_true", help="Always create a new Vector Store")
    ingest_p.add_argument("--limit", type=int, default=None, help="Limit number of audio files processed")
    ingest_p.add_argument("--force", action="store_true", help="Regenerate cached transcripts")
    ingest_p.add_argument("--no-save-encodings", dest="save_encodings", action="store_false", default=True)
    ingest_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run discovery, silence check, MP3 chunking and base64 encoding locally without OpenAI API calls",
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
        help="Filter by Vector Store metadata source_type: all, audio, video, text, or comma-separated (default: all)",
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
