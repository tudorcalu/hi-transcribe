#!/usr/bin/env python3
"""Shared OpenAI Vector Store file metadata, directory hierarchy, filtering, and multi-project sync.

Standardizes Vector Store file attributes across audio, video, and text/PDF uploads:
- source_type: "audio" | "video" | "text" (or custom lowercase tag)
- source_file: original source filename (e.g., MAN6221_SW2.0_02_26.pdf, HI6000_Device_Setup.mp4)
- root_dir: top-level dataset directory name (e.g., HI6000SeriesManuals, HI6000SeriesVideos)
- directory: first-level folder inside root_dir (e.g., MonoParameter, Multiparameter)
- subdirectory: second-level folder inside root_dir (e.g., EU_RED, RestOfWorld, Common)
- relative_dir: full relative parent folder path inside root_dir (e.g., MonoParameter/EU_RED)
- relative_path: full relative source path starting at root_dir
- category: leaf folder / collection name (backward-compatible)
- transcript_file: uploaded filename inside the Vector Store

Standalone CLI subcommands:
- sync-project: upload manuals + cached video/subtitle transcripts with full path metadata & deduplication
- upload-text: upload plain text/PDF/manual files tagged source_type="text" with directory metadata
- tag-existing: backfill source_type metadata in-place on files already inside an OpenAI Vector Store
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from dotenv import load_dotenv
from openai import OpenAI

DEFAULT_OUTPUT_DIR = Path("/home/tudor/Documents/hana/t3/output")
VALID_SOURCE_TYPES = ("audio", "video", "text")
TEXT_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".srt", ".vtt", ".json", ".html", ".csv"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
MAX_ATTRIBUTE_PAIRS = 16
MAX_KEY_LEN = 64
MAX_STR_VALUE_LEN = 512

AttributeValue = str | float | bool


@dataclass
class UploadSpec:
    """Describes a local file to upload to an OpenAI Vector Store with metadata attributes."""

    file_path: Path
    source_type: str
    source_file: str
    category: str = ""
    transcript_file: str = ""
    upload_filename: str = ""
    root_dir: str = ""
    directory: str = ""
    subdirectory: str = ""
    relative_dir: str = ""
    relative_path: str = ""
    extra_attributes: dict[str, AttributeValue] = field(default_factory=dict)

    @property
    def effective_upload_filename(self) -> str:
        return self.upload_filename or self.transcript_file or self.file_path.name

    def to_attributes(self) -> dict[str, AttributeValue]:
        return build_file_attributes(
            source_type=self.source_type,
            source_file=self.source_file,
            category=self.category,
            transcript_file=self.effective_upload_filename,
            root_dir=self.root_dir,
            directory=self.directory,
            subdirectory=self.subdirectory,
            relative_dir=self.relative_dir,
            relative_path=self.relative_path,
            extra=self.extra_attributes,
        )


def parse_key_value_pairs(pairs: Iterable[str] | None) -> dict[str, str]:
    """Parse repeatable CLI 'key=value' arguments into a dictionary."""
    result: dict[str, str] = {}
    for item in pairs or ():
        if "=" not in item:
            raise ValueError(f"Expected 'key=value' format, got {item!r}")
        key, val = item.split("=", 1)
        clean_key = key.strip()
        clean_val = val.strip()
        if not clean_key or not clean_val:
            raise ValueError(f"Key and value must be non-empty in {item!r}")
        result[clean_key] = clean_val
    return result


def extract_path_attributes(source_path: Path, base_dir: Path | None = None) -> dict[str, str]:
    """Extract hierarchical directory/subdirectory metadata relative to base_dir."""
    src = source_path.resolve()
    if base_dir is None:
        parent_name = src.parent.name
        return {
            "root_dir": parent_name,
            "directory": "",
            "subdirectory": "",
            "relative_dir": "",
            "relative_path": f"{parent_name}/{src.name}" if parent_name else src.name,
            "category": parent_name,
        }

    base = base_dir.resolve()
    if base.is_file():
        base = base.parent

    root_dir = base.name
    try:
        rel = src.relative_to(base)
        rel_dir_parts = rel.parts[:-1]
        rel_path_str = "/".join((root_dir, *rel.parts)) if root_dir else "/".join(rel.parts)
    except ValueError:
        rel_dir_parts = (src.parent.name,) if src.parent.name else ()
        rel_path_str = "/".join((*rel_dir_parts, src.name))

    directory = rel_dir_parts[0] if len(rel_dir_parts) >= 1 else ""
    subdirectory = rel_dir_parts[1] if len(rel_dir_parts) >= 2 else ""
    relative_dir = "/".join(rel_dir_parts)
    category = rel_dir_parts[-1] if rel_dir_parts else root_dir

    return {
        "root_dir": root_dir,
        "directory": directory,
        "subdirectory": subdirectory,
        "relative_dir": relative_dir,
        "relative_path": rel_path_str,
        "category": category,
    }


def build_file_attributes(
    *,
    source_type: str,
    source_file: str,
    category: str = "",
    transcript_file: str = "",
    root_dir: str = "",
    directory: str = "",
    subdirectory: str = "",
    relative_dir: str = "",
    relative_path: str = "",
    extra: dict[str, AttributeValue] | None = None,
) -> dict[str, AttributeValue]:
    """Build and sanitize OpenAI Vector Store file attributes within API limits."""
    normalized_type = source_type.strip().lower()
    if not normalized_type:
        raise ValueError("source_type must be a non-empty string.")

    raw: dict[str, Any] = {
        "source_type": normalized_type,
        "source_file": source_file,
    }
    for key, val in (
        ("root_dir", root_dir),
        ("directory", directory),
        ("subdirectory", subdirectory),
        ("relative_dir", relative_dir),
        ("relative_path", relative_path),
        ("category", category),
        ("transcript_file", transcript_file),
    ):
        if val:
            raw[key] = val
    if extra:
        raw.update(extra)

    sanitized: dict[str, AttributeValue] = {}
    for key, value in raw.items():
        if value is None:
            continue
        clean_key = str(key).strip()[:MAX_KEY_LEN]
        if not clean_key:
            continue
        if isinstance(value, bool):
            clean_val: AttributeValue = value
        elif isinstance(value, (int, float)):
            clean_val = float(value)
        else:
            text_val = str(value).strip()
            if not text_val:
                continue
            clean_val = text_val[:MAX_STR_VALUE_LEN]
        sanitized[clean_key] = clean_val
        if len(sanitized) >= MAX_ATTRIBUTE_PAIRS:
            break

    return sanitized


def _build_single_comparison_filter(
    key: str,
    raw_value: str | None,
    *,
    lowercase: bool = False,
    ignore_all: bool = False,
) -> dict[str, Any] | None:
    if not raw_value:
        return None
    parts = [
        (part.strip().lower() if lowercase else part.strip())
        for part in raw_value.split(",")
        if part.strip()
    ]
    if not parts:
        return None
    if ignore_all and any(p.lower() == "all" for p in parts):
        return None
    unique_parts = list(dict.fromkeys(parts))
    if len(unique_parts) == 1:
        return {"type": "eq", "key": key, "value": unique_parts[0]}
    return {"type": "in", "key": key, "value": unique_parts}


def build_source_type_filter(source_type: str | None) -> dict[str, Any] | None:
    """Build an OpenAI file_search ComparisonFilter for source_type ('all', 'audio', 'audio,text')."""
    return _build_single_comparison_filter(
        "source_type", source_type, lowercase=True, ignore_all=True
    )


def build_metadata_filter(
    *,
    source_type: str | None = None,
    root_dir: str | None = None,
    directory: str | None = None,
    subdirectory: str | None = None,
    relative_dir: str | None = None,
    extra_filters: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Build an OpenAI ComparisonFilter or CompoundFilter ('and') across metadata keys."""
    clauses: list[dict[str, Any]] = []

    st_filter = build_source_type_filter(source_type)
    if st_filter is not None:
        clauses.append(st_filter)

    for key, val in (
        ("root_dir", root_dir),
        ("directory", directory),
        ("subdirectory", subdirectory),
        ("relative_dir", relative_dir),
    ):
        clause = _build_single_comparison_filter(key, val, lowercase=False, ignore_all=False)
        if clause is not None:
            clauses.append(clause)

    if extra_filters:
        for key, val in extra_filters.items():
            clause = _build_single_comparison_filter(key, val, lowercase=False, ignore_all=False)
            if clause is not None:
                clauses.append(clause)

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"type": "and", "filters": clauses}


# ---------------------------------------------------------------------------
# Multi-Project OpenAI Client & Non-Destructive State Management
# ---------------------------------------------------------------------------


def create_openai_client(
    *,
    api_key_env: str = "OPENAI_API_KEY",
    project: str | None = None,
) -> OpenAI:
    """Create an OpenAI client using a selectable API key env var and optional project header."""
    api_key = (os.environ.get(api_key_env) or "").strip()
    if not api_key or api_key.startswith("sk-your-"):
        raise SystemExit(
            f"Error: environment variable {api_key_env!r} is not set. "
            f"Add {api_key_env}=sk-proj-... to your .env file or export it in your shell."
        )
    kwargs: dict[str, Any] = {"api_key": api_key}
    if project:
        kwargs["project"] = project
    return OpenAI(**kwargs)


def resolve_state_path(output_dir: Path, state_file: Path | None = None) -> Path:
    if state_file is not None:
        return Path(state_file).resolve()
    return output_dir / "state.json"


def load_state(output_dir: Path, state_file: Path | None = None) -> dict[str, Any]:
    state_path = resolve_state_path(output_dir, state_file)
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {}


def save_state(output_dir: Path, state: dict[str, Any], state_file: Path | None = None) -> Path:
    state_path = resolve_state_path(output_dir, state_file)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state_path


def merge_uploaded_file_records(
    existing_state: dict[str, Any],
    *,
    vector_store_id: str,
    vector_store_name: str | None = None,
    uploaded_records: Iterable[dict[str, Any]],
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge newly uploaded file metadata into state.json without clobbering existing entries."""
    state = dict(existing_state)
    state["vector_store_id"] = vector_store_id
    if vector_store_name:
        state["vector_store_name"] = vector_store_name
    if extra_fields:
        state.update(extra_fields)

    uploaded_map: dict[str, Any] = dict(state.get("uploaded_files") or {})
    transcript_list: list[str] = list(state.get("transcript_files") or [])

    for rec in uploaded_records:
        fname = rec.get("filename") or rec.get("transcript_file")
        if not fname:
            continue
        uploaded_map[fname] = rec
        if fname not in transcript_list:
            transcript_list.append(fname)

    state["uploaded_files"] = uploaded_map
    state["transcript_files"] = transcript_list
    state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    return state


# ---------------------------------------------------------------------------
# OpenAI Vector Store Upload, Deduplication & In-Place Attribute Updates
# ---------------------------------------------------------------------------


def list_existing_vector_store_keys(
    client: OpenAI,
    *,
    vector_store_id: str,
) -> tuple[set[str], set[str]]:
    """Return (existing_relative_paths, existing_filenames) already present in a Vector Store."""
    existing_rel_paths: set[str] = set()
    existing_filenames: set[str] = set()
    after: str | None = None

    while True:
        list_kwargs: dict[str, Any] = {"vector_store_id": vector_store_id, "limit": 100}
        if after:
            list_kwargs["after"] = after
        page = client.vector_stores.files.list(**list_kwargs)
        items = list(getattr(page, "data", []) or [])
        if not items:
            break

        for vs_file in items:
            attrs = getattr(vs_file, "attributes", None) or {}
            rel_path = attrs.get("relative_path")
            t_file = attrs.get("transcript_file")
            if isinstance(rel_path, str) and rel_path:
                existing_rel_paths.add(rel_path)
            if isinstance(t_file, str) and t_file:
                existing_filenames.add(t_file)
            else:
                file_id = getattr(vs_file, "id", "")
                if file_id:
                    file_obj = client.files.retrieve(file_id)
                    fname = getattr(file_obj, "filename", None)
                    if fname:
                        existing_filenames.add(str(fname))

        if not getattr(page, "has_more", False):
            break
        after = getattr(items[-1], "id", None)
        if not after:
            break

    return existing_rel_paths, existing_filenames


def upload_file_with_attributes(
    client: OpenAI,
    *,
    vector_store_id: str,
    file_path: Path,
    attributes: dict[str, AttributeValue],
    upload_filename: str | None = None,
) -> dict[str, Any]:
    """Upload a single file to an OpenAI Vector Store with metadata attributes and wait for indexing."""
    effective_name = upload_filename or file_path.name
    if effective_name != file_path.name:
        file_payload: Any = (effective_name, file_path.read_bytes())
        vs_file = client.vector_stores.files.upload_and_poll(
            vector_store_id=vector_store_id,
            file=file_payload,
            attributes=attributes,
        )
    else:
        with file_path.open("rb") as fh:
            vs_file = client.vector_stores.files.upload_and_poll(
                vector_store_id=vector_store_id,
                file=fh,
                attributes=attributes,
            )

    return {
        "file_id": getattr(vs_file, "id", None),
        "status": getattr(vs_file, "status", "completed"),
        "filename": effective_name,
        "source_type": attributes.get("source_type"),
        "source_file": attributes.get("source_file"),
        "root_dir": attributes.get("root_dir"),
        "directory": attributes.get("directory"),
        "subdirectory": attributes.get("subdirectory"),
        "relative_dir": attributes.get("relative_dir"),
        "relative_path": attributes.get("relative_path"),
        "category": attributes.get("category"),
        "attributes": dict(attributes),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def upload_specs_to_vector_store(
    client: OpenAI,
    specs: list[UploadSpec],
    *,
    vector_store_name: str = "HI6000_Series_Video_Transcripts",
    vector_store_id: str | None = None,
    skip_existing: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Create (or reuse) a Vector Store and upload every UploadSpec with its metadata attributes."""
    if not specs:
        raise ValueError("No files provided to upload.")

    existing_rel_paths: set[str] = set()
    existing_filenames: set[str] = set()

    if not vector_store_id:
        vs = client.vector_stores.create(name=vector_store_name)
        vector_store_id = vs.id
    elif skip_existing:
        existing_rel_paths, existing_filenames = list_existing_vector_store_keys(
            client, vector_store_id=vector_store_id
        )

    records: list[dict[str, Any]] = []
    for spec in specs:
        attrs = spec.to_attributes()
        upload_name = spec.effective_upload_filename
        rel_path = str(attrs.get("relative_path") or "")
        already_exists = (
            (rel_path in existing_rel_paths)
            if rel_path
            else (upload_name in existing_filenames)
        )
        if skip_existing and already_exists:
            records.append(
                {
                    "file_id": None,
                    "status": "skipped_existing",
                    "filename": upload_name,
                    "source_type": attrs.get("source_type"),
                    "source_file": attrs.get("source_file"),
                    "root_dir": attrs.get("root_dir"),
                    "directory": attrs.get("directory"),
                    "subdirectory": attrs.get("subdirectory"),
                    "relative_dir": attrs.get("relative_dir"),
                    "relative_path": attrs.get("relative_path"),
                    "category": attrs.get("category"),
                    "attributes": dict(attrs),
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            continue

        record = upload_file_with_attributes(
            client,
            vector_store_id=vector_store_id,
            file_path=spec.file_path,
            attributes=attrs,
            upload_filename=upload_name,
        )
        records.append(record)
        if rel_path:
            existing_rel_paths.add(rel_path)
        existing_filenames.add(upload_name)

    return vector_store_id, records


def update_file_attributes(
    client: OpenAI,
    *,
    vector_store_id: str,
    file_id: str,
    attributes: dict[str, AttributeValue],
) -> Any:
    """Update metadata attributes in-place on an existing OpenAI Vector Store file."""
    return client.vector_stores.files.update(
        file_id=file_id,
        vector_store_id=vector_store_id,
        attributes=attributes,
    )


def _extract_md_meta(md_path: Path) -> dict[str, str]:
    """Read simple '- **Key**: `value`' metadata lines from generated Markdown transcripts."""
    if not md_path.exists():
        return {}
    meta: dict[str, str] = {}
    for line in md_path.read_text(encoding="utf-8", errors="replace").splitlines()[:25]:
        match = re.match(r"^\s*-\s+\*\*(.+?)\*\*:\s*`?([^`\n]+?)`?\s*$", line)
        if match:
            meta[match.group(1).strip().lower()] = match.group(2).strip()
    return meta


def infer_attributes_for_existing_file(
    filename: str,
    *,
    output_dir: Path | None = None,
    override_source_type: str | None = None,
) -> dict[str, AttributeValue]:
    """Infer standardized source_type attributes for an existing Vector Store filename."""
    lower = filename.lower()
    suffix = Path(filename).suffix.lower()
    source_file = filename
    category = ""
    inferred_type = "text"

    if output_dir is not None:
        audio_md = output_dir / "audio_transcripts" / filename
        video_md = output_dir / "transcripts" / filename
        if audio_md.exists():
            meta = _extract_md_meta(audio_md)
            inferred_type = "audio"
            source_file = meta.get("audio file", filename)
            category = meta.get("category", "")
        elif video_md.exists():
            meta = _extract_md_meta(video_md)
            if lower.endswith("_subtitle_only.md") or "subtitle-only" in meta.get("source type", "").lower():
                inferred_type = "text"
                source_file = meta.get("subtitle file", filename)
            else:
                inferred_type = "video"
                source_file = meta.get("video file", filename)
            category = meta.get("category", "")
        else:
            inferred_type = _infer_type_from_filename(lower, suffix)
    else:
        inferred_type = _infer_type_from_filename(lower, suffix)

    if override_source_type:
        inferred_type = override_source_type.strip().lower()

    return build_file_attributes(
        source_type=inferred_type,
        source_file=source_file,
        category=category,
        transcript_file=filename,
    )


def _infer_type_from_filename(lower: str, suffix: str) -> str:
    if lower.endswith("_subtitle_only.md"):
        return "text"
    if suffix in {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".wma"}:
        return "audio"
    if suffix in {".mp4", ".mov", ".mkv", ".avi", ".webm"}:
        return "video"
    if suffix in {".pdf", ".txt", ".srt", ".vtt", ".docx", ".html", ".csv", ".json"}:
        return "text"
    if suffix == ".md":
        return "video"
    return "text"


def tag_existing_vector_store_files(
    client: OpenAI,
    *,
    vector_store_id: str,
    output_dir: Path | None = None,
    dry_run: bool = False,
    force: bool = False,
    override_source_type: str | None = None,
) -> list[dict[str, Any]]:
    """Inspect files in a Vector Store and backfill standardized attributes in-place."""
    results: list[dict[str, Any]] = []
    after: str | None = None

    while True:
        list_kwargs: dict[str, Any] = {"vector_store_id": vector_store_id, "limit": 100}
        if after:
            list_kwargs["after"] = after
        page = client.vector_stores.files.list(**list_kwargs)
        items = list(getattr(page, "data", []) or [])
        if not items:
            break

        for vs_file in items:
            file_id = getattr(vs_file, "id", "")
            existing_attrs = getattr(vs_file, "attributes", None) or {}
            file_obj = client.files.retrieve(file_id)
            filename = getattr(file_obj, "filename", None) or file_id

            if existing_attrs.get("source_type") and not force:
                results.append(
                    {
                        "file_id": file_id,
                        "filename": filename,
                        "action": "skipped",
                        "attributes": dict(existing_attrs),
                    }
                )
                continue

            attrs = infer_attributes_for_existing_file(
                filename,
                output_dir=output_dir,
                override_source_type=override_source_type,
            )
            if not dry_run:
                update_file_attributes(
                    client,
                    vector_store_id=vector_store_id,
                    file_id=file_id,
                    attributes=attrs,
                )

            results.append(
                {
                    "file_id": file_id,
                    "filename": filename,
                    "action": "dry-run" if dry_run else "updated",
                    "attributes": attrs,
                }
            )

        if not getattr(page, "has_more", False):
            break
        after = getattr(items[-1], "id", None)
        if not after:
            break

    return results


# ---------------------------------------------------------------------------
# Project Bundle Discovery (Manuals + Cached Video/Subtitle Transcripts)
# ---------------------------------------------------------------------------


def matches_any_exclude(path: Path, exclude_patterns: Iterable[str], base_dir: Path | None = None) -> bool:
    """Return True if filename or relative POSIX path matches any glob exclude pattern."""
    patterns = [p for p in exclude_patterns if p]
    if not patterns:
        return False
    candidates = [path.name.lower()]
    if base_dir is not None:
        try:
            candidates.append(path.resolve().relative_to(base_dir.resolve()).as_posix().lower())
        except ValueError:
            pass
    for pattern in patterns:
        pat_low = pattern.lower()
        if any(fnmatch.fnmatch(cand, pat_low) for cand in candidates):
            return True
    return False


def discover_text_files(input_path: Path, exclude_patterns: Iterable[str] = ()) -> list[Path]:
    """Discover plain text / PDF / document files from a single file or directory."""
    if input_path.is_file():
        return [] if matches_any_exclude(input_path, exclude_patterns) else [input_path]
    return sorted(
        p
        for p in input_path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in TEXT_EXTENSIONS
        and not matches_any_exclude(p, exclude_patterns, base_dir=input_path)
    )


def _normalize_media_stem(path: Path) -> str:
    stem = re.sub(r"\.[a-z]{2,3}$", "", path.stem, flags=re.IGNORECASE)
    return stem.strip().lower()


def build_project_sync_specs(
    *,
    manuals_dir: Path | None = None,
    videos_dir: Path | None = None,
    transcripts_dir: Path | None = None,
    exclude_patterns: Iterable[str] = (),
    include_orphan_subtitles: bool = True,
) -> list[UploadSpec]:
    """Build UploadSpecs with full directory/subdirectory metadata for manuals + cached video/SRT transcripts."""
    specs: list[UploadSpec] = []
    excludes = list(exclude_patterns)

    if manuals_dir is not None:
        manuals_root = manuals_dir.resolve()
        if not manuals_root.exists():
            raise FileNotFoundError(f"Manuals directory does not exist: {manuals_root}")
        for doc_path in discover_text_files(manuals_root, exclude_patterns=excludes):
            path_attrs = extract_path_attributes(doc_path, base_dir=manuals_root)
            specs.append(
                UploadSpec(
                    file_path=doc_path,
                    source_type="text",
                    source_file=doc_path.name,
                    transcript_file=doc_path.name,
                    **path_attrs,
                )
            )

    if videos_dir is not None:
        videos_root = videos_dir.resolve()
        if not videos_root.exists():
            raise FileNotFoundError(f"Videos directory does not exist: {videos_root}")
        if transcripts_dir is None:
            raise ValueError("transcripts_dir is required when videos_dir is provided.")
        t_root = transcripts_dir.resolve()

        video_files = sorted(
            p
            for p in videos_root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in VIDEO_EXTENSIONS
            and not matches_any_exclude(p, excludes, base_dir=videos_root)
        )
        srt_files = sorted(
            p
            for p in videos_root.rglob("*")
            if p.is_file()
            and p.suffix.lower() == ".srt"
            and not matches_any_exclude(p, excludes, base_dir=videos_root)
        )
        srt_index = {_normalize_media_stem(s): s for s in srt_files}
        matched_srts: set[Path] = set()

        for vid_path in video_files:
            v_norm = _normalize_media_stem(vid_path)
            matched = srt_index.get(v_norm)
            if matched is None:
                cands = [
                    (len(s_norm), s_path)
                    for s_norm, s_path in srt_index.items()
                    if v_norm.startswith(s_norm + "_")
                    or v_norm.startswith(s_norm + "-")
                    or s_norm.startswith(v_norm + "_")
                    or s_norm.startswith(v_norm + "-")
                ]
                if cands:
                    cands.sort(key=lambda item: item[0], reverse=True)
                    matched = cands[0][1]
            if matched is not None:
                matched_srts.add(matched)

            transcript_path = t_root / f"{vid_path.stem}.md"
            if not transcript_path.exists():
                raise FileNotFoundError(
                    f"Cached video transcript not found for {vid_path.name}: {transcript_path}. "
                    f"Run video_rag.py ingest first."
                )
            path_attrs = extract_path_attributes(vid_path, base_dir=videos_root)
            specs.append(
                UploadSpec(
                    file_path=transcript_path,
                    source_type="video",
                    source_file=vid_path.name,
                    transcript_file=transcript_path.name,
                    **path_attrs,
                )
            )

        if include_orphan_subtitles:
            for srt_path in srt_files:
                if srt_path in matched_srts:
                    continue
                display_stem = re.sub(r"\.[a-z]{2,3}$", "", srt_path.stem, flags=re.IGNORECASE)
                transcript_path = t_root / f"{display_stem}_subtitle_only.md"
                if not transcript_path.exists():
                    raise FileNotFoundError(
                        f"Cached subtitle-only transcript not found for {srt_path.name}: {transcript_path}."
                    )
                path_attrs = extract_path_attributes(srt_path, base_dir=videos_root)
                specs.append(
                    UploadSpec(
                        file_path=transcript_path,
                        source_type="text",
                        source_file=srt_path.name,
                        transcript_file=transcript_path.name,
                        **path_attrs,
                    )
                )

    return specs


# ---------------------------------------------------------------------------
# Standalone CLI (sync-project, upload-text & tag-existing)
# ---------------------------------------------------------------------------


def cmd_upload_text(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_path.exists():
        raise SystemExit(f"Error: input path does not exist: {input_path}")

    files = discover_text_files(input_path, exclude_patterns=args.exclude or ())
    if not files:
        raise SystemExit(f"Error: no supported text/document files found in {input_path}")

    if args.upload_filename and len(files) > 1:
        raise SystemExit("Error: --upload-filename can only be used when uploading a single file.")

    extra_attrs: dict[str, AttributeValue] = dict(parse_key_value_pairs(args.attr))
    base_dir = input_path if input_path.is_dir() else input_path.parent
    specs: list[UploadSpec] = []
    for p in files:
        path_attrs = extract_path_attributes(p, base_dir=base_dir)
        if args.category:
            path_attrs["category"] = args.category
        for override_key in ("root_dir", "directory", "subdirectory", "relative_dir", "relative_path"):
            if override_key in extra_attrs:
                path_attrs[override_key] = str(extra_attrs[override_key])
        upload_name = args.upload_filename or p.name
        source_file = args.source_file if (args.source_file and len(files) == 1) else p.name
        specs.append(
            UploadSpec(
                file_path=p,
                source_type=args.source_type,
                source_file=source_file,
                transcript_file=upload_name,
                upload_filename=upload_name,
                extra_attributes=extra_attrs,
                **path_attrs,
            )
        )

    if args.dry_run:
        print(f"[dry-run] Would upload {len(specs)} file(s) with metadata:")
        for spec in specs:
            print(f"  - {spec.effective_upload_filename} (from {spec.file_path.name}): {spec.to_attributes()}")
        return 0

    client = create_openai_client(api_key_env=args.api_key_env, project=args.project)
    existing_state = load_state(output_dir, state_file=args.state_file)
    vs_id = args.vector_store_id or existing_state.get("vector_store_id")
    if args.new_vector_store:
        vs_id = None

    print(
        f"Uploading {len(specs)} file(s) with source_type={args.source_type!r} to Vector Store "
        f"({vs_id or f'new: {args.vector_store_name}'})..."
    )
    vs_id, records = upload_specs_to_vector_store(
        client,
        specs,
        vector_store_name=args.vector_store_name,
        vector_store_id=vs_id,
        skip_existing=args.skip_existing,
    )
    for rec in records:
        print(f"  -> {rec['filename']} (file_id={rec['file_id']}, status={rec['status']}, attrs={rec['attributes']})")

    uploaded_only = [r for r in records if r.get("status") != "skipped_existing"]
    merged = merge_uploaded_file_records(
        existing_state,
        vector_store_id=vs_id,
        vector_store_name=existing_state.get("vector_store_name") or args.vector_store_name,
        uploaded_records=uploaded_only,
    )
    state_path = save_state(output_dir, merged, state_file=args.state_file)
    print(f"Vector Store ID: {vs_id}\nUpdated state: {state_path}")
    return 0


def cmd_sync_project(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    specs = build_project_sync_specs(
        manuals_dir=args.manuals_dir,
        videos_dir=args.videos_dir,
        transcripts_dir=args.transcripts_dir,
        exclude_patterns=args.exclude or (),
        include_orphan_subtitles=not args.skip_orphan_subtitles,
    )
    if not specs:
        raise SystemExit("Error: no files matched for sync-project.")

    counts_by_type: dict[str, int] = {}
    counts_by_dir: dict[str, int] = {}
    for spec in specs:
        attrs = spec.to_attributes()
        st = str(attrs.get("source_type", "unknown"))
        rd = f"{attrs.get('root_dir', '')}/{attrs.get('relative_dir', '')}".rstrip("/")
        counts_by_type[st] = counts_by_type.get(st, 0) + 1
        counts_by_dir[rd] = counts_by_dir.get(rd, 0) + 1

    print(f"Prepared {len(specs)} file(s) for Vector Store {args.vector_store_id or '(from state/new)'}:")
    print(f"  By source_type: {counts_by_type}")
    print("  By directory:")
    for dir_key, cnt in sorted(counts_by_dir.items()):
        print(f"    - {dir_key}: {cnt}")

    if args.dry_run:
        print("\n[dry-run] Planned uploads and metadata attributes:")
        for idx, spec in enumerate(specs, start=1):
            print(f"  {idx:02d}. {spec.file_path.name} -> {spec.to_attributes()}")
        print("\nDry run complete (no OpenAI API calls were made).")
        return 0

    client = create_openai_client(api_key_env=args.api_key_env, project=args.project)
    existing_state = load_state(output_dir, state_file=args.state_file)
    vs_id = args.vector_store_id or existing_state.get("vector_store_id")
    if not vs_id:
        raise SystemExit("Error: --vector-store-id is required (or must exist in the state file).")

    print(
        f"\nUploading {len(specs)} file(s) to {vs_id} using {args.api_key_env} "
        f"(skip_existing={args.skip_existing})..."
    )
    vs_id, records = upload_specs_to_vector_store(
        client,
        specs,
        vector_store_id=vs_id,
        skip_existing=args.skip_existing,
    )
    uploaded_count = 0
    skipped_count = 0
    for idx, rec in enumerate(records, start=1):
        status = rec.get("status")
        if status == "skipped_existing":
            skipped_count += 1
        else:
            uploaded_count += 1
        print(
            f"  [{idx:02d}/{len(records)}] {rec['filename']} -> status={status}, "
            f"file_id={rec['file_id']}, attrs={rec['attributes']}"
        )

    uploaded_only = [r for r in records if r.get("status") != "skipped_existing"]
    merged = merge_uploaded_file_records(
        existing_state,
        vector_store_id=vs_id,
        uploaded_records=uploaded_only,
        extra_fields={
            "api_key_env": args.api_key_env,
            "project": args.project or existing_state.get("project"),
        },
    )
    state_path = save_state(output_dir, merged, state_file=args.state_file)
    print(
        f"\nSync complete for {vs_id}: uploaded={uploaded_count}, skipped_existing={skipped_count}.\n"
        f"Saved state: {state_path}"
    )
    return 0


def cmd_tag_existing(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    existing_state = load_state(output_dir, state_file=args.state_file)
    vs_id = args.vector_store_id or existing_state.get("vector_store_id")
    if not vs_id:
        raise SystemExit(
            "Error: No vector_store_id provided and none found in state file."
        )

    client = create_openai_client(api_key_env=args.api_key_env, project=args.project)
    results = tag_existing_vector_store_files(
        client,
        vector_store_id=vs_id,
        output_dir=output_dir,
        dry_run=args.dry_run,
        force=args.force,
        override_source_type=args.source_type,
    )
    print(f"Vector Store {vs_id}: inspected {len(results)} file(s)")
    for item in results:
        print(f"  [{item['action']}] {item['filename']} ({item['file_id']}): {item['attributes']}")

    if not args.dry_run and results:
        records = [
            {
                "file_id": r["file_id"],
                "status": "completed",
                "filename": r["filename"],
                "source_type": r["attributes"].get("source_type"),
                "source_file": r["attributes"].get("source_file"),
                "category": r["attributes"].get("category"),
                "attributes": r["attributes"],
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            for r in results
        ]
        merged = merge_uploaded_file_records(
            existing_state,
            vector_store_id=vs_id,
            uploaded_records=records,
        )
        state_path = save_state(output_dir, merged, state_file=args.state_file)
        print(f"Updated state: {state_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage OpenAI Vector Store file source_type and directory/subdirectory metadata."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sync_p = sub.add_parser(
        "sync-project",
        help="Upload manuals + cached video/subtitle transcripts with full directory/subdirectory metadata.",
    )
    sync_p.add_argument("--manuals-dir", type=Path, default=None, help="Directory containing PDF/text manuals")
    sync_p.add_argument("--videos-dir", type=Path, default=None, help="Directory containing original videos/.srt files")
    sync_p.add_argument(
        "--transcripts-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "transcripts",
        help="Directory holding cached video/subtitle .md transcripts",
    )
    sync_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    sync_p.add_argument("--state-file", type=Path, default=None, help="Isolated state JSON path for this project")
    sync_p.add_argument("--vector-store-id", default=None, help="Target OpenAI Vector Store ID (vs_...)")
    sync_p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the OpenAI API key")
    sync_p.add_argument("--project", default=None, help="Optional OpenAI-Project ID header (for user/org keys)")
    sync_p.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Glob pattern to exclude (repeatable, e.g. --exclude 'christmas*')",
    )
    sync_p.add_argument("--skip-orphan-subtitles", action="store_true", help="Exclude subtitle-only .srt transcripts")
    sync_p.add_argument(
        "--no-skip-existing",
        dest="skip_existing",
        action="store_false",
        default=True,
        help="Re-upload even if a file already exists in the Vector Store",
    )
    sync_p.add_argument("--dry-run", action="store_true", help="Preview files and metadata without uploading")
    sync_p.set_defaults(func=cmd_sync_project)

    up_p = sub.add_parser("upload-text", help="Upload text/PDF/manual files with source_type and path metadata.")
    up_p.add_argument("--input", type=Path, required=True, help="Text/document file or directory to upload")
    up_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    up_p.add_argument("--state-file", type=Path, default=None, help="Optional isolated state JSON path")
    up_p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the OpenAI API key")
    up_p.add_argument("--project", default=None, help="Optional OpenAI-Project ID header (for user/org keys)")
    up_p.add_argument("--source-type", default="text", help="Metadata source_type value (default: text)")
    up_p.add_argument("--source-file", default=None, help="Optional original source_file name override (single file)")
    up_p.add_argument("--upload-filename", default=None, help="Optional filename to store in Vector Store (single file)")
    up_p.add_argument("--category", default=None, help="Optional category override (defaults to leaf folder)")
    up_p.add_argument(
        "--attr",
        action="append",
        default=[],
        help="Extra custom metadata attribute as key=value (repeatable, e.g. --attr tag=joke)",
    )
    up_p.add_argument("--vector-store-id", default=None, help="Existing Vector Store ID (defaults to state file)")
    up_p.add_argument("--vector-store-name", default="HI6000_Series_Video_Transcripts")
    up_p.add_argument("--new-vector-store", action="store_true", help="Create a new Vector Store")
    up_p.add_argument("--exclude", action="append", default=[], help="Glob pattern to exclude (repeatable)")
    up_p.add_argument("--skip-existing", action="store_true", default=False, help="Skip files already in Vector Store")
    up_p.add_argument("--dry-run", action="store_true", help="Preview files and metadata without uploading")
    up_p.set_defaults(func=cmd_upload_text)

    tag_p = sub.add_parser("tag-existing", help="Backfill source_type metadata in-place on existing Vector Store files.")
    tag_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    tag_p.add_argument("--state-file", type=Path, default=None, help="Optional isolated state JSON path")
    tag_p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the OpenAI API key")
    tag_p.add_argument("--project", default=None, help="Optional OpenAI-Project ID header (for user/org keys)")
    tag_p.add_argument("--vector-store-id", default=None, help="Vector Store ID (defaults to state file)")
    tag_p.add_argument("--source-type", default=None, help="Optional forced source_type for all matched files")
    tag_p.add_argument("--force", action="store_true", help="Overwrite existing attributes on already-tagged files")
    tag_p.add_argument("--dry-run", action="store_true", help="Preview inferred metadata without modifying OpenAI")
    tag_p.set_defaults(func=cmd_tag_existing)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
