#!/usr/bin/env python3
"""Shared OpenAI Vector Store file metadata, filtering, text upload, and backfill helpers.

Standardizes Vector Store file attributes across audio, video, and text uploads:
- source_type: "audio" | "video" | "text" (or custom lowercase tag)
- source_file: original source filename (e.g., recording.mp3, HI6000_Device_Setup.mp4, manual.pdf)
- category: parent folder / collection name
- transcript_file: uploaded document filename inside the Vector Store

Also provides standalone CLI commands:
- upload-text: upload plain text/document files (.pdf/.md/.txt/.docx/.srt/...) tagged source_type="text"
- tag-existing: backfill source_type metadata in-place on files already inside an OpenAI Vector Store
"""

from __future__ import annotations

import argparse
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
    extra_attributes: dict[str, AttributeValue] = field(default_factory=dict)

    def to_attributes(self) -> dict[str, AttributeValue]:
        return build_file_attributes(
            source_type=self.source_type,
            source_file=self.source_file,
            category=self.category,
            transcript_file=self.transcript_file or self.file_path.name,
            extra=self.extra_attributes,
        )


def build_file_attributes(
    *,
    source_type: str,
    source_file: str,
    category: str = "",
    transcript_file: str = "",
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
    if category:
        raw["category"] = category
    if transcript_file:
        raw["transcript_file"] = transcript_file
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


def build_source_type_filter(source_type: str | None) -> dict[str, Any] | None:
    """Build an OpenAI file_search ComparisonFilter for source_type ('all', 'audio', 'audio,text')."""
    if not source_type:
        return None
    parts = [part.strip().lower() for part in source_type.split(",") if part.strip()]
    if not parts or "all" in parts:
        return None
    unique_parts = list(dict.fromkeys(parts))
    if len(unique_parts) == 1:
        return {"type": "eq", "key": "source_type", "value": unique_parts[0]}
    return {"type": "in", "key": "source_type", "value": unique_parts}


# ---------------------------------------------------------------------------
# Non-Destructive State Management (output/state.json)
# ---------------------------------------------------------------------------


def load_state(output_dir: Path) -> dict[str, Any]:
    state_path = output_dir / "state.json"
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {}


def save_state(output_dir: Path, state: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / "state.json"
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
# OpenAI Vector Store Upload & In-Place Attribute Updates
# ---------------------------------------------------------------------------


def upload_file_with_attributes(
    client: OpenAI,
    *,
    vector_store_id: str,
    file_path: Path,
    attributes: dict[str, AttributeValue],
) -> dict[str, Any]:
    """Upload a single file to an OpenAI Vector Store with metadata attributes and wait for indexing."""
    with file_path.open("rb") as fh:
        vs_file = client.vector_stores.files.upload_and_poll(
            vector_store_id=vector_store_id,
            file=fh,
            attributes=attributes,
        )

    return {
        "file_id": getattr(vs_file, "id", None),
        "status": getattr(vs_file, "status", "completed"),
        "filename": file_path.name,
        "source_type": attributes.get("source_type"),
        "source_file": attributes.get("source_file"),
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
) -> tuple[str, list[dict[str, Any]]]:
    """Create (or reuse) a Vector Store and upload every UploadSpec with its metadata attributes."""
    if not specs:
        raise ValueError("No files provided to upload.")

    if not vector_store_id:
        vs = client.vector_stores.create(name=vector_store_name)
        vector_store_id = vs.id

    records: list[dict[str, Any]] = []
    for spec in specs:
        attrs = spec.to_attributes()
        record = upload_file_with_attributes(
            client,
            vector_store_id=vector_store_id,
            file_path=spec.file_path,
            attributes=attrs,
        )
        records.append(record)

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
# Standalone CLI (upload-text & tag-existing)
# ---------------------------------------------------------------------------


def discover_text_files(input_path: Path) -> list[Path]:
    """Discover plain text / document files from a single file or directory."""
    if input_path.is_file():
        return [input_path]
    return sorted(
        p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_EXTENSIONS
    )


def _require_openai_client() -> OpenAI:
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit(
            "Error: OPENAI_API_KEY is not set. Export OPENAI_API_KEY or add it to a .env file."
        )
    return OpenAI()


def cmd_upload_text(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not input_path.exists():
        raise SystemExit(f"Error: input path does not exist: {input_path}")

    files = discover_text_files(input_path)
    if not files:
        raise SystemExit(f"Error: no supported text/document files found in {input_path}")

    specs = [
        UploadSpec(
            file_path=p,
            source_type=args.source_type,
            source_file=p.name,
            category=args.category or p.parent.name,
            transcript_file=p.name,
        )
        for p in files
    ]

    if args.dry_run:
        print(f"[dry-run] Would upload {len(specs)} file(s) with metadata:")
        for spec in specs:
            print(f"  - {spec.file_path.name}: {spec.to_attributes()}")
        return 0

    client = _require_openai_client()
    existing_state = load_state(output_dir)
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
    )
    for rec in records:
        print(f"  -> {rec['filename']} (file_id={rec['file_id']}, status={rec['status']}, attrs={rec['attributes']})")

    merged = merge_uploaded_file_records(
        existing_state,
        vector_store_id=vs_id,
        vector_store_name=existing_state.get("vector_store_name") or args.vector_store_name,
        uploaded_records=records,
    )
    state_path = save_state(output_dir, merged)
    print(f"Vector Store ID: {vs_id}\nUpdated state: {state_path}")
    return 0


def cmd_tag_existing(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    existing_state = load_state(output_dir)
    vs_id = args.vector_store_id or existing_state.get("vector_store_id")
    if not vs_id:
        raise SystemExit(
            "Error: No vector_store_id provided and none found in output/state.json."
        )

    client = _require_openai_client()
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
        state_path = save_state(output_dir, merged)
        print(f"Updated state: {state_path}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage OpenAI Vector Store file source_type metadata (audio, video, text)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    up_p = sub.add_parser("upload-text", help="Upload text/PDF/manual files with source_type metadata.")
    up_p.add_argument("--input", type=Path, required=True, help="Text/document file or directory to upload")
    up_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    up_p.add_argument("--source-type", default="text", help="Metadata source_type value (default: text)")
    up_p.add_argument("--category", default=None, help="Optional category override (defaults to parent folder)")
    up_p.add_argument("--vector-store-id", default=None, help="Existing Vector Store ID (defaults to state.json)")
    up_p.add_argument("--vector-store-name", default="HI6000_Series_Video_Transcripts")
    up_p.add_argument("--new-vector-store", action="store_true", help="Create a new Vector Store")
    up_p.add_argument("--dry-run", action="store_true", help="Preview files and metadata without uploading")
    up_p.set_defaults(func=cmd_upload_text)

    tag_p = sub.add_parser("tag-existing", help="Backfill source_type metadata in-place on existing Vector Store files.")
    tag_p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    tag_p.add_argument("--vector-store-id", default=None, help="Vector Store ID (defaults to output/state.json)")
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
