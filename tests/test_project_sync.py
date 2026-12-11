"""Automated offline tests for multi-project sync, hierarchical path metadata, and CompoundFilters."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audio_rag as ar
import video_rag as vr
import vs_metadata as vsm

WORKSPACE = Path("/home/tudor/Documents/hana/t3")
MANUALS_DIR = WORKSPACE / "HI6000SeriesManuals"
VIDEOS_DIR = WORKSPACE / "HI6000SeriesVideos"
TRANSCRIPTS_DIR = WORKSPACE / "output" / "transcripts"


def test_extract_path_attributes_multi_depth(tmp_path: Path) -> None:
    base = tmp_path / "HI6000SeriesManuals"
    nested = base / "MonoParameter" / "EU_RED" / "MAN6221_SW2.0_02_26.pdf"
    nested.parent.mkdir(parents=True)
    nested.write_bytes(b"%PDF-1.4")

    attrs = vsm.extract_path_attributes(nested, base_dir=base)
    assert attrs == {
        "root_dir": "HI6000SeriesManuals",
        "directory": "MonoParameter",
        "subdirectory": "EU_RED",
        "relative_dir": "MonoParameter/EU_RED",
        "relative_path": "HI6000SeriesManuals/MonoParameter/EU_RED/MAN6221_SW2.0_02_26.pdf",
        "category": "EU_RED",
    }

    # Single-level nesting (no subdirectory)
    vbase = tmp_path / "HI6000SeriesVideos"
    vid = vbase / "Multiparameter" / "HI6000_Device_Setup.mp4"
    vid.parent.mkdir(parents=True)
    vid.write_bytes(b"mp4")

    vattrs = vsm.extract_path_attributes(vid, base_dir=vbase)
    assert vattrs["root_dir"] == "HI6000SeriesVideos"
    assert vattrs["directory"] == "Multiparameter"
    assert vattrs["subdirectory"] == ""
    assert vattrs["relative_dir"] == "Multiparameter"
    assert vattrs["relative_path"] == "HI6000SeriesVideos/Multiparameter/HI6000_Device_Setup.mp4"
    assert vattrs["category"] == "Multiparameter"


def test_build_metadata_filter_single_and_compound() -> None:
    assert vsm.build_metadata_filter() is None
    assert vsm.build_metadata_filter(source_type="all") is None

    # Single filter -> ComparisonFilter
    single = vsm.build_metadata_filter(subdirectory="EU_RED")
    assert single == {"type": "eq", "key": "subdirectory", "value": "EU_RED"}

    # Multiple filters -> CompoundFilter ("and"), including comma-separated "in"
    compound = vsm.build_metadata_filter(
        source_type="text",
        root_dir="HI6000SeriesManuals",
        directory="Multiparameter",
        subdirectory="EU_RED,Common",
    )
    assert compound == {
        "type": "and",
        "filters": [
            {"type": "eq", "key": "source_type", "value": "text"},
            {"type": "eq", "key": "root_dir", "value": "HI6000SeriesManuals"},
            {"type": "eq", "key": "directory", "value": "Multiparameter"},
            {"type": "in", "key": "subdirectory", "value": ["EU_RED", "Common"]},
        ],
    }


def test_build_project_sync_specs_real_hi6000_workspace() -> None:
    specs = vsm.build_project_sync_specs(
        manuals_dir=MANUALS_DIR,
        videos_dir=VIDEOS_DIR,
        transcripts_dir=TRANSCRIPTS_DIR,
        exclude_patterns=["christmas*"],
        include_orphan_subtitles=True,
    )
    assert len(specs) == 50

    all_attrs = [s.to_attributes() for s in specs]
    # Zero christmas files
    assert not any("christmas" in str(a.get("source_file", "")).lower() for a in all_attrs)
    # Every attribute set respects OpenAI's 16-attribute limit
    assert all(len(a) <= vsm.MAX_ATTRIBUTE_PAIRS for a in all_attrs)

    by_type = Counter(a["source_type"] for a in all_attrs)
    assert by_type == {"text": 38, "video": 12}  # 32 manual PDFs + 6 subtitle-only MDs + 12 video MDs

    by_root = Counter(a["root_dir"] for a in all_attrs)
    assert by_root == {"HI6000SeriesManuals": 32, "HI6000SeriesVideos": 18}

    by_rel_dir = Counter((a["root_dir"], a["relative_dir"]) for a in all_attrs)
    assert by_rel_dir == {
        ("HI6000SeriesManuals", "MonoParameter/EU_RED"): 8,
        ("HI6000SeriesManuals", "MonoParameter/RestOfWorld"): 8,
        ("HI6000SeriesManuals", "Multiparameter/Common"): 5,
        ("HI6000SeriesManuals", "Multiparameter/EU_RED"): 6,
        ("HI6000SeriesManuals", "Multiparameter/RestOfWorld"): 5,
        ("HI6000SeriesVideos", "Monoparameter_OnlyUnboxing"): 3,
        ("HI6000SeriesVideos", "Multiparameter"): 9,
        ("HI6000SeriesVideos", "HelpEnglishSubtitles"): 6,
    }

    # Spot-check a manual PDF attribute dict
    eu_manual = next(a for a in all_attrs if a["source_file"] == "MAN6000_SW2.0_02_26.pdf")
    assert eu_manual["source_type"] == "text"
    assert eu_manual["root_dir"] == "HI6000SeriesManuals"
    assert eu_manual["directory"] == "Multiparameter"
    assert eu_manual["subdirectory"] == "EU_RED"
    assert eu_manual["relative_dir"] == "Multiparameter/EU_RED"
    assert eu_manual["relative_path"] == "HI6000SeriesManuals/Multiparameter/EU_RED/MAN6000_SW2.0_02_26.pdf"

    # Spot-check a video transcript attribute dict (maps cached .md back to original .mp4 path)
    vid_setup = next(a for a in all_attrs if a["source_file"] == "HI6000_Device_Setup.mp4")
    assert vid_setup["source_type"] == "video"
    assert vid_setup["transcript_file"] == "HI6000_Device_Setup.md"
    assert vid_setup["root_dir"] == "HI6000SeriesVideos"
    assert vid_setup["directory"] == "Multiparameter"
    assert "subdirectory" not in vid_setup


def test_create_openai_client_custom_env_and_missing_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY_QUASAR", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY_QUASAR"):
        vsm.create_openai_client(api_key_env="OPENAI_API_KEY_QUASAR")

    monkeypatch.setenv("OPENAI_API_KEY_QUASAR", "sk-proj-test-quasar-key")
    client = vsm.create_openai_client(api_key_env="OPENAI_API_KEY_QUASAR", project="proj_quasar")
    assert client.api_key == "sk-proj-test-quasar-key"
    assert client.project == "proj_quasar"


def test_upload_specs_skip_existing_prevents_duplicates(tmp_path: Path) -> None:
    f1 = tmp_path / "MAN6000_SW2.0_02_26.pdf"
    f2 = tmp_path / "QR6000_02_26.pdf"
    f1.write_bytes(b"%PDF-1.4 one")
    f2.write_bytes(b"%PDF-1.4 two")

    spec1 = vsm.UploadSpec(
        file_path=f1,
        source_type="text",
        source_file=f1.name,
        root_dir="HI6000SeriesManuals",
        directory="Multiparameter",
        subdirectory="EU_RED",
        relative_dir="Multiparameter/EU_RED",
        relative_path="HI6000SeriesManuals/Multiparameter/EU_RED/MAN6000_SW2.0_02_26.pdf",
    )
    spec2 = vsm.UploadSpec(
        file_path=f2,
        source_type="text",
        source_file=f2.name,
        root_dir="HI6000SeriesManuals",
        directory="Multiparameter",
        subdirectory="EU_RED",
        relative_dir="Multiparameter/EU_RED",
        relative_path="HI6000SeriesManuals/Multiparameter/EU_RED/QR6000_02_26.pdf",
    )

    mock_client = MagicMock()
    mock_client.vector_stores.files.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(
                id="file_existing_1",
                attributes={
                    "relative_path": "HI6000SeriesManuals/Multiparameter/EU_RED/MAN6000_SW2.0_02_26.pdf",
                    "transcript_file": "MAN6000_SW2.0_02_26.pdf",
                },
            )
        ],
        has_more=False,
    )
    mock_client.vector_stores.files.upload_and_poll.return_value = SimpleNamespace(
        id="file_new_2", status="completed"
    )

    vs_id, records = vsm.upload_specs_to_vector_store(
        mock_client,
        [spec1, spec2],
        vector_store_id="vs_quasar",
        skip_existing=True,
    )
    assert vs_id == "vs_quasar"
    assert [r["status"] for r in records] == ["skipped_existing", "completed"]
    assert mock_client.vector_stores.files.upload_and_poll.call_count == 1
    uploaded_attrs = mock_client.vector_stores.files.upload_and_poll.call_args.kwargs["attributes"]
    assert uploaded_attrs["subdirectory"] == "EU_RED"


def test_query_passes_compound_directory_filter() -> None:
    mock_client = MagicMock()
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="Found in EU RED manual [MAN6000_SW2.0_02_26.pdf].",
        output=[
            SimpleNamespace(
                type="file_search_call",
                results=[
                    SimpleNamespace(
                        filename="MAN6000_SW2.0_02_26.pdf",
                        score=0.9,
                        text="EU RED specification",
                        file_id="f_eu",
                    )
                ],
            )
        ],
    )

    expected_filter = {
        "type": "and",
        "filters": [
            {"type": "eq", "key": "source_type", "value": "text"},
            {"type": "eq", "key": "root_dir", "value": "HI6000SeriesManuals"},
            {"type": "eq", "key": "directory", "value": "Multiparameter"},
            {"type": "eq", "key": "subdirectory", "value": "EU_RED"},
        ],
    }

    res_v = vr.answer_query(
        mock_client,
        "What is the EU RED spec?",
        vector_store_id="vs_quasar",
        source_type="text",
        root_dir="HI6000SeriesManuals",
        directory="Multiparameter",
        subdirectory="EU_RED",
    )
    assert res_v.grounded is True
    assert mock_client.responses.create.call_args.kwargs["tools"][0]["filters"] == expected_filter

    res_a = ar.answer_query(
        mock_client,
        "What is the EU RED spec?",
        vector_store_id="vs_quasar",
        source_type="text",
        root_dir="HI6000SeriesManuals",
        directory="Multiparameter",
        subdirectory="EU_RED",
    )
    assert res_a.grounded is True
    assert mock_client.responses.create.call_args.kwargs["tools"][0]["filters"] == expected_filter


def test_parse_key_value_pairs_and_custom_filter_joke() -> None:
    parsed = vsm.parse_key_value_pairs(["tag=joke", "region=EU_RED"])
    assert parsed == {"tag": "joke", "region": "EU_RED"}
    with pytest.raises(ValueError, match="key=value"):
        vsm.parse_key_value_pairs(["missing_equals"])

    flt = vsm.build_metadata_filter(extra_filters={"tag": "joke"})
    assert flt == {"type": "eq", "key": "tag", "value": "joke"}


def test_upload_filename_disambiguation_and_relative_path_dedupe(tmp_path: Path) -> None:
    vid_md = tmp_path / "video" / "christmas.md"
    aud_md = tmp_path / "audio" / "christmas.md"
    vid_md.parent.mkdir()
    aud_md.parent.mkdir()
    vid_md.write_text("Video transcript about Chorbaville", encoding="utf-8")
    aud_md.write_text("Audio transcript about Chorbaville", encoding="utf-8")

    spec_v = vsm.UploadSpec(
        file_path=vid_md,
        source_type="video",
        source_file="christmas.mp4",
        category="joke",
        upload_filename="christmas_video.md",
        root_dir="HI6000SeriesVideos",
        relative_path="HI6000SeriesVideos/christmas.mp4",
        extra_attributes={"tag": "joke"},
    )
    spec_a = vsm.UploadSpec(
        file_path=aud_md,
        source_type="audio",
        source_file="christmas.mp3",
        category="joke",
        upload_filename="christmas_audio.md",
        root_dir="HI6000SeriesVideos",
        relative_path="HI6000SeriesVideos/christmas.mp3",
        extra_attributes={"tag": "joke"},
    )

    mock_client = MagicMock()
    mock_client.vector_stores.files.list.return_value = SimpleNamespace(data=[], has_more=False)
    mock_client.vector_stores.files.upload_and_poll.side_effect = [
        SimpleNamespace(id="file_cv", status="completed"),
        SimpleNamespace(id="file_ca", status="completed"),
    ]

    _, records = vsm.upload_specs_to_vector_store(
        mock_client, [spec_v, spec_a], vector_store_id="vs_quasar", skip_existing=True
    )
    assert [r["filename"] for r in records] == ["christmas_video.md", "christmas_audio.md"]
    assert [r["status"] for r in records] == ["completed", "completed"]
    assert records[0]["attributes"]["tag"] == "joke"
    assert records[1]["attributes"]["tag"] == "joke"
    first_file_arg = mock_client.vector_stores.files.upload_and_poll.call_args_list[0].kwargs["file"]
    second_file_arg = mock_client.vector_stores.files.upload_and_poll.call_args_list[1].kwargs["file"]
    assert first_file_arg[0] == "christmas_video.md"
    assert second_file_arg[0] == "christmas_audio.md"
