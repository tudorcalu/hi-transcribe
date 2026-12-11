"""Automated offline unit and FFmpeg integration tests for vs_metadata.py and audio_rag.py."""

from __future__ import annotations

import base64
import hashlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import audio_rag as ar
import vs_metadata as vsm


def _make_ffmpeg_audio(out_path: Path, *, duration: float, silent: bool = False) -> Path:
    src = f"anullsrc=r=16000:cl=mono" if silent else f"sine=frequency=440:sample_rate=16000:duration={duration}"
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, "-t", str(duration), str(out_path)]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return out_path


# ---------------------------------------------------------------------------
# vs_metadata.py tests
# ---------------------------------------------------------------------------


def test_build_file_attributes_sanitization_and_limits() -> None:
    extra = {f"k{i}": f"v{i}" for i in range(25)}
    extra["long_str"] = "x" * 700
    extra["flag"] = True
    extra["count"] = 3
    attrs = vsm.build_file_attributes(
        source_type="  AUDIO ",
        source_file="call_01.mp3",
        category="support",
        transcript_file="call_01.md",
        extra=extra,
    )
    assert attrs["source_type"] == "audio"
    assert attrs["source_file"] == "call_01.mp3"
    assert attrs["category"] == "support"
    assert attrs["transcript_file"] == "call_01.md"
    assert len(attrs) <= vsm.MAX_ATTRIBUTE_PAIRS
    for k, v in attrs.items():
        assert len(k) <= vsm.MAX_KEY_LEN
        if isinstance(v, str):
            assert len(v) <= vsm.MAX_STR_VALUE_LEN


def test_build_source_type_filter_all_eq_and_in() -> None:
    assert vsm.build_source_type_filter(None) is None
    assert vsm.build_source_type_filter("all") is None
    assert vsm.build_source_type_filter("audio") == {"type": "eq", "key": "source_type", "value": "audio"}
    assert vsm.build_source_type_filter("Video, Text, video") == {
        "type": "in",
        "key": "source_type",
        "value": ["video", "text"],
    }


def test_merge_uploaded_file_records_preserves_existing_video_state() -> None:
    existing = {
        "vector_store_id": "vs_existing",
        "vector_store_name": "HI6000_Series_Video_Transcripts",
        "vlm_model": "gpt-6.1-terra",
        "transcript_files": ["HI6000_Device_Setup.md"],
    }
    merged = vsm.merge_uploaded_file_records(
        existing,
        vector_store_id="vs_existing",
        uploaded_records=[
            {
                "file_id": "file_audio_1",
                "status": "completed",
                "filename": "note.md",
                "source_type": "audio",
                "source_file": "note.mp3",
                "category": "audio",
                "attributes": {"source_type": "audio", "source_file": "note.mp3"},
            }
        ],
    )
    assert merged["vlm_model"] == "gpt-6.1-terra"
    assert merged["transcript_files"] == ["HI6000_Device_Setup.md", "note.md"]
    assert merged["uploaded_files"]["note.md"]["source_type"] == "audio"


def test_infer_and_tag_existing_vector_store_files(tmp_path: Path) -> None:
    # Prepare fake local transcripts directory mirroring output/transcripts and output/audio_transcripts
    video_dir = tmp_path / "transcripts"
    audio_dir = tmp_path / "audio_transcripts"
    video_dir.mkdir()
    audio_dir.mkdir()
    (video_dir / "HI6000_Device_Setup.md").write_text(
        "# Video Transcript: HI6000_Device_Setup\n\n## Metadata\n"
        "- **Source Type**: Multimodal Video + Subtitles\n"
        "- **Video File**: `HI6000_Device_Setup.mp4`\n"
        "- **Category**: `Multiparameter`\n",
        encoding="utf-8",
    )
    (video_dir / "HI6221_Calibration_subtitle_only.md").write_text(
        "# Subtitle-Only Transcript\n\n## Metadata\n"
        "- **Source Type**: Subtitle-Only (no matching video file present in folder)\n"
        "- **Subtitle File**: `HI6221_Calibration.en.srt`\n",
        encoding="utf-8",
    )
    (audio_dir / "voice_memo.md").write_text(
        "# Audio Transcript: voice_memo\n\n## Metadata\n"
        "- **Source Type**: Audio\n"
        "- **Audio File**: `voice_memo.m4a`\n"
        "- **Category**: `field_notes`\n",
        encoding="utf-8",
    )

    mock_client = MagicMock()
    mock_client.vector_stores.files.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id="file_v1", attributes={}),
            SimpleNamespace(id="file_t1", attributes={}),
            SimpleNamespace(id="file_a1", attributes={"source_type": "audio"}),
        ],
        has_more=False,
    )
    filename_map = {
        "file_v1": SimpleNamespace(filename="HI6000_Device_Setup.md"),
        "file_t1": SimpleNamespace(filename="HI6221_Calibration_subtitle_only.md"),
        "file_a1": SimpleNamespace(filename="voice_memo.md"),
    }
    mock_client.files.retrieve.side_effect = lambda fid: filename_map[fid]

    # Dry-run must not call update
    dry_results = vsm.tag_existing_vector_store_files(
        mock_client, vector_store_id="vs_123", output_dir=tmp_path, dry_run=True
    )
    assert len(dry_results) == 3
    assert dry_results[0]["action"] == "dry-run"
    assert dry_results[0]["attributes"]["source_type"] == "video"
    assert dry_results[0]["attributes"]["source_file"] == "HI6000_Device_Setup.mp4"
    assert dry_results[1]["attributes"]["source_type"] == "text"
    assert dry_results[1]["attributes"]["source_file"] == "HI6221_Calibration.en.srt"
    assert dry_results[2]["action"] == "skipped"
    mock_client.vector_stores.files.update.assert_not_called()

    # Live mode updates the 2 untagged files and skips the already-tagged audio file
    live_results = vsm.tag_existing_vector_store_files(
        mock_client, vector_store_id="vs_123", output_dir=tmp_path, dry_run=False
    )
    assert [r["action"] for r in live_results] == ["updated", "updated", "skipped"]
    assert mock_client.vector_stores.files.update.call_count == 2


def test_discover_text_files_and_upload_specs(tmp_path: Path) -> None:
    manual = tmp_path / "HI6000_manual.txt"
    manual.write_text("HI6000 user manual text.", encoding="utf-8")
    ignored = tmp_path / "image.png"
    ignored.write_bytes(b"\x89PNG")

    found = vsm.discover_text_files(tmp_path)
    assert found == [manual]

    mock_client = MagicMock()
    mock_client.vector_stores.files.upload_and_poll.return_value = SimpleNamespace(
        id="file_txt_1", status="completed"
    )
    spec = vsm.UploadSpec(
        file_path=manual,
        source_type="text",
        source_file=manual.name,
        category="manuals",
        transcript_file=manual.name,
    )
    vs_id, records = vsm.upload_specs_to_vector_store(
        mock_client, [spec], vector_store_id="vs_existing"
    )
    assert vs_id == "vs_existing"
    assert len(records) == 1
    assert records[0]["source_type"] == "text"
    call_kwargs = mock_client.vector_stores.files.upload_and_poll.call_args.kwargs
    assert call_kwargs["attributes"]["source_type"] == "text"
    assert call_kwargs["attributes"]["source_file"] == "HI6000_manual.txt"


# ---------------------------------------------------------------------------
# audio_rag.py tests
# ---------------------------------------------------------------------------


def test_discover_audio_assets_dir_single_file_and_sidecar_srt(tmp_path: Path) -> None:
    sub = tmp_path / "calls"
    sub.mkdir()
    a1 = sub / "briefing_v2.mp3"
    a2 = sub / "note.wav"
    srt1 = sub / "briefing.en.srt"
    other = sub / "ignore.txt"
    for p in (a1, a2, srt1, other):
        p.write_bytes(b"stub")

    dir_assets = ar.discover_audio_assets(tmp_path)
    assert [a.audio_path.name for a in dir_assets] == ["briefing_v2.mp3", "note.wav"]
    assert dir_assets[0].srt_path == srt1
    assert dir_assets[1].srt_path is None

    single_assets = ar.discover_audio_assets(a1)
    assert len(single_assets) == 1
    assert single_assets[0].srt_path == srt1

    with pytest.raises(ValueError, match="Unsupported audio file extension"):
        ar.discover_audio_assets(other)


def test_probe_and_detect_silence_synthetic_audio(tmp_path: Path) -> None:
    silent_wav = _make_ffmpeg_audio(tmp_path / "silent.wav", duration=2.0, silent=True)
    audible_mp3 = _make_ffmpeg_audio(tmp_path / "audible.mp3", duration=2.0, silent=False)

    s_meta = ar.probe_audio_metadata(silent_wav)
    assert s_meta.duration_sec == pytest.approx(2.0, abs=0.2)
    assert s_meta.sample_rate_hz == 16000
    assert s_meta.channels == 1

    s_vol = ar.detect_audio_volume(silent_wav)
    assert s_vol.is_silent is True
    assert s_vol.max_volume_db is not None and s_vol.max_volume_db <= -60.0

    a_meta = ar.probe_audio_metadata(audible_mp3)
    assert a_meta.duration_sec == pytest.approx(2.0, abs=0.2)
    a_vol = ar.detect_audio_volume(audible_mp3)
    assert a_vol.is_silent is False
    assert a_vol.max_volume_db is not None and a_vol.max_volume_db > -30.0


def test_encode_audio_chunks_single_and_multi_chunk(tmp_path: Path) -> None:
    wav_5s = _make_ffmpeg_audio(tmp_path / "long_test.wav", duration=5.0, silent=False)
    meta = ar.probe_audio_metadata(wav_5s)

    # Single chunk
    single_chunks, single_raw = ar.encode_audio_chunks(wav_5s, meta.duration_sec, chunk_seconds=600.0)
    assert len(single_chunks) == 1
    assert base64.b64decode(single_chunks[0].base64_data) == single_raw[0]
    assert hashlib.sha256(single_raw[0]).hexdigest() == single_chunks[0].sha256

    # Multi-chunk split (2s windows over 5s -> 3 chunks)
    multi_chunks, multi_raw = ar.encode_audio_chunks(wav_5s, meta.duration_sec, chunk_seconds=2.0)
    assert len(multi_chunks) == 3
    assert [c.start_label for c in multi_chunks] == ["00:00", "00:02", "00:04"]
    for chunk, raw in zip(multi_chunks, multi_raw):
        assert chunk.size_bytes == len(raw) > 500
        assert base64.b64decode(chunk.base64_data) == raw


def test_transcribe_chunks_passes_continuity_prompt() -> None:
    chunks = [
        ar.EncodedAudioChunk(1, 0.0, 600.0, "00:00", "10:00", "audio/mpeg", 4, "h1", "AAAA"),
        ar.EncodedAudioChunk(2, 600.0, 900.0, "10:00", "15:00", "audio/mpeg", 4, "h2", "BBBB"),
    ]
    mock_client = MagicMock()
    mock_client.audio.transcriptions.create.side_effect = [
        SimpleNamespace(text="First segment talking about Hanna HI6000 calibration."),
        SimpleNamespace(text="Second segment finishing the pH 7.01 buffer step."),
    ]

    combined, segments = ar.transcribe_chunks(
        mock_client, chunks, [b"mp3a", b"mp3b"], stem="demo", model="gpt-transcribe", language="en"
    )
    assert len(segments) == 2
    assert "[00:00 - 10:00]" in combined
    assert "[10:00 - 15:00]" in combined

    first_call = mock_client.audio.transcriptions.create.call_args_list[0].kwargs
    second_call = mock_client.audio.transcriptions.create.call_args_list[1].kwargs
    assert first_call["model"] == "gpt-transcribe"
    assert first_call["language"] == "en"
    assert "prompt" not in first_call
    assert "HI6000 calibration" in second_call["prompt"]


def test_summarize_and_build_audio_markdown(tmp_path: Path) -> None:
    audio_path = tmp_path / "meeting.mp3"
    audio_path.write_bytes(b"mp3")
    asset = ar.AudioAsset(stem="meeting", audio_path=audio_path, srt_path=None)
    meta = ar.AudioMetadata(65.0, "mp3", 16000, 1, 64000, 3)
    vol = ar.AudioVolumeStats(False, -3.2, -18.4)
    chunks = [ar.EncodedAudioChunk(1, 0.0, 65.0, "00:00", "01:05", "audio/mpeg", 100, "h1", "AA")]

    mock_client = MagicMock()
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="## Summary\nTeam reviewed calibration steps.\n\n## Key Topics & Facts\n- Target buffer is pH 7.01."
    )

    summary = ar.summarize_audio_transcript(
        mock_client, asset, meta, "We confirmed pH 7.01 calibration.", model="gpt-6.1-terra"
    )
    call_kwargs = mock_client.responses.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-6.1-terra"
    assert call_kwargs["reasoning"] == {"effort": "low"}
    assert "temperature" not in call_kwargs

    md = ar.build_audio_transcript_markdown(
        asset,
        meta,
        vol,
        chunks,
        verbatim_transcript="We confirmed pH 7.01 calibration.",
        summary_markdown=summary,
        sidecar_srt_text="",
        transcribe_model="gpt-transcribe",
        summary_model="gpt-6.1-terra",
    )
    assert "- **Source Type**: Audio" in md
    assert "- **Audio File**: `meeting.mp3`" in md
    assert "Target buffer is pH 7.01." in md
    assert "We confirmed pH 7.01 calibration." in md


def test_audio_answer_query_source_type_filter_and_strict_refusal() -> None:
    mock_client = MagicMock()

    # 1. Grounded answer with source_type="audio" filter
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="The recording mentioned pH 7.01 [meeting.md].",
        output=[
            SimpleNamespace(
                type="file_search_call",
                results=[
                    SimpleNamespace(filename="meeting.md", score=0.91, text="pH 7.01 calibration", file_id="f1")
                ],
            ),
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        annotations=[SimpleNamespace(type="file_citation", filename="meeting.md", file_id="f1")]
                    )
                ],
            ),
        ],
    )
    res = ar.answer_query(
        mock_client,
        "What buffer was mentioned?",
        vector_store_id="vs_123",
        source_type="audio",
    )
    assert res.grounded is True
    assert "pH 7.01" in res.answer
    assert res.citations == ["meeting.md"]

    tool_cfg = mock_client.responses.create.call_args.kwargs["tools"][0]
    assert tool_cfg["filters"] == {"type": "eq", "key": "source_type", "value": "audio"}

    # 2. source_type="all" omits filters, and empty results force deterministic refusal
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="Paris is the capital of France.",
        output=[SimpleNamespace(type="file_search_call", results=[])],
    )
    res_refusal = ar.answer_query(
        mock_client,
        "What is the capital of France?",
        vector_store_id="vs_123",
        source_type="all",
    )
    assert res_refusal.grounded is False
    assert res_refusal.answer == ar.REFUSAL_MESSAGE
    assert "filters" not in mock_client.responses.create.call_args.kwargs["tools"][0]
