"""Automated offline unit and FFmpeg integration tests for video_rag.py."""

from __future__ import annotations

import base64
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import video_rag as vr

VIDEOS_DIR = Path("/home/tudor/Documents/hana/t3/HI6000SeriesVideos")
PH_CAL_VIDEO = VIDEOS_DIR / "Multiparameter" / "HI6000_PH_Calibration.mp4"
DEVICE_SETUP_SRT = VIDEOS_DIR / "HelpEnglishSubtitles" / "HI6000_Device_Setup.en.srt"
HI6221_UNBOXING_SRT = VIDEOS_DIR / "HelpEnglishSubtitles" / "HI6221_Unboxing.en.srt"


def test_parse_srt_real_files() -> None:
    setup_cues = vr.parse_srt(DEVICE_SETUP_SRT)
    assert len(setup_cues) == 10
    assert setup_cues[0].index == 1
    assert setup_cues[0].start_sec == pytest.approx(0.001)
    assert "packaging content" in setup_cues[0].text
    assert "up to 9 users" in setup_cues[-1].text

    unboxing_cues = vr.parse_srt(HI6221_UNBOXING_SRT)
    assert len(unboxing_cues) == 17
    assert "Philips screwdriver" in unboxing_cues[1].text


def test_parse_srt_bom_crlf_and_multiline(tmp_path: Path) -> None:
    srt_file = tmp_path / "sample.en.srt"
    srt_file.write_bytes(
        "\ufeff1\r\n00:00:01,500 --> 00:00:04,250\r\nFirst line\r\nSecond line\r\n\r\n"
        "2\r\n00:01:02.100 --> 00:01:05.000\r\nThird line\r\n".encode("utf-8")
    )
    cues = vr.parse_srt(srt_file)
    assert len(cues) == 2
    assert cues[0].start_sec == pytest.approx(1.5)
    assert cues[0].end_sec == pytest.approx(4.25)
    assert cues[0].text == "First line Second line"
    assert cues[1].start_sec == pytest.approx(62.1)


def test_discover_assets_hi6000_dataset() -> None:
    video_assets, orphan_srts = vr.discover_assets(VIDEOS_DIR)
    assert len(video_assets) >= 12
    assert len(orphan_srts) == 6

    # Every core HI6000/HI6x21 video must match its exact corresponding .srt file.
    mapping = {a.video_path.name: (a.srt_path.name if a.srt_path else None) for a in video_assets}
    expected_pairs = {
        "HI6000_Device_Setup.mp4": "HI6000_Device_Setup.en.srt",
        "HI6000_DO_Calibration.mp4": "HI6000_DO_Calibration.en.srt",
        "HI6000_DO_Measurement.mp4": "HI6000_DO_Measurement.en.srt",
        "HI6000_EC_Calibration.mp4": "HI6000_EC_Calibration.en.srt",
        "HI6000_EC_Measurement.mp4": "HI6000_EC_Measurement.en.srt",
        "HI6000_ISE_Calibration.mp4": "HI6000_ISE_Calibration.en.srt",
        "HI6000_ISE_Measurement.mp4": "HI6000_ISE_Measurement.en.srt",
        "HI6000_PH_Calibration.mp4": "HI6000_PH_Calibration.en.srt",
        "HI6000_PH_Measurement.mp4": "HI6000_PH_Measurement.en.srt",
        "HI6221_Unboxing_CAP1_SUB5.mp4": "HI6221_Unboxing.en.srt",
        "HI6321_Unboxing_CAP1_SUB5.mp4": "HI6321_Unboxing.en.srt",
        "HI6421_Unboxing_CAP1_SUB5.mp4": "HI6421_Unboxing.en.srt",
    }
    for vid_name, expected_srt in expected_pairs.items():
        assert mapping[vid_name] == expected_srt

    orphan_names = sorted(p.name for p in orphan_srts)
    assert orphan_names == [
        "HI6221_Calibration.en.srt",
        "HI6221_Measurement.en.srt",
        "HI6321_Calibration.en.srt",
        "HI6321_Measurement.en.srt",
        "HI6421_Calibration.en.srt",
        "HI6421_Measurement.en.srt",
    ]


def test_select_irregular_timestamps_combines_dedupes_and_caps() -> None:
    cues = [
        vr.SubtitleCue(1, 0.0, 6.0, "step 1"),
        vr.SubtitleCue(2, 10.0, 20.0, "step 2"),
        vr.SubtitleCue(3, 30.0, 40.0, "step 3"),
        vr.SubtitleCue(4, 50.0, 60.0, "step 4"),
    ]
    scenes = [3.1, 14.9, 25.0, 45.0, 55.2]  # 3.1/14.9/55.2 collide with subtitle midpoints
    ts = vr.select_irregular_timestamps(
        duration=65.0,
        scene_timestamps=scenes,
        subtitle_cues=cues,
        max_frames=6,
        min_gap_sec=2.0,
    )
    assert len(ts) <= 6
    assert ts == sorted(ts)
    assert all(b - a >= 1.99 for a, b in zip(ts, ts[1:]))


def test_select_irregular_timestamps_fallback_jitter_without_srt_or_scenes() -> None:
    ts1 = vr.select_irregular_timestamps(
        duration=60.0, scene_timestamps=[], subtitle_cues=[], max_frames=8, seed=42
    )
    ts2 = vr.select_irregular_timestamps(
        duration=60.0, scene_timestamps=[], subtitle_cues=[], max_frames=8, seed=42
    )
    assert ts1 == ts2
    assert 3 <= len(ts1) <= 8
    # Verify intervals are genuinely irregular (not strictly uniform)
    gaps = [round(b - a, 2) for a, b in zip(ts1, ts1[1:])]
    assert len(set(gaps)) > 1


def test_extract_and_encode_frames_real_video() -> None:
    duration, has_audio = vr.probe_video_metadata(PH_CAL_VIDEO)
    assert duration > 50.0
    assert has_audio is True

    scenes = vr.detect_scene_changes(PH_CAL_VIDEO)
    cues = vr.parse_srt(VIDEOS_DIR / "HelpEnglishSubtitles" / "HI6000_PH_Calibration.en.srt")
    timestamps = vr.select_irregular_timestamps(duration, scenes, cues, max_frames=4)
    assert 2 <= len(timestamps) <= 4

    frames = vr.extract_and_encode_frames(PH_CAL_VIDEO, timestamps)
    assert len(frames) == len(timestamps)
    for frame in frames:
        raw = base64.b64decode(frame.base64_data)
        assert raw[:3] == b"\xff\xd8\xff"  # Valid JPEG magic header
        assert frame.size_bytes == len(raw)


def test_extract_and_encode_audio_silent_and_nonsilent(tmp_path: Path) -> None:
    # 1. Real HI6000 video (known completely silent AAC stream at -91.0 dB)
    silent_audio, silent_bytes = vr.extract_and_encode_audio(PH_CAL_VIDEO, has_audio=True)
    assert silent_audio.has_audio is True
    assert silent_audio.is_silent is True
    assert silent_audio.max_volume_db is not None and silent_audio.max_volume_db <= -60.0
    assert silent_audio.base64_data is not None
    assert base64.b64decode(silent_audio.base64_data) == silent_bytes
    assert len(silent_bytes) > 100

    # 2. Synthetic 2-second MP4 with audible 440 Hz tone
    synth_mp4 = tmp_path / "spoken_synth.mp4"
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(synth_mp4),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    audible_audio, audible_bytes = vr.extract_and_encode_audio(synth_mp4, has_audio=True)
    assert audible_audio.has_audio is True
    assert audible_audio.is_silent is False
    assert audible_audio.max_volume_db is not None and audible_audio.max_volume_db > -30.0
    assert audible_audio.base64_data is not None
    assert base64.b64decode(audible_audio.base64_data) == audible_bytes


def test_generate_video_transcript_and_subtitle_only_format() -> None:
    mock_client = MagicMock()
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="## Summary\nCalibration procedure.\n\n## Chronological Multimodal Timeline\n- [00:12] Probe in pH 7.01 beaker."
    )

    asset = vr.VideoAsset(
        stem="HI6000_PH_Calibration",
        video_path=PH_CAL_VIDEO,
        srt_path=VIDEOS_DIR / "HelpEnglishSubtitles" / "HI6000_PH_Calibration.en.srt",
    )
    cues = vr.parse_srt(asset.srt_path)  # type: ignore[arg-type]
    frame = vr.EncodedFrame(
        timestamp_sec=12.0,
        timestamp_label="00:12",
        mime_type="image/jpeg",
        base64_data=base64.b64encode(b"\xff\xd8\xff\xd9").decode("ascii"),
        size_bytes=4,
    )
    audio = vr.EncodedAudio(
        has_audio=True,
        is_silent=True,
        max_volume_db=-91.0,
        mean_volume_db=-91.0,
        mime_type="audio/mpeg",
        base64_data="SUQz",
        size_bytes=3,
        sha256="abc",
    )

    md = vr.generate_video_transcript(
        mock_client,
        asset,
        duration_sec=53.3,
        frames=[frame],
        cues=cues,
        audio=audio,
        audio_transcript="",
        vlm_model="gpt-6.1-terra",
    )

    call_kwargs = mock_client.responses.create.call_args.kwargs
    assert call_kwargs["model"] == "gpt-6.1-terra"
    assert call_kwargs["reasoning"] == {"effort": "low"}
    assert "temperature" not in call_kwargs
    user_parts = call_kwargs["input"][0]["content"]
    assert any(p.get("type") == "input_image" and p["image_url"].startswith("data:image/jpeg;base64,") for p in user_parts)

    assert "pH 7.01 beaker" in md
    assert "Rinse the electrode with purified water." in md
    assert "silent (max -91.0 dB" in md

    # Check subtitle-only formatter
    orphan_srt = VIDEOS_DIR / "HelpEnglishSubtitles" / "HI6221_Calibration.en.srt"
    orphan_md = vr.format_subtitle_only_transcript(orphan_srt, vr.parse_srt(orphan_srt))
    assert "Subtitle-Only (no matching video file present in folder)" in orphan_md
    assert "HI6221_Calibration.en.srt" in orphan_md


def test_upload_transcripts_to_vector_store(tmp_path: Path) -> None:
    f_vid = tmp_path / "HI6000_Device_Setup.md"
    f_vid.write_text("# Doc 1\nHello", encoding="utf-8")
    f_txt = tmp_path / "HI6221_Calibration_subtitle_only.md"
    f_txt.write_text("# Subtitle Only\nStep 1", encoding="utf-8")

    mock_client = MagicMock()
    mock_client.vector_stores.create.return_value = SimpleNamespace(id="vs_test_123")
    mock_client.vector_stores.files.upload_and_poll.side_effect = [
        SimpleNamespace(id="file_v1", status="completed"),
        SimpleNamespace(id="file_t1", status="completed"),
    ]

    vs_id, records = vr.upload_transcripts_to_vector_store(mock_client, [f_vid, f_txt])
    assert vs_id == "vs_test_123"
    assert len(records) == 2
    assert records[0]["source_type"] == "video"
    assert records[1]["source_type"] == "text"
    mock_client.vector_stores.create.assert_called_once()
    assert mock_client.vector_stores.files.upload_and_poll.call_count == 2
    first_attrs = mock_client.vector_stores.files.upload_and_poll.call_args_list[0].kwargs["attributes"]
    second_attrs = mock_client.vector_stores.files.upload_and_poll.call_args_list[1].kwargs["attributes"]
    assert first_attrs["source_type"] == "video"
    assert second_attrs["source_type"] == "text"


def test_answer_query_strict_grounding_refuses_when_empty_or_low_score() -> None:
    # Even if the model tries to hallucinate from pretraining knowledge, empty file_search results force refusal.
    mock_client = MagicMock()
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="The capital of France is Paris.",
        output=[SimpleNamespace(type="file_search_call", results=[])],
    )

    res = vr.answer_query(
        mock_client,
        "What is the capital of France?",
        vector_store_id="vs_123",
        model="gpt-6.1-terra",
    )
    assert res.grounded is False
    assert res.answer == vr.REFUSAL_MESSAGE

    # Verify strict request parameters were passed
    kwargs = mock_client.responses.create.call_args.kwargs
    assert kwargs["tool_choice"] == {"type": "file_search"}
    assert kwargs["include"] == ["file_search_call.results"]
    assert kwargs["tools"][0]["vector_store_ids"] == ["vs_123"]
    assert kwargs["tools"][0]["ranking_options"]["score_threshold"] == 0.25

    # Low-score result below threshold also forces deterministic refusal
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="Some tenuous guess.",
        output=[
            SimpleNamespace(
                type="file_search_call",
                results=[SimpleNamespace(filename="a.md", score=0.10, text="unrelated", file_id="f1")],
            )
        ],
    )
    res_low = vr.answer_query(
        mock_client,
        "What is the price of the HI6000?",
        vector_store_id="vs_123",
        score_threshold=0.25,
    )
    assert res_low.grounded is False
    assert res_low.answer == vr.REFUSAL_MESSAGE


def test_answer_query_returns_grounded_answer_and_citations() -> None:
    mock_client = MagicMock()
    mock_client.responses.create.return_value = SimpleNamespace(
        output_text="The admin user can create up to 9 users [HI6000_Device_Setup.md @ 01:31].",
        output=[
            SimpleNamespace(
                type="file_search_call",
                results=[
                    SimpleNamespace(
                        filename="HI6000_Device_Setup.md",
                        score=0.88,
                        text="[01:31 - 01:54] The admin user can create up to 9 users.",
                        file_id="file_abc",
                    )
                ],
            ),
            SimpleNamespace(
                type="message",
                content=[
                    SimpleNamespace(
                        annotations=[
                            SimpleNamespace(type="file_citation", filename="HI6000_Device_Setup.md", file_id="file_abc")
                        ]
                    )
                ],
            ),
        ],
    )

    res = vr.answer_query(
        mock_client,
        "How many users can the admin create?",
        vector_store_id="vs_123",
        model="gpt-6.1-terra",
        source_type="video",
    )
    assert res.grounded is True
    assert "9 users" in res.answer
    assert res.citations == ["HI6000_Device_Setup.md"]
    assert len(res.sources) == 1
    assert res.sources[0].score == pytest.approx(0.88)
    tool_cfg = mock_client.responses.create.call_args.kwargs["tools"][0]
    assert tool_cfg["filters"] == {"type": "eq", "key": "source_type", "value": "video"}
