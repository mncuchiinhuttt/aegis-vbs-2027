"""Tests for full-scale ICMR '26 / DRES v2 / RIVALS interaction logging."""

import json
import os
import sys

from fastapi.testclient import TestClient
import pytest
import requests

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "webapp", "backend"))
sys.path.insert(1, os.path.join(REPO_ROOT, "inference-code"))

import dres_client  # noqa: E402
import interaction_log  # noqa: E402
import main as backend_main  # noqa: E402


@pytest.fixture
def isolated_logs(monkeypatch, tmp_path):
    log_dir = tmp_path / "logs"
    monkeypatch.setattr(interaction_log, "LOG_DIR", log_dir)
    monkeypatch.setattr(interaction_log, "LOG_FILE", log_dir / "interaction_log.jsonl")
    monkeypatch.setattr(interaction_log, "DRES_QUERY_LOG_FILE", log_dir / "dres_query_logs.jsonl")
    monkeypatch.setattr(interaction_log, "DRES_RESULT_LOG_FILE", log_dir / "dres_result_logs.jsonl")
    interaction_log.reset_state_for_tests()
    monkeypatch.setattr(backend_main, "_dres_session_id", None)
    monkeypatch.setattr(backend_main, "_avs_submitted_by_task", {})
    return log_dir


def test_dres_v2_openapi_schema_strictness():
    assert dres_client.normalize_media_item_name("V3C1/00123.mp4") == "00123"
    assert dres_client.normalize_media_item_name("clip_09.mkv") == "clip_09"
    assert dres_client.normalize_media_item_name("   ") is None
    assert dres_client.normalize_media_item_name(None) is None

    ev = dres_client.build_query_event(1700000000123, "INVALID_CAT", "custom_evt", 42)
    assert set(ev.keys()) == {"timestamp", "category", "type", "value"}
    assert ev["category"] == "OTHER"
    assert ev["value"] == "42"

    ev_log = dres_client.build_query_event_log([ev], timestamp_ms=1700000000123)
    assert set(ev_log.keys()) == {"timestamp", "events"}
    assert len(ev_log["events"]) == 1
    assert ev_log["events"][0]["category"] in dres_client.VALID_EVENT_CATEGORIES

    ranked = dres_client.build_ranked_answer(
        rank=1,
        media_item_name="00123",
        start_ms=12500,
        end_ms=13000,
        text="red bus",
        collection_name="V3C",
    )
    assert set(ranked.keys()) == {"answer", "rank"}
    assert set(ranked["answer"].keys()) == {
        "text",
        "mediaItemName",
        "mediaItemCollectionName",
        "start",
        "end",
    }
    assert ranked["rank"] == 1
    assert ranked["answer"]["start"] == 12500
    assert ranked["answer"]["end"] == 13000

    res_log = dres_client.build_query_result_log(
        results=[ranked],
        events=[ev],
        sort_type="vlm_rerank",
        result_set_availability="top",
        timestamp_ms=1700000000123,
    )
    assert set(res_log.keys()) == {
        "timestamp",
        "sortType",
        "resultSetAvailability",
        "results",
        "events",
    }
    assert res_log["sortType"] == "vlm_rerank"
    assert res_log["resultSetAvailability"] == "top"


def test_taxonomy_covers_all_icmr26_classes():
    samples = {
        "text_input": ("Formulation", "TEXT", False),
        "add_positive": ("Formulation", "FILTER", False),
        "text_query": ("Query Submission", "TEXT", True),
        "vqa_query": ("Query Submission", "TEXT", True),
        "rocchio_feedback": ("Query Submission", "FILTER", True),
        "query_by_example": ("Query Submission", "IMAGE", True),
        "intra_video_query": ("Query Submission", "TEXT", True),
        "video_summary": ("Query Submission", "BROWSING", True),
        "history_back": ("Traversing", "BROWSING", True),
        "history_forward": ("Traversing", "BROWSING", True),
        "viewport_visible": ("Browsing", "BROWSING", False),
        "filter_results": ("Browsing", "FILTER", True),
        "open_player": ("Browsing", "BROWSING", False),
        "summary_visible": ("Browsing", "BROWSING", False),
        "image_answer": ("Answer Submission", "OTHER", False),
        "text_answer": ("Answer Submission", "OTHER", False),
        "dres_login": ("Other", "OTHER", False),
        "unmapped_custom_action": ("Other", "OTHER", False),
    }
    for action, (expected_l1, expected_cat, expected_reload) in samples.items():
        meta = interaction_log.classify_action(action)
        assert meta["taxonomy_l1"] == expected_l1
        assert meta["dres_category"] == expected_cat
        assert meta["triggers_display_reload"] is expected_reload


def test_local_first_jsonl_and_result_normalization(isolated_logs):
    type1_results = [
        {
            "rank": 1,
            "score": 0.91,
            "id": "p1",
            "payload": {"source_file": "V3C1/00456.mp4", "timestamp": 12.5, "frame_idx": 300},
            "matched_via": ["query", "hyde"],
        }
    ]
    vqa_results = [
        {
            "rank": 1,
            "score": 0.88,
            "id": "vqa-1",
            "payload": {"source_file": "00789.mp4", "timestamp": 4.0, "frame_idx": 100},
            "answer": "three cyclists",
            "vqa_answer_valid": True,
            "evidence_media_name": "clips/00789.mp4",
            "evidence_frame_idx": 102,
            "evidence_timestamp": 4.25,
        }
    ]
    temporal_results = [
        {
            "rank": 1,
            "score": 0.77,
            "video_name": "00999.mp4",
            "frames": [10, 45],
            "payloads": [
                {"source_file": "00999.mp4", "timestamp": 1.5, "frame_idx": 10},
                {"source_file": "00999.mp4", "timestamp": 3.0, "frame_idx": 45},
            ],
        }
    ]

    interaction_log.log_query("text_query", "red bicycle", type1_results, sort_type="vlm_rerank")
    interaction_log.log_query("vqa_query", "how many cyclists?", vqa_results, sort_type="vqa")
    interaction_log.log_query("temporal_query", "a -> b", temporal_results, sort_type="temporal_chain")
    interaction_log.log_query("search", "legacy ids", ["id-a", "id-b"])

    rich_lines = [json.loads(line) for line in (isolated_logs / "interaction_log.jsonl").read_text().splitlines()]
    dres_res_lines = [json.loads(line) for line in (isolated_logs / "dres_result_logs.jsonl").read_text().splitlines()]
    assert len(rich_lines) == 4
    assert len(dres_res_lines) == 4

    assert dres_res_lines[0]["results"][0]["answer"]["mediaItemName"] == "00456"
    assert dres_res_lines[0]["results"][0]["answer"]["start"] == 12500
    assert dres_res_lines[1]["results"][0]["answer"]["mediaItemName"] == "00789"
    assert dres_res_lines[1]["results"][0]["answer"]["start"] == 4250
    assert dres_res_lines[1]["results"][0]["answer"]["text"] == "three cyclists"
    assert dres_res_lines[2]["results"][0]["answer"]["start"] == 1500
    assert dres_res_lines[2]["results"][0]["answer"]["end"] == 3000
    assert dres_res_lines[3]["results"][0]["answer"]["mediaItemName"] == "id-a"


def test_dres_push_success_and_failure_tracking(isolated_logs, monkeypatch):
    calls = []

    class FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"status": "ok"}

    def fake_post_ok(url, params=None, json=None, timeout=None):
        calls.append((url, params, json))
        return FakeResp()

    monkeypatch.setattr(dres_client.requests, "post", fake_post_ok)
    cfg = {"base_url": "https://dres.example", "evaluation_id": "eval-1"}

    interaction_log.log_interaction(
        "text_input",
        {"length": 5},
        dres_config=cfg,
        session_id="sess-1",
        value="train",
        sync_push=True,
    )
    interaction_log.log_query(
        "text_query",
        "train",
        [{"rank": 1, "id": "x1", "payload": {"source_file": "00010.mp4", "timestamp": 2.0}}],
        dres_config=cfg,
        session_id="sess-1",
        sync_push=True,
    )

    assert len(calls) == 2
    assert calls[0][0] == "https://dres.example/api/v2/log/query/eval-1"
    assert set(calls[0][2].keys()) == {"timestamp", "events"}
    assert calls[1][0] == "https://dres.example/api/v2/log/result/eval-1"
    assert set(calls[1][2].keys()) == {"timestamp", "sortType", "resultSetAvailability", "results", "events"}

    status = interaction_log.get_logging_status()
    assert status["dres_pushed"] == 2
    assert status["dres_failed"] == 0
    assert status["last_dres_error"] is None

    def fake_post_fail(url, params=None, json=None, timeout=None):
        raise requests.ConnectTimeout("dres unreachable")

    monkeypatch.setattr(dres_client.requests, "post", fake_post_fail)
    entry = interaction_log.log_interaction(
        "video_play",
        {"source_file": "00010.mp4"},
        dres_config=cfg,
        session_id="sess-1",
        sync_push=True,
    )
    assert entry["action"] == "video_play"
    status_after = interaction_log.get_logging_status()
    assert status_after["dres_pushed"] == 2
    assert status_after["dres_failed"] == 1
    assert "dres unreachable" in status_after["last_dres_error"]
    assert status_after["local_events"] == 3


def test_fastapi_logging_endpoints_browse_and_dres_submit(isolated_logs, monkeypatch):
    client = TestClient(backend_main.app)

    # 1. Batch events & status
    batch_resp = client.post(
        "/api/logs/events",
        json={
            "events": [
                {
                    "action": "text_input",
                    "details": {"length": 10},
                    "value": "red tram",
                    "timestamp_ms": 1000,
                    "task_mode": "kis-t",
                },
                {
                    "action": "viewport_visible",
                    "details": {"source_file": "00101.mp4", "frame_idx": 12, "timestamp_ms": 500},
                    "timestamp_ms": 2500,
                },
            ]
        },
    )
    assert batch_resp.status_code == 200
    assert batch_resp.json() == {"logged": 2}

    status_resp = client.get("/api/logs/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["local_events"] == 2

    # 2. Config toggle disables recording cleanly
    off_resp = client.post("/api/logs/config", json={"enabled": False, "operator_id": "op-7"})
    assert off_resp.status_code == 200
    assert off_resp.json()["enabled"] is False
    assert off_resp.json()["operator_id"] == "op-7"

    ignored = client.post("/api/logs/events", json={"events": [{"action": "result_scroll", "timestamp_ms": 3000}]})
    assert ignored.status_code == 200
    assert ignored.json() == {"logged": 0}

    on_resp = client.post("/api/logs/config", json={"enabled": True})
    assert on_resp.status_code == 200
    assert on_resp.json()["enabled"] is True

    # 3. /api/browse-video/{video_name} logs video_summary
    class FakeSearcher:
        def get_all_points_for_video(self, video_name):
            return [
                {"id": "f2", "payload": {"source_file": video_name, "frame_idx": 20, "timestamp": 0.8}},
                {"id": "f1", "payload": {"source_file": video_name, "frame_idx": 5, "timestamp": 0.2}},
            ]

    monkeypatch.setattr(backend_main, "init_services", lambda query_type=1: (None, FakeSearcher(), None))
    browse_resp = client.get("/api/browse-video/00101.mp4")
    assert browse_resp.status_code == 200
    assert [f["id"] for f in browse_resp.json()["frames"]] == ["f1", "f2"]

    # 4. DRES current-task & submit (KIS image_answer, AVS duplicate 409, VQA text_answer)
    monkeypatch.setattr(backend_main, "_dres_session_id", "sess-live")
    monkeypatch.setattr(
        backend_main,
        "_dres_config",
        lambda: {"base_url": "", "username": "", "password": "", "evaluation_id": "eval-live"},
    )
    monkeypatch.setattr(
        dres_client,
        "get_current_task",
        lambda base_url, sid, eid: {"task_id": "t-1", "name": "KIS-T-1", "type": "KIS"},
    )
    monkeypatch.setattr(
        dres_client,
        "submit_answer",
        lambda base_url, sid, eid, tid, payload: {"submission": "CORRECT"},
    )

    task_resp = client.get("/api/dres/current-task")
    assert task_resp.status_code == 200
    assert client.get("/api/dres/current-task").status_code == 200  # second call does not re-log task_loaded

    sub_kis = client.post(
        "/api/dres/submit",
        json={
            "task_id": "t-1",
            "payload": {"mediaItemName": "00101.mp4", "timestamp": 0.8},
            "video_name": "00101.mp4",
            "task_mode": "kis-t",
        },
    )
    assert sub_kis.status_code == 200

    sub_dup = client.post(
        "/api/dres/submit",
        json={
            "task_id": "t-1",
            "payload": {"mediaItemName": "00101.mp4", "timestamp": 1.2},
            "video_name": "00101.mp4",
            "task_mode": "avs",
        },
    )
    assert sub_dup.status_code == 409

    sub_vqa = client.post(
        "/api/dres/submit",
        json={
            "task_id": "t-2",
            "payload": {"text": "4 boats"},
            "task_mode": "vqa",
        },
    )
    assert sub_vqa.status_code == 200

    # 5. Export formats (rivals, dres, jsonl, invalid)
    rivals_resp = client.get("/api/logs/export?format=rivals")
    assert rivals_resp.status_code == 200
    rivals_data = rivals_resp.json()
    assert rivals_data["schema_version"] == "vbs-rivals-export-1.0"
    assert rivals_data["paper_reference"] == "10.1145/3805622.3810635"
    actions = [ev["action"] for ev in rivals_data["events"]]
    assert actions == [
        "text_input",
        "viewport_visible",
        "video_summary",
        "task_loaded",
        "image_answer",
        "answer_duplicate_blocked",
        "text_answer",
    ]
    assert rivals_data["analytics_summary"]["total_results_logged"] == 2

    dres_resp = client.get("/api/logs/export?format=dres")
    assert dres_resp.status_code == 200
    dres_data = dres_resp.json()
    assert len(dres_data["dres_query_logs"]) >= 1
    assert len(dres_data["dres_result_logs"]) == 1
    assert dres_data["dres_result_logs"][0]["resultSetAvailability"] == "all"

    jsonl_resp = client.get("/api/logs/export?format=jsonl")
    assert jsonl_resp.status_code == 200
    assert len([l for l in jsonl_resp.text.splitlines() if l.strip()]) == 7

    bad_resp = client.get("/api/logs/export?format=xml")
    assert bad_resp.status_code == 400


def test_rivals_analytics_time_and_unique_frames(isolated_logs):
    interaction_log.log_interaction_batch(
        [
            {"action": "text_input", "details": {}, "timestamp_ms": 1000},
            {"action": "text_query", "details": {}, "timestamp_ms": 3000},
            {
                "action": "viewport_visible",
                "details": {"source_file": "00010.mp4", "frame_idx": 1},
                "timestamp_ms": 5000,
            },
            {
                "action": "summary_visible",
                "details": {
                    "source_file": "00010.mp4",
                    "frames": [
                        {"frame_idx": 1, "timestamp_ms": 40},
                        {"frame_idx": 2, "timestamp_ms": 80},
                    ],
                },
                "timestamp_ms": 8000,
            },
            {"action": "text_query", "details": {}, "timestamp_ms": 13000},
            {"action": "add_positive", "details": {}, "timestamp_ms": 14000},
            {"action": "history_back", "details": {}, "timestamp_ms": 15000},
            {"action": "image_answer", "details": {}, "timestamp_ms": 17000},
        ]
    )

    bundle = interaction_log.build_rivals_export()
    summary = bundle["analytics_summary"]
    assert summary["time_by_category_ms"] == {
        "query_formulation": 1000,
        "inter_video_inspection": 2000,
        "intra_video_inspection": 3000,
        "query_submission": 7000,
        "answer_submission": 2000,
        "traversing": 1000,
        "other": 0,
    }
    assert summary["inter_query_intervals_ms"] == [10000]
    assert summary["display_reload_intervals_ms"] == [10000, 2000]
    assert summary["unique_frames_explored"] == 2
