"""
Full-scale VBS 2027 interaction & result logging aligned with:
  1. Jäckl et al. (ICMR '26, DOI: 10.1145/3805622.3810635),
     "What Drove Success at the 15th Video Browser Showdown?
      A Comprehensive Interaction-Logging Analysis"
     - Hierarchical taxonomy: Formulation, Query Submission, Traversing,
       Browsing (Inter-Video / Intra-Video), Answer Submission, Other
     - High-frequency viewport visibility, hover, player, summary,
       query-formulation, and display-reload tracking
     - Analytics & export compatible with post-competition RIVALS inspection
  2. DRES v2 OpenAPI specification (QueryEventLog & QueryResultLog)

Persistence contract:
  Every event is written locally first (JSONL) under a thread lock before any
  remote DRES push is attempted. DRES submission runs asynchronously in a small
  background worker pool by default (with `sync_push=True` available for tests)
  and never raises or blocks live interactive search.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional
import uuid

import dres_client

SCHEMA_VERSION = "vbs-full-log-1.0"
RIVALS_EXPORT_SCHEMA_VERSION = "vbs-rivals-export-1.0"
DRES_EXPORT_SCHEMA_VERSION = "dres-v2-export-1.0"
PAPER_DOI = "10.1145/3805622.3810635"
IDLE_GAP_CAP_MS = 300_000

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_FILE = LOG_DIR / "interaction_log.jsonl"
DRES_QUERY_LOG_FILE = LOG_DIR / "dres_query_logs.jsonl"
DRES_RESULT_LOG_FILE = LOG_DIR / "dres_result_logs.jsonl"

_LOG_LOCK = threading.Lock()
_DRES_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dres-log")


def _tax(l1: str, l2: str, l3: str, dres_category: str, triggers_display_reload: bool = False) -> dict:
    return {
        "taxonomy_l1": l1,
        "taxonomy_l2": l2,
        "taxonomy_l3": l3,
        "dres_category": dres_category,
        "triggers_display_reload": triggers_display_reload,
    }


TAXONOMY_MAP: dict[str, dict] = {
    # Formulation (query construction/refinement prior to submission)
    "text_input": _tax("Formulation", "Text Input", "Text Input", "TEXT"),
    "clarification_input": _tax("Formulation", "Text Input", "Clarification Input", "TEXT"),
    "temporal_step_input": _tax("Formulation", "Text Input", "Temporal Step Input", "TEXT"),
    "add_temporal_step": _tax("Formulation", "State-Based Formulation", "Temporal Configuration", "FILTER"),
    "remove_temporal_step": _tax("Formulation", "State-Based Formulation", "Temporal Configuration", "FILTER"),
    "toggle_temporal_mode": _tax("Formulation", "State-Based Formulation", "Temporal Configuration", "FILTER"),
    "toggle_exact_search": _tax("Formulation", "State-Based Formulation", "Search Options", "FILTER"),
    "toggle_verify_results": _tax("Formulation", "State-Based Formulation", "Search Options", "FILTER"),
    "select_visual_clip": _tax("Formulation", "State-Based Formulation", "Visual Input", "IMAGE"),
    "clear_visual_clip": _tax("Formulation", "State-Based Formulation", "Visual Input", "IMAGE"),
    "add_positive": _tax("Formulation", "State-Based Formulation", "Relevance Label", "FILTER"),
    "add_negative": _tax("Formulation", "State-Based Formulation", "Relevance Label", "FILTER"),
    # Query Submission (triggers backend retrieval + result display reload)
    "text_query": _tax("Query Submission", "Textually-Constrained Queries", "Text Query", "TEXT", True),
    "search": _tax("Query Submission", "Textually-Constrained Queries", "Text Query", "TEXT", True),
    "vqa_query": _tax("Query Submission", "Textually-Constrained Queries", "VQA Query", "TEXT", True),
    "temporal_query": _tax("Query Submission", "Textually-Constrained Queries", "Temporal Query", "TEXT", True),
    "temporal_search": _tax("Query Submission", "Textually-Constrained Queries", "Temporal Query", "TEXT", True),
    "rocchio_feedback": _tax("Query Submission", "State-Based Query Submission", "Relevance Search", "FILTER", True),
    "feedback": _tax("Query Submission", "State-Based Query Submission", "Relevance Search", "FILTER", True),
    "query_by_example": _tax("Query Submission", "State-Based Query Submission", "Image Query", "IMAGE", True),
    "search_by_image": _tax("Query Submission", "State-Based Query Submission", "Image Query", "IMAGE", True),
    "search_by_video": _tax("Query Submission", "State-Based Query Submission", "Image Query", "IMAGE", True),
    "intra_video_query": _tax("Query Submission", "State-Based Query Submission", "Intra-Video Query", "TEXT", True),
    "video_summary": _tax("Query Submission", "State-Based Query Submission", "Video Summary", "BROWSING", True),
    "clear_search": _tax("Query Submission", "Reset", "Clear Search", "OTHER", True),
    "reset_search": _tax("Query Submission", "Reset", "Clear Search", "OTHER", True),
    # Traversing (undo/redo across previous result sets)
    "history_back": _tax("Traversing", "History Navigation", "Back", "BROWSING", True),
    "history_forward": _tax("Traversing", "History Navigation", "Forward", "BROWSING", True),
    # Browsing - Inter-Video
    "result_scroll": _tax("Browsing", "Inter-Video", "Inspection", "BROWSING"),
    "viewport_visible": _tax("Browsing", "Inter-Video", "Inspection", "BROWSING"),
    "result_hover": _tax("Browsing", "Inter-Video", "Inspection", "BROWSING"),
    "toggle_video_info": _tax("Browsing", "Inter-Video", "Inspection", "BROWSING"),
    "filter_results": _tax("Browsing", "Inter-Video", "Filtering", "FILTER", True),
    "sort_results": _tax("Browsing", "Inter-Video", "Filtering", "FILTER", True),
    # Browsing - Intra-Video (Video Player + Video Summary)
    "open_player": _tax("Browsing", "Intra-Video", "Video Player", "BROWSING"),
    "close_player": _tax("Browsing", "Intra-Video", "Video Player", "BROWSING"),
    "video_play": _tax("Browsing", "Intra-Video", "Video Player", "BROWSING"),
    "video_pause": _tax("Browsing", "Intra-Video", "Video Player", "BROWSING"),
    "video_seek": _tax("Browsing", "Intra-Video", "Video Player", "BROWSING"),
    "open_summary": _tax("Browsing", "Intra-Video", "Summary Inspection", "BROWSING"),
    "close_summary": _tax("Browsing", "Intra-Video", "Summary Inspection", "BROWSING"),
    "summary_scroll": _tax("Browsing", "Intra-Video", "Summary Inspection", "BROWSING"),
    "summary_visible": _tax("Browsing", "Intra-Video", "Summary Inspection", "BROWSING"),
    "summary_hover": _tax("Browsing", "Intra-Video", "Summary Inspection", "BROWSING"),
    "summary_select_frame": _tax("Browsing", "Intra-Video", "Summary Inspection", "BROWSING"),
    # Answer Submission
    "image_answer": _tax("Answer Submission", "Answer Submission", "Image Answer", "OTHER"),
    "dres_submit": _tax("Answer Submission", "Answer Submission", "Image Answer", "OTHER"),
    "text_answer": _tax("Answer Submission", "Answer Submission", "Text Answer", "OTHER"),
    "answer_duplicate_blocked": _tax("Answer Submission", "Answer Submission", "Duplicate Warning", "OTHER"),
    # Other
    "dres_login": _tax("Other", "Session Context", "System Control", "OTHER"),
    "task_loaded": _tax("Other", "Session Context", "System Control", "OTHER"),
    "select_task_mode": _tax("Other", "Session Context", "System Control", "OTHER"),
    "switch_tab": _tax("Other", "Session Context", "System Control", "OTHER"),
}


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _default_operator_id() -> str:
    return (os.getenv("AEGIS_OPERATOR_ID") or os.getenv("DRES_USERNAME") or "operator").strip() or "operator"


_STATE = {
    "enabled": _env_bool("VBS_LOGGING_ENABLED", True),
    "session_id": str(uuid.uuid4()),
    "operator_id": _default_operator_id(),
    "evaluation_id": os.getenv("DRES_EVALUATION_ID", "").strip(),
    "collection_name": os.getenv("DRES_COLLECTION_NAME", "").strip() or None,
    "task_mode": None,
    "active_task": None,
    "local_events": 0,
    "query_result_logs": 0,
    "dres_pushed": 0,
    "dres_failed": 0,
    "last_dres_error": None,
}


def reset_state_for_tests() -> None:
    """Reset in-memory logger counters and context (intended for unit tests)."""
    with _LOG_LOCK:
        _STATE.update(
            {
                "enabled": _env_bool("VBS_LOGGING_ENABLED", True),
                "session_id": str(uuid.uuid4()),
                "operator_id": _default_operator_id(),
                "evaluation_id": os.getenv("DRES_EVALUATION_ID", "").strip(),
                "collection_name": os.getenv("DRES_COLLECTION_NAME", "").strip() or None,
                "task_mode": None,
                "active_task": None,
                "local_events": 0,
                "query_result_logs": 0,
                "dres_pushed": 0,
                "dres_failed": 0,
                "last_dres_error": None,
            }
        )


def _timestamp_ms() -> int:
    return int(time.time() * 1000)


def _coerce_timestamp_ms(value: Any, fallback: Optional[int] = None) -> int:
    if isinstance(value, bool) or value is None:
        return fallback if fallback is not None else _timestamp_ms()
    try:
        parsed = int(value)
        if parsed > 0:
            return parsed
    except (TypeError, ValueError):
        pass
    return fallback if fallback is not None else _timestamp_ms()


def _iso_utc(timestamp_ms: int) -> str:
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc).isoformat()


def classify_action(action: str) -> dict:
    """Resolve an action string to its ICMR '26 taxonomy entry and DRES category."""
    key = (action or "").strip()
    if key in TAXONOMY_MAP:
        return dict(TAXONOMY_MAP[key])
    return _tax("Other", "Uncategorized", key or "unknown", "OTHER", False)


def _append_jsonl(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    items: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(json.loads(stripped))
            except json.JSONDecodeError:
                continue
    return items


def configure_logging(
    enabled: Optional[bool] = None,
    operator_id: Optional[str] = None,
    task_id: Optional[str] = None,
    task_name: Optional[str] = None,
    task_mode: Optional[str] = None,
    collection_name: Optional[str] = None,
    evaluation_id: Optional[str] = None,
) -> dict:
    """Update runtime logging settings and active operator/task context."""
    with _LOG_LOCK:
        if enabled is not None:
            _STATE["enabled"] = bool(enabled)
        if operator_id is not None and operator_id.strip():
            _STATE["operator_id"] = operator_id.strip()
        if collection_name is not None:
            _STATE["collection_name"] = collection_name.strip() or None
        if evaluation_id is not None:
            _STATE["evaluation_id"] = evaluation_id.strip()
        if task_mode is not None:
            _STATE["task_mode"] = task_mode.strip() or None
        if task_id is not None or task_name is not None:
            current = dict(_STATE["active_task"] or {})
            if task_id is not None:
                current["task_id"] = task_id.strip() or None
            if task_name is not None:
                current["task_name"] = task_name.strip() or None
            _STATE["active_task"] = current if any(current.values()) else None
    return get_logging_status()


def set_active_task(task_info: Optional[dict]) -> tuple[bool, Optional[dict]]:
    """Normalize and store the active DRES task. Returns (changed, normalized_task)."""
    if not isinstance(task_info, dict) or not task_info:
        with _LOG_LOCK:
            changed = _STATE["active_task"] is not None
            _STATE["active_task"] = None
        return changed, None

    task_id = task_info.get("task_id") or task_info.get("taskId") or task_info.get("id")
    task_name = (
        task_info.get("task_name")
        or task_info.get("taskName")
        or task_info.get("name")
        or task_info.get("taskType")
        or task_info.get("type")
    )
    normalized = {
        "task_id": str(task_id) if task_id is not None else None,
        "task_name": str(task_name) if task_name is not None else None,
        "task_type": task_info.get("taskType") or task_info.get("type"),
        "task_group": task_info.get("taskGroup"),
        "remaining_time": task_info.get("remainingTime")
        if task_info.get("remainingTime") is not None
        else task_info.get("time_remaining"),
    }
    with _LOG_LOCK:
        prev = _STATE["active_task"] or {}
        changed = (
            prev.get("task_id") != normalized.get("task_id")
            or prev.get("task_name") != normalized.get("task_name")
        )
        _STATE["active_task"] = normalized
    return changed, normalized


def get_logging_status() -> dict:
    """Return current logging status, active task context, and counters."""
    with _LOG_LOCK:
        local_file_events = 0
        if LOG_FILE.exists():
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                local_file_events = sum(1 for line in f if line.strip())
        result_file_logs = 0
        if DRES_RESULT_LOG_FILE.exists():
            with open(DRES_RESULT_LOG_FILE, "r", encoding="utf-8") as f:
                result_file_logs = sum(1 for line in f if line.strip())

        return {
            "schema_version": SCHEMA_VERSION,
            "paper_doi": PAPER_DOI,
            "enabled": _STATE["enabled"],
            "session_id": _STATE["session_id"],
            "operator_id": _STATE["operator_id"],
            "evaluation_id": _STATE["evaluation_id"] or None,
            "collection_name": _STATE["collection_name"],
            "task_mode": _STATE["task_mode"],
            "active_task": dict(_STATE["active_task"]) if _STATE["active_task"] else None,
            "local_events": max(_STATE["local_events"], local_file_events),
            "query_result_logs": max(_STATE["query_result_logs"], result_file_logs),
            "dres_pushed": _STATE["dres_pushed"],
            "dres_failed": _STATE["dres_failed"],
            "last_dres_error": _STATE["last_dres_error"],
        }


def _to_ms(sec_val: Any) -> Optional[int]:
    if isinstance(sec_val, bool) or sec_val is None:
        return None
    try:
        val = float(sec_val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return int(round(val * 1000))


def _to_int(val: Any) -> Optional[int]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num) or not num.is_integer():
        return None
    return int(num)


def _to_float(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def normalize_results_for_log(
    results: Optional[list],
    collection_name: Optional[str] = None,
    default_source_file: Optional[str] = None,
) -> tuple[list[dict], list[dict]]:
    """
    Convert any backend result list (Type 1/2/3, feedback, QBE, temporal-search,
    browse-video, or legacy ID strings) into:
      1. rich_results: normalized per-rank dicts for interaction_log.jsonl & RIVALS
      2. ranked_answers: strict DRES v2 RankedAnswer objects
    """
    rich_results: list[dict] = []
    ranked_answers: list[dict] = []
    eff_collection = collection_name if collection_name is not None else _STATE.get("collection_name")

    for idx, item in enumerate(results or [], start=1):
        if not isinstance(item, dict):
            item_str = str(item)
            media_name = dres_client.normalize_media_item_name(item_str) or item_str
            rich_results.append(
                {
                    "rank": idx,
                    "id": item_str,
                    "source_file": default_source_file,
                    "media_item_name": media_name,
                    "frame_idx": None,
                    "timestamp_ms": None,
                    "end_ms": None,
                    "score": None,
                    "matched_via": [],
                    "text": None,
                }
            )
            ranked_answers.append(
                dres_client.build_ranked_answer(
                    rank=idx,
                    media_item_name=media_name,
                    collection_name=eff_collection,
                )
            )
            continue

        payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
        payloads = item.get("payloads") if isinstance(item.get("payloads"), list) else []

        rank = _to_int(item.get("rank")) or idx
        source_file = (
            item.get("evidence_media_name")
            or payload.get("source_file")
            or item.get("video_name")
            or default_source_file
        )
        media_item_name = dres_client.normalize_media_item_name(source_file)

        frame_idx = _to_int(item.get("evidence_frame_idx"))
        if frame_idx is None:
            frame_idx = _to_int(item.get("answer_frame_idx"))
        if frame_idx is None:
            frame_idx = _to_int(payload.get("frame_idx"))
        if frame_idx is None and isinstance(item.get("frames"), list) and item["frames"]:
            frame_idx = _to_int(item["frames"][0])
        if frame_idx is None and isinstance(item.get("frame_ids"), list) and item["frame_ids"]:
            frame_idx = _to_int(item["frame_ids"][0])

        # Temporal sequences carry either `timestamps` (list of sec) or `payloads`
        ts_candidates: list[int] = []
        if isinstance(item.get("timestamps"), list):
            for ts_sec in item["timestamps"]:
                ms = _to_ms(ts_sec)
                if ms is not None:
                    ts_candidates.append(ms)
        for p in payloads:
            if isinstance(p, dict):
                ms = _to_ms(p.get("timestamp"))
                if ms is not None:
                    ts_candidates.append(ms)

        single_ts_ms = _to_ms(item.get("evidence_timestamp"))
        if single_ts_ms is None:
            single_ts_ms = _to_ms(payload.get("timestamp"))

        if ts_candidates:
            start_ms = min(ts_candidates)
            end_ms = max(ts_candidates)
        else:
            start_ms = single_ts_ms
            end_ms = _to_ms(payload.get("end_timestamp"))
            if end_ms is None:
                end_ms = start_ms

        score = _to_float(item.get("score"))
        if score is None:
            score = _to_float(item.get("rrf_score"))

        raw_answer = item.get("answer")
        vqa_valid = bool(item.get("vqa_answer_valid"))
        answer_text = str(raw_answer) if (vqa_valid and raw_answer and raw_answer != "N/A") else None

        result_id = item.get("id")
        if result_id is None:
            if item.get("video_name") and isinstance(item.get("frames"), list):
                result_id = f"{item['video_name']}:{'-'.join(str(f) for f in item['frames'])}"
            elif item.get("video_name") and isinstance(item.get("frame_ids"), list):
                result_id = f"{item['video_name']}:{'-'.join(str(f) for f in item['frame_ids'])}"
            elif media_item_name:
                result_id = f"{media_item_name}:{frame_idx if frame_idx is not None else start_ms}"
            else:
                result_id = f"rank-{rank}"

        matched_via = item.get("matched_via") if isinstance(item.get("matched_via"), list) else []

        rich_results.append(
            {
                "rank": rank,
                "id": str(result_id),
                "source_file": source_file,
                "media_item_name": media_item_name,
                "frame_idx": frame_idx,
                "timestamp_ms": start_ms,
                "end_ms": end_ms,
                "score": score,
                "matched_via": [str(m) for m in matched_via],
                "text": answer_text,
            }
        )
        ranked_answers.append(
            dres_client.build_ranked_answer(
                rank=rank,
                media_item_name=media_item_name,
                start_ms=start_ms,
                end_ms=end_ms,
                text=answer_text,
                collection_name=eff_collection,
            )
        )

    return rich_results, ranked_answers


def _dispatch_dres(
    endpoint_kind: str,
    dres_config: Optional[dict],
    session_id: Optional[str],
    payload: dict,
    sync_push: bool = False,
) -> None:
    if not dres_config or not dres_config.get("base_url") or not session_id or not dres_config.get("evaluation_id"):
        return

    base_url = dres_config["base_url"]
    evaluation_id = dres_config["evaluation_id"]

    def _send() -> None:
        if endpoint_kind == "result":
            ok, info = dres_client.submit_result_log(
                base_url, session_id, evaluation_id, payload, return_error=True
            )
        else:
            ok, info = dres_client.submit_query_log(
                base_url, session_id, evaluation_id, payload, return_error=True
            )
        with _LOG_LOCK:
            if ok:
                _STATE["dres_pushed"] += 1
                _STATE["last_dres_error"] = None
            else:
                _STATE["dres_failed"] += 1
                _STATE["last_dres_error"] = str(info)

    if sync_push:
        _send()
    else:
        _DRES_EXECUTOR.submit(_send)


def _build_rich_entry(
    action: str,
    value: str,
    details: dict,
    timestamp_ms: int,
    dres_config: Optional[dict],
    dres_session_id: Optional[str],
    task_mode: Optional[str],
    results: Optional[list[dict]] = None,
) -> dict:
    tax = classify_action(action)
    active_task = _STATE.get("active_task") or {}
    eval_id = (dres_config or {}).get("evaluation_id") or _STATE.get("evaluation_id") or None
    entry = {
        "schema_version": SCHEMA_VERSION,
        "event_id": str(uuid.uuid4()),
        "session_id": _STATE["session_id"],
        "dres_session_id": dres_session_id,
        "operator_id": _STATE["operator_id"],
        "evaluation_id": eval_id,
        "task_id": active_task.get("task_id"),
        "task_name": active_task.get("task_name"),
        "task_mode": task_mode if task_mode is not None else _STATE.get("task_mode"),
        "timestamp_ms": timestamp_ms,
        "timestamp_iso": _iso_utc(timestamp_ms),
        "taxonomy_l1": tax["taxonomy_l1"],
        "taxonomy_l2": tax["taxonomy_l2"],
        "taxonomy_l3": tax["taxonomy_l3"],
        "action": action,
        "dres_category": tax["dres_category"],
        "triggers_display_reload": tax["triggers_display_reload"],
        "value": value,
        "details": details,
    }
    if results is not None:
        entry["results"] = results
    return entry


def log_query(
    action: str,
    query: str,
    result_ids: Any = None,
    dres_config: Optional[dict] = None,
    session_id: Optional[str] = None,
    extra: Optional[dict] = None,
    sort_type: Optional[str] = None,
    result_set_availability: str = "top",
    task_mode: Optional[str] = None,
    sync_push: bool = False,
    results: Any = None,
) -> dict:
    """
    Record one query-issuing action together with its ranked result set.
    Accepts either a list of IDs (backward compatible) or a list of full
    result dicts. Writes both the rich full-scale entry and a strict DRES v2
    QueryResultLog locally, then pushes QueryResultLog to DRES asynchronously.
    """
    raw_results = results if result_ids is None else result_ids
    ts_ms = _timestamp_ms()
    extra_dict = dict(extra or {})
    default_source = extra_dict.get("video_name")
    rich_results, ranked_answers = normalize_results_for_log(
        raw_results,
        collection_name=_STATE.get("collection_name"),
        default_source_file=default_source,
    )
    query_str = "" if query is None else str(query)
    eff_sort_type = sort_type or action
    details = {
        "query": query_str,
        "result_count": len(rich_results),
        "sort_type": eff_sort_type,
        "result_set_availability": result_set_availability,
        **extra_dict,
    }

    with _LOG_LOCK:
        enabled = _STATE["enabled"]
        entry = _build_rich_entry(
            action=action,
            value=query_str,
            details=details,
            timestamp_ms=ts_ms,
            dres_config=dres_config,
            dres_session_id=session_id,
            task_mode=task_mode,
            results=rich_results,
        )
        # Preserve top-level backward-compatible keys for legacy consumers
        entry["type"] = "query"
        entry["query"] = query_str
        entry["result_ids"] = [r["id"] for r in rich_results]
        if extra_dict:
            for k, v in extra_dict.items():
                entry.setdefault(k, v)

        if not enabled:
            entry["logged"] = False
            return entry

        tax = classify_action(action)
        dres_event = dres_client.build_query_event(
            timestamp_ms=ts_ms,
            category=tax["dres_category"],
            event_type=action,
            value=query_str,
        )
        dres_result_log = dres_client.build_query_result_log(
            results=ranked_answers,
            events=[dres_event],
            sort_type=eff_sort_type,
            result_set_availability=result_set_availability,
            timestamp_ms=ts_ms,
        )

        _append_jsonl(LOG_FILE, entry)
        _append_jsonl(DRES_RESULT_LOG_FILE, dres_result_log)
        _STATE["local_events"] += 1
        _STATE["query_result_logs"] += 1

    _dispatch_dres("result", dres_config, session_id, dres_result_log, sync_push=sync_push)
    return entry


def log_interaction(
    action: str,
    details: Optional[dict] = None,
    dres_config: Optional[dict] = None,
    session_id: Optional[str] = None,
    value: Optional[str] = None,
    timestamp_ms: Optional[int] = None,
    task_mode: Optional[str] = None,
    sync_push: bool = False,
) -> dict:
    """
    Record a single non-query interaction event (formulation, browsing,
    player, summary, traversing, submission, or session context) locally and
    push a strict DRES v2 QueryEventLog to /api/v2/log/query/{evaluationId}.
    """
    details_dict = dict(details or {})
    ts_ms = _coerce_timestamp_ms(timestamp_ms)
    val_str = str(value) if value is not None else json.dumps(details_dict, ensure_ascii=False)

    with _LOG_LOCK:
        enabled = _STATE["enabled"]
        entry = _build_rich_entry(
            action=action,
            value=val_str,
            details=details_dict,
            timestamp_ms=ts_ms,
            dres_config=dres_config,
            dres_session_id=session_id,
            task_mode=task_mode,
        )
        entry["type"] = "interaction"

        if not enabled:
            entry["logged"] = False
            return entry

        tax = classify_action(action)
        dres_event = dres_client.build_query_event(
            timestamp_ms=ts_ms,
            category=tax["dres_category"],
            event_type=action,
            value=val_str,
        )
        dres_query_log = dres_client.build_query_event_log([dres_event], timestamp_ms=ts_ms)

        _append_jsonl(LOG_FILE, entry)
        _append_jsonl(DRES_QUERY_LOG_FILE, dres_query_log)
        _STATE["local_events"] += 1

    _dispatch_dres("query", dres_config, session_id, dres_query_log, sync_push=sync_push)
    return entry


def log_interaction_batch(
    events: list[dict],
    dres_config: Optional[dict] = None,
    session_id: Optional[str] = None,
    sync_push: bool = False,
) -> list[dict]:
    """
    Record a batch of client interaction events locally and dispatch a single
    combined DRES v2 QueryEventLog payload to /api/v2/log/query/{evaluationId}.
    """
    if not events:
        return []

    now_ms = _timestamp_ms()
    entries: list[dict] = []
    dres_events: list[dict] = []

    with _LOG_LOCK:
        if not _STATE["enabled"]:
            return []

        for raw in events:
            if not isinstance(raw, dict):
                continue
            action = str(raw.get("action") or "unknown").strip() or "unknown"
            details = raw.get("details") if isinstance(raw.get("details"), dict) else {}
            ts_ms = _coerce_timestamp_ms(raw.get("timestamp_ms"), fallback=now_ms)
            raw_val = raw.get("value")
            val_str = (
                str(raw_val)
                if raw_val is not None
                else json.dumps(details, ensure_ascii=False)
            )
            task_mode = raw.get("task_mode")

            entry = _build_rich_entry(
                action=action,
                value=val_str,
                details=dict(details),
                timestamp_ms=ts_ms,
                dres_config=dres_config,
                dres_session_id=session_id,
                task_mode=task_mode,
            )
            entry["type"] = "interaction"
            if raw.get("task_id") and not entry.get("task_id"):
                entry["task_id"] = str(raw["task_id"])
            if raw.get("task_name") and not entry.get("task_name"):
                entry["task_name"] = str(raw["task_name"])

            tax = classify_action(action)
            dres_event = dres_client.build_query_event(
                timestamp_ms=ts_ms,
                category=tax["dres_category"],
                event_type=action,
                value=val_str,
            )

            _append_jsonl(LOG_FILE, entry)
            _STATE["local_events"] += 1
            entries.append(entry)
            dres_events.append(dres_event)

        if not entries:
            return []

        batch_ts = max(ev["timestamp"] for ev in dres_events)
        dres_query_log = dres_client.build_query_event_log(dres_events, timestamp_ms=batch_ts)
        _append_jsonl(DRES_QUERY_LOG_FILE, dres_query_log)

    _dispatch_dres("query", dres_config, session_id, dres_query_log, sync_push=sync_push)
    return entries


def _taxonomy_tree() -> dict:
    tree: dict = {}
    for action, meta in TAXONOMY_MAP.items():
        l1 = meta["taxonomy_l1"]
        l2 = meta["taxonomy_l2"]
        l3 = meta["taxonomy_l3"]
        actions = tree.setdefault(l1, {}).setdefault(l2, {}).setdefault(l3, [])
        if action not in actions:
            actions.append(action)
    return tree


def _duration_bucket(entry: dict) -> str:
    l1 = entry.get("taxonomy_l1")
    l2 = entry.get("taxonomy_l2")
    if l1 == "Formulation":
        return "query_formulation"
    if l1 == "Query Submission":
        return "query_submission"
    if l1 == "Answer Submission":
        return "answer_submission"
    if l1 == "Traversing":
        return "traversing"
    if l1 == "Browsing":
        if l2 == "Intra-Video":
            return "intra_video_inspection"
        return "inter_video_inspection"
    return "other"


def _compute_analytics_summary(events: list[dict], dres_result_logs: list[dict]) -> dict:
    counts_by_l1: dict[str, int] = {}
    counts_by_l2: dict[str, int] = {}
    counts_by_action: dict[str, int] = {}
    time_by_category_ms = {
        "query_formulation": 0,
        "inter_video_inspection": 0,
        "intra_video_inspection": 0,
        "query_submission": 0,
        "answer_submission": 0,
        "traversing": 0,
        "other": 0,
    }
    inter_query_intervals_ms: list[int] = []
    display_reload_intervals_ms: list[int] = []
    explored_frames: set[tuple[str, str]] = set()

    ordered = [
        ev for _, ev in sorted(
            enumerate(events),
            key=lambda pair: (_coerce_timestamp_ms(pair[1].get("timestamp_ms"), 0), pair[0]),
        )
    ]

    last_query_ts: Optional[int] = None
    last_reload_ts: Optional[int] = None

    for idx, ev in enumerate(ordered):
        l1 = ev.get("taxonomy_l1") or "Other"
        l2 = ev.get("taxonomy_l2") or "Uncategorized"
        action = ev.get("action") or "unknown"
        ts = _coerce_timestamp_ms(ev.get("timestamp_ms"), 0)

        counts_by_l1[l1] = counts_by_l1.get(l1, 0) + 1
        counts_by_l2[l2] = counts_by_l2.get(l2, 0) + 1
        counts_by_action[action] = counts_by_action.get(action, 0) + 1

        if idx > 0:
            prev = ordered[idx - 1]
            prev_ts = _coerce_timestamp_ms(prev.get("timestamp_ms"), 0)
            prev_task = prev.get("task_id")
            curr_task = ev.get("task_id")
            same_task = not (prev_task and curr_task and prev_task != curr_task)
            dt = ts - prev_ts
            if same_task and 0 <= dt <= IDLE_GAP_CAP_MS:
                bucket = _duration_bucket(ev)
                time_by_category_ms[bucket] += dt

        if l1 == "Query Submission":
            if last_query_ts is not None and 0 <= (ts - last_query_ts) <= IDLE_GAP_CAP_MS:
                inter_query_intervals_ms.append(ts - last_query_ts)
            last_query_ts = ts

        if ev.get("triggers_display_reload"):
            if last_reload_ts is not None and 0 <= (ts - last_reload_ts) <= IDLE_GAP_CAP_MS:
                display_reload_intervals_ms.append(ts - last_reload_ts)
            last_reload_ts = ts

        if action in {"viewport_visible", "summary_visible"}:
            details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
            if isinstance(details.get("frames"), list):
                video_key = str(details.get("source_file") or details.get("video_name") or "")
                for f in details["frames"]:
                    if isinstance(f, dict):
                        m = str(
                            dres_client.normalize_media_item_name(f.get("source_file") or video_key)
                            or f.get("source_file")
                            or video_key
                        )
                        fk = f.get("frame_idx") if f.get("frame_idx") is not None else f.get("timestamp_ms")
                        if m or fk is not None:
                            explored_frames.add((m, str(fk)))
            else:
                m = str(
                    dres_client.normalize_media_item_name(details.get("source_file"))
                    or details.get("source_file")
                    or ""
                )
                fk = (
                    details.get("frame_idx")
                    if details.get("frame_idx") is not None
                    else details.get("timestamp_ms")
                )
                if fk is None:
                    fk = details.get("id")
                if m or fk is not None:
                    explored_frames.add((m, str(fk)))

    total_results_logged = sum(
        len(r.get("results", [])) for r in dres_result_logs if isinstance(r, dict)
    )

    return {
        "total_events": len(ordered),
        "counts_by_l1": counts_by_l1,
        "counts_by_l2": counts_by_l2,
        "counts_by_action": counts_by_action,
        "time_by_category_ms": time_by_category_ms,
        "inter_query_intervals_ms": inter_query_intervals_ms,
        "display_reload_intervals_ms": display_reload_intervals_ms,
        "unique_frames_explored": len(explored_frames),
        "total_results_logged": total_results_logged,
    }


def _filtered_dres_logs(events: list[dict], task_id: Optional[str]) -> tuple[list[dict], list[dict]]:
    if not task_id:
        return _read_jsonl(DRES_QUERY_LOG_FILE), _read_jsonl(DRES_RESULT_LOG_FILE)

    query_logs: list[dict] = []
    result_logs: list[dict] = []
    eff_collection = _STATE.get("collection_name")
    for ev in events:
        ts = _coerce_timestamp_ms(ev.get("timestamp_ms"), 0)
        dres_event = dres_client.build_query_event(
            timestamp_ms=ts,
            category=ev.get("dres_category", "OTHER"),
            event_type=ev.get("action", "unknown"),
            value=ev.get("value", ""),
        )
        if ev.get("type") == "query" or "results" in ev:
            results_raw = ev.get("results") or []
            ranked = [
                dres_client.build_ranked_answer(
                    rank=r.get("rank", idx),
                    media_item_name=r.get("media_item_name"),
                    start_ms=r.get("timestamp_ms"),
                    end_ms=r.get("end_ms"),
                    text=r.get("text"),
                    collection_name=eff_collection,
                )
                for idx, r in enumerate(results_raw, start=1)
                if isinstance(r, dict)
            ]
            details = ev.get("details") if isinstance(ev.get("details"), dict) else {}
            sort_type = str(details.get("sort_type") or ev.get("action") or "unknown")
            avail = str(details.get("result_set_availability") or "top")
            result_logs.append(
                dres_client.build_query_result_log(
                    results=ranked,
                    events=[dres_event],
                    sort_type=sort_type,
                    result_set_availability=avail,
                    timestamp_ms=ts,
                )
            )
        else:
            query_logs.append(dres_client.build_query_event_log([dres_event], timestamp_ms=ts))
    return query_logs, result_logs


def build_dres_export(task_id: Optional[str] = None) -> dict:
    """Build strict DRES v2 JSON export bundle (QueryEventLog + QueryResultLog lists)."""
    with _LOG_LOCK:
        events = _read_jsonl(LOG_FILE)
        if task_id:
            events = [ev for ev in events if ev.get("task_id") == task_id]
        dres_query_logs, dres_result_logs = _filtered_dres_logs(events, task_id)
        eval_id = _STATE["evaluation_id"] or None
        operator_id = _STATE["operator_id"]
        session_id = _STATE["session_id"]

    return {
        "schema_version": DRES_EXPORT_SCHEMA_VERSION,
        "exported_at_ms": _timestamp_ms(),
        "session_id": session_id,
        "operator_id": operator_id,
        "evaluation_id": eval_id,
        "task_id": task_id,
        "dres_query_logs": dres_query_logs,
        "dres_result_logs": dres_result_logs,
    }


def build_rivals_export(task_id: Optional[str] = None) -> dict:
    """Build full-scale RIVALS / ICMR '26 analysis bundle with taxonomy & metrics."""
    with _LOG_LOCK:
        events = _read_jsonl(LOG_FILE)
        if task_id:
            events = [ev for ev in events if ev.get("task_id") == task_id]
        dres_query_logs, dres_result_logs = _filtered_dres_logs(events, task_id)
        eval_id = _STATE["evaluation_id"] or None
        operator_id = _STATE["operator_id"]
        session_id = _STATE["session_id"]

    analytics = _compute_analytics_summary(events, dres_result_logs)
    return {
        "schema_version": RIVALS_EXPORT_SCHEMA_VERSION,
        "paper_reference": PAPER_DOI,
        "exported_at_ms": _timestamp_ms(),
        "task_id": task_id,
        "system": {
            "name": "AEGIS",
            "version": "2027",
            "session_id": session_id,
            "operator_id": operator_id,
            "evaluation_id": eval_id,
        },
        "taxonomy": _taxonomy_tree(),
        "events": events,
        "dres_query_logs": dres_query_logs,
        "dres_result_logs": dres_result_logs,
        "analytics_summary": analytics,
    }


def read_raw_jsonl(task_id: Optional[str] = None) -> str:
    """Return raw JSONL text of local interaction logs (optionally filtered by task_id)."""
    with _LOG_LOCK:
        events = _read_jsonl(LOG_FILE)
        if task_id:
            events = [ev for ev in events if ev.get("task_id") == task_id]
    return "\n".join(json.dumps(ev, ensure_ascii=False) for ev in events) + ("\n" if events else "")
