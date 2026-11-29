"""
Thin wrapper around DRES (Distributed Retrieval Evaluation Server), the
evaluation infrastructure VBS runs on (VBS_GUIDE.md section 6). DRES's own
recommended workflow is to generate a typed client from its OpenAPI spec
(https://raw.githubusercontent.com/dres-dev/DRES/master/doc/oas-client.json,
pinned to whatever release the competition runs) rather than hand-writing
REST calls - the guide's worked example does this for Angular/TypeScript.

We don't have a live DRES instance to develop against in this sandbox, and
by VBS 2027 the deployed version will likely be newer than the guide's
pinned 2.0.1 example - so this module hand-rolls the calls against DRES's
documented endpoint shapes as a starting point. TREAT THIS AS UNVERIFIED:
once the competition's actual DRES version/instance is known, either
regenerate a typed Python client (e.g. via `openapi-python-client generate
--url <oas-client.json for that version>`) and swap it in behind the same
functions below, or hit a real instance and fix up whatever paths/payload
shapes turn out to differ.

Every function here is a plain, stateless helper - no module-level session
state - callers (webapp/backend/main.py) hold the session token and pass it
into each call, matching how a single-operator-per-instance webapp uses it.
"""
import time
from pathlib import Path
from typing import Any, Optional, Tuple
import requests


VALID_EVENT_CATEGORIES = (
    "TEXT",
    "IMAGE",
    "SKETCH",
    "FILTER",
    "BROWSING",
    "COOPERATION",
    "OTHER",
)


class DresError(Exception):
    """Raised when a DRES call fails - callers should surface this as a
    clear error rather than silently treating the competition server as
    unreachable."""


def _now_ms() -> int:
    return int(time.time() * 1000)


def normalize_media_item_name(source_file: Optional[str]) -> Optional[str]:
    """Strip directory prefixes and file extensions to yield DRES mediaItemName."""
    if not source_file or not isinstance(source_file, str):
        return None
    cleaned = source_file.strip().replace("\\", "/")
    if not cleaned:
        return None
    name = Path(cleaned).name
    if not name:
        return None
    stem = Path(name).stem
    return stem or name


def build_query_event(
    timestamp_ms: int,
    category: str,
    event_type: str,
    value: Any,
) -> dict:
    """Build a strict DRES v2 QueryEvent object (additionalProperties: false)."""
    cat = category if category in VALID_EVENT_CATEGORIES else "OTHER"
    ts = int(timestamp_ms) if timestamp_ms is not None else _now_ms()
    ev_type = str(event_type or "unknown")
    ev_val = "" if value is None else str(value)
    return {
        "timestamp": ts,
        "category": cat,
        "type": ev_type,
        "value": ev_val,
    }


def build_query_event_log(
    events: list[dict],
    timestamp_ms: Optional[int] = None,
) -> dict:
    """Build a strict DRES v2 QueryEventLog object."""
    ts = int(timestamp_ms) if timestamp_ms is not None else _now_ms()
    normalized_events = [
        build_query_event(
            ev.get("timestamp", ts),
            ev.get("category", "OTHER"),
            ev.get("type", "unknown"),
            ev.get("value", ""),
        )
        for ev in (events or [])
    ]
    return {
        "timestamp": ts,
        "events": normalized_events,
    }


def build_ranked_answer(
    rank: int,
    media_item_name: Optional[str] = None,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    text: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> dict:
    """Build a strict DRES v2 RankedAnswer wrapping ApiClientAnswer."""
    answer = {
        "text": None if text is None else str(text),
        "mediaItemName": None if media_item_name is None else str(media_item_name),
        "mediaItemCollectionName": None if collection_name is None else str(collection_name),
        "start": None if start_ms is None else int(start_ms),
        "end": None if end_ms is None else int(end_ms),
    }
    return {
        "answer": answer,
        "rank": int(rank),
    }


def build_query_result_log(
    results: list[dict],
    events: list[dict],
    sort_type: str,
    result_set_availability: str = "top",
    timestamp_ms: Optional[int] = None,
) -> dict:
    """Build a strict DRES v2 QueryResultLog object."""
    ts = int(timestamp_ms) if timestamp_ms is not None else _now_ms()
    normalized_events = [
        build_query_event(
            ev.get("timestamp", ts),
            ev.get("category", "OTHER"),
            ev.get("type", "unknown"),
            ev.get("value", ""),
        )
        for ev in (events or [])
    ]
    normalized_results = []
    for idx, item in enumerate(results or [], start=1):
        if isinstance(item, dict) and "answer" in item and isinstance(item["answer"], dict):
            ans = item["answer"]
            normalized_results.append(
                build_ranked_answer(
                    rank=item.get("rank", idx),
                    media_item_name=ans.get("mediaItemName"),
                    start_ms=ans.get("start"),
                    end_ms=ans.get("end"),
                    text=ans.get("text"),
                    collection_name=ans.get("mediaItemCollectionName"),
                )
            )
        elif isinstance(item, dict):
            normalized_results.append(
                build_ranked_answer(
                    rank=item.get("rank", idx),
                    media_item_name=item.get("media_item_name") or item.get("mediaItemName"),
                    start_ms=item.get("start_ms") if item.get("start_ms") is not None else item.get("start"),
                    end_ms=item.get("end_ms") if item.get("end_ms") is not None else item.get("end"),
                    text=item.get("text"),
                    collection_name=item.get("collection_name") or item.get("mediaItemCollectionName"),
                )
            )
    return {
        "timestamp": ts,
        "sortType": str(sort_type or "unknown"),
        "resultSetAvailability": str(result_set_availability or "top"),
        "results": normalized_results,
        "events": normalized_events,
    }


def login(base_url: str, username: str, password: str, timeout: float = 10.0) -> str:
    """
    POST /api/v2/login -> session id.
    DRES's v2 API returns a session identifier in the JSON body (commonly
    "sessionId"); older/newer versions may use a cookie instead - if this
    endpoint 404s against the real instance, check whether the competition
    is running the v1 API path (`/api/login`) instead.
    """
    url = f"{base_url.rstrip('/')}/api/v2/login"
    try:
        resp = requests.post(url, json={"username": username, "password": password}, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise DresError(f"DRES login failed: {e}") from e
    data = resp.json()
    session_id = data.get("sessionId") or data.get("session_id")
    if not session_id:
        raise DresError(f"DRES login response missing sessionId: {data}")
    return session_id


def get_current_task(base_url: str, session_id: str, evaluation_id: str, timeout: float = 10.0) -> dict:
    """
    GET the current task for a running evaluation. Returns a dict with at
    least {task_id, type, hints, time_remaining} once verified against a
    real instance - field names are a best guess from the guide's
    description (section 6/13), not yet confirmed against a live response.
    """
    url = f"{base_url.rstrip('/')}/api/v2/client/evaluation/currentTask/{evaluation_id}"
    try:
        resp = requests.get(url, params={"session": session_id}, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise DresError(f"DRES get_current_task failed: {e}") from e
    return resp.json()


def submit_answer(
    base_url: str,
    session_id: str,
    evaluation_id: str,
    task_id: str,
    payload: dict,
    timeout: float = 10.0,
) -> dict:
    """
    Submit an answer for the current task. `payload` shape depends on task
    type (VBS_GUIDE.md section 4) and must be built by the caller:
      - KIS (KIS-V/T/C): a video item + a temporal range or single frame
        (e.g. {"mediaItemName": ..., "start": ms, "end": ms}).
      - AVS: a list of media items (one submission per shot found).
      - VQA: free-text answer (e.g. {"text": "..."}).
    These shapes are inferred from the guide's description of DRES's
    submission model, not yet verified against a live OpenAPI spec - build
    a small helper per task type once the real schema is confirmed rather
    than constructing payload dicts ad hoc at call sites.
    """
    url = f"{base_url.rstrip('/')}/api/v2/submit/{evaluation_id}"
    try:
        resp = requests.post(
            url, params={"session": session_id}, json={"taskId": task_id, **payload}, timeout=timeout
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        raise DresError(f"DRES submit_answer failed: {e}") from e
    return resp.json()


def _post_log(
    url: str,
    session_id: str,
    payload: dict,
    timeout: float = 5.0,
) -> Tuple[bool, Any]:
    """Post a log payload to DRES and return (success, data_or_error_str)."""
    try:
        resp = requests.post(url, params={"session": session_id}, json=payload, timeout=timeout)
        resp.raise_for_status()
        try:
            return True, resp.json()
        except ValueError:
            return True, {"status": "ok"}
    except requests.RequestException as exc:
        return False, str(exc)


def submit_query_log(
    base_url: str,
    session_id: str,
    evaluation_id: str,
    query_log: dict,
    timeout: float = 5.0,
    return_error: bool = False,
) -> Any:
    """
    Submit a DRES v2 QueryEventLog to POST /api/v2/log/query/{evaluationId}.
    Best-effort: callers should NOT let a failure here block the actual search
    or UI response - log locally first (interaction_log.py).
    """
    url = f"{base_url.rstrip('/')}/api/v2/log/query/{evaluation_id}"
    ok, data_or_err = _post_log(url, session_id, query_log, timeout=timeout)
    if return_error:
        return ok, data_or_err
    return data_or_err if ok else None


def submit_result_log(
    base_url: str,
    session_id: str,
    evaluation_id: str,
    result_log: dict,
    timeout: float = 5.0,
    return_error: bool = False,
) -> Any:
    """
    Submit a DRES v2 QueryResultLog to POST /api/v2/log/result/{evaluationId}.
    Best-effort: returns None (or (False, err) when return_error=True) on failure.
    """
    url = f"{base_url.rstrip('/')}/api/v2/log/result/{evaluation_id}"
    ok, data_or_err = _post_log(url, session_id, result_log, timeout=timeout)
    if return_error:
        return ok, data_or_err
    return data_or_err if ok else None


def submit_interaction_log(
    base_url: str,
    session_id: str,
    evaluation_id: str,
    interaction_log: dict,
    timeout: float = 5.0,
    return_error: bool = False,
) -> Any:
    """
    Backward-compatible alias for submit_query_log: posts QueryEventLog to
    POST /api/v2/log/query/{evaluationId}.
    """
    return submit_query_log(
        base_url,
        session_id,
        evaluation_id,
        interaction_log,
        timeout=timeout,
        return_error=return_error,
    )
