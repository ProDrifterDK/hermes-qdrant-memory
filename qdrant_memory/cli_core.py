from __future__ import annotations

import functools
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from qdrant_memory.guarded_auto import GuardedAutoPolicy, apply_guarded_auto
from qdrant_memory.watcher_state import (
    next_scan_window_state,
    proposal_signature,
    scan_offsets_from_state,
    watcher_state_fields,
)
from qdrant_memory import evaluation as _evaluation


class CliUsageError(ValueError):
    """Raised when CLI arguments violate the plugin safety contract."""


def _require_live_approval(args: Namespace) -> None:
    if getattr(args, "dry_run", True) is False and not getattr(args, "approve", False):
        raise CliUsageError("--approve is required when using --no-dry-run")


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _split_tags(values: Any) -> list[str]:
    if not values:
        return []
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return []
    tags: list[str] = []
    for raw in values:
        for item in str(raw).split(","):
            tag = item.strip()
            if tag:
                tags.append(tag)
    return tags


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _search_filter_tool_args(args: Namespace, *, include_collection: bool = False) -> dict[str, Any]:
    tool_args: dict[str, Any] = {}
    tags = _split_tags(getattr(args, "tag", []))
    if tags:
        tool_args["tags"] = tags
    for key in ("source", "file_path", "project_path", "since", "until"):
        value = _optional_text(getattr(args, key, None))
        if value:
            tool_args[key] = value
    if include_collection:
        collection = _optional_text(getattr(args, "collection", None))
        if collection:
            tool_args["collection"] = collection
    return tool_args


def _non_empty(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise CliUsageError(f"{name} is required")
    return text


def _raw_exact(value: Any, name: str) -> str:
    """Validate that a value is non-empty and has no leading/trailing whitespace.

    Unlike ``_non_empty``, this does NOT strip — it rejects values with
    leading/trailing whitespace so the raw input reaches the provider unmodified.
    """
    text = str(value or "")
    if not text.strip():
        raise CliUsageError(f"{name} is required")
    if text != text.strip():
        raise CliUsageError(f"{name} must not have leading or trailing whitespace")
    return text


_ARTIFACT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _safe_artifact_id(value: Any, name: str) -> str:
    text = _non_empty(value, name)
    if text in {".", ".."} or "/" in text or "\\" in text or not _ARTIFACT_ID_RE.match(text):
        raise CliUsageError(f"invalid {name}")
    return text


def _hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


_SECRET_CONFIG_KEYWORDS = (
    "api_key",
    "apikey",
    "token",
    "password",
    "passwd",
    "secret",
    "authorization",
    "bearer",
    "credential",
    "private_key",
)


def _is_secret_config_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    return any(keyword in normalized for keyword in _SECRET_CONFIG_KEYWORDS)


def _redact_url_component_secrets(component: str) -> str:
    if not component:
        return component
    try:
        pairs = parse_qsl(component, keep_blank_values=True)
    except Exception:
        pairs = []
    if pairs:
        redacted_pairs = [(key, "<redacted>" if _is_secret_config_key(key) else val) for key, val in pairs]
        return urlencode(redacted_pairs)
    if _is_secret_config_key(component):
        return "<redacted>"
    return component


def _redact_credentialed_url(value: str) -> str:
    try:
        parts = urlsplit(value)
    except Exception:
        return value
    if not parts.scheme or not parts.netloc:
        return value
    netloc = parts.netloc
    if parts.username is not None or parts.password is not None:
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"<redacted>@{host}"
        try:
            if parts.port is not None:
                netloc = f"{netloc}:{parts.port}"
        except ValueError:
            pass
    query = _redact_url_component_secrets(parts.query)
    fragment = _redact_url_component_secrets(parts.fragment)
    if netloc == parts.netloc and query == parts.query and fragment == parts.fragment:
        return value
    return urlunsplit((parts.scheme, netloc, parts.path, query, fragment))


def _redact_config_value(key: str, value: Any) -> Any:
    if _is_secret_config_key(key):
        return "<redacted>" if value else ""
    if isinstance(value, str):
        return _redact_credentialed_url(value)
    if isinstance(value, dict):
        return {str(item_key): _redact_config_value(str(item_key), item_value) for item_key, item_value in value.items()}
    if isinstance(value, list):
        return [_redact_config_value(key, item) for item in value]
    return value


def redact_config(config: dict[str, Any]) -> dict[str, Any]:
    return {str(key): _redact_config_value(str(key), value) for key, value in config.items()}


def _redacted_config() -> dict[str, Any]:
    from qdrant_memory.config import load_config

    config = load_config(hermes_home=str(_hermes_home()))
    return redact_config(dict(config))


_WATCHER_CRON_BEGIN = "# BEGIN HERMES_QDRANT_WATCHER"
_WATCHER_CRON_END = "# END HERMES_QDRANT_WATCHER"
_WATCHER_SIGNATURE_KEYS = {
    "last_proposal_signature",
    "last_signature",
    "last_alert_signature",
    "last_alert_at",
    "last_signature_changed",
    "last_alerted",
    "last_force_alert",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _watcher_dir() -> Path:
    return _hermes_home() / "qdrant_memory" / "consolidation"


def _watcher_state_path() -> Path:
    return _watcher_dir() / "watcher_state.json"


def _watcher_log_path() -> Path:
    return _watcher_dir() / "watcher.log"


def _read_watcher_state() -> tuple[dict[str, Any], bool, str | None]:
    state_path = _watcher_state_path()
    if not state_path.exists():
        return {}, False, None
    try:
        parsed = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"error": f"failed to read watcher state: {exc}"}, True, str(exc)
    return (parsed if isinstance(parsed, dict) else {"raw": parsed}), True, None


def _write_watcher_state(state: dict[str, Any]) -> None:
    state_path = _watcher_state_path()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _append_watcher_log(event: dict[str, Any]) -> None:
    log_path = _watcher_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True) + "\n")


def _read_watcher_log_tail(limit: int = 20) -> dict[str, Any]:
    log_path = _watcher_log_path()
    events: list[Any] = []
    exists = log_path.exists()
    if exists:
        try:
            lines = log_path.read_text(encoding="utf-8").splitlines()
        except Exception as exc:
            return {"log_path": str(log_path), "log_exists": True, "count": 0, "events": [], "error": str(exc)}
        for line in lines[-max(1, int(limit or 20)) :]:
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except Exception:
                parsed = {"raw": line}
            events.append(redact_config(parsed) if isinstance(parsed, dict) else parsed)
    return {"log_path": str(log_path), "log_exists": exists, "count": len(events), "events": events}


def _read_user_crontab() -> str:
    result = subprocess.run(["crontab", "-l"], capture_output=True, text=True, check=False)
    if result.returncode == 0:
        return result.stdout
    if result.returncode == 1:
        return ""
    raise RuntimeError((result.stderr or "failed to read crontab").strip())


def _write_user_crontab(text: str) -> None:
    result = subprocess.run(["crontab", "-"], input=text, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "failed to write crontab").strip())


def _extract_managed_cron_block(crontab_text: str) -> tuple[str | None, str]:
    lines = crontab_text.splitlines(keepends=True)
    begin_index: int | None = None
    for index, line in enumerate(lines):
        if line.strip() == _WATCHER_CRON_BEGIN:
            begin_index = index
            break
    if begin_index is None:
        return None, crontab_text
    end_index: int | None = None
    for index in range(begin_index + 1, len(lines)):
        if lines[index].strip() == _WATCHER_CRON_END:
            end_index = index
            break
    if end_index is None:
        raise CliUsageError("managed watcher crontab block is missing its END sentinel")
    block = "".join(lines[begin_index : end_index + 1]).rstrip("\n")
    remaining = "".join(lines[:begin_index] + lines[end_index + 1 :])
    return block, remaining


def _watcher_schedule_status() -> dict[str, Any]:
    try:
        crontab_text = _read_user_crontab()
    except Exception as exc:
        return {"installed": False, "error": str(exc)}
    block, _ = _extract_managed_cron_block(crontab_text)
    return {"installed": block is not None, "block": block or ""}


def _validate_cron_schedule(schedule: str) -> str:
    text = str(schedule or "").strip()
    if "\n" in text or "\r" in text:
        raise CliUsageError("schedule must be one line")
    parts = text.split()
    if len(parts) != 5:
        raise CliUsageError("schedule must contain exactly five cron fields")
    return " ".join(parts)


def _validate_cron_component(value: Any, *, label: str) -> str:
    text = str(value)
    if any(delimiter in text for delimiter in ("\r", "\n", "%")):
        raise CliUsageError(f"{label} contains a character that is unsafe in cron")
    return text


def _resolve_hermes_cli() -> str:
    resolved = shutil.which("hermes")
    if not resolved:
        raise CliUsageError("Hermes CLI executable was not found on PATH; watcher install was not changed")
    absolute = _validate_cron_component(os.path.abspath(resolved), label="resolved Hermes CLI path")
    if not os.path.isfile(absolute) or not os.access(absolute, os.X_OK):
        raise CliUsageError(f"resolved Hermes CLI is not an existing executable: {absolute}")
    return absolute


def _watcher_run_command(args: Namespace) -> str:
    parts = [
        _resolve_hermes_cli(),
        "qdrant",
        "watcher",
        "run",
        "--scope",
        args.scope,
        "--max-points",
        str(args.max_points),
        "--max-groups",
        str(args.max_groups),
        "--reconsolidation-max-candidates",
        str(args.reconsolidation_max_candidates),
    ]
    if not getattr(args, "include_reconsolidation", True):
        parts.append("--no-include-reconsolidation")
    if getattr(args, "scan_window", "fixed") != "fixed":
        parts.extend(["--scan-window", args.scan_window])
    if getattr(args, "autonomy_mode", "report-only") != "report-only":
        parts.extend(["--autonomy-mode", args.autonomy_mode])
        parts.extend(["--max-auto-actions", str(getattr(args, "max_auto_actions", 10))])
        parts.extend(["--quarantine-days", str(getattr(args, "quarantine_days", 30))])
    parts.append("--json")
    return " ".join(shlex.quote(str(part)) for part in parts)


def _managed_cron_block(args: Namespace, *, command: str | None = None) -> str:
    schedule = _validate_cron_schedule(args.schedule)
    log_path = _validate_cron_component(_watcher_log_path(), label="watcher log path")
    command = command if command is not None else _watcher_run_command(args)
    return "\n".join(
        [
            _WATCHER_CRON_BEGIN,
            f"# schedule: {schedule}",
            f"{schedule} {command} >> {shlex.quote(str(log_path))} 2>&1",
            _WATCHER_CRON_END,
        ]
    )


def _install_watcher(args: Namespace) -> dict[str, Any]:
    command = _watcher_run_command(args)
    new_block = _managed_cron_block(args, command=command)
    crontab_text = _read_user_crontab()
    existing_block, remaining = _extract_managed_cron_block(crontab_text)
    changed = existing_block != new_block
    if existing_block and changed and not getattr(args, "approve", False):
        raise CliUsageError("--approve is required to replace an existing managed watcher entry")
    if changed:
        prefix = remaining.rstrip("\n")
        updated = (prefix + "\n" if prefix else "") + new_block + "\n"
        _write_user_crontab(updated)
    state, _, _ = _read_watcher_state()
    if state.get("error"):
        state = {}
    timestamp = _now_iso()
    state.update(
        {
            "installed": True,
            "schedule": _validate_cron_schedule(args.schedule),
            "command": command,
            "installed_at": timestamp,
            "updated_at": timestamp,
        }
    )
    _write_watcher_state(state)
    return {
        "installed": True,
        "changed": changed,
        "schedule": state["schedule"],
        "command": state["command"],
        "state_path": str(_watcher_state_path()),
        "log_path": str(_watcher_log_path()),
    }


def _uninstall_watcher(args: Namespace) -> dict[str, Any]:
    if not getattr(args, "approve", False):
        raise CliUsageError("--approve is required to uninstall the managed watcher entry")
    crontab_text = _read_user_crontab()
    existing_block, remaining = _extract_managed_cron_block(crontab_text)
    changed = existing_block is not None
    if changed:
        _write_user_crontab(remaining.rstrip("\n") + ("\n" if remaining.strip() else ""))
    state, _, _ = _read_watcher_state()
    if state.get("error"):
        state = {}
    timestamp = _now_iso()
    state.update({"installed": False, "uninstalled_at": timestamp, "updated_at": timestamp})
    _write_watcher_state(state)
    return {"installed": False, "changed": changed, "state_path": str(_watcher_state_path()), "log_path": str(_watcher_log_path())}


def _inspect_watcher_state_payload() -> dict[str, Any]:
    state, exists, error = _read_watcher_state()
    payload = {"state_path": str(_watcher_state_path()), "state_exists": exists, "state": redact_config(state)}
    if error:
        payload["error"] = error
    return payload


def _reset_watcher_signature(args: Namespace) -> dict[str, Any]:
    if not getattr(args, "approve", False):
        raise CliUsageError("--approve is required to reset watcher signatures")
    state, exists, _ = _read_watcher_state()
    if state.get("error"):
        state = {}
    removed = sorted(key for key in _WATCHER_SIGNATURE_KEYS if key in state)
    for key in removed:
        state.pop(key, None)
    state["signature_reset_at"] = _now_iso()
    _write_watcher_state(state)
    return {"reset": True, "removed_keys": removed, "state_exists_before": exists, "state_path": str(_watcher_state_path())}


def _proposal_signature(report: dict[str, Any]) -> str:
    """Compatibility wrapper for the shared watcher signature helper."""
    return proposal_signature(report.get("proposals"))


def _watcher_scan_offsets() -> dict[str, Any]:
    """Start cursors for a rotating-window run, from the persisted watcher state."""
    from qdrant_memory.config import load_config

    state, _, _ = _read_watcher_state()
    if state.get("error"):
        state = {}
    try:
        config = load_config(hermes_home=str(_hermes_home()))
        names = {
            "memory": str(config.get("collection_name") or ""),
            "learning": str(config.get("learning_collection_name") or ""),
        }
    except Exception:
        names = {}
    return scan_offsets_from_state(state.get("scan_window"), names)


def _guarded_auto_policy_from_args(args: Namespace) -> GuardedAutoPolicy:
    return GuardedAutoPolicy(
        mode=str(getattr(args, "autonomy_mode", "report-only") or "report-only"),
        max_actions=int(getattr(args, "max_auto_actions", 10) or 10),
        quarantine_days=int(getattr(args, "quarantine_days", 30) or 30),
    )


_WINDOW_HOLDING_ERRORS = frozenset({"backup_failed", "missing_report_id"})


def _run_backup_retention(provider: Any, summary: dict[str, Any]) -> None:
    """Prune the watcher's old full backups after a guarded-auto night (never on report-only).

    The result goes into the run summary (``backup_retention``, printed to watcher.log) and
    the log event; a failure is a run error (it alerts) but never holds the scan cursor.
    """
    prune = getattr(provider, "guarded_auto_prune_backups", None)
    if not callable(prune):
        return
    try:
        result = prune()
        retention: dict[str, Any] = result if isinstance(result, dict) else {"deleted": [], "error": "invalid result"}
    except Exception as exc:
        retention = {"deleted": [], "error": f"{type(exc).__name__}"}
    summary["backup_retention"] = retention
    if retention.get("error") or retention.get("errors"):
        summary.setdefault("errors", []).append({"code": "backup_retention_failed"})


def _record_watcher_run(args: Namespace, report: dict[str, Any]) -> None:
    if getattr(args, "qdrant_subcommand", None) != "watcher" or getattr(args, "watcher_subcommand", None) != "run":
        return
    state, _, _ = _read_watcher_state()
    if state.get("error"):
        state = {}
    proposals = report.get("proposals")
    proposal_list = proposals if isinstance(proposals, list) else []
    shared_state = watcher_state_fields(
        proposals=proposal_list,
        counts=report.get("summary"),
        artifact=report.get("artifact"),
    )
    signature = shared_state["last_proposal_signature"]
    previous_signature = state.get("last_proposal_signature")
    signature_changed = previous_signature != signature
    force_alert = bool(getattr(args, "force_alert", False))
    alerted = bool(signature_changed or force_alert)
    timestamp = _now_iso()
    guarded_auto = report.get("guarded_auto") if isinstance(report.get("guarded_auto"), dict) else {}
    guarded_auto_applied = len(guarded_auto.get("applied", []) or []) if guarded_auto else 0
    guarded_auto_errors = len(guarded_auto.get("errors", []) or []) if guarded_auto else 0
    guarded_auto_would_apply = len(guarded_auto.get("would_apply", []) or []) if guarded_auto else 0
    rotating = isinstance(report.get("scan_window"), dict) and report["scan_window"].get("mode") == "rotating"
    # A night whose guarded-auto actions could not be attempted at all (the pre-mutation
    # backup failed) keeps its cursor, so the same window is retried the next night instead
    # of waiting a whole cycle. Per-proposal refusals do not hold it: they would recur.
    held = next((str(error.get("code")) for error in guarded_auto.get("errors", []) or []
                 if isinstance(error, dict) and error.get("code") in _WINDOW_HOLDING_ERRORS), "") if guarded_auto else ""
    if rotating:
        # Every rotating window differs, so the signature changes nightly; a clean window
        # (no proposals) carries nothing to review and does not page the notifier.
        alerted = bool((signature_changed and proposal_list) or force_alert)
        if held:
            state["scan_window_held"] = {"reason": held, "at": timestamp, "report_id": report.get("report_id")}
        else:
            state["scan_window"] = next_scan_window_state(state.get("scan_window"), report["scan_window"])
            state.pop("scan_window_held", None)
        state["last_scan_window"] = {
            label: {
                key: entry.get(key)
                for key in ("collection_name", "scanned", "reached_end")
            }
            for label, entry in report["scan_window"].items()
            if isinstance(entry, dict)
        }
    if guarded_auto_applied or guarded_auto_errors:
        alerted = True
    state.update(
        {
            "last_run_at": timestamp,
            "last_report_id": report.get("report_id"),
            "last_scope": report.get("scope") or getattr(args, "scope", None),
            "last_proposal_count": len(proposal_list),
            "last_signature_changed": signature_changed,
            "last_alerted": alerted,
            "last_force_alert": force_alert,
            "last_guarded_auto_mode": guarded_auto.get("mode") if guarded_auto else getattr(args, "autonomy_mode", "report-only"),
            "last_guarded_auto_applied_count": guarded_auto_applied,
            "last_guarded_auto_error_count": guarded_auto_errors,
            "last_guarded_auto_would_apply_count": guarded_auto_would_apply,
            **shared_state,
            "updated_at": timestamp,
        }
    )
    if alerted:
        state["last_alert_signature"] = signature
        state["last_alert_at"] = timestamp
    _write_watcher_state(state)
    _append_watcher_log(
        {
            "event": "watcher_run",
            "timestamp": timestamp,
            "report_id": report.get("report_id"),
            "scope": report.get("scope") or getattr(args, "scope", None),
            "proposal_count": len(proposal_list),
            "signature_changed": signature_changed,
            "force_alert": force_alert,
            "alerted": alerted,
            "guarded_auto_mode": guarded_auto.get("mode") if guarded_auto else getattr(args, "autonomy_mode", "report-only"),
            "guarded_auto_applied_count": guarded_auto_applied,
            "guarded_auto_error_count": guarded_auto_errors,
            "guarded_auto_would_apply_count": guarded_auto_would_apply,
            **({"scan_window": state["last_scan_window"]} if rotating else {}),
            **({"scan_window_held": held} if rotating and held else {}),
            **({"backup_retention_deleted": list(guarded_auto["backup_retention"].get("deleted") or [])}
               if isinstance(guarded_auto.get("backup_retention"), dict) else {}),
        }
    )


def _watcher_status_payload(*, verbose: bool = False) -> dict[str, Any]:
    state, exists, error = _read_watcher_state()
    payload: dict[str, Any] = {
        "configured": True,
        "state_path": str(_watcher_state_path()),
        "state_exists": exists,
        "state": redact_config(state),
    }
    if error:
        payload["state_error"] = error
    if verbose:
        payload["log_path"] = str(_watcher_log_path())
        payload["schedule"] = _watcher_schedule_status()
        payload["recent_log_events"] = _read_watcher_log_tail(5).get("events", [])
    return payload


def _configured_artifact_dir(config: dict[str, Any], hermes_home: Path) -> Path:
    configured = str(config.get("consolidation_artifact_dir") or "").strip()
    return Path(configured).expanduser() if configured else hermes_home / "qdrant_memory" / "consolidation"


def _safe_report_path(config: dict[str, Any], hermes_home: Path, report_id: str) -> Path:
    safe_id = _safe_artifact_id(report_id, "report_id")
    root = _configured_artifact_dir(config, hermes_home).resolve()
    path = (root / f"report-{safe_id}.json").resolve()
    if path.parent != root:
        raise CliUsageError("invalid report_id path")
    return path


def _load_report_artifact(config: dict[str, Any], hermes_home: Path, report_id: str) -> dict[str, Any]:
    path = _safe_report_path(config, hermes_home, report_id)
    if not path.exists() or not path.is_file():
        raise CliUsageError(f"consolidation report not found: {_safe_artifact_id(report_id, 'report_id')}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CliUsageError(f"failed to read consolidation report: {exc}") from exc
    if not isinstance(data, dict):
        raise CliUsageError("invalid consolidation report")
    return data


def _report_proposal_count(report: dict[str, Any]) -> int:
    proposals = report.get("proposals")
    if isinstance(proposals, list):
        return len(proposals)
    artifact_raw = report.get("artifact")
    artifact = artifact_raw if isinstance(artifact_raw, dict) else {}
    try:
        return int(artifact.get("proposal_count", 0))
    except Exception:
        return 0


def _report_summary_item(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    return {
        "report_id": str(report.get("report_id") or path.stem.removeprefix("report-")),
        "created_at": report.get("created_at"),
        "scope": report.get("scope"),
        "proposal_count": _report_proposal_count(report),
        "summary": report.get("summary") if isinstance(report.get("summary"), dict) else {},
        "path": str(path),
    }


def _list_report_artifacts(config: dict[str, Any], hermes_home: Path, *, limit: int = 20) -> dict[str, Any]:
    root = _configured_artifact_dir(config, hermes_home)
    reports: list[dict[str, Any]] = []
    if root.exists() and root.is_dir():
        for path in root.glob("report-*.json"):
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    reports.append(_report_summary_item(path, data))
            except Exception:
                continue
    reports.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    max_reports = max(1, int(limit or 20))
    return {
        "artifact_root": str(root),
        "count": len(reports),
        "reports": reports[:max_reports],
        "truncated": len(reports) > max_reports,
    }


def _json_flag(args: Namespace) -> bool:
    return bool(getattr(args, "json", False))


def _one_line(value: Any, *, max_chars: int = 220) -> str:
    text = " ".join(str(value if value is not None else "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _plural(count: Any, singular: str, plural: str | None = None) -> str:
    try:
        return singular if int(count) == 1 else (plural or f"{singular}s")
    except Exception:
        return plural or f"{singular}s"


def _safe_scalar(value: Any) -> str:
    if isinstance(value, (dict, list, tuple)):
        try:
            return _one_line(json.dumps(value, sort_keys=True, default=str), max_chars=220)
        except Exception:
            return _one_line(value)
    return _one_line(value)


def _ordered_collections(collections: Any) -> list[tuple[str, dict[str, Any]]]:
    if not isinstance(collections, dict):
        return []
    order = {"memory": 0, "learning": 1}
    items: list[tuple[str, dict[str, Any]]] = []
    for scope, details in collections.items():
        if isinstance(details, dict):
            items.append((str(scope), details))
    return sorted(items, key=lambda item: (order.get(item[0], 99), item[0]))


def _collection_count_line(scope: str, details: dict[str, Any], *, indent: str = "") -> str:
    count = details.get("count")
    try:
        count_text = str(int(count))
    except Exception:
        count_text = "unknown"
    line = f"{indent}{scope}: {count_text} {_plural(count, 'point')}"
    sha = details.get("sha256")
    if sha:
        line += f" sha256: {_one_line(sha, max_chars=80)}"
    return line


def _format_export_summary(payload: dict[str, Any]) -> str:
    lines = [f"Exported {payload.get('scope')} collection"]
    if payload.get("collection_name"):
        lines.append(f"collection: {payload.get('collection_name')}")
    lines.append(f"path: {payload.get('path')}")
    lines.append(f"count: {payload.get('count')}")
    if payload.get("sha256"):
        lines.append(f"sha256: {payload.get('sha256')}")
    return "\n".join(lines)


def _format_backup_create_summary(payload: dict[str, Any]) -> str:
    lines = ["Created backup:", f"backup_id: {payload.get('backup_id')}", f"scope: {payload.get('scope')}"]
    if payload.get("backup_dir"):
        lines.append(f"path: {payload.get('backup_dir')}")
    for scope, details in _ordered_collections(payload.get("collections")):
        lines.append(_collection_count_line(scope, details))
    return "\n".join(lines)


def _format_backup_list_summary(payload: dict[str, Any]) -> str:
    backups = payload.get("backups") if isinstance(payload.get("backups"), list) else []
    lines = [f"Backups: {payload.get('count', len(backups))}", f"backup_root: {payload.get('backup_root')}"]
    for index, backup in enumerate(backups[:20], start=1):
        if not isinstance(backup, dict):
            continue
        line = f"{index}. {backup.get('backup_id')} scope={backup.get('scope')}"
        if backup.get("backup_dir"):
            line += f" path={backup.get('backup_dir')}"
        lines.append(line)
        for scope, details in _ordered_collections(backup.get("collections")):
            lines.append(_collection_count_line(scope, details, indent="   "))
    if len(backups) > 20:
        lines.append(f"... {len(backups) - 20} more backups not shown")
    return "\n".join(lines)


def _format_backup_inspect_summary(payload: dict[str, Any]) -> str:
    lines = [f"Backup: {payload.get('backup_id')}", f"scope: {payload.get('scope')}"]
    if payload.get("backup_dir"):
        lines.append(f"path: {payload.get('backup_dir')}")
    if "checksum_ok" in payload:
        lines.append(f"checksum_ok: {payload.get('checksum_ok')}")
    for scope, details in _ordered_collections(payload.get("collections")):
        lines.append(_collection_count_line(scope, details))
    return "\n".join(lines)


def _format_restore_summary(payload: dict[str, Any]) -> str:
    mode = "dry-run" if payload.get("dry_run", True) else "applied"
    lines = [f"Restore {mode}: {payload.get('backup_id')}"]
    if "validated" in payload:
        lines.append(f"validated: {payload.get('validated')}")
    if payload.get("pre_restore_backup_id"):
        lines.append(f"pre_restore_backup_id: {payload.get('pre_restore_backup_id')}")
    for scope, details in _ordered_collections(payload.get("collections")):
        parts = [
            f"total={details.get('total')}",
            f"same={details.get('same')}",
            f"changed={details.get('changed')}",
            f"missing={details.get('missing')}",
            f"would_upsert={details.get('would_upsert')}",
        ]
        if not payload.get("dry_run", True) or details.get("upserted"):
            parts.append(f"upserted={details.get('upserted')}")
        lines.append(f"{scope}: " + " ".join(parts))
    return "\n".join(lines)


def _print_payload(payload: dict[str, Any], args: Namespace, stdout, formatter: Callable[[dict[str, Any]], str]) -> None:
    if _json_flag(args):
        print(json.dumps(payload, sort_keys=True), file=stdout)
    else:
        print(formatter(payload), file=stdout)


def _local_service_error_message(exc: RuntimeError) -> str:
    message = str(exc)
    http_match = re.search(r"\bQdrant HTTP\s+([0-9]{3})\b", message)
    if http_match:
        return f"Qdrant service request failed (HTTP {http_match.group(1)})"
    if "qdrant" in message.lower():
        return "Qdrant service request failed"
    return "Local qdrant command failed"


def _local_config() -> tuple[Path, dict[str, Any]]:
    from qdrant_memory.config import load_config

    hermes_home = _hermes_home()
    return hermes_home, load_config(hermes_home=str(hermes_home))


def _redact_for_output(value: Any) -> Any:
    from qdrant_memory.consolidation import redact_secrets

    return redact_secrets(value)


def _collection_name_for_cli_scope(config: dict[str, Any], scope: str) -> str:
    if scope == "memory":
        return str(config.get("collection_name") or "hermes_memory")
    if scope == "learning":
        return str(config.get("learning_collection_name") or "hermes_learnings")
    raise CliUsageError("collection must be one of: memory, learning")


def _point_vector(point: dict[str, Any]) -> Any:
    if "vector" in point:
        return point.get("vector")
    if "vectors" in point:
        return point.get("vectors")
    return None


def _point_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    keys = ("source_type", "created_at", "updated_at", "importance", "confidence", "learning_type", "file_path", "source", "session_id", "tags")
    return {key: payload.get(key) for key in keys if payload.get(key) not in (None, "")}


def _point_snippet(payload: dict[str, Any]) -> str:
    text = payload.get("text") or payload.get("lesson") or ""
    return _one_line(_redact_for_output(text), max_chars=180) if text else ""


def _build_point_payload(raw_point: dict[str, Any] | None, *, point_id: str, collection: str, collection_name: str, include_payload: bool, include_vector: bool) -> dict[str, Any]:
    result: dict[str, Any] = {
        "found": raw_point is not None,
        "point_id": point_id,
        "collection": collection,
        "collection_name": collection_name,
        "payload_included": bool(include_payload),
        "vector_included": bool(include_vector),
    }
    if raw_point is None:
        return result
    payload_raw = raw_point.get("payload") if isinstance(raw_point.get("payload"), dict) else {}
    payload = _redact_for_output(payload_raw)
    payload = payload if isinstance(payload, dict) else {}
    result["metadata"] = _point_metadata(payload)
    if include_payload:
        snippet = _point_snippet(payload)
        if snippet:
            result["snippet"] = snippet
        result["payload"] = payload
    if include_vector:
        vector = _point_vector(raw_point)
        if vector is not None:
            result["vector"] = vector
    return result


def _execute_inspection_command(args: Namespace, stdout) -> int | None:
    subcommand = getattr(args, "qdrant_subcommand", None)
    if subcommand not in {"show", "reports", "proposals"}:
        return None

    hermes_home, config = _local_config()
    if subcommand == "show":
        from qdrant_memory.backup import qdrant_client_from_config
        from qdrant_memory.sources import retrieve_point

        point_id = _non_empty(getattr(args, "point_id", ""), "point_id")
        collection = str(getattr(args, "collection", ""))
        collection_name = _collection_name_for_cli_scope(config, collection)
        include_vector = bool(getattr(args, "include_vector", False))
        qdrant = qdrant_client_from_config(config)
        raw_point = retrieve_point(qdrant, collection_name, point_id, with_payload=True, with_vector=include_vector)
        payload = _build_point_payload(
            raw_point,
            point_id=point_id,
            collection=collection,
            collection_name=collection_name,
            include_payload=bool(getattr(args, "include_payload", False)),
            include_vector=include_vector,
        )
        _print_payload(payload, args, stdout, _format_point_summary)
        return 0

    if subcommand == "reports":
        reports_subcommand = getattr(args, "reports_subcommand", None)
        if reports_subcommand == "list":
            payload = _list_report_artifacts(config, hermes_home, limit=int(getattr(args, "limit", 20) or 20))
            payload = _redact_for_output(payload)
            _print_payload(payload if isinstance(payload, dict) else {}, args, stdout, _format_reports_list_summary)
            return 0
        if reports_subcommand == "show":
            report_id = _safe_artifact_id(getattr(args, "report_id", ""), "report_id")
            report = _load_report_artifact(config, hermes_home, report_id)
            payload = _redact_for_output(report)
            _print_payload(payload if isinstance(payload, dict) else {}, args, stdout, _format_report_show_summary)
            return 0
        raise CliUsageError("unsupported qdrant reports command")

    if subcommand == "proposals":
        proposals_subcommand = getattr(args, "proposals_subcommand", None)
        if proposals_subcommand == "show":
            from qdrant_memory.consolidation import expected_action_for_proposal, find_proposal

            report_id = _safe_artifact_id(getattr(args, "report_id", ""), "report_id")
            proposal_id = _safe_artifact_id(getattr(args, "proposal_id", ""), "proposal_id")
            report = _load_report_artifact(config, hermes_home, report_id)
            try:
                proposal = find_proposal(report, proposal_id)
            except KeyError as exc:
                raise CliUsageError(f"proposal_id not found: {proposal_id}") from exc
            proposal = _redact_for_output(proposal)
            proposal = proposal if isinstance(proposal, dict) else {}
            payload = {
                "report_id": report_id,
                "proposal_id": proposal_id,
                "expected_action": expected_action_for_proposal(str(proposal.get("proposal_type") or "")),
                "proposal": proposal,
            }
            _print_payload(payload, args, stdout, _format_proposal_show_summary)
            return 0
        raise CliUsageError("unsupported qdrant proposals command")

    return None


def _execute_backup_export_restore_command(args: Namespace, stdout) -> int | None:
    subcommand = getattr(args, "qdrant_subcommand", None)
    if subcommand not in {"export", "backup", "restore"}:
        return None

    from qdrant_memory.backup import (
        create_backup,
        export_collection,
        inspect_backup,
        list_backups,
        qdrant_client_from_config,
        restore_backup,
    )

    hermes_home, config = _local_config()
    if subcommand == "export":
        qdrant = qdrant_client_from_config(config)
        payload = export_collection(qdrant, config, scope=str(getattr(args, "export_scope", "")), out_file=getattr(args, "out", ""), overwrite=bool(getattr(args, "overwrite", False)))
        _print_payload(payload, args, stdout, _format_export_summary)
        return 0

    if subcommand == "backup":
        backup_subcommand = getattr(args, "backup_subcommand", None)
        if backup_subcommand == "create":
            qdrant = qdrant_client_from_config(config)
            payload = create_backup(qdrant, config, hermes_home=hermes_home, scope=str(getattr(args, "scope", "both")))
            _print_payload(payload, args, stdout, _format_backup_create_summary)
            return 0
        if backup_subcommand == "list":
            payload = list_backups(config, hermes_home=hermes_home)
            _print_payload(payload, args, stdout, _format_backup_list_summary)
            return 0
        if backup_subcommand == "inspect":
            payload = inspect_backup(str(getattr(args, "backup_id", "")), config, hermes_home=hermes_home)
            _print_payload(payload, args, stdout, _format_backup_inspect_summary)
            return 0
        raise CliUsageError("unsupported qdrant backup command")

    if subcommand == "restore":
        _require_live_approval(args)
        qdrant = qdrant_client_from_config(config)
        payload = restore_backup(
            qdrant,
            config,
            hermes_home=hermes_home,
            backup_id=str(getattr(args, "backup_id", "")),
            dry_run=bool(getattr(args, "dry_run", True)),
            backup_first=bool(getattr(args, "backup_first", False)),
        )
        _print_payload(payload, args, stdout, _format_restore_summary)
        return 0

    return None


def _doctor_check(name: str, ok: bool, summary: str, *, critical: bool = True, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "ok": bool(ok),
        "critical": bool(critical),
        "summary": summary,
        "details": details or {},
    }


def _plugin_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_simple_yaml(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = line.split(":", 1)
        data[key.strip()] = value.strip().strip('"').strip("'")
    return data


def _plugin_discovery_check(plugin_root: Path | None = None) -> dict[str, Any]:
    plugin_root = plugin_root or _plugin_root()
    cli_path = plugin_root / "cli.py"
    metadata_path = plugin_root / "plugin.yaml"
    package_path = plugin_root / "qdrant_memory" / "cli_core.py"
    missing = [str(path) for path in (cli_path, metadata_path, package_path) if not path.exists()]
    metadata: dict[str, str] = {}
    if metadata_path.exists():
        try:
            metadata = _read_simple_yaml(metadata_path)
        except Exception:
            metadata = {}
    ok = not missing and metadata.get("name") == "qdrant" and metadata.get("category") == "memory"
    summary = "plugin CLI and memory-provider metadata are discoverable" if ok else "plugin CLI discovery files or metadata are invalid"
    return _doctor_check(
        "plugin_discovery",
        ok,
        summary,
        details={
            "plugin_root": str(plugin_root),
            "cli_path": str(cli_path),
            "metadata_path": str(metadata_path),
            "missing": missing,
            "metadata_name": metadata.get("name"),
            "metadata_category": metadata.get("category"),
        },
    )


def _first_match(pattern: str, text: str) -> str:
    match = re.search(pattern, text, flags=re.MULTILINE)
    return match.group(1) if match else ""


def _metadata_version_check(plugin_root: Path | None = None) -> dict[str, Any]:
    plugin_root = plugin_root or _plugin_root()
    metadata_path = plugin_root / "plugin.yaml"
    release_notes_path = plugin_root / "RELEASE_NOTES.md"
    changelog_path = plugin_root / "CHANGELOG.md"
    details: dict[str, Any] = {
        "plugin_yaml": str(metadata_path),
        "release_notes": str(release_notes_path),
        "changelog": str(changelog_path),
    }
    try:
        metadata_version = _read_simple_yaml(metadata_path).get("version", "")
        release_version = _first_match(r"Release Notes:\s*v([0-9]+\.[0-9]+\.[0-9]+)", release_notes_path.read_text(encoding="utf-8"))
        changelog_version = _first_match(r"^## \[([0-9]+\.[0-9]+\.[0-9]+)\]", changelog_path.read_text(encoding="utf-8"))
        details.update(
            {
                "plugin_version": metadata_version,
                "release_notes_version": release_version,
                "changelog_version": changelog_version,
            }
        )
        ok = bool(metadata_version) and metadata_version == release_version == changelog_version
        summary = f"metadata version {metadata_version} matches release docs" if ok else "plugin metadata version does not match release docs"
    except Exception as exc:
        ok = False
        summary = f"failed to read metadata/release docs: {exc}"
    return _doctor_check("metadata_version", ok, summary, details=details)


def _artifact_dir_from_config(config: dict[str, Any], hermes_home: Path) -> Path:
    configured = str(config.get("consolidation_artifact_dir") or "").strip()
    return Path(configured).expanduser() if configured else hermes_home / "qdrant_memory" / "consolidation"


def _watcher_artifacts_check(config: dict[str, Any]) -> dict[str, Any]:
    hermes_home = _hermes_home()
    watcher = _watcher_status_payload()
    state = watcher.get("state") if isinstance(watcher.get("state"), dict) else {}
    state_ok = not (watcher.get("state_exists") and isinstance(state, dict) and state.get("error"))
    artifact_dir = _artifact_dir_from_config(config, hermes_home)
    writable = False
    readable = False
    error = ""
    try:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        readable = os.access(artifact_dir, os.R_OK | os.X_OK)
        with tempfile.NamedTemporaryFile(prefix=".doctor-", suffix=".tmp", dir=artifact_dir, delete=True) as handle:
            handle.write(b"ok")
            handle.flush()
        writable = True
    except Exception as exc:
        error = str(exc)
    ok = bool(state_ok and readable and writable)
    summary = "watcher state is readable and artifact directory is writable" if ok else "watcher state or artifact directory is not usable"
    return _doctor_check(
        "watcher_artifacts",
        ok,
        summary,
        details={
            "state_path": watcher.get("state_path"),
            "state_exists": watcher.get("state_exists"),
            "artifact_dir": str(artifact_dir),
            "artifact_dir_readable": readable,
            "artifact_dir_writable": writable,
            "error": error,
        },
    )


def _config_redaction_check(config: dict[str, Any]) -> dict[str, Any]:
    markers = {
        "api_key": "MARKER_DOCTOR_API",
        "nested": "MARKER_DOCTOR_NESTED",
        "user": "MARKER_DOCTOR_USER",
        "password": "MARKER_DOCTOR_PASSWORD",
        "query": "MARKER_DOCTOR_QUERY",
        "fragment": "MARKER_DOCTOR_FRAGMENT",
    }
    sample = {
        "qdrant_api_key": markers["api_key"],
        "nested": {"access_token": markers["nested"]},
        "embedding_url": f"https://{markers['user']}:{markers['password']}@example.invalid/v1?api_key={markers['query']}#access_token={markers['fragment']}",
    }
    sample_redacted = redact_config(sample)
    sample_text = json.dumps(sample_redacted, sort_keys=True)
    redacted_config = redact_config(dict(config))
    leaked = [marker for marker in markers.values() if marker in sample_text]
    ok = not leaked and "@example.invalid" in sample_text and "<redacted>" in sample_text
    summary = "API-key fields and credentialed URLs are redacted" if ok else "config redaction self-test leaked sensitive markers"
    return _doctor_check(
        "config_redaction",
        ok,
        summary,
        details={
            "redacted_config_keys": sorted(redacted_config),
            "redacted_config_preview": {
                "qdrant_url": redacted_config.get("qdrant_url"),
                "embedding_url": redacted_config.get("embedding_url"),
                "qdrant_api_key": redacted_config.get("qdrant_api_key"),
                "embedding_api_key": redacted_config.get("embedding_api_key"),
            },
            "leaked_markers": leaked,
            "self_test_passed": ok,
        },
    )


def _provider_status(provider_factory: Callable[[], Any]) -> tuple[dict[str, Any], str]:
    provider = provider_factory()
    raw = provider.handle_tool_call("qdrant_memory_status", {})
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise RuntimeError("qdrant_memory_status did not return a JSON object")
    return parsed, raw


def _status_bool(status: dict[str, Any], key: str) -> bool:
    return bool(status.get(key))


def _status_check(name: str, ok: bool, summary_ok: str, summary_fail: str, *, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return _doctor_check(name, ok, summary_ok if ok else summary_fail, details=details)


def _collection_vector_size_check(status: dict[str, Any]) -> dict[str, Any]:
    configured = status.get("vector_size")
    memory_size = status.get("collection_vector_size")
    learning_size = status.get("learning_collection_vector_size")
    memory_ok = memory_size == configured
    learning_ok = learning_size == configured
    ok = bool(memory_ok and learning_ok)
    if memory_size is None or learning_size is None:
        ok = False
    return _doctor_check(
        "collection_vector_size",
        ok,
        "collection vector sizes match configured embedding size" if ok else "collection vector sizes do not match configured embedding size",
        details={
            "configured_vector_size": configured,
            "collection_vector_size": memory_size,
            "learning_collection_vector_size": learning_size,
            "collection_name": status.get("collection_name"),
            "learning_collection_name": status.get("learning_collection_name"),
        },
    )


def _session_recall_check(config: dict[str, Any], hermes_home: Path) -> dict[str, Any]:
    """Warn when the session-window index silently stops following state.db.

    Non-critical: a stale recall index degrades recall, it does not break the plugin.
    """
    from qdrant_memory.session_recall import RecallSettings, build_session_recall, lag_warnings

    name = "session_recall_lag"
    if not config.get("session_recall_enabled", True):
        return _doctor_check(name, True, "session recall is disabled", critical=False)
    try:
        settings = RecallSettings.from_config(config, str(hermes_home))
        if not Path(settings.state_db).is_file():
            return _doctor_check(name, False, "state.db not found; session recall has nothing to index", critical=False,
                                 details={"state_db": settings.state_db})
        lag = build_session_recall(config, str(hermes_home)).lag()
    except Exception as exc:
        return _doctor_check(name, False, f"session recall lag unavailable ({type(exc).__name__})", critical=False)
    warnings = lag_warnings(lag, int(config.get("session_recall_lag_warn_messages", 500)))
    summary = "; ".join(warnings) if warnings else (
        f"session recall index follows state.db (lag {lag['messages']} messages, {lag['seconds']} s)"
    )
    return _doctor_check(name, not warnings, summary, critical=False,
                         details={"collection": settings.collection, "index_lag": lag})


def build_doctor_report(provider_factory: Callable[[], Any]) -> dict[str, Any]:
    from qdrant_memory.config import load_config

    try:
        config = load_config(hermes_home=str(_hermes_home()))
    except ValueError as exc:
        # The plugin refuses a configuration whose memory and learning collections
        # coincide. Doctor is the tool an operator runs when the plugin will not
        # start, so it has to be able to report that refusal instead of dying with
        # the same traceback and telling them nothing.
        checks = [
            _plugin_discovery_check(),
            _doctor_check(
                "config_invariants",
                False,
                f"configuration refused: {exc}",
                details={"error": type(exc).__name__},
            ),
        ]
        return {
            "ok": False,
            "summary": {
                "total_checks": len(checks),
                "passed": len([check for check in checks if check.get("ok")]),
                "failed_critical": len([check for check in checks if check.get("critical") and not check.get("ok")]),
            },
            "checks": checks,
        }
    checks: list[dict[str, Any]] = [
        _plugin_discovery_check(),
        _metadata_version_check(),
        _watcher_artifacts_check(config),
        _config_redaction_check(config),
        _session_recall_check(config, _hermes_home()),
    ]
    status: dict[str, Any] = {}
    try:
        status, _raw_status = _provider_status(provider_factory)
        checks.extend(
            [
                _status_check(
                    "active_provider",
                    status.get("provider") == "qdrant" and _status_bool(status, "active"),
                    "active qdrant memory provider is initialized",
                    "qdrant memory provider is not active",
                    details={"provider": status.get("provider"), "active": status.get("active")},
                ),
                _status_check(
                    "qdrant_reachable",
                    _status_bool(status, "qdrant_ok"),
                    "Qdrant endpoint is reachable",
                    "Qdrant endpoint is not reachable",
                    details={"qdrant_url": redact_config({"qdrant_url": status.get("qdrant_url", "")}).get("qdrant_url")},
                ),
                _status_check(
                    "embedding_reachable",
                    _status_bool(status, "embedding_ok"),
                    "embedding endpoint is reachable",
                    "embedding endpoint is not reachable",
                    details={
                        "embedding_url": redact_config({"embedding_url": status.get("embedding_url", "")}).get("embedding_url"),
                        "embedding_model": status.get("embedding_model"),
                    },
                ),
                _collection_vector_size_check(status),
                _status_check(
                    "memory_collection",
                    _status_bool(status, "collection_exists"),
                    "memory collection exists",
                    "memory collection does not exist",
                    details={"collection_name": status.get("collection_name")},
                ),
                _status_check(
                    "learning_collection",
                    _status_bool(status, "learning_collection_exists"),
                    "learning collection exists",
                    "learning collection does not exist",
                    details={"learning_collection_name": status.get("learning_collection_name")},
                ),
            ]
        )
    except Exception as exc:
        checks.append(
            _doctor_check(
                "active_provider",
                False,
                "failed to construct or query qdrant memory provider",
                details={"provider_error": type(exc).__name__},
            )
        )
        checks.extend(
            [
                _doctor_check("qdrant_reachable", False, "provider status unavailable"),
                _doctor_check("embedding_reachable", False, "provider status unavailable"),
                _doctor_check("collection_vector_size", False, "provider status unavailable"),
                _doctor_check("memory_collection", False, "provider status unavailable"),
                _doctor_check("learning_collection", False, "provider status unavailable"),
            ]
        )
    failed_critical = [check for check in checks if check.get("critical") and not check.get("ok")]
    ok = not failed_critical
    return {
        "ok": ok,
        "summary": {
            "total_checks": len(checks),
            "passed": len([check for check in checks if check.get("ok")]),
            "failed_critical": len(failed_critical),
        },
        "checks": checks,
    }


def _format_config_summary(payload: dict[str, Any]) -> str:
    lines = ["Qdrant memory configuration"]
    for key in sorted(payload):
        lines.append(f"{key}: {_safe_scalar(payload.get(key))}")
    return "\n".join(lines)


def _format_watcher_status_summary(payload: dict[str, Any]) -> str:
    lines = ["Watcher state"]
    lines.append(f"configured: {payload.get('configured')}")
    lines.append(f"state_exists: {payload.get('state_exists')}")
    lines.append(f"state_path: {payload.get('state_path')}")
    if payload.get("log_path"):
        lines.append(f"log_path: {payload.get('log_path')}")
    schedule = payload.get("schedule") if isinstance(payload.get("schedule"), dict) else {}
    if schedule:
        lines.append(f"installed: {schedule.get('installed')}")
        if schedule.get("error"):
            lines.append(f"schedule_error: {_one_line(schedule.get('error'))}")
    state = payload.get("state") if isinstance(payload.get("state"), dict) else {}
    if state.get("last_report_id"):
        lines.append(f"last_report_id: {state.get('last_report_id')}")
    if state.get("last_proposal_signature"):
        lines.append(f"last_proposal_signature: {state.get('last_proposal_signature')}")
    if state.get("error"):
        lines.append(f"state_error: {_one_line(state.get('error'))}")
    events = payload.get("recent_log_events") if isinstance(payload.get("recent_log_events"), list) else []
    if events:
        lines.append(f"recent_log_events: {len(events)}")
    return "\n".join(lines)


def _format_watcher_logs_summary(payload: dict[str, Any]) -> str:
    lines = [f"Watcher log events: {payload.get('count', 0)}", f"log_path: {payload.get('log_path')}"]
    if not payload.get("log_exists"):
        lines.append("log_exists: False")
    events = payload.get("events") if isinstance(payload.get("events"), list) else []
    for index, event in enumerate(events, start=1):
        if isinstance(event, dict):
            summary = event.get("event") or event.get("report_id") or event
            lines.append(f"{index}. {_safe_scalar(summary)}")
    if payload.get("error"):
        lines.append(f"error: {_one_line(payload.get('error'))}")
    return "\n".join(lines)


def _format_watcher_inspect_summary(payload: dict[str, Any]) -> str:
    lines = ["Watcher state inspect", f"state_exists: {payload.get('state_exists')}", f"state_path: {payload.get('state_path')}"]
    state = payload.get("state") if isinstance(payload.get("state"), dict) else {}
    for key in sorted(state):
        lines.append(f"{key}: {_safe_scalar(state.get(key))}")
    if payload.get("error"):
        lines.append(f"error: {_one_line(payload.get('error'))}")
    return "\n".join(lines)


def _format_watcher_install_summary(payload: dict[str, Any]) -> str:
    action = "installed" if payload.get("installed") else "uninstalled"
    lines = [f"Watcher {action}: changed={payload.get('changed')}"]
    if payload.get("schedule"):
        lines.append(f"schedule: {payload.get('schedule')}")
    if payload.get("state_path"):
        lines.append(f"state_path: {payload.get('state_path')}")
    if payload.get("log_path"):
        lines.append(f"log_path: {payload.get('log_path')}")
    return "\n".join(lines)


def _format_watcher_reset_summary(payload: dict[str, Any]) -> str:
    removed = payload.get("removed_keys") if isinstance(payload.get("removed_keys"), list) else []
    lines = [f"Watcher signature reset: {payload.get('reset')}", f"removed_keys: {', '.join(str(key) for key in removed)}"]
    if payload.get("state_path"):
        lines.append(f"state_path: {payload.get('state_path')}")
    return "\n".join(lines)


def _format_point_summary(payload: dict[str, Any]) -> str:
    found = bool(payload.get("found"))
    point_id = payload.get("point_id") or "<unknown>"
    lines = [f"Point: {point_id}" if found else f"Point not found: {point_id}"]
    lines.append(f"collection: {payload.get('collection')} ({payload.get('collection_name')})")
    lines.append(f"payload_included: {payload.get('payload_included')}")
    lines.append(f"vector_included: {payload.get('vector_included')}")
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    for key in ("source_type", "created_at", "updated_at", "importance", "confidence", "learning_type", "file_path", "session_id"):
        if metadata.get(key) not in (None, ""):
            lines.append(f"{key}: {_safe_scalar(metadata.get(key))}")
    if payload.get("snippet"):
        lines.append(f"snippet: {_one_line(payload.get('snippet'), max_chars=180)}")
    vector = payload.get("vector")
    if isinstance(vector, list):
        lines.append(f"vector_size: {len(vector)}")
    elif isinstance(vector, dict):
        lines.append(f"vector_names: {', '.join(sorted(str(key) for key in vector))}")
    payload_data = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
    if payload_data:
        lines.append("payload:")
        for key in sorted(payload_data)[:20]:
            lines.append(f"  {key}: {_safe_scalar(payload_data.get(key))}")
        if len(payload_data) > 20:
            lines.append(f"  ... {len(payload_data) - 20} more payload fields not shown")
    return "\n".join(lines)


def _format_inspect_summary(payload: dict[str, Any]) -> str:
    found = bool(payload.get("found", True))
    point_id = payload.get("point_id") or "<unknown>"
    lines = [f"Point: {point_id}" if found else f"Point not found: {point_id}"]
    if payload.get("collection") or payload.get("collection_name"):
        lines.append(f"collection: {payload.get('collection')} ({payload.get('collection_name')})")
    source_raw = payload.get("source")
    source: dict[str, Any] = source_raw if isinstance(source_raw, dict) else {}
    for key in (
        "memory_kind",
        "source_uri",
        "source_type",
        "derivation_type",
        "canonical",
        "stale",
        "requires_review",
        "fact_status",
        "observed_at",
        "valid_from",
        "valid_until",
    ):
        if source.get(key) not in (None, "", [], {}):
            lines.append(f"{key}: {_safe_scalar(source.get(key))}")
    for key in ("supersedes", "superseded_by", "invalidated_by"):
        raw_values = source.get(key)
        values = raw_values if isinstance(raw_values, list) else []
        if values:
            lines.append(f"{key}: {len(values)}")
    lineage = source if source.get("lineage_schema_version") else {}
    for key in ("lineage_schema_version", "lineage_role", "lineage_operation",
                "file_version_id", "current_version_id", "lineage_entity_id",
                "source_deleted", "lineage_history_complete", "upstream_count"):
        if lineage.get(key) not in (None, "", [], {}):
            lines.append(f"{key}: {_safe_scalar(lineage.get(key))}")
    upstream_ids = lineage.get("upstream_point_ids") if isinstance(lineage.get("upstream_point_ids"), list) else []
    if upstream_ids:
        lines.append(f"upstream_point_ids: {len(upstream_ids)}")
        for upstream_id in upstream_ids[:5]:
            lines.append(f"  - {_safe_scalar(upstream_id)}")
    derived = source.get("derived_from") if isinstance(source.get("derived_from"), list) else []
    if derived:
        lines.append(f"derived_from: {len(derived)}")
    if payload.get("snippet"):
        lines.append(f"snippet: {_one_line(payload.get('snippet'), max_chars=220)}")
    lines.extend(_session_origin_lines(payload))
    return "\n".join(lines)


def _session_origin_lines(payload: dict[str, Any]) -> list[str]:
    """Human lines for a disclosed ``session_origin`` (inspect, trace); none without one."""
    origin = payload.get("session_origin")
    if not isinstance(origin, dict):
        return []
    lines = [f"session_origin: {_safe_scalar(origin.get('producer'))} captured in "
             f"{_safe_scalar(origin.get('captured_session_id'))} ({_safe_scalar(origin.get('citation_status'))})"]
    if origin.get("valid") is False:
        lines.append(f"  invalid: {_one_line(origin.get('invalid_reason'))}")
    citations = origin.get("citations") if isinstance(origin.get("citations"), list) else []
    for citation in citations[:8]:
        if isinstance(citation, dict):
            span = (f"{citation.get('first_msg_id')}..{citation.get('last_msg_id')}" if "first_msg_id" in citation
                    else f"after {citation.get('after_msg_id')}")
            lines.append(f"  - {_safe_scalar(citation.get('session_id'))} {span} {_safe_scalar(citation.get('basis'))} "
                         f"now={_safe_scalar(citation.get('current_status'))}")
    return lines


def _format_origin_check_summary(payload: dict[str, Any]) -> str:
    lines = [f"Origin check: {payload.get('collection')} ({payload.get('collection_name')}), read-only"]
    if payload.get("collection_missing"):
        lines.append("collection missing; nothing to check")
        return "\n".join(lines)
    lines.append(f"points: {payload.get('points_checked', 0)}  citations: {payload.get('citations_checked', 0)}")
    counts = payload.get("counts") if isinstance(payload.get("counts"), dict) else {}
    point_ids = payload.get("point_ids") if isinstance(payload.get("point_ids"), dict) else {}
    if not counts:
        lines.append("no citations on this page")
    for status, count in counts.items():
        ids = point_ids.get(status) if isinstance(point_ids.get(status), list) else []
        shown = ", ".join(_safe_scalar(pid) for pid in ids[:5]) + (", ..." if len(ids) > 5 else "")
        lines.append(f"{status}: {count}" + (f"  [{shown}]" if shown else ""))
    uncited = payload.get("uncited_counts") if isinstance(payload.get("uncited_counts"), dict) else {}
    for status, count in uncited.items():
        lines.append(f"no citation ({status}): {count}")
    if payload.get("invalid_count"):
        lines.append(f"invalid session_origin: {payload.get('invalid_count')}")
    if payload.get("next_offset"):
        lines.append(f"more pages: --offset {payload.get('next_offset')}")
    lines.append("expired is host retention, not a retraction; nothing was changed.")
    return "\n".join(lines)


def _format_trace_summary(payload: dict[str, Any]) -> str:
    point_id = payload.get("point_id") or "<unknown>"
    lines = [f"Trace: {point_id}"]
    if payload.get("direction"):
        lines.append(f"direction: {payload.get('direction')}")
    for key in ("fact_status", "observed_at", "valid_from", "valid_until"):
        if payload.get(key) not in (None, "", [], {}):
            lines.append(f"{key}: {_safe_scalar(payload.get(key))}")
    lineage = payload.get("lineage") if isinstance(payload.get("lineage"), dict) else {}
    for key in ("lineage_role", "lineage_operation", "file_version_id",
                "current_version_id", "lineage_entity_id", "upstream_count"):
        if lineage.get(key) not in (None, "", [], {}):
            lines.append(f"{key}: {_safe_scalar(lineage.get(key))}")
    supersession_raw = payload.get("supersession")
    supersession: dict[str, Any] = supersession_raw if isinstance(supersession_raw, dict) else {}
    for key in ("supersedes", "superseded_by", "invalidated_by"):
        raw_links = supersession.get(key)
        links = raw_links if isinstance(raw_links, list) else []
        if links:
            lines.append(f"{key}: {len(links)}")
            for link in links[:5]:
                if isinstance(link, dict):
                    status = link.get("status") or "unknown"
                    fact_status = f" fact_status={_safe_scalar(link.get('fact_status'))}" if link.get("fact_status") else ""
                    lines.append(f"  - {_safe_scalar(link.get('point_id') or '<unknown>')} status={_safe_scalar(status)}{fact_status}")
    upstream = payload.get("upstream") if isinstance(payload.get("upstream"), list) else []
    if "upstream" in payload:
        lines.append(f"upstream: {len(upstream)}")
        for edge in upstream[:10]:
            if isinstance(edge, dict):
                source_uri = edge.get("source_uri") or edge.get("point_id") or "<unknown>"
                status = edge.get("status") or "unknown"
                relation = f" relation={_safe_scalar(edge.get('relation_type'))}" if edge.get("relation_type") else ""
                lines.append(f"  - {_safe_scalar(source_uri)} status={_safe_scalar(status)}{relation}")
    downstream = payload.get("downstream") if isinstance(payload.get("downstream"), dict) else None
    if downstream is not None:
        lines.append(f"downstream: {downstream.get('status', 'unknown')}")
        if downstream.get("message"):
            lines.append(f"downstream_message: {_one_line(downstream.get('message'))}")
    lines.extend(_session_origin_lines(payload))
    return "\n".join(lines)


def _format_expand_summary(payload: dict[str, Any]) -> str:
    point_id = payload.get("point_id") or "<unknown>"
    lines = [f"Expansion: {point_id}"]
    for key in ("mode", "status", "source_uri", "fallback", "reason"):
        if payload.get(key) not in (None, "", [], {}):
            lines.append(f"{key}: {_safe_scalar(payload.get(key))}")
    if payload.get("truncated") is not None:
        lines.append(f"truncated: {payload.get('truncated')}")
    text = str(payload.get("text") or "")
    if text:
        lines.append("text:")
        lines.append(text)
    elif payload.get("message"):
        lines.append(f"message: {_one_line(payload.get('message'))}")
    return "\n".join(lines)


def _format_source_status_summary(payload: dict[str, Any]) -> str:
    point_id = payload.get("point_id") or "<unknown>"
    lines = [f"Source status: {point_id}"]
    for key in ("status", "source_uri", "exists", "changed", "reason"):
        if payload.get(key) not in (None, "", [], {}):
            lines.append(f"{key}: {_safe_scalar(payload.get(key))}")
    if payload.get("message"):
        lines.append(f"message: {_one_line(payload.get('message'))}")
    return "\n".join(lines)


def _format_graph_search_summary(payload: dict[str, Any]) -> str:
    results = payload.get("results") or []
    lines = [f"Graph search: {len(results)} result(s)"]
    for idx, item in enumerate(results[:10], 1):
        score = item.get("final_score", 0.0)
        dist = item.get("graph_distance", 0)
        point_id = item.get("point_id", "?")
        text = _one_line(item.get("text", ""))[:80]
        lines.append(f"  {idx}. [score={score:.3f} dist={dist}] {point_id}: {text}")
    debug = payload.get("debug")
    if isinstance(debug, dict):
        stages = debug.get("stages", {})
        caps = debug.get("hard_caps_hit", {})
        warnings = debug.get("warnings", [])
        if stages:
            lines.append(f"  stages: {json.dumps(stages, sort_keys=True)[:200]}")
        if any(caps.values()):
            lines.append(f"  hard_caps_hit: {json.dumps(caps, sort_keys=True)}")
        if warnings:
            lines.append(f"  warnings: {', '.join(str(w) for w in warnings[:5])}")
    return "\n".join(lines)


def _bool_line(value: Any) -> str:
    return str(bool(value)).lower()


def _format_context_summary(payload: dict[str, Any]) -> str:
    lines = [f"Context template: {payload.get('template') or '<unknown>'}"]
    if payload.get("topic"):
        lines.append(f"topic: {_safe_scalar(payload.get('topic'))}")
    lines.append(f"recipe: {payload.get('recipe_name') or payload.get('template') or '<unknown>'}")
    lines.append(f"read_only: {_bool_line(payload.get('read_only', True))}")
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    point_ids = summary.get("point_ids") if isinstance(summary.get("point_ids"), list) else []
    source_uris = summary.get("source_uris") if isinstance(summary.get("source_uris"), list) else []
    lines.append(f"result_count: {summary.get('result_count', 0)}")
    if point_ids:
        lines.append("point_ids: " + ", ".join(str(item) for item in point_ids))
    if source_uris:
        lines.append("source_uris: " + ", ".join(str(item) for item in source_uris))
    flags = payload.get("status_flags") if isinstance(payload.get("status_flags"), dict) else {}
    for key in ("stale", "review_required", "disputed", "superseded"):
        lines.append(f"{key}: {_bool_line(flags.get(key, False))}")
    sections = payload.get("sections") if isinstance(payload.get("sections"), dict) else {}
    for section_name in ("source_text", "generated_summary", "extracted_assertion"):
        lines.append(f"{section_name}:")
        items = sections.get(section_name) if isinstance(sections.get(section_name), list) else []
        if not items:
            lines.append("  (none)")
            continue
        for item in items[:5]:
            if not isinstance(item, dict):
                continue
            point_id = item.get("point_id") or "<unknown>"
            source_uri = item.get("source_uri") or "<unknown>"
            lines.append(f"  - point_id={_safe_scalar(point_id)} source_uri={_safe_scalar(source_uri)}")
            text = _one_line(item.get("text") or "", max_chars=180)
            if text:
                lines.append(f"    text: {text}")
        if len(items) > 5:
            lines.append(f"  ... {len(items) - 5} more items not shown")
    return "\n".join(lines)


def _format_reports_list_summary(payload: dict[str, Any]) -> str:
    reports = payload.get("reports") if isinstance(payload.get("reports"), list) else []
    lines = [f"Reports: {payload.get('count', len(reports))}", f"artifact_root: {payload.get('artifact_root')}"]
    for index, report in enumerate(reports, start=1):
        if not isinstance(report, dict):
            continue
        line = f"{index}. {report.get('report_id')} proposals={report.get('proposal_count')} scope={report.get('scope')}"
        if report.get("created_at"):
            line += f" created_at={report.get('created_at')}"
        lines.append(line)
        summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
        for key in sorted(summary):
            lines.append(f"   {key}: {summary.get(key)}")
    if payload.get("truncated"):
        lines.append("... additional reports not shown")
    return "\n".join(lines)


def _format_report_show_summary(payload: dict[str, Any]) -> str:
    lines = [f"Report: {payload.get('report_id')}"]
    if payload.get("created_at"):
        lines.append(f"created_at: {payload.get('created_at')}")
    if payload.get("scope"):
        lines.append(f"scope: {payload.get('scope')}")
    lines.append(f"proposal_count: {_proposal_count(payload)}")
    artifact = payload.get("artifact") if isinstance(payload.get("artifact"), dict) else {}
    if artifact.get("path"):
        lines.append(f"artifact: {artifact.get('path')}")
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    for key in sorted(summary):
        lines.append(f"{key}: {summary.get(key)}")
    proposals = payload.get("proposals") if isinstance(payload.get("proposals"), list) else []
    for index, proposal in enumerate(proposals[:20], start=1):
        if not isinstance(proposal, dict):
            continue
        lines.append(
            f"{index}. {proposal.get('proposal_id')} [{proposal.get('proposal_type')}] action={proposal.get('suggested_action')} affected={len(proposal.get('affected_ids') or [])}"
        )
    if len(proposals) > 20:
        lines.append(f"... {len(proposals) - 20} more proposals not shown")
    return "\n".join(lines)


def _format_proposal_show_summary(payload: dict[str, Any]) -> str:
    proposal = payload.get("proposal") if isinstance(payload.get("proposal"), dict) else {}
    affected = proposal.get("affected_ids") if isinstance(proposal.get("affected_ids"), list) else []
    lines = [f"Proposal: {payload.get('proposal_id')}", f"report_id: {payload.get('report_id')}"]
    lines.append(f"type: {proposal.get('proposal_type')}")
    lines.append(f"expected_action: {payload.get('expected_action')}")
    lines.append(f"suggested_action: {proposal.get('suggested_action')}")
    lines.append(f"risk: {proposal.get('risk')}")
    lines.append(f"confidence: {_format_score(proposal.get('confidence'))}")
    lines.append(f"affected_ids: {', '.join(str(item) for item in affected)}")
    evidence = proposal.get("evidence") if isinstance(proposal.get("evidence"), list) else []
    for item in evidence[:10]:
        if isinstance(item, dict):
            lines.append(f"evidence: {_safe_scalar(item)}")
    if len(evidence) > 10:
        lines.append(f"... {len(evidence) - 10} more evidence items not shown")
    return "\n".join(lines)


def _format_doctor_summary(report: dict[str, Any]) -> str:
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    total = summary.get("total_checks", 0)
    passed = summary.get("passed", 0)
    failed = summary.get("failed_critical", 0)
    if failed:
        lines = [f"Diagnostics: {passed}/{total} checks passed, {failed} critical failed"]
    else:
        lines = [f"Diagnostics: {passed}/{total} checks passed"]
    checks = report.get("checks") if isinstance(report.get("checks"), list) else []
    for check in checks:
        if not isinstance(check, dict):
            continue
        ok = bool(check.get("ok"))
        critical = bool(check.get("critical", True))
        marker = "OK" if ok else ("FAIL" if critical else "WARN")
        lines.append(f"[{marker}] {check.get('name')}: {_one_line(check.get('summary'))}")
    return "\n".join(lines)


def _format_status_summary(payload: dict[str, Any]) -> str:
    active = "active" if payload.get("active") else "inactive"
    lines = [f"Qdrant memory provider: {active}"]
    qdrant_marker = "OK" if payload.get("qdrant_ok") else "WARN"
    qdrant_text = "reachable" if payload.get("qdrant_ok") else "unavailable"
    lines.append(f"[{qdrant_marker}] qdrant: {qdrant_text}")
    embedding_marker = "OK" if payload.get("embedding_ok") else "WARN"
    embedding_text = "reachable" if payload.get("embedding_ok") else "unavailable"
    lines.append(f"[{embedding_marker}] embeddings: {embedding_text}")
    if payload.get("collection_name"):
        count = payload.get("point_count")
        count_text = "unknown" if count is None else str(count)
        lines.append(f"memory: {count_text} (collection: {payload.get('collection_name')})")
    if payload.get("learning_collection_name"):
        count = payload.get("learning_point_count")
        count_text = "unknown" if count is None else str(count)
        lines.append(f"learnings: {count_text} (collection: {payload.get('learning_collection_name')})")
    return "\n".join(lines)


def _format_score(value: Any) -> str:
    try:
        return f"{float(value):.3f}"
    except Exception:
        return _one_line(value, max_chars=40)


def _format_result_list(payload: dict[str, Any], *, label: str, plural_label: str | None = None) -> str:
    results = payload.get("results") if isinstance(payload.get("results"), list) else []
    count = payload.get("count", len(results))
    noun = label if count == 1 else (plural_label or f"{label}s")
    lines = [f"Found {count} {noun}"]
    for index, item in enumerate(results[:10], start=1):
        if not isinstance(item, dict):
            continue
        item_id = item.get("id") or "<unknown>"
        score = _format_score(item.get("score")) if "score" in item else ""
        text = _one_line(item.get("text") or item.get("lesson") or "", max_chars=180)
        prefix = f"{index}. {item_id}"
        if score:
            prefix += f" score={score}"
        if item.get("learning_type"):
            prefix += f" [{item.get('learning_type')}]"
        lines.append(f"{prefix} {text}".rstrip())
    if len(results) > 10:
        lines.append(f"... {len(results) - 10} more results not shown")
    return "\n".join(lines)


def _store_cite_arg(args: Namespace) -> dict[str, Any] | None:
    """``store --cite FIRST:LAST --session-id SID [--cite-quote]`` as the tool's ``cite``."""
    raw = getattr(args, "cite", None)
    session_id = getattr(args, "session_id", None)
    quote = bool(getattr(args, "cite_quote", False))
    if raw is None:
        if session_id is not None or quote:
            raise CliUsageError("--session-id and --cite-quote need --cite FIRST:LAST")
        return None
    match = re.fullmatch(r"\s*(\d+)\s*:\s*(\d+)\s*", str(raw))
    if not match or int(match.group(1)) < 1 or int(match.group(1)) > int(match.group(2)):
        raise CliUsageError("--cite must be FIRST:LAST with message ids 1 <= FIRST <= LAST")
    if not str(session_id or "").strip():
        raise CliUsageError("--cite needs --session-id (the CLI has no current session)")
    cite: dict[str, Any] = {"session_id": str(session_id).strip(), "first_msg_id": int(match.group(1)),
                            "last_msg_id": int(match.group(2))}
    if quote:
        cite["quote"] = True
    return cite


def _format_store_summary(payload: dict[str, Any], *, learning: bool = False) -> str:
    label = "learning" if learning else "memory"
    item_id = payload.get("id") or "<unknown>"
    if payload.get("saved"):
        lines = [f"Saved {label}: {item_id}"]
    elif payload.get("dry_run", False):
        lines = [f"{label.capitalize()} store dry-run: {item_id}"]
        if payload.get("would_store") is not None:
            lines.append(f"would_store: {str(bool(payload.get('would_store'))).lower()}")
    elif payload.get("duplicate_found"):
        lines = [f"{label.capitalize()} not saved: duplicate found"]
    else:
        lines = [f"{label.capitalize()} not saved"]
    if payload.get("source_type"):
        lines.append(f"source_type: {payload.get('source_type')}")
    if payload.get("collection_name"):
        lines.append(f"collection: {payload.get('collection_name')}")
    if payload.get("duplicate_preview") is not None:
        lines.append(f"duplicate_preview: {str(bool(payload.get('duplicate_preview'))).lower()}")
    if payload.get("duplicate_found") is not None:
        lines.append(f"duplicate_found: {str(bool(payload.get('duplicate_found'))).lower()}")
    duplicate = payload.get("duplicate") if isinstance(payload.get("duplicate"), dict) else None
    if duplicate:
        if duplicate.get("id"):
            lines.append(f"duplicate_id: {duplicate.get('id')}")
        try:
            lines.append(f"duplicate_score: {float(duplicate.get('score', 0.0)):.3f}")
        except Exception:
            pass
    origin = payload.get("session_origin") if isinstance(payload.get("session_origin"), dict) else None
    if origin:
        lines.append(f"session_origin.citation_status: {_safe_scalar(origin.get('citation_status'))}")
        citation = origin.get("citation") if isinstance(origin.get("citation"), dict) else None
        if citation:
            span = (f"{citation.get('first_msg_id')}..{citation.get('last_msg_id')}" if "first_msg_id" in citation
                    else f"after {citation.get('after_msg_id')}")
            lines.append(f"session_origin.citation: {_safe_scalar(citation.get('session_id'))} {span} "
                         f"{_safe_scalar(citation.get('basis'))}")
            if citation.get("span_sha256"):
                lines.append(f"session_origin.span_sha256: {_safe_scalar(citation.get('span_sha256'))}")
    return "\n".join(lines)


def _format_index_summary(payload: dict[str, Any]) -> str:
    mode = (
        "refused" if payload.get("refused")
        else "partial failure" if payload.get("partial_failure")
        else "dry-run" if payload.get("dry_run", True)
        else "applied"
    )
    lines = [f"Index {mode}: files={payload.get('files_indexed', 0)}/{payload.get('files_seen', 0)} chunks_prepared={payload.get('chunks_prepared', 0)}"]
    if payload.get("refused"):
        lines.append("refused: true")
    if payload.get("partial_failure"):
        lines.append("partial_failure: true")
    if payload.get("chunks_upserted"):
        lines.append(f"chunks_upserted: {payload.get('chunks_upserted')}")
    if payload.get("stale_count"):
        lines.append(f"stale_chunks: {payload.get('stale_count')} delete_mode={payload.get('delete_mode')}")
    if payload.get("lineage_mode") and payload.get("lineage_mode") != "off":
        lines.append(f"lineage_mode: {_safe_scalar(payload.get('lineage_mode'))}")
        coverage = payload.get("lineage_coverage") if isinstance(payload.get("lineage_coverage"), dict) else {}
        if coverage:
            lines.append(
                "lineage_coverage: "
                f"eligible={coverage.get('eligible_files', 0)}/{coverage.get('selected_files', 0)} files "
                f"captured={coverage.get('captured_files', 0)} "
                f"legacy_blocked={coverage.get('legacy_blocked_files', 0)}"
            )
        for key in ("lineage_entity_ids", "lineage_edge_ids", "lineage_point_ids",
                    "lineage_existing_ids", "lineage_repair_ids",
                    "lineage_acknowledged_ids", "lineage_read_back_ids"):
            values = payload.get(key) if isinstance(payload.get(key), list) else []
            if values:
                lines.append(f"{key}: {len(values)}")
    blocked = payload.get("lineage_blocked_files") if isinstance(payload.get("lineage_blocked_files"), list) else []
    for item in blocked:
        if isinstance(item, dict):
            lines.append(
                f"blocked: {_safe_scalar(item.get('file_path'))} "
                f"reason={_safe_scalar(item.get('lineage_blocked_reason'))}"
            )
    foreign = payload.get("foreign_scope_chunks") if isinstance(payload.get("foreign_scope_chunks"), list) else []
    for item in foreign:
        if isinstance(item, dict):
            count = item.get("count")
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                chunk_ids = item.get("chunk_ids") if isinstance(item.get("chunk_ids"), list) else []
                count = len(chunk_ids)
            lines.append(f"foreign_scope_chunks: {_safe_scalar(item.get('file_path'))} count={count}")
    if payload.get("errors"):
        lines.append(f"errors: {len(payload.get('errors') or [])}")
    return "\n".join(lines)


def _format_forget_summary(payload: dict[str, Any]) -> str:
    ids = payload.get("ids") if isinstance(payload.get("ids"), list) else []
    if payload.get("dry_run", True):
        return f"Forget dry-run: {len(ids)} explicit {_plural(len(ids), 'id')}"
    return f"Forgot memories: deleted={payload.get('deleted', 0)}"


def _proposal_count(payload: dict[str, Any]) -> int:
    proposals = payload.get("proposals")
    if isinstance(proposals, list):
        return len(proposals)
    if isinstance(payload.get("artifact"), dict) and payload["artifact"].get("proposal_count") is not None:
        try:
            return int(payload["artifact"].get("proposal_count"))
        except Exception:
            return 0
    if payload.get("proposal_count") is not None:
        try:
            return int(payload.get("proposal_count"))
        except Exception:
            return 0
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    total = 0
    for value in summary.values():
        try:
            total += int(value)
        except Exception:
            pass
    return total


def _format_consolidate_summary(payload: dict[str, Any]) -> str:
    count = _proposal_count(payload)
    guarded_auto = payload.get("guarded_auto") if isinstance(payload.get("guarded_auto"), dict) else {}
    guarded_auto_applied = len(guarded_auto.get("applied", []) or []) if guarded_auto else 0
    guarded_auto_errors = len(guarded_auto.get("errors", []) or []) if guarded_auto else 0
    if guarded_auto:
        mode = guarded_auto.get("mode", "report-only")
        lines = [
            f"Consolidation watcher ({mode}): {count} {_plural(count, 'proposal')}, "
            f"guarded-auto applied={guarded_auto_applied}, errors={guarded_auto_errors}"
        ]
    else:
        lines = [f"Report-only consolidation: {count} {_plural(count, 'proposal')}"]
    if payload.get("report_id"):
        lines.append(f"report_id: {payload.get('report_id')}")
    if payload.get("scope"):
        lines.append(f"scope: {payload.get('scope')}")
    if payload.get("persisted") is not None:
        lines.append(f"persisted: {payload.get('persisted')}")
    artifact = payload.get("artifact") if isinstance(payload.get("artifact"), dict) else {}
    if artifact.get("path"):
        lines.append(f"artifact: {artifact.get('path')}")
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    for key in sorted(summary):
        lines.append(f"{key}: {summary.get(key)}")
    return "\n".join(lines)


def _format_apply_summary(payload: dict[str, Any]) -> str:
    affected = payload.get("affected_ids") if isinstance(payload.get("affected_ids"), list) else []
    if not affected and isinstance(payload.get("delete_ids"), list):
        affected = payload.get("delete_ids")
    mode = "dry-run" if payload.get("dry_run", True) else "applied"
    lines = [f"Apply {mode}: action={payload.get('action')} proposal={payload.get('proposal_id')} affected={len(affected)}"]
    if payload.get("report_id"):
        lines.append(f"report_id: {payload.get('report_id')}")
    if payload.get("application_id"):
        lines.append(f"application_id: {payload.get('application_id')}")
    if payload.get("pre_apply_backup_id"):
        lines.append(f"pre_apply_backup_id: {payload.get('pre_apply_backup_id')}")
    return "\n".join(lines)


def _format_generic_summary(payload: Any, args: Namespace, tool_name: str = "") -> str:
    subcommand = getattr(args, "qdrant_subcommand", None) or tool_name or "command"
    if isinstance(payload, dict):
        keys = ", ".join(sorted(str(key) for key in payload.keys())[:12])
        return f"{subcommand}: completed" + (f" ({keys})" if keys else "")
    return f"{subcommand}: completed"


def _format_human_payload(payload: Any, args: Namespace, tool_name: str) -> str:
    if not isinstance(payload, dict):
        return _format_generic_summary(payload, args, tool_name)
    if tool_name == "qdrant_memory_status":
        return _format_status_summary(payload)
    if tool_name == "qdrant_memory_search":
        return _format_result_list(payload, label="memory", plural_label="memories")
    if tool_name == "qdrant_memory_context":
        return _format_context_summary(payload)
    if tool_name == "qdrant_memory_inspect":
        return _format_inspect_summary(payload)
    if tool_name == "qdrant_memory_trace":
        return _format_trace_summary(payload)
    if tool_name == "qdrant_memory_origin_check":
        return _format_origin_check_summary(payload)
    if tool_name == "qdrant_memory_expand":
        return _format_expand_summary(payload)
    if tool_name == "qdrant_memory_source_status":
        return _format_source_status_summary(payload)
    if tool_name == "qdrant_memory_graph_search":
        return _format_graph_search_summary(payload)
    if tool_name == "qdrant_learning_search":
        return _format_result_list(payload, label="learning", plural_label="learnings")
    if tool_name == "qdrant_memory_store":
        return _format_store_summary(payload)
    if tool_name == "qdrant_learning_store":
        return _format_store_summary(payload, learning=True)
    if tool_name == "qdrant_memory_index":
        return _format_index_summary(payload)
    if tool_name == "qdrant_memory_forget":
        return _format_forget_summary(payload)
    if tool_name == "qdrant_memory_consolidate":
        return _format_consolidate_summary(payload)
    if tool_name == "qdrant_memory_consolidation_apply":
        return _format_apply_summary(payload)
    return _format_generic_summary(payload, args, tool_name)


def _provider_error_message(payload: Any) -> str:
    if isinstance(payload, dict):
        message = payload.get("message")
        if not message:
            error = payload.get("error")
            message = error if error is not True else "Provider returned an error"
        return _one_line(message or "Provider returned an error")
    return "Provider returned an error"


def _print_cli_error(message: str, args: Namespace, stderr) -> None:
    if _json_flag(args):
        print(json.dumps({"error": True, "message": message}, sort_keys=True), file=stderr)
    else:
        print(f"Error: {message}", file=stderr)


def _execute_eval_command(args: Namespace, stdout) -> int:
    """Run the offline Phase 6A evaluator over local JSONL artifacts.

    This handler is intentionally local-only: it does not import
    :class:`QdrantMemoryProvider`, does not touch any Qdrant client,
    and never mutates memory. All input is read from disk via
    :mod:`qdrant_memory.evaluation`. Errors from the evaluator
    surface as a single-line user-facing message and a nonzero exit
    code so callers can detect failure.
    """

    cases_path = str(getattr(args, "cases", "") or "")
    runs_path = str(getattr(args, "runs", "") or "")
    if not cases_path:
        raise CliUsageError("--cases is required")
    if not runs_path:
        raise CliUsageError("--runs is required")
    top_k = int(getattr(args, "top_k", _evaluation.DEFAULT_TOP_K) or _evaluation.DEFAULT_TOP_K)
    latency_budget_ms_raw = getattr(args, "latency_budget_ms", _evaluation.DEFAULT_LATENCY_BUDGET_MS)
    if latency_budget_ms_raw is None or int(latency_budget_ms_raw) <= 0:
        latency_budget_ms: float | None = None
    else:
        latency_budget_ms = float(int(latency_budget_ms_raw))

    try:
        report = _evaluation.evaluate(
            cases_path,
            runs_path,
            top_k=top_k,
            latency_budget_ms=latency_budget_ms,
        )
    except _evaluation.EvaluationError as exc:
        # Treat every evaluator-side validation problem as a CLI
        # usage error so :func:`execute_command` prints a clean
        # single-line error envelope (JSON when --json is on) and
        # returns a nonzero exit code. The original message
        # already carries the offending line number.
        raise CliUsageError(str(exc)) from exc
    if _json_flag(args):
        print(json.dumps(report, sort_keys=True), file=stdout)
    else:
        stdout.write(_evaluation._format_human_summary(report))
    return 0


def _execute_eval_capture_command(args: Namespace, stdout, *, provider_factory: Callable[[], Any]) -> int:
    """Run the Phase 6B capture command for retrieval eval variants.

    Unlike the offline Phase 6A ``eval`` command, this command
    **constructs the provider** and contacts live local Qdrant/embeddings.
    It does so **read-only**: every retrieval call passes
    ``update_access=False`` and no mutation path is reachable. The
    command is CLI/operator-initiated only — it is not wired to
    auto-recall or cron, and it is not registered as a Hermes tool.

    The capture core (:mod:`qdrant_memory.eval_capture`) emits JSONL
    run rows whose ``packet`` shape is compatible with the Phase 6A
    evaluator. Run rows never carry raw query text; captured errors
    are sanitized to ``<redacted>`` plus a stable error kind.
    """

    from qdrant_memory import eval_capture as _eval_capture
    from qdrant_memory import evaluation as _evaluation

    cases_path = str(getattr(args, "cases", "") or "")
    runs_out_path = str(getattr(args, "runs_out", "") or "")
    if not cases_path:
        raise CliUsageError("--cases is required")
    if not runs_out_path:
        raise CliUsageError("--runs-out is required")

    variants_value = getattr(args, "variants", "all") or "all"
    try:
        variants = _eval_capture.parse_variants(variants_value)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc

    top_k = int(getattr(args, "top_k", _evaluation.DEFAULT_TOP_K) or _evaluation.DEFAULT_TOP_K)
    mode = str(getattr(args, "mode", "hybrid") or "hybrid")
    max_depth = int(getattr(args, "max_depth", 2) or 2)
    max_children = int(getattr(args, "max_children", 8) or 8)
    max_source_chars = int(getattr(args, "max_source_chars", 1200) or 1200)
    candidate_seed_top_k = int(getattr(args, "candidate_seed_top_k", 20) or 20)
    max_graph_results = int(getattr(args, "max_graph_results", 20) or 20)
    include_fact_history = bool(getattr(args, "include_fact_history", False))
    include_metadata = bool(getattr(args, "include_metadata", False))

    # Load and validate cases through the Phase 6A evaluator's own
    # loader/validators so the cases file format is identical. We use
    # the validator to ensure each case has the required fields, but
    # we do NOT run the full evaluate() here (that is the next step).
    try:
        raw_cases = _evaluation.load_jsonl(cases_path)
    except _evaluation.EvaluationError as exc:
        raise CliUsageError(str(exc)) from exc

    cases: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_cases, start=1):
        try:
            case = _evaluation._validate_case_dict(raw, line=index)
        except _evaluation.EvaluationError as exc:
            raise CliUsageError(str(exc)) from exc
        cases.append(case)

    if not cases:
        raise CliUsageError("cases file contains no valid eval cases")

    # Construct the provider. This is the key difference from Phase 6A
    # eval: capture needs the provider for live read-only retrieval.
    provider = provider_factory()

    result = _eval_capture.capture_eval_runs(
        provider,
        cases,
        variants=variants,
        top_k=top_k,
        mode=mode,
        max_depth=max_depth,
        max_children=max_children,
        max_source_chars=max_source_chars,
        candidate_seed_top_k=candidate_seed_top_k,
        max_graph_results=max_graph_results,
        include_fact_history=include_fact_history,
        include_metadata=include_metadata,
    )

    # Write the JSONL runs file.
    _eval_capture.write_runs_jsonl(runs_out_path, result["rows"])

    summary = result["summary"]
    if _json_flag(args):
        payload = {
            "runs_out": runs_out_path,
            "summary": summary,
        }
        print(json.dumps(payload, sort_keys=True), file=stdout)
    else:
        _print_eval_capture_summary(summary, runs_out_path, variants, stdout)
    return 0


def _execute_eval_gate_command(args: Namespace, stdout) -> int:
    """Run the Phase 6F shadow gate over an evaluator JSON report.

    Local-only: does not import the provider, does not touch Qdrant.
    Reads the report from disk, builds explicit thresholds, evaluates
    the gate, and prints a JSON or human summary.

    Exit code:
      * ``0`` — all checks passed (gate status = pass)
      * ``1`` — one or more checks failed (gate status = fail)
      * ``2`` — usage/input error (missing file, invalid JSON, etc.)

    Tests call :func:`evaluate_gate` directly to avoid exit-code
    handling; this wrapper is the CLI surface.
    """

    from qdrant_memory import eval_gate

    report_path = str(getattr(args, "report", "") or "")
    if not report_path:
        raise CliUsageError("--report is required")

    candidate_variant = str(
        getattr(args, "candidate_variant", eval_gate.DEFAULT_CANDIDATE_VARIANT)
        or eval_gate.DEFAULT_CANDIDATE_VARIANT,
    )

    baseline_variants_raw = getattr(args, "baseline_variants", None)
    if baseline_variants_raw:
        baseline_variants: list[str] = [str(v) for v in baseline_variants_raw if v]
    else:
        baseline_variants = list(eval_gate.DEFAULT_BASELINE_VARIANTS)

    # Build thresholds: start from preset or file, then apply CLI overrides.
    thresholds_file = getattr(args, "thresholds_file", None)
    if thresholds_file:
        try:
            thresholds = eval_gate.load_thresholds_file(str(thresholds_file))
        except eval_gate.EvalGateError as exc:
            raise CliUsageError(str(exc)) from exc
    else:
        thresholds = eval_gate.GateThresholds.auto_recall_default()

    override_map = {
        "min_case_count": getattr(args, "min_case_count", None),
        "min_scored_count": getattr(args, "min_scored_count", None),
        "max_errored_count": getattr(args, "max_errored_count", None),
        "min_candidate_hit_at_k": getattr(args, "min_candidate_hit_at_k", None),
        "min_candidate_source_hit_at_k": getattr(args, "min_candidate_source_hit_at_k", None),
        "min_hit_at_k_lift": getattr(args, "min_hit_at_k_lift", None),
        "min_source_hit_at_k_lift": getattr(args, "min_source_hit_at_k_lift", None),
        "max_exact_id_drop": getattr(args, "max_exact_id_drop", None),
        "max_wrong_memory_rate": getattr(args, "max_wrong_memory_rate", None),
        "max_wrong_memory_regression": getattr(args, "max_wrong_memory_regression", None),
        "max_latency_p95_ms": getattr(args, "max_latency_p95_ms", None),
        "min_latency_budget_pass_rate": getattr(args, "min_latency_budget_pass_rate", None),
    }
    try:
        thresholds = eval_gate.merge_threshold_overrides(thresholds, override_map)
    except eval_gate.EvalGateError as exc:
        raise CliUsageError(str(exc)) from exc

    try:
        report = eval_gate.load_report(report_path)
    except eval_gate.EvalGateError as exc:
        raise CliUsageError(str(exc)) from exc

    result = eval_gate.evaluate_gate(
        report,
        thresholds=thresholds,
        candidate_variant=candidate_variant,
        baseline_variants=baseline_variants,
    )

    if _json_flag(args):
        print(json.dumps(result, sort_keys=True), file=stdout)
    else:
        stdout.write(eval_gate.format_human_summary(result))

    return 0 if result.get("status") == "pass" else 1


def _print_eval_capture_summary(
    summary: dict[str, Any],
    runs_out_path: str,
    variants: list[str],
    stdout,
) -> None:
    """Print a compact human summary that never echoes raw query text."""

    lines: list[str] = [
        "Phase 6B eval-capture report",
        f"variants: {', '.join(variants)}",
        f"cases: {summary.get('cases', 0)}",
        f"rows: {summary.get('total_rows', 0)}",
        f"errored: {summary.get('errored_rows', 0)}",
        f"runs written to: {runs_out_path}",
    ]
    variant_counts = summary.get("variants", {})
    if variant_counts:
        lines.append("per-variant:")
        for variant_name in variants:
            counts = variant_counts.get(variant_name, {})
            if isinstance(counts, dict):
                lines.append(
                    f"  - {variant_name}: "
                    f"rows={counts.get('rows', 0)}, "
                    f"errored={counts.get('errored', 0)}"
                )
    stdout.write("\n".join(lines) + "\n")


def _format_session_recall_payload(payload: dict[str, Any], subcommand: str) -> str:
    raw_lag = payload.get("index_lag")
    lag: dict[str, Any] = raw_lag if isinstance(raw_lag, dict) else {}
    lag_line = f"index_lag: {lag.get('messages')} messages, {lag.get('seconds')} s"
    if subcommand == "index":
        lines = [
            f"Session recall index: lock {payload.get('lock')}, {payload.get('windows_upserted', 0)} windows upserted, "
            f"{payload.get('sessions_completed', 0)}/{payload.get('sessions_selected', 0)} sessions completed "
            f"in {payload.get('elapsed_s')} s",
        ]
        if payload.get("stopped"):
            lines.append(f"stopped: {payload['stopped']}")
        if payload.get("state_reset"):
            lines.append(f"cursor reset: {payload['state_reset']}")
        lines.append(lag_line)
        return "\n".join(lines)
    if subcommand == "status":
        health = payload.get("collection_health") or {}
        cursor = payload.get("cursor") or {}
        rerank = payload.get("rerank") or {}
        lines = [
            f"collection: {payload.get('collection')} (exists={health.get('exists')}, status={health.get('status')}, "
            f"vector_size={health.get('vector_size')})",
            f"windows: {payload.get('windows')}",
            f"cursor: {cursor.get('sessions_complete')}/{cursor.get('sessions_tracked')} sessions complete, "
            f"newest indexed {cursor.get('newest_indexed_time') or 'never'}"
            + (f", reset: {cursor['reset_reason']}" if cursor.get("reset_reason") else ""),
            lag_line,
            f"rerank: {payload.get('rerank_url') or 'not configured'} (reachable={rerank.get('reachable')})"
            + (f" {rerank['reason']}" if rerank.get("reason") else ""),
        ]
        lines.extend(f"[WARN] {warning}" for warning in payload.get("warnings") or [])
        return "\n".join(lines)
    lines = [f"{payload.get('count', 0)} windows (scope={payload.get('scope')}, rerank: {payload.get('rerank')})", lag_line]
    for item in payload.get("results") or []:
        lines.append(
            f"\n#{item.get('rank')} {item.get('start_time')} {item.get('session_source')} "
            f"session={item.get('session_id')} msg={item.get('first_msg_id')} "
            f"dense={item.get('dense_score')} rerank={item.get('rerank_score')}"
        )
        lines.append(str(item.get("text") or ""))
    return "\n".join(lines)


def _execute_session_recall_command(args: Namespace, stdout) -> int:
    """`session-recall index|search|status`. Only `index` writes, and only its own collection."""
    import time

    from qdrant_memory.session_recall import SessionRecallError, build_session_recall, lag_warnings

    subcommand = getattr(args, "session_recall_subcommand", "")
    try:
        hermes_home, config = _local_config()
        recall = build_session_recall(config, str(hermes_home), embedding_url=str(getattr(args, "embedding_url", "") or ""))
        if subcommand == "index":
            last = [time.monotonic()]

            def progress(report: dict[str, Any]) -> None:
                if time.monotonic() - last[0] >= 10.0:
                    last[0] = time.monotonic()
                    print(f"session-recall: {report['windows_upserted']} windows, "
                          f"{report['sessions_completed']}/{report['sessions_selected']} sessions", file=sys.stderr)

            payload = recall.run(
                full=bool(args.full), max_seconds=args.max_seconds, lock_timeout=float(args.lock_timeout),
                batch=int(args.batch), progress=progress,
            )
            payload["index_lag"] = recall.lag()
        elif subcommand == "search":
            chain = recall.chain(args.session_id) if args.session_id else []
            payload = recall.search(
                args.query, scope=args.scope, chain=chain, top_k=args.top_k,
                after=args.after, before=args.before, sources=args.source,
            )
            payload["index_lag"] = recall.lag(chain=chain)
        else:
            payload = recall.status()
            payload["rerank_url"] = _redact_credentialed_url(str(payload.get("rerank_url") or ""))
            payload["warnings"] = lag_warnings(payload["index_lag"], int(config.get("session_recall_lag_warn_messages", 500)))
    except (SessionRecallError, ValueError) as exc:
        _print_cli_error(str(exc), args, sys.stderr)
        return 2 if isinstance(exc, ValueError) and not isinstance(exc, SessionRecallError) else 1
    except (RuntimeError, OSError) as exc:
        _print_cli_error(f"session recall failed: {_local_service_error_message(exc) if isinstance(exc, RuntimeError) else type(exc).__name__}",
                         args, sys.stderr)
        return 1
    if _json_flag(args):
        print(json.dumps(payload, sort_keys=True), file=stdout)
    else:
        print(_format_session_recall_payload(payload, subcommand), file=stdout)
    return 1 if subcommand == "index" and payload.get("lock") == "busy" else 0


def _format_capture_scan(payload: dict[str, Any]) -> str:
    cursor = payload.get("cursor") or {}
    by_class = payload.get("by_class") or {}
    lines = [
        f"Capture scan: {payload.get('rows', 0)} rows "
        f"(host {by_class.get('host', 0)}, machine {by_class.get('machine', 0)}, human {by_class.get('human', 0)})",
        f"msg ids: {payload.get('first_msg_id')}..{payload.get('last_msg_id')} (snapshot max {payload.get('snapshot_max_id')})",
        f"cursor: {cursor.get('before')} -> {cursor.get('after')} "
        + ("(advanced)" if cursor.get("advanced") else "(not advanced; pass --advance to move it)"),
    ]
    for key, count in sorted((payload.get("by_kind") or {}).items()):
        lines.append(f"  {key}: {count}")
    return "\n".join(lines)


def _format_capture_review(payload: dict[str, Any]) -> str:
    items = payload.get("items") or []
    lines = [f"Capture review: {payload.get('total', 0)} pending"]
    for item in items:
        fact = " ".join(str(item.get("fact") or "").split())
        lines.append(f"  [{item.get('short_id')}] ({item.get('kind')}, {item.get('lane')}) "
                     f"{fact[:160]}{'...' if len(fact) > 160 else ''}  expires {item.get('expires_at')}")
    if payload.get("next_offset") is not None:
        lines.append(f"  more: --offset {payload['next_offset']}")
    if items:
        lines.append("Approve: hermes qdrant capture approve <id> --no-dry-run --approve [--fact \"one sentence\"]")
        lines.append("Reject:  hermes qdrant capture reject <id> --no-dry-run --approve")
    return "\n".join(lines)


def _format_capture_decision(payload: dict[str, Any]) -> str:
    head = f"[{payload.get('short_id')}] {' '.join(str(payload.get('fact') or '').split())[:160]}"
    if payload.get("dry_run"):
        if "would_reject" in payload:
            return f"Dry run: would reject {head}\nRun again with --no-dry-run --approve to reject."
        decision = (payload.get("write_decision") or {}).get("decision")
        return (f"Dry run: {head}\ncitation: verified; write gate: {decision}; point {payload.get('point_id')}\n"
                "Run again with --no-dry-run --approve to store it.")
    if payload.get("rejected"):
        return f"Rejected {head}"
    if payload.get("saved"):
        return f"Stored {head}\npoint {payload.get('point_id')}"
    return f"Not stored: {head} ({json.dumps(payload.get('write_decision'), sort_keys=True)})"


def _execute_capture_decision(args: Namespace, stdout, provider_factory: Callable[[], Any] | None) -> int:
    """`capture review | approve | reject` through the provider (same rules as the tools)."""
    if provider_factory is None:
        raise CliUsageError("capture review/approve/reject need the provider")
    provider = provider_factory()
    sub = args.capture_subcommand
    raw_ids = getattr(args, "id", "") or ""
    idents = [str(i) for i in raw_ids] if isinstance(raw_ids, (list, tuple)) else [str(raw_ids)]
    if sub == "review":
        result = provider.capture_review(offset=int(getattr(args, "offset", 0) or 0),
                                         limit=int(getattr(args, "limit", 10) or 10))
    elif len(idents) > 1:
        return _execute_capture_batch(args, stdout, provider, sub, idents)
    else:
        ident = idents[0]
        decide = (functools.partial(provider.capture_approve, fact=getattr(args, "fact", None))
                  if sub == "approve" else provider.capture_reject)
        # One process per command: a live decision runs its own dry run first (the explicit
        # --no-dry-run --approve flags are the owner's confirmation).
        result = decide(ident, dry_run=True, actor="cli")
        if not getattr(args, "dry_run", True) and "error" not in json.loads(result):
            result = decide(ident, dry_run=False, approve=bool(getattr(args, "approve", False)), actor="cli")
    payload = json.loads(result)
    if payload.get("error"):
        _print_cli_error(str(payload["error"]), args, sys.stderr)
        return 1
    _print_payload(payload, args, stdout, _format_capture_review if sub == "review" else _format_capture_decision)
    return 0


def _format_capture_batch(payload: dict[str, Any]) -> str:
    verb = payload.get("decision")
    lines = [f"{'Dry run: ' if payload.get('dry_run') else ''}{verb} {payload.get('ok', 0)} of "
             f"{payload.get('count', 0)} item(s); {payload.get('failed', 0)} refused"]
    for result in payload.get("results") or []:
        short = result.get("short_id") or str(result.get("id") or "")[:12]
        if result.get("error"):
            lines.append(f"  [{short}] refused: {result['error']}")
            continue
        fact = " ".join(str(result.get("fact") or "").split())[:120]
        state = ("would " + str(verb) if payload.get("dry_run") else
                 "stored" if result.get("saved") else "rejected" if result.get("rejected") else "not stored")
        lines.append(f"  [{short}] {state}{': ' + fact if fact else ''}")
    if payload.get("dry_run") and payload.get("ok"):
        lines.append("Run again with the same ids and --no-dry-run --approve to apply.")
    return "\n".join(lines)


def _execute_capture_batch(args: Namespace, stdout, provider: Any, sub: str, idents: list[str]) -> int:
    """Several ids: one batch dry run, then (with --no-dry-run --approve) the live batch of the same ids."""
    if sub == "approve" and getattr(args, "fact", None) is not None:
        _print_cli_error("--fact applies to one id only; approve items with their own fact one at a time", args,
                         sys.stderr)
        return 2
    payload = json.loads(provider.capture_decide_batch(sub, idents, dry_run=True, actor="cli"))
    if not payload.get("error") and not getattr(args, "dry_run", True):
        payload = json.loads(provider.capture_decide_batch(sub, idents, dry_run=False,
                                                           approve=bool(getattr(args, "approve", False)), actor="cli"))
    if payload.get("error"):
        _print_cli_error(str(payload["error"]), args, sys.stderr)
        return 1
    _print_payload(payload, args, stdout, _format_capture_batch)
    return 1 if payload.get("failed") else 0


def _format_capture_run(payload: dict[str, Any]) -> str:
    counts = payload.get("counts") or {}
    cursor = payload.get("cursor") or {}
    lines = [
        f"Capture run {payload.get('run_id')} ({'apply' if payload.get('apply') else 'dry run'}; mode "
        f"{payload.get('mode')}; mirror {'on' if payload.get('mirror_enabled') else 'off'}; auto "
        f"{'on' if payload.get('auto_apply') else 'off'}, cap {payload.get('daily_auto_cap')}/day)",
        f"rows: {json.dumps(payload.get('rows') or {}, sort_keys=True)}",
        f"routes: {json.dumps(counts.get('by_route') or {}, sort_keys=True)}",
        f"kinds: {json.dumps(counts.get('by_kind') or {}, sort_keys=True)}",
        f"drops: {json.dumps(counts.get('drops') or {}, sort_keys=True)}",
        f"expired: {len(payload.get('expired') or [])}; errors: {len(payload.get('errors') or [])}",
        f"cursor: {cursor.get('before')} -> {cursor.get('after')} (bound {cursor.get('upto')})"
        + ("" if payload.get("apply") else "; dry run: cursor unchanged"),
    ]
    return "\n".join(lines)


def _execute_capture_run(args: Namespace, stdout, provider_factory: Callable[[], Any] | None) -> int:
    from qdrant_memory.capture_run import CaptureRunRefused, run_capture

    if provider_factory is None:
        raise CliUsageError("capture run needs the provider")
    provider = provider_factory()
    try:
        result = run_capture(provider, apply=bool(getattr(args, "apply", False)),
                             since_days=getattr(args, "since_days", None))
    except CaptureRunRefused as exc:
        _print_cli_error(str(exc), args, sys.stderr)
        return 2
    _print_payload(result["report"], args, stdout, _format_capture_run)
    return 0


def _execute_capture_command(args: Namespace, stdout, provider_factory: Callable[[], Any] | None = None) -> int:
    """`capture scan` (read-only classification), `capture run` and the review routes."""
    from qdrant_memory.capture_reader import CaptureReadError, scan

    if getattr(args, "capture_subcommand", None) in {"review", "approve", "reject"}:
        return _execute_capture_decision(args, stdout, provider_factory)
    if getattr(args, "capture_subcommand", None) == "run":
        return _execute_capture_run(args, stdout, provider_factory)
    if getattr(args, "capture_subcommand", None) == "digest":
        from qdrant_memory.capture_digest import digest, digest_language

        hermes_home, config = _local_config()
        text = digest(str(hermes_home), max_items=int(getattr(args, "max_items", 10) or 10),
                      language=digest_language(config, getattr(args, "language", None)))
        if text:  # nothing new: print nothing, so a cron job delivers nothing
            print(text, file=stdout)
        return 0
    if getattr(args, "capture_subcommand", None) != "scan":
        raise CliUsageError("unsupported qdrant capture command")
    hermes_home, config = _local_config()
    home = str(hermes_home)
    state_db = str(config.get("session_recall_state_db") or "$HERMES_HOME/state.db").replace("$HERMES_HOME", home)
    state_db = str(Path(state_db).expanduser())
    try:
        payload = scan(state_db, home, since_days=getattr(args, "since_days", None),
                       advance=bool(getattr(args, "advance", False)))
    except CaptureReadError as exc:
        _print_cli_error(str(exc), args, sys.stderr)
        return 1
    payload["state_db"] = state_db
    _print_payload(payload, args, stdout, _format_capture_scan)
    return 0


def _execute_local_command(args: Namespace, stdout, *, provider_factory: Callable[[], Any] | None = None) -> int | None:
    if getattr(args, "qdrant_subcommand", None) == "session-recall":
        return _execute_session_recall_command(args, stdout)
    if getattr(args, "qdrant_subcommand", None) == "capture":
        return _execute_capture_command(args, stdout, provider_factory)
    inspection_exit = _execute_inspection_command(args, stdout)
    if inspection_exit is not None:
        return inspection_exit
    backup_exit = _execute_backup_export_restore_command(args, stdout)
    if backup_exit is not None:
        return backup_exit
    subcommand = getattr(args, "qdrant_subcommand", None)
    if subcommand == "config" and getattr(args, "config_subcommand", None) == "show":
        _print_payload(_redacted_config(), args, stdout, _format_config_summary)
        return 0
    if subcommand == "eval":
        return _execute_eval_command(args, stdout)
    if subcommand == "eval-gate":
        return _execute_eval_gate_command(args, stdout)
    if subcommand == "eval-capture":
        if provider_factory is None:
            raise CliUsageError("eval-capture requires a provider factory")
        return _execute_eval_capture_command(args, stdout, provider_factory=provider_factory)
    if subcommand == "watcher":
        watcher_subcommand = getattr(args, "watcher_subcommand", None)
        if watcher_subcommand == "status":
            _print_payload(_watcher_status_payload(verbose=getattr(args, "verbose", False)), args, stdout, _format_watcher_status_summary)
            return 0
        if watcher_subcommand == "logs":
            _print_payload(_read_watcher_log_tail(getattr(args, "tail", 20)), args, stdout, _format_watcher_logs_summary)
            return 0
        if watcher_subcommand == "inspect-state":
            _print_payload(_inspect_watcher_state_payload(), args, stdout, _format_watcher_inspect_summary)
            return 0
        if watcher_subcommand == "install":
            _print_payload(_install_watcher(args), args, stdout, _format_watcher_install_summary)
            return 0
        if watcher_subcommand == "uninstall":
            _print_payload(_uninstall_watcher(args), args, stdout, _format_watcher_install_summary)
            return 0
        if watcher_subcommand == "reset-signature":
            _print_payload(_reset_watcher_signature(args), args, stdout, _format_watcher_reset_summary)
            return 0
    return None


def build_tool_call(args: Namespace) -> tuple[str, dict[str, Any]]:
    """Convert parsed qdrant CLI args into the existing Hermes tool surface."""

    subcommand = getattr(args, "qdrant_subcommand", None)

    if subcommand == "status":
        return "qdrant_memory_status", {}
    if subcommand == "doctor":
        raise CliUsageError("doctor is handled by execute_command diagnostics")

    if subcommand == "config":
        raise CliUsageError("unsupported qdrant config command")

    if subcommand == "eval":
        # The eval subcommand is local-only by design; it must not
        # fall through to the provider/tool dispatch path. Surface
        # the same CliUsageError that ``_execute_local_command`` would
        # have already handled so callers get a uniform error shape.
        raise CliUsageError("eval is handled by _execute_local_command")

    if subcommand == "eval-capture":
        # The eval-capture subcommand is CLI-only: it constructs the
        # provider and runs read-only retrieval, but it is NOT a Hermes
        # tool and must not be routed through provider dispatch. Fail
        # closed just like the Phase 6A ``eval`` guard.
        raise CliUsageError("eval-capture is CLI-only; use the CLI subcommand directly")

    if subcommand == "eval-gate":
        # The eval-gate subcommand is local-only: it reads a report
        # from disk and evaluates explicit thresholds. It is NOT a
        # Hermes tool and must not be routed through provider dispatch.
        raise CliUsageError("eval-gate is handled by _execute_local_command")

    if subcommand == "store":
        _require_live_approval(args)
        text = _non_empty(args.text, "text")
        tool_args = {
            "text": text,
            "source_type": args.source_type or "manual",
            "importance": args.importance,
            "tags": _split_tags(getattr(args, "tag", [])),
            "dry_run": args.dry_run,
            "duplicate_preview": bool(getattr(args, "preview_duplicates", False)),
        }
        if getattr(args, "approve", False):
            tool_args["approve"] = True
        cite = _store_cite_arg(args)
        if cite is not None:
            tool_args["cite"] = cite
        return "qdrant_memory_store", tool_args

    if subcommand == "search":
        tool_args = {
            "query": args.query,
            "top_k": args.top_k,
            "source_type": args.source_type,
            "include_metadata": args.include_metadata,
        }
        if getattr(args, "include_fact_history", False):
            tool_args["include_fact_history"] = True
        tool_args.update(_search_filter_tool_args(args, include_collection=True))
        return "qdrant_memory_search", tool_args

    if subcommand == "context":
        from qdrant_memory.context import ContextTemplateError, default_context_top_k

        template = _non_empty(getattr(args, "template", "source_backed_answer"), "template")
        topic = _non_empty(getattr(args, "topic", ""), "topic")
        try:
            top_k = getattr(args, "top_k", None) or default_context_top_k(template)
        except ContextTemplateError as exc:
            raise CliUsageError(str(exc)) from exc
        return "qdrant_memory_context", {"template": template, "topic": topic, "top_k": int(top_k)}

    if subcommand == "inspect":
        return "qdrant_memory_inspect", {"point_id": _non_empty(args.point_id, "point_id"), "collection": getattr(args, "collection", "memory") or "memory"}

    if subcommand == "trace":
        return "qdrant_memory_trace", {
            "point_id": _non_empty(args.point_id, "point_id"),
            "direction": getattr(args, "direction", "upstream") or "upstream",
            "collection": getattr(args, "collection", "memory") or "memory",
        }

    if subcommand == "origin-check":
        tool_args = {
            "collection": getattr(args, "collection", "memory") or "memory",
            "limit": int(getattr(args, "limit", 100) or 100),
            "max_ids": int(getattr(args, "max_ids", 100) or 100),
        }
        if getattr(args, "offset", None):
            tool_args["offset"] = str(args.offset)
        return "qdrant_memory_origin_check", tool_args

    if subcommand == "expand":
        return "qdrant_memory_expand", {
            "point_id": _non_empty(args.point_id, "point_id"),
            "mode": getattr(args, "mode", "excerpt") or "excerpt",
            "max_chars": int(getattr(args, "max_chars", 8000) or 8000),
            "collection": getattr(args, "collection", "memory") or "memory",
        }

    if subcommand == "source-status":
        return "qdrant_memory_source_status", {"point_id": _non_empty(args.point_id, "point_id"), "collection": getattr(args, "collection", "memory") or "memory"}

    if subcommand == "index":
        _require_live_approval(args)
        tool_args: dict[str, Any] = {
            "paths": args.paths,
            "dry_run": args.dry_run,
            "force": args.force,
        }
        max_files = _optional_int(args.max_files)
        if max_files is not None:
            tool_args["max_files"] = max_files
        return "qdrant_memory_index", tool_args

    if subcommand == "forget":
        _require_live_approval(args)
        if not args.ids:
            raise CliUsageError("at least one point id is required")
        return "qdrant_memory_forget", {"ids": args.ids, "dry_run": args.dry_run}

    if subcommand == "consolidate":
        return "qdrant_memory_consolidate", {
            "dry_run": True,
            "scope": args.scope,
            "persist": args.persist,
            "include_reconsolidation": args.include_reconsolidation,
        }

    if subcommand == "apply":
        _require_live_approval(args)
        tool_args = {
            "report_id": args.report_id,
            "proposal_id": args.proposal_id,
            "action": args.action,
            "dry_run": args.dry_run,
            "approve": args.approve,
        }
        if getattr(args, "backup_first", False):
            tool_args["backup_first"] = True
        if getattr(args, "action", None) == "quarantine" and getattr(args, "quarantine_days", None):
            tool_args["quarantine_days"] = args.quarantine_days
        return "qdrant_memory_consolidation_apply", tool_args

    if subcommand == "learning":
        learning_subcommand = getattr(args, "learning_subcommand", None)
        if learning_subcommand == "search":
            tool_args = {
                "query": args.query,
                "top_k": args.top_k,
                "learning_type": args.learning_type,
                "include_metadata": args.include_metadata,
            }
            tool_args.update(_search_filter_tool_args(args))
            return "qdrant_learning_search", tool_args
        if learning_subcommand == "store":
            lesson = _non_empty(args.lesson, "lesson")
            return "qdrant_learning_store", {
                "lesson": lesson,
                "learning_type": args.learning_type,
                "trigger": args.trigger,
                "mistake": args.mistake,
                "correction": args.correction,
                "evidence": args.evidence,
                "tool_name": args.tool_name,
                "command": args.command,
                "importance": args.importance,
                "confidence": args.confidence,
                "tags": _split_tags(getattr(args, "tag", [])),
                "promote_to_skill_candidate": args.promote_to_skill_candidate,
            }

    if subcommand == "watcher":
        watcher_subcommand = getattr(args, "watcher_subcommand", None)
        if watcher_subcommand == "run":
            tool_args = {
                "dry_run": True,
                "scope": args.scope,
                "persist": True,
                "include_reconsolidation": args.include_reconsolidation,
                "include_examples": False,
                "max_points": args.max_points,
                "max_groups": args.max_groups,
                "reconsolidation_max_candidates": args.reconsolidation_max_candidates,
            }
            if getattr(args, "scan_window", "fixed") == "rotating":
                tool_args["scan_window"] = "rotating"
                tool_args["scan_offsets"] = _watcher_scan_offsets()
            return "qdrant_memory_consolidate", tool_args
        raise CliUsageError("unsupported qdrant watcher command")

    if subcommand == "graph-search":
        tool_args: dict[str, Any] = {
            "query": _non_empty(args.query, "query"),
            "top_k": int(getattr(args, "top_k", 5) or 5),
            "candidate_seed_top_k": int(getattr(args, "candidate_seed_top_k", 20) or 20),
            "max_graph_results": int(getattr(args, "max_graph_results", 20) or 20),
            "max_depth": int(getattr(args, "max_depth", 2) or 2),
            "include_fact_history": bool(getattr(args, "include_fact_history", False)),
            "debug": bool(getattr(args, "debug", True)),
            "collection": getattr(args, "collection", "memory") or "memory",
        }
        entity_types = _split_tags(getattr(args, "entity_type", []))
        if entity_types:
            tool_args["entity_types"] = entity_types
        relation_types = _split_tags(getattr(args, "relation_type", []))
        if relation_types:
            tool_args["relation_types"] = relation_types
        return "qdrant_memory_graph_search", tool_args

    if subcommand == "retrieve":
        tool_args: dict[str, Any] = {
            "query": _non_empty(args.query, "query"),
            "top_k": int(getattr(args, "top_k", 5) or 5),
            "mode": getattr(args, "mode", "hybrid") or "hybrid",
            "include_fact_history": bool(getattr(args, "include_fact_history", False)),
            "include_metadata": bool(getattr(args, "include_metadata", False)),
            "max_depth": int(getattr(args, "max_depth", 2) or 2),
            "max_children": int(getattr(args, "max_children", 8) or 8),
            "max_source_chars": int(getattr(args, "max_source_chars", 1200) or 1200),
            "candidate_seed_top_k": int(getattr(args, "candidate_seed_top_k", 20) or 20),
            "max_graph_results": int(getattr(args, "max_graph_results", 20) or 20),
        }
        source_type = getattr(args, "source_type", None)
        if source_type:
            tool_args["source_type"] = source_type
        tool_args.update(_search_filter_tool_args(args, include_collection=True))
        return "qdrant_memory_retrieve", tool_args

    if subcommand == "improve":
        improve_sub = getattr(args, "improve_subcommand", None)
        if improve_sub == "preview":
            tool_args: dict[str, Any] = {}
            source_scope = getattr(args, "source_scope", None)
            if source_scope:
                tool_args["source_scope"] = source_scope
            source_text = getattr(args, "source_text", None)
            if source_text:
                tool_args["source_text"] = source_text
            source_uri = getattr(args, "source_uri", None)
            if source_uri:
                tool_args["source_uri"] = source_uri
            point_ids = getattr(args, "point_ids", None)
            if point_ids:
                tool_args["point_ids"] = point_ids
            session_id = getattr(args, "session_id", None)
            if session_id:
                tool_args["session_id"] = session_id
            tool_args["max_candidates"] = int(getattr(args, "max_candidates", 20) or 20)
            tool_args["persist"] = not bool(getattr(args, "no_persist", False))
            tool_args["include_metadata"] = bool(getattr(args, "include_metadata", False))
            return "qdrant_memory_improve_preview", tool_args
        if improve_sub == "apply":
            _require_live_approval(args)
            tool_args = {
                "report_id": _raw_exact(args.report_id, "report_id"),
                "candidate_id": _raw_exact(args.candidate_id, "candidate_id"),
                "dry_run": getattr(args, "dry_run", True),
                "approve": getattr(args, "approve", False),
            }
            return "qdrant_memory_improve_apply", tool_args
        raise CliUsageError(f"unsupported improve subcommand: {improve_sub or '<missing>'}")

    raise CliUsageError(f"unsupported qdrant command: {subcommand or '<missing>'}")


def _load_provider_class():
    provider_module_path = Path(__file__).resolve().parents[1] / "__init__.py"
    module_name = "_hermes_qdrant_memory_provider_cli"
    existing = sys.modules.get(module_name)
    if existing is not None and hasattr(existing, "QdrantMemoryProvider"):
        return existing.QdrantMemoryProvider

    spec = importlib.util.spec_from_file_location(module_name, provider_module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Qdrant provider from {provider_module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.QdrantMemoryProvider


def default_provider_factory():
    """Lazily construct and initialize the provider only when a command runs."""

    provider = _load_provider_class()()
    provider.initialize("cli", platform="cli", agent_context="cli")
    return provider


def execute_command(
    args: Namespace,
    *,
    provider_factory: Callable[[], Any] | None = None,
    stdout=None,
    stderr=None,
) -> int:
    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    provider_factory = provider_factory or default_provider_factory

    try:
        local_exit = _execute_local_command(args, stdout, provider_factory=provider_factory)
    except CliUsageError as exc:
        _print_cli_error(str(exc), args, stderr)
        return 2
    except RuntimeError as exc:
        if getattr(args, "qdrant_subcommand", None) in {"show", "export", "backup", "restore"}:
            _print_cli_error(_local_service_error_message(exc), args, stderr)
            return 1
        raise
    except ValueError as exc:
        if exc.__class__.__name__ == "BackupError":
            _print_cli_error(str(exc), args, stderr)
            return 2
        raise
    if local_exit is not None:
        return local_exit

    if getattr(args, "qdrant_subcommand", None) == "doctor":
        report = build_doctor_report(provider_factory)
        if _json_flag(args):
            print(json.dumps(report, sort_keys=True), file=stdout)
        else:
            print(_format_doctor_summary(report), file=stdout)
        return 0 if report.get("ok") else 1

    try:
        tool_name, tool_args = build_tool_call(args)
    except CliUsageError as exc:
        _print_cli_error(str(exc), args, stderr)
        return 2

    provider = provider_factory()
    if tool_name == "qdrant_memory_store" and "cite" in tool_args:
        mode_of = getattr(provider, "_session_origin_mode", None)
        if not callable(mode_of) or mode_of() != "recorded":
            _print_cli_error("--cite needs qdrant_memory.session_origin_mode: recorded", args, stderr)
            return 2
    result = provider.handle_tool_call(tool_name, tool_args)
    try:
        parsed = json.loads(result)
    except Exception:
        if _json_flag(args):
            _print_cli_error("Provider returned invalid JSON; expected a JSON object", args, stderr)
            return 1
        print(_format_generic_summary(None, args, tool_name), file=stdout)
        return 0
    if not isinstance(parsed, dict):
        if _json_flag(args):
            _print_cli_error("Provider returned non-object JSON; expected a JSON object", args, stderr)
            return 1
        print(_format_generic_summary(parsed, args, tool_name), file=stdout)
        return 0
    if parsed.get("error"):
        if _json_flag(args):
            print(result, file=stderr)
        else:
            print(f"Error: {_provider_error_message(parsed)}", file=stderr)
        return 1
    if getattr(args, "qdrant_subcommand", None) == "watcher" and getattr(args, "watcher_subcommand", None) == "run":
        policy = _guarded_auto_policy_from_args(args)
        guarded_auto = apply_guarded_auto(provider, parsed, policy)
        if policy.enabled:
            _run_backup_retention(provider, guarded_auto)
        parsed["guarded_auto"] = guarded_auto
        result = json.dumps(parsed, sort_keys=True)
    _record_watcher_run(args, parsed)
    index_failed = tool_name == "qdrant_memory_index" and bool(
        parsed.get("refused") or parsed.get("partial_failure") or parsed.get("errors")
    )
    output = result if _json_flag(args) else _format_human_payload(parsed, args, tool_name)
    print(output, file=stderr if index_failed else stdout)
    return 1 if index_failed else 0
