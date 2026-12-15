#!/usr/bin/env python3
"""Scheduled, local YouTube Shorts automation for Viral Clip Forge.

The workflow is deliberately boring and inspectable:

1. Pick up new videos from an inbox folder and/or ``queue.txt`` URLs.
2. Render the single best Short from each source (one per run).
3. Generate the title, description, and hashtags locally.
4. Upload the Short to YouTube as a **private draft** when OAuth is configured.
5. Write ``review.html`` / ``REVIEW.md`` with links so a human can verify each
   upload before publishing it.

Nothing here publishes a video publicly. Uploads use ``privacyStatus=private``
by default, which is the closest thing the YouTube Data API offers to a draft.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import app

LOG = logging.getLogger("viral-clipper-automation")

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".m4v", ".avi"}
UPLOAD_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]
DEFAULT_CATEGORY = "24"  # Entertainment
GAMING_CATEGORY = "20"
SPORTS_CATEGORY = "17"
HOWTO_CATEGORY = "26"
SUCCESS_STATES = {"uploaded", "rendered"}
RETRYABLE_STATES = {"upload_failed", "failed"}


class AutomationError(RuntimeError):
    """A configuration or automation failure with a user-facing message."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class YouTubeConfig:
    enabled: bool = False
    privacy_status: str = "private"
    category_id: str = "auto"
    client_secrets: Path = Path("automation/client_secret.json")
    token: Path = Path("automation/token.json")
    made_for_kids: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "privacy_status": self.privacy_status,
            "category_id": self.category_id,
            "client_secrets": str(self.client_secrets),
            "token": str(self.token),
            "made_for_kids": self.made_for_kids,
        }


@dataclass
class AutomationConfig:
    inbox: Path = Path("automation/inbox")
    queue_file: Path = Path("automation/queue.txt")
    output_dir: Path = Path("automation/ready")
    state_file: Path = Path("automation/state.json")
    review_file: Path = Path("automation/REVIEW.md")
    layout: str = "template"
    fallback_layout: str = "full"
    duration: int = 45
    clip_count: int = 1
    model_size: str = "base"
    language: str | None = None
    crop_mode: str = "face"
    camera: str = "auto"
    burn_captions: bool = True
    min_age_seconds: int = 30
    max_attempts: int = 2
    facecam_crop: str | None = None
    youtube: YouTubeConfig = field(default_factory=YouTubeConfig)

    def to_dict(self) -> dict[str, Any]:
        return {
            "inbox": str(self.inbox),
            "queue_file": str(self.queue_file),
            "output_dir": str(self.output_dir),
            "state_file": str(self.state_file),
            "review_file": str(self.review_file),
            "layout": self.layout,
            "fallback_layout": self.fallback_layout,
            "duration": self.duration,
            "clip_count": self.clip_count,
            "model_size": self.model_size,
            "language": self.language,
            "crop_mode": self.crop_mode,
            "camera": self.camera,
            "burn_captions": self.burn_captions,
            "min_age_seconds": self.min_age_seconds,
            "max_attempts": self.max_attempts,
            "facecam_crop": self.facecam_crop,
            "youtube": self.youtube.to_dict(),
        }


def _resolve_path(base: Path, value: str | os.PathLike[str] | None, default: str) -> Path:
    path = Path(value if value not in (None, "") else default).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def load_config(path: Path | str = Path("automation.json")) -> AutomationConfig:
    """Load ``automation.json``, resolving relative paths beside the config."""
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    if not config_path.exists():
        raise AutomationError(
            f"Config not found: {config_path}\n"
            "Copy automation.example.json to automation.json and edit the paths."
        )
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AutomationError(f"Could not read {config_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise AutomationError(f"{config_path} must contain a JSON object.")
    base = config_path.parent
    youtube_data = data.get("youtube") or {}
    if not isinstance(youtube_data, dict):
        raise AutomationError("`youtube` must be a JSON object.")

    config = AutomationConfig(
        inbox=_resolve_path(base, data.get("inbox"), "automation/inbox"),
        queue_file=_resolve_path(base, data.get("queue_file"), "automation/queue.txt"),
        output_dir=_resolve_path(base, data.get("output_dir"), "automation/ready"),
        state_file=_resolve_path(base, data.get("state_file"), "automation/state.json"),
        review_file=_resolve_path(base, data.get("review_file"), "automation/REVIEW.md"),
        layout=str(data.get("layout", "template")),
        fallback_layout=str(data.get("fallback_layout", "full")),
        duration=int(data.get("duration", 45)),
        clip_count=1,
        model_size=str(data.get("model_size", "base")),
        language=data.get("language") or None,
        crop_mode=str(data.get("crop_mode", "face")),
        camera=str(data.get("camera", "auto")),
        burn_captions=bool(data.get("burn_captions", True)),
        min_age_seconds=int(data.get("min_age_seconds", 30)),
        max_attempts=int(data.get("max_attempts", 2)),
        facecam_crop=data.get("facecam_crop") or None,
        youtube=YouTubeConfig(
            enabled=bool(youtube_data.get("enabled", False)),
            privacy_status=str(youtube_data.get("privacy_status", "private")),
            category_id=str(youtube_data.get("category_id", "auto")),
            client_secrets=_resolve_path(
                base,
                youtube_data.get("client_secrets"),
                "automation/client_secret.json",
            ),
            token=_resolve_path(base, youtube_data.get("token"), "automation/token.json"),
            made_for_kids=bool(youtube_data.get("made_for_kids", False)),
        ),
    )
    if config.layout not in app.SUPPORTED_LAYOUTS:
        raise AutomationError(
            f"layout must be one of {', '.join(app.SUPPORTED_LAYOUTS)}."
        )
    if config.fallback_layout not in app.SUPPORTED_LAYOUTS:
        raise AutomationError(
            f"fallback_layout must be one of {', '.join(app.SUPPORTED_LAYOUTS)}."
        )
    if config.youtube.privacy_status not in {"private", "unlisted", "public"}:
        raise AutomationError("youtube.privacy_status must be private, unlisted, or public.")
    if config.youtube.privacy_status == "public":
        LOG.warning(
            "youtube.privacy_status is 'public': uploads will be live immediately. "
            "Use 'private' or 'unlisted' to review before publishing."
        )
    return config


# ---------------------------------------------------------------------------
# State and source discovery
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "sources": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AutomationError(f"Could not read state file {path}: {exc}") from exc
    if not isinstance(data, dict):
        return {"version": 1, "sources": {}}
    data.setdefault("version", 1)
    data.setdefault("sources", {})
    return data


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def local_fingerprint(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}"


@dataclass
class SourceItem:
    key: str
    source: str | Path
    label: str
    kind: str  # "file" | "url"


def _video_files(folder: Path) -> Iterable[Path]:
    if not folder.exists():
        return []
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
        and not path.name.startswith(".")
    )


def _queue_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def collect_sources(config: AutomationConfig, *, now: float | None = None) -> list[SourceItem]:
    current = time.time() if now is None else now
    items: list[SourceItem] = []
    seen: set[str] = set()

    for path in _video_files(config.inbox):
        age = current - path.stat().st_mtime
        if age < config.min_age_seconds:
            LOG.info("Skipping %s: still being copied (%.0fs old).", path.name, age)
            continue
        key = local_fingerprint(path)
        if key in seen:
            continue
        seen.add(key)
        items.append(
            SourceItem(key=key, source=path, label=path.name, kind="file")
        )

    for line in _queue_lines(config.queue_file):
        candidate = Path(line).expanduser()
        if candidate.exists() and candidate.is_file():
            key = local_fingerprint(candidate)
            label = candidate.name
            source: str | Path = candidate
            kind = "file"
        else:
            key = f"url|{line}"
            label = line
            source = line
            kind = "url"
        if key in seen:
            continue
        seen.add(key)
        items.append(SourceItem(key=key, source=source, label=label, kind=kind))
    return items


def rewrite_queue(config: AutomationConfig, completed_keys: set[str]) -> None:
    """Remove successfully processed URLs from the queue, keeping the rest."""
    if not config.queue_file.exists() or not completed_keys:
        return
    remaining: list[str] = []
    for raw in config.queue_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            remaining.append(raw)
            continue
        candidate = Path(line).expanduser()
        key = (
            local_fingerprint(candidate)
            if candidate.exists() and candidate.is_file()
            else f"url|{line}"
        )
        if key not in completed_keys:
            remaining.append(raw)
    config.queue_file.write_text(
        "\n".join(remaining).rstrip() + ("\n" if remaining else ""),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Rendering and upload payloads
# ---------------------------------------------------------------------------


def _slug(text: str, limit: int = 48) -> str:
    value = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return value[:limit] or "short"


def _job_directory(config: AutomationConfig, label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = config.output_dir / f"{stamp}_{_slug(Path(label).stem)}"
    suffix = 1
    while path.exists():
        suffix += 1
        path = config.output_dir / f"{stamp}_{_slug(Path(label).stem)}-{suffix}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def resolve_category(config: AutomationConfig, metadata: dict[str, Any]) -> str:
    if config.youtube.category_id not in ("", "auto"):
        return config.youtube.category_id
    haystack = " ".join(
        [
            str(metadata.get("title", "")),
            str(metadata.get("description", "")),
            " ".join(metadata.get("hashtags", []) or []),
        ]
    ).lower()
    if any(word in haystack for word in ("#gaming", "#gamer", "#gameplay", "gta",
                                         "valorant", "fortnite", "minecraft")):
        return GAMING_CATEGORY
    if any(word in haystack for word in ("#fitness", "#gym", "#workout", "sports")):
        return SPORTS_CATEGORY
    if any(word in haystack for word in ("#cooking", "#recipe", "#food", "#skincare")):
        return HOWTO_CATEGORY
    return DEFAULT_CATEGORY


def build_upload_payload(
    clip: app.ClipResult,
    *,
    source_label: str,
    category_id: str,
    privacy_status: str,
    made_for_kids: bool,
) -> dict[str, Any]:
    metadata = clip.youtube or app.generate_youtube_metadata(
        clip.text, layout=clip.layout, duration=clip.duration
    ).to_dict()
    title = str(metadata.get("title") or "New Short")[:100]
    description = str(metadata.get("description") or "")[:5000]
    tags = [str(tag)[:60] for tag in metadata.get("tags", [])][:25]
    payload: dict[str, Any] = {
        "clip_id": f"{source_label}-{clip.rank}",
        "source": source_label,
        "video": str(clip.path),
        "captions": str(clip.caption_path) if clip.caption_path else None,
        "metadata_file": str(clip.youtube_path) if clip.youtube_path else None,
        "title": title,
        "alternate_titles": metadata.get("alternate_titles", []),
        "description": description,
        "tags": tags,
        "hashtags": metadata.get("hashtags", []),
        "category_id": category_id,
        "privacy_status": privacy_status,
        "made_for_kids": made_for_kids,
        "status": "pending",
        "youtube_video_id": None,
        "youtube_url": None,
        "uploaded_at": None,
        "verified_privacy_status": None,
        "error": None,
    }
    return payload


def write_upload_payload(payload: dict[str, Any], job_dir: Path) -> Path:
    path = job_dir / "upload.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _youtube_service(config: AutomationConfig):
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise AutomationError(
            "YouTube upload support needs the optional Google dependencies. "
            "Run:\n  pip install -r requirements-automation.txt"
        ) from exc
    if not config.youtube.token.exists():
        raise AutomationError(
            f"YouTube token not found: {config.youtube.token}\n"
            "Run `python automation.py --auth` once to connect your channel."
        )
    try:
        credentials = Credentials.from_authorized_user_file(
            str(config.youtube.token), UPLOAD_SCOPES
        )
        if not credentials.valid:
            credentials.refresh(Request())
            config.youtube.token.write_text(credentials.to_json(), encoding="utf-8")
    except Exception as exc:
        raise AutomationError(
            f"Could not use the YouTube token: {exc}\n"
            "Run `python automation.py --auth` to reconnect."
        ) from exc
    return build("youtube", "v3", credentials=credentials, cache_discovery=False)


def upload_draft(payload: dict[str, Any], config: AutomationConfig) -> dict[str, Any]:
    """Upload one rendered Short as a private/unlisted draft and verify it."""
    try:
        from googleapiclient.errors import HttpError
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise AutomationError(
            "YouTube upload support needs the optional Google dependencies. "
            "Run:\n  pip install -r requirements-automation.txt"
        ) from exc

    video_path = Path(payload["video"])
    if not video_path.exists():
        raise AutomationError(f"Rendered clip is missing: {video_path}")
    service = _youtube_service(config)
    body = {
        "snippet": {
            "title": payload["title"],
            "description": payload["description"],
            "tags": payload["tags"],
            "categoryId": payload["category_id"],
        },
        "status": {
            "privacyStatus": payload["privacy_status"],
            "selfDeclaredMadeForKids": bool(payload["made_for_kids"]),
        },
    }
    media = MediaFileUpload(
        str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True
    )
    LOG.info("Uploading %s as a %s draft…", video_path.name, payload["privacy_status"])
    response: dict[str, Any] | None = None
    try:
        request = service.videos().insert(
            part="snippet,status", body=body, media_body=media
        )
        while response is None:
            progress, response = request.next_chunk()
            if progress:
                LOG.info("Upload progress: %d%%", int(progress.progress() * 100))
    except HttpError as exc:
        raise AutomationError(f"YouTube rejected the upload: {exc}") from exc
    video_id = response.get("id")
    if not video_id:
        raise AutomationError(f"YouTube returned no video id: {response}")
    payload["status"] = "uploaded"
    payload["youtube_video_id"] = video_id
    payload["youtube_url"] = f"https://youtube.com/shorts/{video_id}"
    payload["uploaded_at"] = _now_iso()
    payload["error"] = None

    try:
        verified = (
            service.videos()
            .list(part="status,snippet", id=video_id)
            .execute()
            .get("items", [{}])[0]
        )
        payload["verified_privacy_status"] = (
            verified.get("status", {}).get("privacyStatus")
        )
        payload["verified_title"] = verified.get("snippet", {}).get("title")
        payload["verified_at"] = _now_iso()
        if payload["verified_privacy_status"] == "public":
            LOG.warning("Uploaded video %s is PUBLIC. Review it immediately.", video_id)
    except Exception as exc:  # verification must not fail the upload record
        LOG.warning("Uploaded %s, but verification failed: %s", video_id, exc)
        payload["verification_error"] = str(exc)
    return payload


def authorize(config: AutomationConfig) -> Path:
    """Run the one-time OAuth flow and save a refreshable token."""
    try:
        from google_auth_oauthlib.flow import InstalledAppFlow
    except ImportError as exc:
        raise AutomationError(
            "OAuth support needs the optional Google dependencies. "
            "Run:\n  pip install -r requirements-automation.txt"
        ) from exc
    if not config.youtube.client_secrets.exists():
        raise AutomationError(
            f"OAuth client secrets not found: {config.youtube.client_secrets}\n"
            "Create a Google Cloud OAuth *Desktop app* client, download the JSON, "
            "and save it at that path. See README → Automated Shorts."
        )
    flow = InstalledAppFlow.from_client_secrets_file(
        str(config.youtube.client_secrets), UPLOAD_SCOPES
    )
    credentials = flow.run_local_server(
        port=0,
        authorization_prompt_message="Open this URL to connect your YouTube channel:\n{url}",
        success_message="YouTube connected. You can close this window.",
    )
    config.youtube.token.parent.mkdir(parents=True, exist_ok=True)
    config.youtube.token.write_text(credentials.to_json(), encoding="utf-8")
    try:
        os.chmod(config.youtube.token, 0o600)
    except OSError:
        pass
    return config.youtube.token


# ---------------------------------------------------------------------------
# Job runner
# ---------------------------------------------------------------------------


def _render_source(
    config: AutomationConfig, item: SourceItem
) -> tuple[app.JobResult, str, list[str]]:
    notifications: list[str] = []
    layout = config.layout
    settings = app.ClipSettings(
        target_duration=config.duration,
        clip_count=1,
        model_size=config.model_size,
        language=config.language,
        crop_mode=config.crop_mode,
        layout=layout,
        facecam_crop=app.parse_facecam_crop(config.facecam_crop),
        camera=config.camera,
        burn_captions=config.burn_captions,
        output_dir=config.output_dir,
    )
    job_dir = _job_directory(config, item.label)
    settings.output_dir = job_dir

    def progress(fraction: float, message: str) -> None:
        LOG.info("[%s] %3.0f%% %s", item.label, max(0.0, min(1.0, fraction)) * 100, message)

    try:
        result = app.create_clips(
            item.source, settings, progress=progress
        )
    except app.ClipperError as exc:
        webcam_problem = "webcam" in str(exc).lower() and layout in ("split", "template")
        if not webcam_problem:
            raise
        LOG.warning(
            "%s: could not detect a streamer webcam; retrying with the '%s' layout.",
            item.label,
            config.fallback_layout,
        )
        notifications.append(
            f"Webcam not detected; used the {config.fallback_layout} layout instead."
        )
        settings.layout = config.fallback_layout
        result = app.create_clips(item.source, settings, progress=progress)
    return result, settings.layout, notifications


def _process_item(
    config: AutomationConfig,
    item: SourceItem,
    *,
    upload: bool,
) -> dict[str, Any]:
    result, used_layout, notifications = _render_source(config, item)
    if not result.clips:
        raise AutomationError("The pipeline produced no clips.")
    clip = result.clips[0]
    job_dir = result.output_dir
    payload = build_upload_payload(
        clip,
        source_label=item.label,
        category_id=resolve_category(config, clip.youtube),
        privacy_status=config.youtube.privacy_status,
        made_for_kids=config.youtube.made_for_kids,
    )
    payload["layout"] = used_layout
    upload_file = write_upload_payload(payload, job_dir)
    record: dict[str, Any] = {
        "key": item.key,
        "source": str(item.source),
        "label": item.label,
        "job_dir": str(job_dir),
        "upload_file": str(upload_file),
        "manifest": str(result.manifest_path),
        "layout": used_layout,
        "notifications": notifications,
        "processed_at": _now_iso(),
        "attempts": 1,
        "status": "rendered",
        "title": payload["title"],
        "description": payload["description"],
        "youtube_url": None,
        "privacy_status": payload["privacy_status"],
    }
    if upload and config.youtube.enabled:
        try:
            payload = upload_draft(payload, config)
        except AutomationError as exc:
            payload["status"] = "upload_failed"
            payload["error"] = str(exc)
            record["status"] = "upload_failed"
            record["error"] = str(exc)
            LOG.error("%s: upload failed: %s", item.label, exc)
        else:
            record["status"] = "uploaded"
            record["youtube_url"] = payload.get("youtube_url")
            record["youtube_video_id"] = payload.get("youtube_video_id")
            record["privacy_status"] = payload.get("verified_privacy_status") or payload[
                "privacy_status"
            ]
        write_upload_payload(payload, job_dir)
        record["title"] = payload["title"]
        record["youtube_url"] = payload.get("youtube_url")
    return record


def retry_pending_upload(
    config: AutomationConfig, record: dict[str, Any]
) -> dict[str, Any]:
    upload_file = record.get("upload_file")
    if not upload_file or not Path(upload_file).exists():
        record["status"] = "failed"
        record["error"] = "Upload package is missing; the source will be re-rendered."
        return record
    try:
        payload = json.loads(Path(upload_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        record["status"] = "failed"
        record["error"] = f"Could not read upload package: {exc}"
        return record
    try:
        payload = upload_draft(payload, config)
    except AutomationError as exc:
        record["status"] = "upload_failed"
        record["error"] = str(exc)
        LOG.error("%s: upload retry failed: %s", record.get("label"), exc)
    else:
        record["status"] = "uploaded"
        record["youtube_url"] = payload.get("youtube_url")
        record["youtube_video_id"] = payload.get("youtube_video_id")
        record["privacy_status"] = payload.get("verified_privacy_status") or payload[
            "privacy_status"
        ]
    record["last_attempt_at"] = _now_iso()
    record["attempts"] = int(record.get("attempts", 0)) + 1
    write_upload_payload(payload, Path(upload_file).parent)
    return record


def run_once(
    config: AutomationConfig, *, upload: bool = True, retry_uploads: bool = True
) -> dict[str, Any]:
    state = load_state(config.state_file)
    sources: dict[str, Any] = state["sources"]
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.inbox.mkdir(parents=True, exist_ok=True)
    config.queue_file.parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "started_at": _now_iso(),
        "processed": [],
        "skipped": [],
        "retried": [],
        "failed": [],
    }

    # Retry uploads that already rendered successfully, so a temporary network
    # or auth problem does not force another expensive Whisper/FFmpeg run.
    if upload and config.youtube.enabled and retry_uploads:
        for key, record in list(sources.items()):
            if record.get("status") not in ("upload_failed", "rendered"):
                continue
            if int(record.get("attempts", 0)) >= config.max_attempts:
                LOG.warning(
                    "%s: upload retries exhausted (%s). Edit upload.json or raise "
                    "max_attempts after fixing the problem.",
                    record.get("label"),
                    record.get("attempts"),
                )
                continue
            updated = retry_pending_upload(config, record)
            sources[key] = updated
            summary["retried"].append(updated)
            if updated.get("status") == "uploaded":
                summary["processed"].append(updated)
            elif updated.get("status") == "failed":
                summary["failed"].append(updated)
            save_state(config.state_file, state)

    completed_keys: set[str] = set()
    for item in collect_sources(config):
        record = sources.get(item.key)
        if record and record.get("status") in SUCCESS_STATES:
            LOG.info("Already processed: %s", item.label)
            summary["skipped"].append({"label": item.label, "reason": "already processed"})
            completed_keys.add(item.key)
            continue
        if record and record.get("status") in RETRYABLE_STATES:
            attempts = int(record.get("attempts", 0))
            if record.get("status") == "upload_failed" and upload:
                # Handled by the retry pass above this run.
                continue
            if attempts >= config.max_attempts:
                LOG.warning(
                    "%s: retries exhausted after %s attempts.", item.label, attempts
                )
                summary["skipped"].append(
                    {"label": item.label, "reason": "retries exhausted"}
                )
                continue

        LOG.info("Processing %s", item.label)
        try:
            new_record = _process_item(config, item, upload=upload)
        except Exception as exc:
            error = str(exc).strip() or exc.__class__.__name__
            LOG.exception("Failed to process %s", item.label)
            previous = sources.get(item.key, {})
            new_record = {
                **item.__dict__,
                "source": str(item.source),
                "label": item.label,
                "status": "failed",
                "error": error,
                "attempts": int(previous.get("attempts", 0)) + 1,
                "processed_at": _now_iso(),
            }
            sources[item.key] = new_record
            summary["failed"].append(new_record)
        else:
            if record:
                new_record["attempts"] = int(record.get("attempts", 0)) + 1
            sources[item.key] = new_record
            if new_record["status"] in SUCCESS_STATES:
                summary["processed"].append(new_record)
                completed_keys.add(item.key)
            elif new_record["status"] == "upload_failed":
                summary["failed"].append(new_record)
                if not upload:
                    summary["processed"].append(new_record)
        save_state(config.state_file, state)

    rewrite_queue(config, completed_keys)
    state["updated_at"] = _now_iso()
    save_state(config.state_file, state)
    summary["finished_at"] = _now_iso()
    summary["review_file"] = str(write_review(config, sources))
    return summary


# ---------------------------------------------------------------------------
# Human review
# ---------------------------------------------------------------------------


def _review_records(sources: dict[str, Any]) -> list[dict[str, Any]]:
    return sorted(
        sources.values(), key=lambda item: item.get("processed_at", ""), reverse=True
    )


def write_review(config: AutomationConfig, sources: dict[str, Any]) -> Path:
    """Write a local review page listing every draft and its link."""
    records = _review_records(sources)
    uploaded = [r for r in records if r.get("status") == "uploaded"]
    pending = [r for r in records if r.get("status") in ("rendered", "upload_failed")]
    failed = [r for r in records if r.get("status") == "failed"]

    config.review_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# YouTube Shorts review",
        "",
        f"Generated {_now_iso()}",
        "",
        f"- Uploaded drafts: **{len(uploaded)}**",
        f"- Waiting for upload: **{len(pending)}**",
        f"- Failed: **{len(failed)}**",
        "",
        "Uploads use `privacyStatus` from `automation.json` (default **private**). "
        "Open YouTube Studio, watch each draft, then publish it yourself.",
        "",
    ]

    def record_block(record: dict[str, Any]) -> list[str]:
        status = record.get("status", "unknown")
        title = record.get("title") or "(no title)"
        url = record.get("youtube_url")
        block = [f"## {title}", "", f"- Status: `{status}`"]
        if url:
            block.append(f"- Draft link: {url}")
            video_id = record.get("youtube_video_id")
            if video_id:
                block.append(
                    f"- YouTube Studio: https://studio.youtube.com/video/{video_id}/edit"
                )
        block.append(f"- Source: `{record.get('source', '')}`")
        if record.get("privacy_status"):
            block.append(f"- Privacy: `{record.get('privacy_status')}`")
        if record.get("error"):
            block.append(f"- Error: `{record['error']}`")
        for note in record.get("notifications", []) or []:
            block.append(f"- Note: {note}")
        if record.get("description"):
            block.extend(["", "```text", str(record["description"]), "```"])
        block.append("")
        return block

    for heading, group in (
        ("Uploaded drafts", uploaded),
        ("Waiting for upload", pending),
        ("Failed", failed),
    ):
        lines.extend([f"# {heading}", ""])
        if not group:
            lines.extend(["_None._", ""])
        for record in group:
            lines.extend(record_block(record))
    review_path = config.review_file
    review_path.write_text("\n".join(lines), encoding="utf-8")

    html_path = review_path.with_suffix(".html")
    cards: list[str] = []
    for record in records:
        status = html.escape(str(record.get("status", "")))
        title = html.escape(record.get("title") or "(no title)")
        url = record.get("youtube_url")
        link = (
            f'<a href="{html.escape(url)}">Open draft on YouTube</a>'
            if url
            else ""
        )
        desc = html.escape(record.get("description") or "")
        error = html.escape(record.get("error") or "")
        cards.append(
            f'<article><div class="status {status}">{status}</div><h2>{title}</h2>'
            f"<p>{link}</p><pre>{desc}</pre>"
            + (f'<p class="error">{error}</p>' if error else "")
            + "</article>"
        )
    html_path.write_text(
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>YouTube Shorts review</title>
<style>
:root{color-scheme:dark}body{margin:0;padding:32px;background:#0b0d12;color:#f4f7fa;
font-family:Inter,system-ui,sans-serif}main{max-width:860px;margin:auto}
h1{letter-spacing:-.03em}article{border:1px solid #242a32;border-radius:16px;
padding:18px;margin:16px 0;background:#14181d}h2{font-size:1.05rem;margin:8px 0}
a{color:#8ab4ff}.status{font-size:.75rem;text-transform:uppercase;letter-spacing:.08em;
opacity:.8}.uploaded{color:#4ade80}.failed,.upload_failed{color:#ff7b88}
pre{white-space:pre-wrap;font:inherit;opacity:.8;font-size:.9rem}
.error{color:#ff7b88}
</style></head><body><main><h1>YouTube Shorts review</h1>
<p>Uploads are drafts. Watch each one, then publish in YouTube Studio.</p>
"""
        + "\n".join(cards)
        + "</main></body></html>\n",
        encoding="utf-8",
    )
    return review_path


def print_status(config: AutomationConfig) -> None:
    state = load_state(config.state_file)
    records = _review_records(state.get("sources", {}))
    if not records:
        print("No automation runs recorded yet.")
        return
    print(f"State: {config.state_file}")
    for record in records:
        print(
            f"- {record.get('status', 'unknown'):<13} "
            f"{record.get('label', '')} → {record.get('youtube_url') or record.get('job_dir', '')}"
        )
    print(f"Review: {config.review_file}")


def check_config(config: AutomationConfig, *, upload: bool) -> list[str]:
    problems: list[str] = []
    if not shutil_which("ffmpeg") or not shutil_which("ffprobe"):
        problems.append("FFmpeg/FFprobe not found on PATH.")
    if upload and config.youtube.enabled:
        if not config.youtube.token.exists():
            problems.append(
                f"YouTube token missing: {config.youtube.token} "
                "(run `python automation.py --auth`)."
            )
        if not config.youtube.client_secrets.exists():
            problems.append(
                f"OAuth client secrets missing: {config.youtube.client_secrets}."
            )
        try:
            import googleapiclient  # noqa: F401
            import google_auth_oauthlib  # noqa: F401
        except ImportError:
            problems.append(
                "Google API dependencies missing "
                "(pip install -r requirements-automation.txt)."
            )
    return problems


def shutil_which(name: str) -> str | None:
    import shutil

    return shutil.which(name)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scheduled local automation: render one best Short per source, "
            "generate metadata, upload private drafts, and write a review page."
        )
    )
    parser.add_argument(
        "--config", type=Path, default=Path("automation.json"),
        help="Path to automation.json (default: ./automation.json).",
    )
    parser.add_argument("--run", action="store_true", help="Process the inbox and queue.")
    parser.add_argument(
        "--auth", action="store_true",
        help="Run the one-time YouTube OAuth flow and save a token.",
    )
    parser.add_argument(
        "--review", action="store_true",
        help="Rewrite and print the review page for existing runs.",
    )
    parser.add_argument(
        "--status", action="store_true", help="Print the recorded run status."
    )
    parser.add_argument(
        "--check", action="store_true", help="Validate the config without rendering."
    )
    parser.add_argument(
        "--no-upload", action="store_true",
        help="Render packages without uploading (overrides youtube.enabled).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        config = load_config(args.config)
    except AutomationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.auth:
        try:
            token = authorize(config)
        except AutomationError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(f"ERROR: OAuth failed: {exc}", file=sys.stderr)
            return 2
        print(f"Saved YouTube token to {token}")
        return 0

    if args.status:
        print_status(config)
        return 0

    if args.review:
        state = load_state(config.state_file)
        path = write_review(config, state.get("sources", {}))
        print(f"Review written to {path}")
        return 0

    upload = bool(config.youtube.enabled) and not args.no_upload
    problems = check_config(config, upload=upload)
    if args.check or problems:
        if problems:
            for problem in problems:
                print(f"- {problem}", file=sys.stderr)
            return 2
        print("Config OK.")
        print(json.dumps(config.to_dict(), indent=2))
        if not args.run:
            return 0

    if not args.run:
        build_parser().print_help()
        return 0

    try:
        summary = run_once(config, upload=upload)
    except AutomationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Cancelled.", file=sys.stderr)
        return 130

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nReview: {summary['review_file']}")
    if upload:
        print("Drafts are unlisted/private until you publish them in YouTube Studio.")
    else:
        print("Upload disabled: rendered packages only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
