"""Offline tests for the scheduled Shorts automation."""

import json
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

import automation


def write_config(base: Path, **overrides) -> Path:
    data = {
        "inbox": "automation/inbox",
        "queue_file": "automation/queue.txt",
        "output_dir": "automation/ready",
        "state_file": "automation/state.json",
        "review_file": "automation/REVIEW.md",
        "clip_count": 5,
        "layout": "template",
        "youtube": {
            "enabled": True,
            "privacy_status": "private",
            "client_secrets": "automation/client_secret.json",
            "token": "automation/token.json",
        },
    }
    data.update(overrides)
    path = base / "automation.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def fake_clip(tmp: Path) -> SimpleNamespace:
    video = tmp / "clip.mp4"
    video.write_bytes(b"fake")
    captions = tmp / "clip.ass"
    captions.write_text("[Script Info]\n", encoding="utf-8")
    metadata = tmp / "clip.youtube.txt"
    metadata.write_text("TITLE\nTest\n", encoding="utf-8")
    return SimpleNamespace(
        rank=1,
        path=video,
        caption_path=captions,
        youtube_path=metadata,
        text="Kai's GTA 6 boss tells fugitives to shoot! What do I do?",
        layout="template",
        duration=28.0,
        youtube={
            "title": "Kai's GTA 6 boss tells fugitives to shoot!",
            "alternate_titles": ["What do I do"],
            "description": "A test description.\n\n#Gaming #Shorts",
            "hashtags": ["#Gaming", "#Shorts"],
            "tags": ["Gaming", "Shorts"],
        },
    )



class ConfigTests(unittest.TestCase):
    def test_loads_relative_paths_beside_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = automation.load_config(write_config(base))
            self.assertEqual(config.inbox, (base / "automation/inbox").resolve())
            self.assertEqual(
                config.youtube.token, (base / "automation/token.json").resolve()
            )

    def test_forces_one_clip_per_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = automation.load_config(write_config(Path(tmp), clip_count=4))
            self.assertEqual(config.clip_count, 1)

    def test_rejects_unknown_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(automation.AutomationError):
                automation.load_config(write_config(Path(tmp), layout="hologram"))

    def test_rejects_invalid_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(
                Path(tmp), youtube={"enabled": True, "privacy_status": "secret"}
            )
            with self.assertRaises(automation.AutomationError):
                automation.load_config(path)


class SourceDiscoveryTests(unittest.TestCase):
    def _config(self, base: Path, **overrides) -> automation.AutomationConfig:
        return automation.load_config(write_config(base, **overrides))

    def test_collects_old_videos_and_skips_fresh_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = self._config(base)
            config.inbox.mkdir(parents=True)
            old = config.inbox / "old.mp4"
            old.write_bytes(b"x")
            fresh = config.inbox / "fresh.mp4"
            fresh.write_bytes(b"x")
            old_time = time.time() - 3600
            os_utime = __import__("os").utime
            os_utime(old, (old_time, old_time))
            items = automation.collect_sources(config)
            labels = {item.label for item in items}
            self.assertIn("old.mp4", labels)
            self.assertNotIn("fresh.mp4", labels)

    def test_queue_accepts_urls_and_local_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = self._config(base)
            config.queue_file.parent.mkdir(parents=True, exist_ok=True)
            local = base / "queued.mp4"
            local.write_bytes(b"x")
            config.queue_file.write_text(
                "# comment\nhttps://youtu.be/abc\n" + str(local) + "\n",
                encoding="utf-8",
            )
            items = automation.collect_sources(config)
            kinds = {item.kind for item in items}
            self.assertEqual(kinds, {"url", "file"})
            self.assertTrue(any(item.source == "https://youtu.be/abc" for item in items))

    def test_rewrite_queue_removes_completed_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = self._config(base)
            config.queue_file.parent.mkdir(parents=True, exist_ok=True)
            config.queue_file.write_text(
                "https://youtu.be/done\nhttps://youtu.be/keep\n", encoding="utf-8"
            )
            automation.rewrite_queue(config, {"url|https://youtu.be/done"})
            text = config.queue_file.read_text(encoding="utf-8")
            self.assertNotIn("done", text)
            self.assertIn("keep", text)


class UploadPayloadTests(unittest.TestCase):
    def _config(self, tmp: Path) -> automation.AutomationConfig:
        return automation.load_config(write_config(tmp))

    def test_payload_is_private_and_uses_generated_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = self._config(base)
            payload = automation.build_upload_payload(
                fake_clip(base),
                source_label="source.mp4",
                category_id=automation.resolve_category(config, fake_clip(base).youtube),
                privacy_status=config.youtube.privacy_status,
                made_for_kids=config.youtube.made_for_kids,
            )
            self.assertEqual(payload["privacy_status"], "private")
            self.assertFalse(payload["made_for_kids"])
            self.assertEqual(payload["category_id"], automation.GAMING_CATEGORY)
            self.assertEqual(payload["status"], "pending")
            self.assertEqual(payload["title"], "Kai's GTA 6 boss tells fugitives to shoot!")
            self.assertIn("#Gaming", payload["description"])

    def test_category_auto_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self._config(Path(tmp))
            self.assertEqual(
                automation.resolve_category(
                    config, {"title": "GTA clutch", "hashtags": ["#Gaming"]}
                ),
                automation.GAMING_CATEGORY,
            )
            self.assertEqual(
                automation.resolve_category(
                    config, {"title": "Full body workout", "hashtags": ["#Fitness"]}
                ),
                automation.SPORTS_CATEGORY,
            )
            self.assertEqual(
                automation.resolve_category(
                    config, {"title": "A day in my life", "hashtags": ["#Vlog"]}
                ),
                automation.DEFAULT_CATEGORY,
            )

    def test_explicit_category_is_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(
                Path(tmp),
                youtube={
                    "enabled": True,
                    "category_id": "22",
                    "privacy_status": "private",
                },
            )
            config = automation.load_config(path)
            self.assertEqual(
                automation.resolve_category(config, {"title": "GTA", "hashtags": []}),
                "22",
            )

    def test_upload_payload_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            payload = automation.build_upload_payload(
                fake_clip(Path(tmp)),
                source_label="source.mp4",
                category_id="24",
                privacy_status="private",
                made_for_kids=False,
            )
            path = automation.write_upload_payload(payload, Path(tmp))
            restored = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(restored["title"], payload["title"])
            self.assertEqual(restored["status"], "pending")


class StateAndReviewTests(unittest.TestCase):
    def test_state_round_trip_is_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = {"version": 1, "sources": {"a": {"status": "uploaded"}}}
            automation.save_state(path, state)
            self.assertEqual(automation.load_state(path), state)

    def test_review_lists_drafts_and_studio_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = automation.load_config(write_config(base))
            sources = {
                "a": {
                    "status": "uploaded",
                    "title": "A & B <test>",
                    "youtube_video_id": "vid123",
                    "youtube_url": "https://youtube.com/shorts/vid123",
                    "source": "src.mp4",
                    "privacy_status": "private",
                    "description": "#Gaming #Shorts",
                    "processed_at": "2026-01-01T00:00:00+00:00",
                },
                "b": {
                    "status": "failed",
                    "title": "Broken",
                    "error": "boom",
                    "processed_at": "2026-01-02T00:00:00+00:00",
                },
            }
            path = automation.write_review(config, sources)
            text = path.read_text(encoding="utf-8")
            self.assertIn("https://youtube.com/shorts/vid123", text)
            self.assertIn("studio.youtube.com/video/vid123/edit", text)
            self.assertIn("boom", text)
            html_text = path.with_suffix(".html").read_text(encoding="utf-8")
            self.assertIn("A &amp; B &lt;test&gt;", html_text)
            self.assertIn('class="status uploaded"', html_text)


class UploadFlowTests(unittest.TestCase):
    def test_upload_records_video_id_url_and_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = automation.load_config(write_config(base))
            payload = automation.build_upload_payload(
                fake_clip(base),
                source_label="source.mp4",
                category_id="24",
                privacy_status="private",
                made_for_kids=False,
            )

            class FakeRequest:
                def next_chunk(self):
                    return None, {"id": "abc123"}

            class FakeVideos:
                def insert(self, **kwargs):
                    self.insert_kwargs = kwargs
                    return FakeRequest()

                def list(self, **kwargs):
                    class FakeList:
                        def execute(self):
                            return {
                                "items": [
                                    {
                                        "status": {"privacyStatus": "private"},
                                        "snippet": {"title": payload["title"]},
                                    }
                                ]
                            }
                    return FakeList()

            class FakeService:
                def videos(self):
                    return FakeVideos()

            with mock.patch.object(
                automation, "_youtube_service", return_value=FakeService()
            ):
                result = automation.upload_draft(payload, config)

            self.assertEqual(result["status"], "uploaded")
            self.assertEqual(result["youtube_video_id"], "abc123")
            self.assertEqual(
                result["youtube_url"], "https://youtube.com/shorts/abc123"
            )
            self.assertEqual(result["verified_privacy_status"], "private")
            self.assertEqual(result["verified_title"], payload["title"])


class UploadRetryTests(unittest.TestCase):
    def test_rendered_package_is_uploaded_without_rerendering(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = automation.load_config(write_config(base))
            config.output_dir.mkdir(parents=True)
            job_dir = config.output_dir / "job1"
            job_dir.mkdir()
            payload = automation.build_upload_payload(
                fake_clip(job_dir),
                source_label="source.mp4",
                category_id="24",
                privacy_status="private",
                made_for_kids=False,
            )
            upload_file = automation.write_upload_payload(payload, job_dir)
            automation.save_state(
                config.state_file,
                {
                    "version": 1,
                    "sources": {
                        "key1": {
                            "status": "rendered",
                            "label": "source.mp4",
                            "upload_file": str(upload_file),
                            "attempts": 1,
                            "processed_at": "2026-01-01T00:00:00+00:00",
                        }
                    },
                },
            )

            def fake_upload(payload, config):
                payload["status"] = "uploaded"
                payload["youtube_video_id"] = "vid999"
                payload["youtube_url"] = "https://youtube.com/shorts/vid999"
                payload["verified_privacy_status"] = "private"
                return payload

            with mock.patch.object(automation, "upload_draft", side_effect=fake_upload):
                summary = automation.run_once(config, upload=True)

            self.assertEqual(len(summary["retried"]), 1)
            state = automation.load_state(config.state_file)
            self.assertEqual(state["sources"]["key1"]["status"], "uploaded")
            self.assertEqual(
                state["sources"]["key1"]["youtube_url"],
                "https://youtube.com/shorts/vid999",
            )
            saved = json.loads(upload_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["status"], "uploaded")



class StateSkipTests(unittest.TestCase):
    def test_successful_sources_are_not_reprocessed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            config = automation.load_config(write_config(base))
            config.inbox.mkdir(parents=True)
            video = config.inbox / "done.mp4"
            video.write_bytes(b"x")
            old = time.time() - 3600
            __import__("os").utime(video, (old, old))
            key = automation.local_fingerprint(video)
            automation.save_state(
                config.state_file,
                {"version": 1, "sources": {key: {"status": "uploaded"}}},
            )
            summary = automation.run_once(config, upload=False)
            self.assertEqual(summary["processed"], [])
            self.assertTrue(
                any(item["label"] == "done.mp4" for item in summary["skipped"])
            )


if __name__ == "__main__":
    unittest.main()
