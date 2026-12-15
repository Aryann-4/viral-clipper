"""Offline tests for the split (streamer top / gameplay bottom) layout."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import app


class FacecamCropParsingTests(unittest.TestCase):
    def test_parses_normalized_tuple(self):
        self.assertEqual(
            app.parse_facecam_crop("0.70, 0.55, 0.28, 0.40"),
            (0.70, 0.55, 0.28, 0.40),
        )

    def test_empty_values_mean_auto_detect(self):
        self.assertIsNone(app.parse_facecam_crop(""))
        self.assertIsNone(app.parse_facecam_crop(None))

    def test_rejects_out_of_bounds_crop(self):
        with self.assertRaises(ValueError):
            app.parse_facecam_crop("0.8,0.8,0.3,0.3")
        with self.assertRaises(ValueError):
            app.parse_facecam_crop("0,0,0,0.4")
        with self.assertRaises(ValueError):
            app.parse_facecam_crop("left,top,right,bottom")


class FacecamPixelTests(unittest.TestCase):
    def test_outputs_even_in_bounds_pixels(self):
        media = SimpleNamespace(width=1920, height=1080)
        x, y, w, h = app._facecam_pixels(media, (0.71, 0.53, 0.29, 0.45))
        self.assertEqual((x % 2, y % 2, w % 2, h % 2), (0, 0, 0, 0))
        self.assertLessEqual(x + w, media.width)
        self.assertLessEqual(y + h, media.height)
        self.assertGreater(w, 0)
        self.assertGreater(h, 0)

    def test_clamps_oversized_crop(self):
        media = SimpleNamespace(width=640, height=480)
        x, y, w, h = app._facecam_pixels(media, (0.9, 0.9, 1.0, 1.0))
        self.assertGreaterEqual(x, 0)
        self.assertGreaterEqual(y, 0)
        self.assertLessEqual(x + w, media.width)
        self.assertLessEqual(y + h, media.height)


class SplitFilterTests(unittest.TestCase):
    def test_split_script_stacks_webcam_over_gameplay(self):
        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            script = app._write_filter_script(
                workdir,
                None,
                "0",
                layout="split",
                facecam_pixels=(1280, 720, 480, 360),
            )
            text = script.read_text(encoding="utf-8")
            self.assertIn("split=2[top][bot]", text)
            self.assertIn("crop=w=480:h=360:x=1280:y=720", text)
            self.assertIn(
                f"vstack=inputs=2,fps={app.OUTPUT_FPS}", text
            )
            self.assertIn(f"crop={app.TARGET_WIDTH}:{app.SPLIT_TOP_HEIGHT}", text)
            self.assertIn(
                f"crop={app.TARGET_WIDTH}:{app.SPLIT_BOTTOM_HEIGHT}", text
            )

    def test_split_requires_a_webcam_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(app.ClipperError):
                app._write_filter_script(
                    Path(tmp), None, "0", layout="split", facecam_pixels=None
                )

    def test_full_layout_uses_single_vertical_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = app._write_filter_script(
                Path(tmp), None, "max(0,(in_w-1080)/2)", layout="full"
            )
            text = script.read_text(encoding="utf-8")
            self.assertIn("scale=1080:1920", text)
            self.assertNotIn("vstack", text)


class StableFaceClusterTests(unittest.TestCase):
    def test_prefers_persistent_webcam_over_gameplay_faces(self):
        detections = []
        for i in range(20):
            jitter = (i % 3 - 1) * 0.004
            detections.append((0.08 + jitter, 0.35 - jitter, 0.10, 0.15))
            # A smaller static face, such as a scoreboard overlay.
            detections.append((0.77, 0.10, 0.05, 0.06))
            # Moving faces inside the gameplay.
            detections.append((0.30 + 0.02 * i, 0.60 - 0.01 * i, 0.04, 0.06))
        result = app._stable_face_cluster(detections, 20)
        self.assertIsNotNone(result)
        cx, cy, fw, fh = result
        self.assertAlmostEqual(cx, 0.08, delta=0.02)
        self.assertAlmostEqual(cy, 0.35, delta=0.02)
        self.assertAlmostEqual(fw, 0.10, delta=0.02)
        self.assertAlmostEqual(fh, 0.15, delta=0.02)

    def test_ignores_faces_that_do_not_persist(self):
        detections = [(0.3, 0.4, 0.1, 0.1), (0.31, 0.41, 0.1, 0.1)]
        self.assertIsNone(app._stable_face_cluster(detections, 20))

    def test_handles_no_detections(self):
        self.assertIsNone(app._stable_face_cluster([], 20))


class TemplateLayoutTests(unittest.TestCase):
    def test_template_filter_uses_smaller_top_band_and_brand(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = app._write_filter_script(
                Path(tmp), None, "0", layout="template",
                facecam_pixels=(10, 20, 300, 200), brand_input=1, brand_width=0.35,
            )
            text = script.read_text(encoding="utf-8")
            self.assertIn(f"crop={app.TARGET_WIDTH}:{app.TEMPLATE_TOP_HEIGHT}", text)
            self.assertIn("overlay=W-w:H-h[vout]", text)

    def test_template_caption_contains_headline_quote_and_subtitle(self):
        words = [app.Word(0.2, 0.8, "HELLO"), app.Word(0.9, 1.4, "WORLD")]
        with tempfile.TemporaryDirectory() as tmp:
            p = app.build_template_ass_captions(
                words, 0.0, 2.0, Path(tmp) / "c.ass",
                headline="Test headline", quote="BIG QUOTE!",
            )
            text = p.read_text(encoding="utf-8")
            self.assertIn("Style: Headline", text)
            self.assertIn("Style: Quote", text)
            self.assertIn("Style: Sub", text)
            self.assertIn("BIG", text)
            self.assertIn("QUOTE", text)

    def test_auto_helpers_return_non_empty_text(self):
        h = app.auto_headline("Kai tells fugitives to shoot and shoot yourselves")
        q = app.auto_quote("Kai tells fugitives to shoot and shoot yourselves")
        self.assertTrue(h)
        self.assertTrue(q)
        self.assertLessEqual(len(app._wrap_text_lines(q, 14, 2)), 2)


class SplitCaptionTests(unittest.TestCase):
    def test_seam_captions_are_positioned(self):
        words = [app.Word(0.2, 0.8, "HELLO"), app.Word(0.9, 1.4, "WORLD")]
        with tempfile.TemporaryDirectory() as tmp:
            path = app.build_ass_captions(
                words, 0.0, 2.0, Path(tmp) / "captions.ass",
                caption_y=app.SPLIT_CAPTION_Y,
            )
            text = path.read_text(encoding="utf-8")
            self.assertIn(f"\\pos({app.TARGET_WIDTH // 2},{app.SPLIT_CAPTION_Y})", text)
            self.assertIn(",5,70,70,0,1", text)

    def test_default_captions_use_bottom_margin(self):
        words = [app.Word(0.2, 0.8, "HELLO")]
        with tempfile.TemporaryDirectory() as tmp:
            path = app.build_ass_captions(
                words, 0.0, 2.0, Path(tmp) / "captions.ass"
            )
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\\pos(", text)
            self.assertIn(",2,70,70,330,1", text)


class CameraPlanTests(unittest.TestCase):
    def _audio(self, duration: float, peaks=(3.0, 8.0, 14.0)) -> app.AudioEnergy:
        import numpy as np

        db = np.full(int(duration / 0.05), -40.0)
        for time in peaks:
            index = int(time / 0.05)
            db[max(0, index - 4) : index + 5] = -12.0
        return app.AudioEnergy(
            db=db, hop_seconds=0.05, p10=-60.0, p50=-42.0, p90=-20.0
        )

    def test_shot_plan_builds_hook_push_and_loop_release(self):
        import numpy as np

        motion = np.abs(np.sin(np.linspace(0, 20, 4 * 24))).astype(float)
        plan = app.build_shot_plan(
            24.0,
            motion=motion,
            motion_fps=4.0,
            audio=self._audio(24.0),
            layout="full",
        )
        self.assertGreaterEqual(len(plan.shots), 2)
        self.assertEqual(plan.shots[0].label, "hook push-in")
        self.assertEqual(plan.shots[-1].zoom_end, 1.0)
        for shot in plan.shots:
            self.assertGreaterEqual(shot.zoom_start, 1.0)
            self.assertLessEqual(shot.zoom_end, app.CAMERA_MAX_ZOOM + 1e-6)
            self.assertLess(shot.start, shot.end)
        self.assertAlmostEqual(plan.shots[0].end, plan.shots[1].start)

    def test_zoom_expression_is_time_based_and_bounded(self):
        plan = app.build_shot_plan(12.0, layout="template")
        expression = app.zoom_expression(plan)
        self.assertIn("if(lt(time,", expression)
        self.assertTrue(expression.startswith("if("))

    def test_camera_filter_uses_zoompan_and_keeps_bands(self):
        plan = app.build_shot_plan(20.0, layout="template")
        with tempfile.TemporaryDirectory() as tmp:
            path = app._write_filter_script(
                Path(tmp), None, "0", layout="template",
                facecam_pixels=(10, 20, 300, 200), shot_plan=plan,
            )
            text = path.read_text(encoding="utf-8")
            self.assertIn("zoompan", text)
            self.assertIn(f"s={app.TARGET_WIDTH}x{app.TEMPLATE_TOP_HEIGHT}", text)
            self.assertIn("vstack=inputs=2", text)
            self.assertIn("[vout]", text)

    def test_camera_off_keeps_steady_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = app._write_filter_script(
                Path(tmp), None, "0", layout="full",
            )
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("zoompan", text)
            self.assertIn("[vout]", text)

    def test_payoff_profile_prefers_midclip_peak(self):
        audio = self._audio(20.0, peaks=(12.0,))
        profile = audio.payoff_profile(0.0, 20.0)
        self.assertGreater(profile["payoff"], 0.6)
        self.assertAlmostEqual(profile["peak_position"], 0.6, delta=0.05)

    def test_peak_times_finds_loud_beats(self):
        audio = self._audio(20.0, peaks=(4.0, 11.0))
        peaks = audio.peak_times(0.0, 20.0)
        self.assertTrue(any(abs(peak - 4.0) < 0.4 for peak in peaks))
        self.assertTrue(any(abs(peak - 11.0) < 0.4 for peak in peaks))


class YouTubeMetadataTests(unittest.TestCase):
    TEXT = (
        "I tried the 5am morning routine for 30 days and it completely "
        "changed my energy. Here is the honest truth about waking up early."
    )

    def test_generates_a_bounded_title_with_emoji(self):
        metadata = app.generate_youtube_metadata(self.TEXT, layout="full")
        self.assertLessEqual(len(metadata.title), 76)
        self.assertGreaterEqual(len(metadata.title), 18)
        self.assertIn("✨", metadata.title)

    def test_generates_distinct_alternate_titles(self):
        metadata = app.generate_youtube_metadata(self.TEXT, layout="full")
        keys = [metadata.title.lower()] + [
            title.lower() for title in metadata.alternate_titles
        ]
        self.assertEqual(len(keys), len(set(keys)))
        for title in metadata.alternate_titles:
            self.assertLessEqual(len(title), 72)

    def test_description_has_summary_hook_cta_and_hashtags(self):
        metadata = app.generate_youtube_metadata(self.TEXT, layout="template")
        self.assertIn("Watch until the end", metadata.description)
        self.assertIn("streamer moments", metadata.description)
        self.assertIn("#Shorts", metadata.description)
        for hashtag in metadata.hashtags:
            self.assertIn(hashtag, metadata.description)

    def test_gaming_layout_gets_gaming_hashtags(self):
        metadata = app.generate_youtube_metadata(
            "Kai's GTA 6 boss tells fugitives to shoot and shoot yourselves!",
            layout="template",
        )
        self.assertIn("#Gaming", metadata.hashtags)
        self.assertIn("#GTA", metadata.hashtags)
        self.assertLessEqual(len(metadata.hashtags), 8)

    def test_text_writer_marks_sections_and_rank(self):
        metadata = app.generate_youtube_metadata(self.TEXT, layout="full")
        text = metadata.to_text(rank=2)
        for heading in ("CLIP 2", "TITLE", "ALTERNATE TITLES", "DESCRIPTION",
                        "HASHTAGS", "TAGS"):
            self.assertIn(heading, text)
        self.assertIn(metadata.title, text)
        self.assertTrue(text.endswith("\n"))

    def test_falls_back_when_transcript_is_empty(self):
        metadata = app.generate_youtube_metadata("", layout="full")
        self.assertTrue(metadata.title)
        self.assertTrue(metadata.description)
        self.assertIn("#Shorts", metadata.hashtags)

    def test_round_trips_through_manifest_dict(self):
        metadata = app.generate_youtube_metadata(self.TEXT, layout="split")
        restored = app.YouTubeMetadata.from_dict(metadata.to_dict())
        self.assertEqual(restored.to_dict(), metadata.to_dict())


if __name__ == "__main__":
    unittest.main()
