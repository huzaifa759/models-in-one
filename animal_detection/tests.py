from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase

from animal_detection.forms import AnimalDetectionForm
from animal_detection.ml import (
    _polygon_to_path,
    _preview_scale,
    merge_fragment_detections,
)


class PolygonToPathTests(SimpleTestCase):
    def test_builds_closed_svg_path(self):
        points = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
        path = _polygon_to_path(points, scale_x=0.5, scale_y=0.5)
        self.assertIsNotNone(path)
        self.assertTrue(path.startswith("M "))
        self.assertTrue(path.endswith(" Z"))

    def test_returns_none_for_too_few_points(self):
        self.assertIsNone(_polygon_to_path([(0, 0), (1, 1)], 1.0, 1.0))


class PreviewScaleTests(SimpleTestCase):
    def test_scales_to_preview_dimensions(self):
        from PIL import Image

        img = Image.new("RGB", (800, 400))
        sx, sy = _preview_scale(img, (400, 200))
        self.assertEqual(sx, 0.5)
        self.assertEqual(sy, 0.5)


class MergeFragmentTests(SimpleTestCase):
    def test_merges_nearby_fragments(self):
        body = {
            "label": "dog",
            "confidence": 47.8,
            "points": [(10, 10), (90, 10), (90, 80), (10, 80)],
        }
        tail = {
            "label": "dog",
            "confidence": 35.5,
            "points": [(85, 5), (95, 5), (95, 40), (85, 40)],
        }
        merged = merge_fragment_detections([body, tail])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["label"], "dog")
        self.assertEqual(merged[0]["confidence"], 47.8)

    def test_keeps_separate_animals_apart(self):
        left = {
            "label": "cat",
            "confidence": 80.0,
            "points": [(10, 10), (40, 10), (40, 40), (10, 40)],
        }
        right = {
            "label": "cat",
            "confidence": 75.0,
            "points": [(200, 10), (230, 10), (230, 40), (200, 40)],
        }
        merged = merge_fragment_detections([left, right])
        self.assertEqual(len(merged), 2)


class AnimalDetectionFormTests(SimpleTestCase):
    def test_requires_file_or_url(self):
        form = AnimalDetectionForm({})
        self.assertFalse(form.is_valid())
        self.assertIn("Please upload an image or provide an image URL.", str(form.errors))

    def test_rejects_both_file_and_url(self):
        form = AnimalDetectionForm(
            {"image_url": "https://example.com/cat.jpg"},
            {
                "image_file": SimpleUploadedFile(
                    "cat.jpg", b"fake", content_type="image/jpeg"
                )
            },
        )
        self.assertFalse(form.is_valid())

    def test_accepts_url_only(self):
        form = AnimalDetectionForm({"image_url": "https://example.com/cat.jpg"})
        self.assertTrue(form.is_valid())

    def test_rejects_non_http_url(self):
        form = AnimalDetectionForm({"image_url": "ftp://example.com/cat.jpg"})
        self.assertFalse(form.is_valid())
