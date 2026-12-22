import inspect
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.core import detection as detection_module
from src.core.detector import registry as detector_registry
from src.core.detector.aux_yolo import (
    detect_aux_yolo_lines,
    merge_aux_yolo_lines,
    maybe_merge_with_aux_yolo,
    normalize_aux_overlap_threshold,
)
from src.core.detector.data_types import DetectionResult, TextBlock, TextLine
from src.core.detector.base import BaseTextDetector
from src.core.detector.backends.default_backend import DefaultBackend
from src.core.detector.backends.yolo_backend import (
    DEFAULT_DETECT_SIZE as DEFAULT_YOLO_DETECT_SIZE,
    YoloBackend,
)
from src.core.detector.postprocess import complete_text_regions, filter_panel_rules, merge_overlapping_blocks
from src.core.detector.geometry import merge_gap
from src.core.detector.textline_merge import build_text_block_from_lines, merge_textlines
from src.core.large_image_detection import LargeImageDetectorWrapper
from src.utils.image_rearrange import (
    PatchInfo,
    RearrangeContext,
    merge_lines_from_patches,
    merge_masks_from_patches,
)


def make_line(x1: int, y1: int, x2: int, y2: int) -> TextLine:
    return TextLine(
        pts=np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.int32,
        ),
        confidence=0.95,
    )


class AuxYoloDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (240, 160), "white")

    def tearDown(self) -> None:
        self.image.close()

    def test_panel_rules_are_filtered_without_losing_tiny_marks(self) -> None:
        pixels = np.full((80, 192, 3), 235, dtype=np.uint8)
        pixels[6:21] = (96, 116, 133)
        for row in range(18, 25):
            pixels[row, row % 3::5] = (31, 43, 51)
        pixels[38:40] = 35
        pixels[37, 112] = 20  # A tiny glyph breaks an otherwise straight rule.
        pixels[61, 25:165] = 25  # A bounded dash has endpoints inside the box.
        coords = [(12, 20, 180, 24), (12, 37, 180, 41), (12, 60, 180, 63)]
        for vertical in (False, True):
            with self.subTest(vertical=vertical):
                image = pixels.swapaxes(0, 1) if vertical else pixels
                lines = [
                    make_line(y1, x1, y2, x2) if vertical else make_line(x1, y1, x2, y2)
                    for x1, y1, x2, y2 in coords
                ]
                actual = filter_panel_rules(image, lines)
                self.assertEqual([line.xyxy for line in actual], [line.xyxy for line in lines[1:]])

    def test_continuous_ornament_is_not_a_string_of_repeated_letters(self) -> None:
        pixels = np.full((88, 218, 3), 226, np.uint8)
        for x in range(12, 204, 24):
            # Crosspieces of a repeating rail continue through the whole band.
            pixels[16:19, x:x+24] = 40
            pixels[9:29, x+6:x+10] = 40
            # The same shape in separate characters has distinct gaps.
            pixels[56:59, x+3:x+20] = 40
            pixels[49:69, x+6:x+10] = 40
        pixels[15, 75] = 62
        for vertical in (False, True):
            image = pixels.swapaxes(0, 1) if vertical else pixels
            lines = [make_line(y, 12, y+20, 204) if vertical else make_line(12, y, 204, y+20)
                     for y in (9, 49)]
            for line in lines:
                line.confidence = 0.76
            self.assertEqual(filter_panel_rules(image, lines), lines[1:])

    def test_merge_aux_detection_adds_non_overlapping_box(self) -> None:
        main_lines = [make_line(10, 20, 40, 60)]
        aux_lines = [make_line(120, 20, 160, 60)]

        merged = merge_aux_yolo_lines(
            main_lines,
            aux_lines,
            overlap_threshold=0.1,
        )

        self.assertEqual(len(merged), 2)
        self.assertEqual(sorted(line.xyxy for line in merged), [(10, 20, 40, 60), (120, 20, 160, 60)])

    def test_merge_aux_detection_drops_overlapping_box_without_replacement(self) -> None:
        main_line = make_line(10, 20, 70, 80)
        main_lines = [main_line]
        aux_lines = [make_line(20, 30, 60, 70)]

        merged = merge_aux_yolo_lines(
            main_lines,
            aux_lines,
            overlap_threshold=0.1,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].xyxy, main_line.xyxy)

    def test_merge_aux_detection_replaces_fully_contained_smaller_main_boxes(self) -> None:
        left_line = make_line(20, 20, 40, 60)
        right_line = make_line(45, 20, 65, 60)
        main_lines = [left_line, right_line]
        aux_lines = [make_line(10, 10, 90, 90)]

        merged = merge_aux_yolo_lines(
            main_lines,
            aux_lines,
            overlap_threshold=0.1,
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].xyxy, (10, 10, 90, 90))

    def test_aux_detection_skips_when_main_detector_is_yolo(self) -> None:
        main_line = make_line(10, 20, 40, 60)

        with mock.patch("src.core.detector.aux_yolo.detect_aux_yolo_lines", side_effect=AssertionError("should not call aux detect")):
            merged = maybe_merge_with_aux_yolo(
                np.zeros((20, 20, 3), dtype=np.uint8),
                [main_line],
                detector_type="yolo",
                enabled=True,
                conf_threshold=0.4,
                overlap_threshold=0.1,
            )

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].xyxy, main_line.xyxy)

    def test_aux_detection_propagates_aux_detector_failure(self) -> None:
        main_line = make_line(10, 20, 40, 60)

        with mock.patch(
            "src.core.detector.aux_yolo.detect_aux_yolo_lines",
            side_effect=RuntimeError("aux failed"),
        ), self.assertRaisesRegex(RuntimeError, "aux failed"):
            maybe_merge_with_aux_yolo(
                np.zeros((20, 20, 3), dtype=np.uint8),
                [main_line],
                detector_type="default",
                enabled=True,
                conf_threshold=0.4,
                overlap_threshold=0.1,
            )

    def test_aux_detection_can_recover_from_empty_main_result(self) -> None:
        aux_line = make_line(80, 20, 120, 60)

        merged = maybe_merge_with_aux_yolo(
            np.zeros((80, 160, 3), dtype=np.uint8),
            [],
            detector_type="default",
            enabled=True,
            aux_detector=mock.Mock(_detect_raw=mock.Mock(return_value=([aux_line], None))),
        )

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].xyxy, aux_line.xyxy)

    def test_aux_threshold_rejects_invalid_values_instead_of_clamping(self) -> None:
        for value in (-0.1, 1.1, float("nan"), "0.5", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_aux_overlap_threshold(value)

    def test_detect_with_optional_saber_refinement_runs_aux_before_saber(self) -> None:
        main_result = DetectionResult(
            blocks=[TextBlock(lines=[make_line(10, 20, 40, 60)])],
            raw_lines=[make_line(10, 20, 40, 60)],
        )

        with mock.patch.object(detection_module, "detect", return_value=main_result) as detect_mock, \
             mock.patch.object(detection_module, "apply_saber_yolo_refinement", return_value=main_result) as saber_mock:
            result = detection_module._detect_with_optional_saber_refinement(
                self.image,
                detector_type="default",
                edge_ratio_threshold=0.0,
                merge_lines=None,
                enable_aux_yolo_detection=True,
                aux_yolo_conf_threshold=0.55,
                aux_yolo_overlap_threshold=0.2,
                enable_saber_yolo_refine=True,
                saber_yolo_refine_overlap_threshold=0.35,
            )

        self.assertIs(result, main_result)
        self.assertEqual(detect_mock.call_count, 1)
        self.assertEqual(saber_mock.call_count, 1)
        self.assertIs(saber_mock.call_args.args[1], main_result)
        self.assertEqual(detect_mock.call_args.kwargs["enable_aux_yolo_detection"], True)
        self.assertEqual(detect_mock.call_args.kwargs["aux_yolo_conf_threshold"], 0.55)
        self.assertEqual(detect_mock.call_args.kwargs["aux_yolo_overlap_threshold"], 0.2)

    def test_long_strips_keep_short_replies_but_filter_smaller_decorative_fragments(self):
        word = TextBlock(lines=[make_line(10, 10, 100, 40)])
        speck = TextBlock(lines=[make_line(30, 100, 40, 110)])
        blocks = [word, speck]
        keep = detection_module._filter_small_text_blocks
        for size in ((800, 3840), (800, 10000), (10000, 800)):
            self.assertEqual(keep(blocks, *size, 0.05), [word])
            self.assertEqual(keep(blocks, *size, 0.1), [])
            self.assertEqual(keep(blocks, *size, 0), blocks)
        self.assertEqual(keep(blocks, 800, 1400, 0.1), [word])
        fragment = TextBlock(lines=[make_line(30, 90, 80, 130)])
        self.assertEqual(keep([fragment], 800, 10000, 0.05), [])
        with mock.patch.object(detection_module.constants, "LARGE_IMAGE_ENABLED", False):
            self.assertEqual(keep(blocks, 800, 10000, 0.05), [])

    def test_confident_short_replies_use_the_slice_scale_only_with_primary_evidence(self):
        reply = make_line(20, 40, 68, 60)
        weak = make_line(20, 100, 68, 120)
        weak.confidence = 0.52
        tiny = make_line(20, 200, 40, 212)
        extra = make_line(20, 300, 68, 320)
        blocks = [TextBlock(lines=[line]) for line in (reply, weak, tiny, extra)]
        keep = detection_module._filter_small_text_blocks
        for size in ((800, 12000), (12000, 800)):
            self.assertEqual(keep(blocks, *size, 0.05, raw_lines=[reply, weak, tiny]), blocks[:1])
            self.assertEqual(keep(blocks, *size, 0.1, raw_lines=[reply, weak, tiny]), [])
        self.assertEqual(keep(blocks, 800, 3000, 0.05, raw_lines=[reply]), [])

    def test_small_recovery_can_confirm_a_weak_line_but_not_a_nearby_pattern(self):
        primary = make_line(25, 40, 50, 60)
        primary.confidence = 0.62
        recovered = TextBlock(lines=[make_line(20, 39, 65, 61)])
        neighbour = TextBlock(lines=[make_line(49, 39, 89, 61)])
        for size in ((800, 10000), (10000, 800)):
            kept = detection_module._filter_small_text_blocks(
                [TextBlock(lines=[primary]), recovered, neighbour], *size, 0.05, raw_lines=[primary],
            )
            self.assertEqual(kept, [recovered])

    def test_detectors_share_one_page_and_sort_final_groups_once(self):
        self.image.putpixel((0, 0), (18, 90, 42))
        left = make_line(15, 40, 65, 60)
        right = make_line(130, 40, 180, 60)
        mask = np.zeros((160, 240), np.uint8)
        mask[40:60, 130:180] = 255
        for recover in (True, False):
            lines = [left] if recover else [left, right]
            main = DetectionResult([TextBlock(lines=[line]) for line in lines], mask, lines)
            reference = DetectionResult([TextBlock(lines=[right])])
            with mock.patch.object(detection_module, "detect", return_value=main) as primary, mock.patch(
                "src.core.detector.refinement.detect", return_value=reference,
            ) as auxiliary, mock.patch("src.core.detector.smart_sort.get_panels_from_array", return_value=[]) as panels:
                result = detection_module.get_bubble_detection_result_with_auto_directions(
                    self.image, detector_type="default", enable_saber_yolo_refine=True,
                )
            frame = primary.call_args.args[0]
            self.assertEqual(frame[0, 0].tolist(), [42, 90, 18])
            self.assertIs(auxiliary.call_args.args[0], frame)
            self.assertEqual(primary.call_args.kwargs["sort_method"], "none")
            panels.assert_called_once_with(frame)
            self.assertEqual(result["coords"], [right.xyxy, left.xyxy])

    def test_adjacent_rows_obey_the_configured_gap_ratio(self):
        lines = [make_line(5, y, 110, y + 20) for y in (5, 27, 66, 114)]
        self.assertEqual([len(b.lines) for b in merge_textlines(lines, 180, 160)], [3, 1])
        split = merge_textlines(lines, 180, 160, edge_ratio_threshold=1.5)
        self.assertEqual([len(b.lines) for b in split], [2, 1, 1])

    def test_abrupt_gap_separates_dialogue_without_splitting_evenly_spaced_lines(self):
        for vertical in (False, True):
            for positions, expected in [((0, 60, 175), [2, 1]), ((0, 115, 230), [3])]:
                lines = [
                    make_line(i, 10, i + 60, 210) if vertical else make_line(10, i, 210, i + 60)
                    for i in positions
                ]
                blocks = merge_textlines(lines, 320, 320)
                self.assertEqual([len(b.lines) for b in blocks], expected)

    def test_tiny_fragments_do_not_block_recovery_of_a_complete_word(self):
        pieces = [make_line(30, 30, 34, 34), make_line(43, 30, 48, 34)]
        mask = np.zeros((160, 240), np.uint8)
        mask[30:40, 30:63] = 255
        original = DetectionResult([TextBlock(lines=[line]) for line in pieces], mask, pieces)
        refs = [make_line(27, 28, 68, 44), make_line(150, 101, 152, 105)]
        mask[101:106, 150:153] = 255
        reference = DetectionResult([TextBlock(lines=[line]) for line in refs], raw_lines=refs)
        with mock.patch.object(detection_module, "detect", return_value=original), mock.patch(
            "src.core.detector.refinement.detect", return_value=reference,
        ):
            result = detection_module.get_bubble_detection_result_with_auto_directions(
                self.image, detector_type="default", enable_saber_yolo_refine=True,
                min_text_block_area_percent=0.1,
            )
        self.assertEqual(result["coords"], [refs[0].xyxy])

    def test_auto_direction_detection_propagates_main_detector_failure(self) -> None:
        with mock.patch.object(
            detection_module,
            "_detect_with_optional_saber_refinement",
            side_effect=RuntimeError("detector failed"),
        ), self.assertRaisesRegex(RuntimeError, "detector failed"):
            detection_module.get_bubble_detection_result_with_auto_directions(
                self.image
            )

    def test_large_image_detection_runs_aux_on_empty_patch_result(self) -> None:
        line = make_line(10, 10, 40, 40)
        fake_detector = mock.Mock()
        fake_detector.requires_merge = False
        fake_detector.detector_id = "default"
        fake_detector._detect_raw.return_value = ([], None)
        wrapper = LargeImageDetectorWrapper(detector=fake_detector, target_size=1536)

        context = RearrangeContext(
            is_rearranged=True,
            original_height=120,
            original_width=120,
            patches_info=[
                PatchInfo(
                    top=0,
                    bottom=120,
                    down_scale_ratio=1.0,
                    pad_height=0,
                    pad_width=0,
                )
            ],
        )

        with mock.patch("src.core.large_image_detection.slice_image_for_detection", return_value=([np.zeros((64, 64, 3), dtype=np.uint8)], context)), \
             mock.patch("src.core.large_image_detection.transform_textlines_to_original", return_value=[line]), \
             mock.patch("src.core.large_image_detection.maybe_merge_with_aux_yolo", return_value=[line]):
            result = wrapper._detect_with_slicing(
                np.zeros((120, 120, 3), dtype=np.uint8),
                120,
                120,
                merge_lines=False,
                edge_ratio_threshold=0.0,
                enable_aux_yolo_detection=True,
            )

        self.assertEqual(len(result.raw_lines), 1)
        self.assertEqual(result.raw_lines[0].xyxy, line.xyxy)

    def test_large_image_detection_propagates_mask_merge_failure(self) -> None:
        line = make_line(10, 10, 40, 40)
        fake_detector = mock.Mock()
        fake_detector.requires_merge = False
        fake_detector.detector_id = "default"
        fake_detector._detect_raw.return_value = (
            [line],
            np.zeros((64, 64), dtype=np.uint8),
        )
        wrapper = LargeImageDetectorWrapper(detector=fake_detector, target_size=1536)
        context = RearrangeContext(
            is_rearranged=True,
            original_height=120,
            original_width=120,
            patches_info=[
                PatchInfo(
                    top=0,
                    bottom=120,
                    down_scale_ratio=1.0,
                    pad_height=0,
                    pad_width=0,
                )
            ],
        )

        with mock.patch(
            "src.core.large_image_detection.slice_image_for_detection",
            return_value=([np.zeros((64, 64, 3), dtype=np.uint8)], context),
        ), mock.patch(
            "src.core.large_image_detection.transform_textlines_to_original",
            return_value=[line],
        ), mock.patch(
            "src.core.large_image_detection.merge_masks_from_patches",
            side_effect=RuntimeError("mask merge failed"),
        ), self.assertRaisesRegex(RuntimeError, "mask merge failed"):
            wrapper._detect_with_slicing(
                np.zeros((120, 120, 3), dtype=np.uint8),
                120,
                120,
                merge_lines=False,
                edge_ratio_threshold=0.0,
            )

    def test_large_image_registry_propagates_wrapper_failure(self) -> None:
        fake_detector = mock.Mock()
        with mock.patch.object(
            detector_registry,
            "get_detector",
            return_value=fake_detector,
        ), mock.patch(
            "src.core.large_image_detection.LargeImageDetectorWrapper.detect",
            side_effect=RuntimeError("slice failed"),
        ), self.assertRaisesRegex(RuntimeError, "slice failed"):
            detector_registry.detect(
                self.image,
                enable_large_image=True,
            )

    def test_overlapping_slices_do_not_double_count_a_row_or_drop_one_sided_text(self):
        first = make_line(20, 60, 90, 72)
        partial = make_line(20, 80, 66, 86)
        full = make_line(19, 79, 90, 93)
        last = make_line(20, 100, 90, 113)
        rows = merge_lines_from_patches([[first, partial], [full, last]])
        self.assertCountEqual([line.xyxy for line in rows], [first.xyxy, full.xyxy, last.xyxy])

    def test_mask_overlap_retains_strokes_seen_on_either_side_in_both_orientations(self):
        for horizontal in (False, True):
            context = RearrangeContext(
                is_rearranged=True, transpose=horizontal,
                original_height=2 if horizontal else 6,
                original_width=6 if horizontal else 2,
                patches_info=[PatchInfo(0, 4, 1.0, 0, 0), PatchInfo(2, 6, 1.0, 0, 0)],
            )
            top = np.zeros((4, 2), np.uint8)
            bottom = np.zeros_like(top)
            top[2, 0] = 255
            bottom[1, 1] = 197
            expected = np.zeros((6, 2), np.uint8)
            expected[2, 0], expected[3, 1] = 255, 197
            merged = merge_masks_from_patches([top, bottom], context)
            np.testing.assert_array_equal(merged, expected.T if horizontal else expected)

    def test_mask_merge_preserves_patch_index_and_uint8_range(self) -> None:
        context = RearrangeContext(
            is_rearranged=True,
            original_height=6,
            original_width=2,
            patches_info=[
                PatchInfo(0, 2, 1.0, 0, 0),
                PatchInfo(2, 4, 1.0, 0, 0),
                PatchInfo(4, 6, 1.0, 0, 0),
            ],
        )

        merged = merge_masks_from_patches(
            [
                np.full((2, 2), 64, dtype=np.uint8),
                None,
                np.full((2, 2), 128, dtype=np.uint8),
            ],
            context,
        )

        self.assertIsNotNone(merged)
        np.testing.assert_array_equal(merged[:2], np.full((2, 2), 64, dtype=np.uint8))
        np.testing.assert_array_equal(merged[2:4], np.zeros((2, 2), dtype=np.uint8))
        np.testing.assert_array_equal(merged[4:], np.full((2, 2), 128, dtype=np.uint8))

    def test_raw_detector_contract_rejects_misaligned_mask(self) -> None:
        with self.assertRaisesRegex(ValueError, "掩码尺寸"):
            BaseTextDetector._validate_raw_result(
                ([make_line(0, 0, 4, 4)], np.zeros((3, 4), dtype=np.uint8)),
                4,
                4,
            )

    def test_textline_clip_refreshes_cached_geometry(self) -> None:
        line = make_line(-100, 0, 100, 10)
        self.assertEqual(line.direction, "h")
        _ = line.xyxy

        line.clip(5, 10)

        self.assertEqual(line.xyxy, (0, 0, 5, 10))
        self.assertEqual(line.direction, "v")

    def test_zero_confidence_line_keeps_zero_block_confidence(self) -> None:
        line = make_line(0, 0, 10, 10)
        line.confidence = 0.0

        block = build_text_block_from_lines([line])

        self.assertIsNotNone(block)
        self.assertEqual(block.prob, 0.0)

    def test_default_detector_keeps_valid_low_confidence_boxes_and_drops_tiny_boxes(self) -> None:
        class FakeTensor:
            def __init__(self, value: np.ndarray) -> None:
                self.value = value

            def sigmoid(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.value

        backend = object.__new__(DefaultBackend)
        backend.model = mock.Mock(
            return_value=(
                FakeTensor(np.zeros((1, 2, 2, 2), dtype=np.float32)),
                FakeTensor(np.zeros((1, 1, 4, 4), dtype=np.float32)),
            )
        )
        backend.seg_rep = mock.Mock(
            return_value=(
                [
                    np.array(
                        [
                            [[0, 0], [5, 0], [5, 5], [0, 5]],
                            [[1, 1], [7, 1], [7, 7], [1, 7]],
                            [[1, 1], [3, 1], [3, 3], [1, 3]],
                            [[0, 0], [0, 0], [0, 0], [0, 0]],
                        ],
                        dtype=np.int64,
                    )
                ],
                [np.array([0.69, 0.71, 0.99, 0.99], dtype=np.float32)],
            )
        )
        backend.device = "cpu"
        backend.detect_size = 8
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        with mock.patch("src.interfaces.default.imgproc.resize_aspect_ratio", return_value=(image, 1.0, 0, 0)):
            lines, _mask = backend._detect_raw(image)

        self.assertEqual(len(lines), 2)
        self.assertEqual([line.xyxy for line in lines], [(0, 0, 5, 5), (1, 1, 7, 7)])
        self.assertAlmostEqual(lines[0].confidence, 0.69, places=2)
        self.assertNotIn("box_threshold", inspect.signature(DefaultBackend.__init__).parameters)

    def test_large_type_is_rechecked_only_when_needed_and_with_ink_support(self):
        backend = object.__new__(DefaultBackend)
        backend.model = mock.Mock()
        backend.detect_size = 1536
        image = np.zeros((480, 640, 3), np.uint8)
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[65:124, 20:255] = 255
        fragment = make_line(25, 60, 250, 127)
        title = make_line(15, 55, 420, 138)
        other = make_line(15, 251, 420, 331)
        small = make_line(75, 156, 200, 175)
        with mock.patch.object(backend, "_detect_scale", return_value=([small], mask)) as run:
            backend._detect_raw(image)
            self.assertEqual(run.call_count, 1)
        with mock.patch.object(backend, "_detect_scale", side_effect=[
            ([fragment, small], mask), ([title, other], np.full_like(mask, 255)),
        ]) as run:
            lines, enlarged = backend._detect_raw(image)
        self.assertEqual(run.call_count, 2)
        self.assertEqual([item.xyxy for item in lines], [small.xyxy, title.xyxy])
        self.assertEqual(enlarged[73, 370], 255)
        self.assertEqual(enlarged[310, 370], 0)

    def test_connected_ink_completes_clipped_glyph_but_does_not_absorb_other_text(self):
        image = Image.new("L", (180, 120), 255)
        line = make_line(20, 14, 62, 112)
        block = TextBlock(lines=[line])
        mask = np.zeros((120, 180), np.uint8)
        mask[50:70, 35:76] = 255
        mask[80:95, 65:80] = 255
        self.assertEqual(complete_text_regions([block], mask, image), [(20, 14, 75, 112)])
        self.assertEqual(block.xyxy, line.xyxy)
        other = TextBlock(lines=[make_line(67, 80, 81, 96)])
        self.assertEqual(complete_text_regions([block, other], mask, image)[0], block.xyxy)
        mask[50:70, 76:125] = 255
        self.assertEqual(complete_text_regions([block], mask, image)[0], block.xyxy)

    def test_precise_mask_follows_dark_and_light_strokes_but_not_unmarked_or_crossing_lines(self):
        for background in (0, 255):
            frame = np.full((128, 192), background, np.uint8)
            frame[42:85, 44:82] = frame[42:85, 99:112] = 255 - background
            frame[:, 120:124] = 255 - background
            mask = np.zeros_like(frame)
            mask[43:84, 45:76] = mask[40:84, 120:124] = 255
            block = TextBlock(lines=[make_line(25, 30, 160, 100)])
            with Image.fromarray(frame) as page:
                complete_text_regions([block], mask, page)
            self.assertEqual(mask[52, 81], 255)
            self.assertEqual(mask[52, 99], 0)
            self.assertEqual(mask[38, 120], 0)

    def test_large_type_recovers_a_clipped_initial_only_with_matching_letters_on_the_line(self):
        rgb = np.zeros((260, 420, 3), np.uint8)
        rgb[:] = (64, 84, 133)
        fill = (225, 160, 30)
        rgb[85:151, 44:104] = fill
        rgb[155:191, 114:157] = fill  # 同色图案轻微碰到行框
        rgb[110:147, 340:374] = fill  # 没有笔迹支持
        for x in (114, 168, 222, 276):
            rgb[108:148, x:x+41] = fill
        for vertical in (False, True):
            for anchors in (1, 4):
                mask = np.zeros(rgb.shape[:2], np.uint8)
                mask[113:122, 98:104] = mask[155:156, 120:125] = 255
                for x in (114, 168, 222, 276)[:anchors]:
                    mask[108:148, x:x+41] = 255
                coords = (94, 100, 326, 156)
                if vertical:
                    mask, coords = mask.T.copy(), (100, 94, 156, 326)
                block = TextBlock(lines=[make_line(*coords)])
                with Image.fromarray(rgb.swapaxes(0, 1) if vertical else rgb) as image:
                    result, = complete_text_regions([block], mask, image)
                if vertical:
                    mask = mask.T
                self.assertEqual(result[int(vertical)], 44 if anchors == 4 else 94)
                self.assertEqual(mask[115, 55], 255 if anchors == 4 else 0)
                self.assertEqual(mask[180, 130], 0)
                self.assertEqual(mask[140, 363], 0)

    def test_coarse_title_does_not_replace_separate_small_credits(self):
        backend = object.__new__(DefaultBackend)
        backend.model = mock.Mock()
        backend.detect_size = 1536
        frame = np.zeros((600, 800, 3), np.uint8)
        lines = [make_line(30, 26, 222, 43), make_line(36, 116, 190, 136), make_line(35, 300, 400, 382)]
        mask = np.zeros(frame.shape[:2], np.uint8)
        mask[34:127, 40:235] = 255
        with mock.patch.object(backend, "_detect_scale", side_effect=[
            (lines, mask.copy()), ([make_line(12, 18, 320, 182)], np.full_like(mask, 255)),
        ]):
            result, ink = backend._detect_raw(frame)
        self.assertEqual(result, lines)
        np.testing.assert_array_equal(ink, mask)

    def test_confirmed_large_type_recovers_missing_ink_but_excludes_unrelated_marks(self):
        backend = object.__new__(DefaultBackend)
        backend.model = mock.Mock()
        backend.detect_size = 1536
        line = make_line(70, 50, 450, 122)
        primary = np.zeros((600, 800), np.uint8)
        primary[60:110, 100:424] = 255
        secondary = primary.copy()
        primary[70:97, 225:254] = 0
        secondary[75:89, 422:466] = 255
        secondary[56:62, 457:470] = 255
        with mock.patch.object(backend, "_detect_scale", side_effect=[
            ([line], primary), ([make_line(68, 51, 453, 120)], secondary)
        ]):
            lines, mask = backend._detect_raw(np.zeros((600, 800, 3), np.uint8))
        self.assertEqual(lines, [line])
        self.assertEqual(mask[82, 242], 255)  # 主尺度遗漏的字内笔画
        self.assertEqual(mask[82, 462], 255)  # 与标题相连的字尾
        self.assertEqual(mask[59, 462], 0)    # 独立的图案

    def test_grouping_considers_diverging_baselines_and_preserves_close_parallel_rows(self):
        top = make_line(10, 10, 170, 26)
        parallel = make_line(10, 38, 170, 54)
        diverging = TextLine(np.int32([[10, 30], [170, 53], [168, 69], [8, 46]]))
        self.assertEqual(merge_gap(top, parallel), 12)
        self.assertIsNone(merge_gap(top, diverging))
        self.assertIsNone(merge_gap(top, make_line(10, 45, 170, 61)))

    def test_adjacent_paragraphs_do_not_join_through_one_pair_of_corners(self):
        for vertical in (False, True):
            def line(x, y, right, bottom):
                return make_line(y, x, bottom, right) if vertical else make_line(x, y, right, bottom)

            first = [line(10, 10, 110, 30), line(12, 36, 118, 56)]
            second = [line(113, 68, 220, 88), line(124, 94, 230, 114)]
            blocks = merge_textlines(first + second, 250, 250)
            self.assertCountEqual([block.xyxy for block in blocks], [
                line(10, 10, 118, 56).xyxy, line(113, 68, 230, 114).xyxy,
            ])
            # A short last line and a fragment on the same baseline still fit.
            self.assertEqual(merge_gap(first[1], line(96, 68, 135, 88)), 12)
            self.assertEqual(merge_gap(first[1], line(130, 36, 181, 56)), 12)

    def test_coarse_line_can_join_broken_title_but_not_expand_an_isolated_word(self):
        backend = object.__new__(DefaultBackend)
        backend.model = mock.Mock()
        backend.detect_size = 1536
        a, b = make_line(90, 41, 218, 95), make_line(271, 55, 321, 80)
        title = make_line(30, 40, 415, 100)
        frame = np.zeros((600, 800, 3), np.uint8)
        for fragments in ([a], [a, b]):
            primary = np.zeros(frame.shape[:2], np.uint8)
            primary[49:89, 100:210] = 255
            with mock.patch.object(backend, "_detect_scale", side_effect=[
                (fragments, primary), ([title], primary.copy())
            ]):
                lines, _ = backend._detect_raw(frame)
            self.assertEqual(lines, [title] if len(fragments) == 2 else [a])

    def test_inset_in_an_empty_corner_separates_groups_without_losing_lines(self):
        for vertical in (True, False):
            def rect(x, y, u, v):
                return make_line(x, y, u, v) if vertical else make_line(y, x, v, u)

            main = [rect(86, 8, 100, 125), rect(66, 8, 80, 92)]
            side = [rect(42, 52, 60, 118), rect(22, 52, 40, 105)]
            header = build_text_block_from_lines([rect(10, 16, 58, 38)])
            group = build_text_block_from_lines(main + side)
            for pair in ([group, header], [header, group]):
                result = merge_overlapping_blocks(pair)
                self.assertCountEqual([b.xyxy for b in result], [
                    header.xyxy, build_text_block_from_lines(main).xyxy,
                    build_text_block_from_lines(side).xyxy,
                ])
            # A short last line alongside a different bubble is still part of its paragraph.
            neighbour = build_text_block_from_lines([rect(0, 16, 27, 38)])
            self.assertEqual(merge_overlapping_blocks([group, neighbour]), [group, neighbour])
            punctuation = build_text_block_from_lines([rect(32, 29, 36, 38)])
            self.assertEqual(merge_overlapping_blocks([group, punctuation]), [group])

    def test_slightly_protruding_fragment_does_not_rotate_a_full_line(self):
        row = TextBlock(lines=[make_line(10, 20, 160, 60)])
        mark = TextBlock(lines=[TextLine(np.int32([[150, 40], [157, 33], [164, 40], [157, 47]]))])
        for pair in ([row, mark], [mark, row]):
            self.assertEqual(merge_overlapping_blocks(pair), [row])

    def test_rotated_bounds_contain_all_original_points_and_overlap_uses_the_same_axes(self):
        row = TextLine(np.int32([[65, 25], [194, 67], [188, 85], [59, 43]]))
        short = TextLine(np.int32([[40, 53], [97, 72], [91, 90], [34, 71]]))
        block = build_text_block_from_lines([row, short])
        for line in block.lines:
            self.assertTrue(block.shape.buffer(1).covers(line.polygon))
        outside = TextBlock(lines=[make_line(160, 28, 177, 40)])
        self.assertEqual(len(merge_overlapping_blocks([block, outside])), 2)
        inside = TextBlock(lines=[make_line(154, 78, 170, 88)])
        self.assertEqual(merge_overlapping_blocks([block, inside]), [block])

    def test_base_detector_does_not_drop_tiny_lines_from_other_backends(self) -> None:
        class TinyLineDetector(BaseTextDetector):
            detector_id = "tiny"
            requires_merge = False

            def _load_model(self) -> None:
                self.model = object()

            def _detect_raw(self, image: np.ndarray):
                return [make_line(0, 0, 2, 2)], np.zeros(image.shape[:2], dtype=np.uint8)

        detector = TinyLineDetector(device="cpu")
        result = detector.detect(
            self.image,
            merge_lines=False,
            sort_method="none",
            enable_aux_yolo_detection=False,
        )

        self.assertEqual(len(result.raw_lines), 1)
        self.assertEqual(result.raw_lines[0].area, 4)

    def test_yolo_primary_and_aux_use_historical_inference_size(self) -> None:
        backend = object.__new__(YoloBackend)
        backend.model = mock.Mock()
        backend.model.predict.return_value = [
            SimpleNamespace(names={}, boxes=None, obb=None)
        ]
        backend.conf_thresh = 0.3
        backend.iou_thresh = 0.5
        backend.detect_size = DEFAULT_YOLO_DETECT_SIZE
        backend.mask_dilate_size = 2
        backend.labels = {}
        image = np.zeros((16, 24, 3), dtype=np.uint8)

        backend._detect_raw(image)
        detect_aux_yolo_lines(image, conf_threshold=0.4, aux_detector=backend)

        self.assertEqual(DEFAULT_YOLO_DETECT_SIZE, 640)
        self.assertEqual(backend.model.predict.call_count, 2)
        primary_call, aux_call = backend.model.predict.call_args_list
        self.assertEqual(primary_call.kwargs["imgsz"], 640)
        self.assertEqual(aux_call.kwargs["imgsz"], 640)
        self.assertEqual(primary_call.kwargs["conf"], 0.3)
        self.assertEqual(aux_call.kwargs["conf"], 0.4)
        self.assertEqual(primary_call.kwargs["iou"], 0.5)
        self.assertEqual(aux_call.kwargs["iou"], 0.5)


if __name__ == "__main__":
    unittest.main()
