import os
import sys
import unittest
from unittest import mock

import numpy as np
from PIL import Image


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.core.detector.data_types import DetectionResult, TextBlock, TextLine
from src.core.detector.refinement import (
    apply_saber_yolo_refinement,
    refine_detection_result_with_reference_blocks,
)


def make_line(x1: int, y1: int, x2: int, y2: int) -> TextLine:
    return TextLine(
        pts=np.array(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
            dtype=np.int32,
        ),
        confidence=0.95,
    )


class SaberYoloRefinementTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (180, 120), "white")

    def tearDown(self) -> None:
        self.image.close()

    def test_split_columns_keep_a_shared_caption_with_its_short_last_line(self):
        caption = [make_line(8, 5, 146, 13), make_line(8, 15, 75, 23)]
        left = [make_line(8, 32, 94, 40), make_line(10, 43, 66, 51)]
        right = [make_line(99, 31, 168, 40), make_line(93, 43, 170, 51)]
        columns = [TextBlock(lines=[make_line(*coords)]) for coords in (
            (5, 3, 92, 54), (93, 29, 173, 55),
        )]
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([TextBlock(lines=caption + left + right)]),
            DetectionResult(columns), self.image,
        )
        self.assertCountEqual(
            [b.xyxy for b in result.blocks],
            [(8, 5, 146, 23), (8, 32, 94, 51), (93, 31, 170, 51)],
        )

    def test_caption_and_short_tail_outside_reference_keep_both_columns(self):
        for vertical in (False, True):
            def line(x, y, r, b):
                return make_line(y, x, b, r) if vertical else make_line(x, y, r, b)

            caption = [line(6, 5, 112, 13), line(6, 16, 98, 24)]
            left = [line(6, 28, 53, 36), line(8, 39, 52, 47), line(20, 50, 34, 58)]
            right = [line(65, 28, 112, 36), line(67, 39, 112, 47)]
            refs = [line(5, 27, 54, 49), line(63, 26, 114, 48)]
            result = refine_detection_result_with_reference_blocks(
                DetectionResult([TextBlock(lines=caption + left + right)]),
                DetectionResult([TextBlock(lines=[ref]) for ref in refs]), self.image,
            )
            self.assertCountEqual(
                [b.xyxy for b in result.blocks],
                [TextBlock(lines=part).xyxy for part in (caption, left, right)],
            )

    def test_unassigned_row_cannot_create_an_unrelated_caption(self):
        lines = [make_line(4, 5, 40, 13), make_line(5, 35, 65, 43), make_line(78, 33, 147, 41)]
        refs = [make_line(4, 32, 67, 45), make_line(72, 31, 149, 43)]
        block = TextBlock(lines=lines)
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([block]),
            DetectionResult([TextBlock(lines=[ref]) for ref in refs]), self.image,
        )
        self.assertEqual(result.blocks, [block])

    def test_only_unconfirmed_parallel_strokes_and_grids_are_discarded(self):
        image = np.full((120, 180), 245, dtype=np.uint8)
        for x in range(10, 150, 12):
            image[20:35, x:x+2] = 0
            image[64:82, x:x+2] = 0
        image[66:68, 10:150] = image[78:80, 10:150] = 0
        strokes, grid = make_line(10, 20, 150, 35), make_line(10, 64, 150, 82)
        strokes.confidence = grid.confidence = 0.8
        blocks = [TextBlock(lines=[line]) for line in (strokes, grid)]
        detected = DetectionResult(blocks, mask=np.zeros_like(image))
        ref = make_line(6, 14, 160, 40)
        reference = DetectionResult([TextBlock(lines=[ref])])
        with Image.fromarray(image) as page:
            result = refine_detection_result_with_reference_blocks(detected, reference, page)
            self.assertEqual(result.blocks, [blocks[0]])
            ref.confidence = 0.3
            self.assertEqual(refine_detection_result_with_reference_blocks(detected, reference, page).blocks, [])
            strokes.confidence = 0.98
            self.assertEqual(refine_detection_result_with_reference_blocks(detected, reference, page).blocks, [blocks[0]])

    def test_unconfirmed_rays_do_not_remove_parallel_marks_or_punctuation(self):
        import cv2

        line = make_line(12, 18, 168, 100)
        line.confidence = 0.6
        block = TextBlock(lines=[line])
        ref = DetectionResult([TextBlock(lines=[make_line(10, 15, 170, 105)])])
        for tilt, dots, expected in ((22, False, []), (0, False, [block]), (22, True, [block])):
            image = np.full((120, 180), 255, np.uint8)
            for i in (-1, 0, 1):
                x = 90 + 42 * i
                points = cv2.boxPoints(((x, 48), (12, 40), tilt * i))
                cv2.fillConvexPoly(image, np.int32(points), 0)
                if dots:
                    cv2.circle(image, (x, 85), 5, 0, -1)
            result = DetectionResult([block], mask=255 - image)
            with Image.fromarray(image) as page:
                self.assertEqual(refine_detection_result_with_reference_blocks(result, DetectionResult(), page).blocks, expected)
                self.assertIs(refine_detection_result_with_reference_blocks(result, ref, page), result)

    def test_background_crossing_a_line_does_not_hide_separate_glyphs(self):
        image = np.full((120, 180), 255, np.uint8)
        image[26:31] = 0
        image[36:46, 45:56] = image[36:46, 100:111] = 0
        line = make_line(24, 20, 156, 50)
        line.confidence = 0.65
        detected = DetectionResult([TextBlock(lines=[line])], mask=255 - image)
        with Image.fromarray(image) as page:
            self.assertIs(refine_detection_result_with_reference_blocks(detected, DetectionResult(), page), detected)

    def test_border_connecting_outside_a_weak_row_needs_independent_text_evidence(self):
        image = np.full((120, 180), 255, np.uint8)
        image[17:21, :] = 0
        for x in range(35, 150, 20):
            image[20:49, x:x+4] = image[43:49, x:x+13] = 0
        line = make_line(24, 22, 156, 52)
        line.confidence = 0.65
        detected = DetectionResult([TextBlock(lines=[line])], mask=255 - image)
        confirmed = DetectionResult([TextBlock(lines=[make_line(22, 21, 158, 53)])])
        with Image.fromarray(image) as page:
            self.assertEqual(refine_detection_result_with_reference_blocks(detected, DetectionResult(), page).blocks, [])
            self.assertIs(refine_detection_result_with_reference_blocks(detected, confirmed, page), detected)

    def test_an_unconfirmed_zigzag_must_cross_both_ends_to_be_rejected(self):
        for vertical in (False, True):
            image = np.full((100, 200), 245, np.uint8)
            for x in range(10, 190):
                y = 36 + abs(x % 22 - 11)
                image[y:y+3, x] = 5
            line = make_line(27, 30, 173, 60)
            if vertical:
                image, line = image.T, make_line(30, 27, 60, 173)
            line.confidence = 0.7
            block = TextBlock(lines=[line])
            result = DetectionResult([block], mask=np.zeros_like(image))
            empty = DetectionResult([])
            with Image.fromarray(image) as page:
                self.assertEqual(refine_detection_result_with_reference_blocks(result, empty, page).blocks, [])
                self.assertIs(refine_detection_result_with_reference_blocks(result, result, page), result)
            # Even with the same ink, a bounded string of punctuation is not a crossing.
            if vertical:
                image[:30, :] = image[170:, :] = 245
            else:
                image[:, :30] = image[:, 170:] = 245
            with Image.fromarray(image) as page:
                self.assertIs(refine_detection_result_with_reference_blocks(result, empty, page), result)

    def test_tilted_texture_uses_line_axes_and_excludes_art_outside_polygon(self):
        line = TextLine(np.int32([[15, 10], [165, 70], [159, 85], [9, 25]]), confidence=0.78)
        random = np.random.default_rng(1)
        image = random.integers(0, 255, (120, 180), dtype=np.uint8)
        y, x = np.indices(image.shape)
        band = (y > x * 0.4) & (y < x * 0.4 + 26)
        image[band] = (x[band] % 12 > 2) * 255
        caption = make_line(10, 90, 70, 109)
        detected = DetectionResult([TextBlock(lines=[line, caption])], mask=np.zeros_like(image))
        reference = DetectionResult([TextBlock(lines=[make_line(5, 94, 75, 110)])])
        with Image.fromarray(image) as page:
            result = refine_detection_result_with_reference_blocks(detected, reference, page)
            self.assertEqual([block.xyxy for block in result.blocks], [caption.xyxy])
            self.assertEqual(result.blocks[0].lines, [caption])

    def test_row_spanning_disjoint_columns_is_split_at_reference_boundaries(self):
        lines = [make_line(10, 20, 160, 30), make_line(10, 40, 72, 50), make_line(94, 40, 160, 50)]
        refs = [make_line(8, 18, 74, 52), make_line(92, 18, 162, 52)]
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([TextBlock(lines=lines)], raw_lines=lines),
            DetectionResult([TextBlock(lines=[line]) for line in refs], raw_lines=refs),
            self.image,
        )
        self.assertEqual(sorted(b.xyxy for b in result.blocks), [(10, 20, 74, 50), (92, 20, 160, 50)])
        self.assertEqual([len(b.lines) for b in result.blocks], [2, 2])

    def test_shared_rows_follow_the_ink_gaps_in_both_directions(self):
        rows = [(8, 10, 166, 20), (10, 24, 41, 34), (57, 24, 97, 34), (107, 24, 165, 34)]
        refs = [(8, 8, 50, 35), (44, 8, 97, 35), (104, 8, 167, 35)]
        for vertical in (False, True):
            def line(x, y, r, b):
                return make_line(y, x, b, r) if vertical else make_line(x, y, r, b)
            lines = [line(*coords) for coords in rows]
            mask = np.zeros((180, 180), np.uint8)
            mask[10:20, 8:166] = 255
            mask[10:20, 46:48] = mask[10:20, 102:104] = 0
            blocks = [TextBlock(lines=[line(*coords)]) for coords in refs]
            result = refine_detection_result_with_reference_blocks(
                DetectionResult([TextBlock(lines=lines)], mask=mask.T.copy() if vertical else mask),
                DetectionResult(blocks), Image.new("RGB", (180, 180), "white"),
            )
            boxes = sorted(b.xyxy for b in result.blocks)
            if vertical:
                boxes = [(y, x, b, r) for x, y, r, b in boxes]
            self.assertEqual(len(boxes), 3)
            self.assertTrue(all(len(b.lines) == 2 for b in result.blocks))
            self.assertIn(boxes[0][2], (46, 47))
            self.assertIn(boxes[1][2], (102, 103))
            self.assertEqual(boxes[0][2], boxes[1][0])
            self.assertEqual(boxes[1][2], boxes[2][0])

    def test_unmatched_caption_above_a_second_bubble_does_not_swallow_it(self):
        lines = [make_line(10, 10, 165, 20), make_line(110, 24, 166, 34),
                 make_line(18, 36, 88, 46), make_line(112, 38, 164, 48)]
        refs = [make_line(106, 9, 170, 50), make_line(16, 34, 89, 48)]
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([TextBlock(lines=lines)], mask=np.zeros((120, 180), np.uint8)),
            DetectionResult([TextBlock(lines=[ref]) for ref in refs]), self.image,
        )
        self.assertEqual(sorted(b.xyxy for b in result.blocks), [
            (10, 10, 106, 20), (18, 36, 88, 46), (106, 10, 166, 48),
        ])

    def test_stacked_captions_do_not_cut_a_long_first_line_in_half(self):
        lines = [make_line(10, 10, 165, 20), make_line(10, 22, 50, 32),
                 make_line(56, 25, 160, 35), make_line(36, 38, 158, 48)]
        refs = [make_line(8, 8, 62, 33), make_line(30, 24, 168, 51)]
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([TextBlock(lines=lines)], mask=np.zeros((120, 180), np.uint8)),
            DetectionResult([TextBlock(lines=[ref]) for ref in refs]), self.image,
        )
        self.assertCountEqual([b.xyxy for b in result.blocks], [(10, 10, 165, 32), (36, 25, 160, 48)])

    def test_overlapping_reference_fragments_do_not_cut_a_single_caption(self):
        lines = [make_line(8, 10, 162, 20), make_line(32, 28, 132, 40)]
        refs = [make_line(7, 9, 98, 22), make_line(62, 8, 168, 24), make_line(31, 26, 139, 44)]
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([TextBlock(lines=lines)], mask=np.zeros((120, 180), np.uint8)),
            DetectionResult([TextBlock(lines=[ref]) for ref in refs]), self.image,
        )
        self.assertEqual(sorted(b.xyxy for b in result.blocks), [line.xyxy for line in lines])

    def test_recovery_requires_independent_ink_and_confident_reference(self):
        mask = np.zeros((120, 180), dtype=np.uint8)
        mask[25:42, 12:43] = mask[25:42, 128:159] = 255
        refs = [make_line(10, 20, 48, 50), make_line(65, 20, 103, 50), make_line(120, 20, 166, 50)]
        refs[-1].confidence = 0.35
        reference = DetectionResult([TextBlock(lines=[line]) for line in refs], raw_lines=refs)
        with mock.patch("src.core.detector.refinement.detect", return_value=reference):
            result = apply_saber_yolo_refinement(
                self.image, DetectionResult([], mask=mask, raw_lines=[]), enabled=True,
            )
        self.assertIs(result.mask, mask)
        self.assertEqual([b.xyxy for b in result.blocks], [refs[0].xyxy])
        self.assertEqual(result.raw_lines, [])

    def test_isolated_large_square_requires_more_ink_than_a_small_label(self):
        mask = np.zeros((120, 180), np.uint8)
        mask[20:28, 10:50] = mask[20:40, 66:106] = mask[20:22, 130:140] = 255
        refs = [TextBlock(lines=[make_line(*r)]) for r in (
            (10, 20, 50, 60), (66, 20, 106, 60), (130, 20, 140, 30),
        )]
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([], mask=mask), DetectionResult(refs), self.image,
        )
        self.assertEqual({b.xyxy for b in result.blocks}, {b.xyxy for b in refs[1:]})

    def test_overlapping_line_fragments_require_one_shared_reference_and_real_ink(self):
        lines = [make_line(31, 15, 120, 50), make_line(19, 20, 53, 40), make_line(94, 20, 134, 40)]
        mask = np.zeros((120, 180), np.uint8)
        detected = DetectionResult([TextBlock(lines=[line]) for line in lines], mask=mask, raw_lines=lines)
        ref = TextBlock(lines=[make_line(10, 9, 145, 58)])
        reference = DetectionResult([ref])
        self.assertIs(refine_detection_result_with_reference_blocks(detected, reference, self.image), detected)
        mask[21:41, 20:136] = 255
        recovered = refine_detection_result_with_reference_blocks(detected, reference, self.image)
        self.assertEqual([b.xyxy for b in recovered.blocks], [(20, 21, 135, 40)])
        self.assertEqual(recovered.raw_lines, lines)
        reference.blocks.append(TextBlock(lines=[lines[-1]]))
        self.assertIs(refine_detection_result_with_reference_blocks(detected, reference, self.image), detected)

    def test_recovery_completes_only_missing_ink_and_preserves_primary_lines(self):
        ref = make_line(8, 14, 123, 84)
        reference = DetectionResult([TextBlock(lines=[ref])], raw_lines=[ref])
        fragment = make_line(12, 20, 30, 32)
        mask = np.zeros((120, 180), dtype=np.uint8)
        mask[20:33, 12:31] = 255

        def recover(lines):
            detection = DetectionResult([TextBlock(lines=lines)], mask=mask, raw_lines=lines)
            return refine_detection_result_with_reference_blocks(detection, reference, self.image).blocks

        self.assertEqual([b.xyxy for b in recover([fragment])], [fragment.xyxy])
        mask[35:71, 44:106] = 255
        result = recover([fragment])[0]
        self.assertEqual(result.xyxy, (12, 20, 105, 70))
        self.assertEqual(result.lines, [fragment])
        lines = [fragment, make_line(12, 36, 30, 50)]
        self.assertEqual(recover(lines)[0].lines, lines)

    def test_completing_opposite_ends_of_one_line_preserves_both_in_either_order(self):
        mask = np.zeros((120, 120), dtype=np.uint8)
        mask[22:39, 18:103] = 255
        for vertical in (False, True):
            def line(start, end):
                return make_line(20, start, 40, end) if vertical else make_line(start, 20, end, 40)

            refs = [TextBlock(lines=[line(3, 85)]), TextBlock(lines=[line(35, 117)])]
            for order in (refs, refs[::-1]):
                main = line(34, 86)
                detected = DetectionResult([TextBlock(lines=[main])], mask=mask.T if vertical else mask)
                result = refine_detection_result_with_reference_blocks(
                    detected, DetectionResult(order), self.image,
                )
                self.assertEqual([b.xyxy for b in result.blocks], [line(18, 102).xyxy])
                self.assertEqual(result.blocks[0].lines, [main])

    def test_filtered_short_line_needs_both_a_reference_and_ink_at_the_line(self):
        for vertical in (False, True):
            def line(x, y, r, b):
                return make_line(y, x, b, r) if vertical else make_line(x, y, r, b)

            main = line(12, 20, 107, 43)
            tail = line(55, 51, 68, 61)
            ref = line(10, 17, 110, 66)
            reference = DetectionResult([TextBlock(lines=[ref])])
            ink = np.zeros((120, 120), dtype=np.uint8)
            ink[20:44, 12:108] = 255
            ink[56:58, 19:21] = 255  # Unrelated speck beside the short line.

            def recover(raw, refs=reference):
                source = DetectionResult(
                    [TextBlock(lines=[main])], mask=ink.T if vertical else ink, raw_lines=raw,
                )
                result = refine_detection_result_with_reference_blocks(source, refs, self.image)
                self.assertEqual(len(result.blocks), 1)
                self.assertEqual(result.blocks[0].lines, [main])
                return result.blocks[0].xyxy

            self.assertEqual(recover([main, tail]), main.xyxy)
            ink[54:57, 60:64] = 255
            self.assertEqual(recover([main]), main.xyxy)
            self.assertEqual(recover([main, tail], DetectionResult()), main.xyxy)
            self.assertEqual(recover([main, tail]), line(12, 20, 107, 61).xyxy)

    def test_reference_covering_two_independent_blocks_does_not_recombine_them(self):
        left = TextBlock(lines=[make_line(12, 20, 30, 32)])
        right = TextBlock(lines=[make_line(108, 20, 120, 32)])
        ref = make_line(8, 14, 123, 84)
        mask = np.full((120, 180), 255, dtype=np.uint8)
        result = refine_detection_result_with_reference_blocks(
            DetectionResult([left, right], mask=mask), DetectionResult([TextBlock(lines=[ref])]), self.image,
        )
        self.assertEqual(result.blocks, [left, right])

    def test_aligned_paragraph_keeps_short_last_line_unless_spacing_breaks(self):
        for vertical in (False, True):
            def line(x, y, r, b):
                return make_line(y, x, b, r) if vertical else make_line(x, y, r, b)

            for start, expected in [(40, 1), (57, 2)]:
                lines = [line(23, 10, 73, 20), line(12, 25, 88, 35), line(40, start, 60, start + 10)]
                refs = [line(10, 8, 90, 37), line(38, start - 2, 62, start + 12)]
                result = refine_detection_result_with_reference_blocks(
                    DetectionResult([TextBlock(lines=lines)]),
                    DetectionResult([TextBlock(lines=[ref]) for ref in refs]), self.image,
                )
                self.assertEqual(len(result.blocks), expected)

    def test_refinement_splits_merged_block_with_two_reference_blocks(self) -> None:
        left_line = make_line(10, 20, 50, 60)
        right_line = make_line(90, 20, 130, 60)
        merged_result = DetectionResult(
            blocks=[TextBlock(lines=[left_line, right_line])],
            raw_lines=[left_line, right_line],
        )
        reference_result = DetectionResult(
            blocks=[TextBlock(lines=[make_line(8, 18, 52, 62)]), TextBlock(lines=[make_line(88, 18, 132, 62)])],
            raw_lines=[],
        )

        refined = refine_detection_result_with_reference_blocks(
            merged_result,
            reference_result,
            self.image,
            right_to_left=False,
        )

        self.assertEqual(len(refined.blocks), 2)
        self.assertEqual(sorted(block.xyxy for block in refined.blocks), [(10, 20, 50, 60), (90, 20, 130, 60)])

    def test_refinement_keeps_block_when_only_one_reference_block_matches(self) -> None:
        left_line = make_line(10, 20, 50, 60)
        right_line = make_line(90, 20, 130, 60)
        merged_block = TextBlock(lines=[left_line, right_line])
        merged_result = DetectionResult(blocks=[merged_block], raw_lines=[left_line, right_line])
        reference_result = DetectionResult(
            blocks=[TextBlock(lines=[make_line(5, 15, 140, 65)])],
            raw_lines=[],
        )

        refined = refine_detection_result_with_reference_blocks(
            merged_result,
            reference_result,
            self.image,
            right_to_left=False,
        )

        self.assertEqual(len(refined.blocks), 1)
        self.assertEqual(refined.blocks[0].xyxy, merged_block.xyxy)

    def test_refinement_rolls_back_when_a_reference_block_gets_no_lines(self) -> None:
        left_line = make_line(10, 20, 50, 30)
        right_line = make_line(90, 20, 130, 30)
        merged_block = TextBlock(lines=[left_line, right_line])
        merged_result = DetectionResult(blocks=[merged_block], raw_lines=[left_line, right_line])
        reference_result = DetectionResult(
            blocks=[TextBlock(lines=[make_line(8, 18, 52, 32)]), TextBlock(lines=[make_line(66, 18, 70, 22)])],
            raw_lines=[],
        )

        refined = refine_detection_result_with_reference_blocks(
            merged_result,
            reference_result,
            self.image,
            right_to_left=False,
        )

        self.assertEqual(len(refined.blocks), 1)
        self.assertEqual(refined.blocks[0].xyxy, merged_block.xyxy)

    def test_refinement_uses_raw_lines_not_reference_boxes_for_final_boxes(self) -> None:
        left_line = make_line(20, 20, 45, 50)
        right_line = make_line(90, 20, 115, 50)
        merged_result = DetectionResult(
            blocks=[TextBlock(lines=[left_line, right_line])],
            raw_lines=[left_line, right_line],
        )
        reference_result = DetectionResult(
            blocks=[TextBlock(lines=[make_line(0, 0, 70, 70)]), TextBlock(lines=[make_line(70, 0, 150, 70)])],
            raw_lines=[],
        )

        refined = refine_detection_result_with_reference_blocks(
            merged_result,
            reference_result,
            self.image,
            right_to_left=False,
        )

        self.assertEqual(sorted(block.xyxy for block in refined.blocks), [(20, 20, 45, 50), (90, 20, 115, 50)])

    def test_refinement_does_not_remerge_split_blocks(self) -> None:
        left_line = make_line(10, 20, 110, 50)
        right_line = make_line(20, 20, 120, 50)
        merged_result = DetectionResult(
            blocks=[TextBlock(lines=[left_line, right_line])],
            raw_lines=[left_line, right_line],
        )
        reference_result = DetectionResult(
            blocks=[TextBlock(lines=[left_line]), TextBlock(lines=[right_line])],
            raw_lines=[],
        )

        refined = refine_detection_result_with_reference_blocks(
            merged_result,
            reference_result,
            self.image,
            right_to_left=False,
        )

        self.assertEqual(len(refined.blocks), 2)

    def test_refinement_respects_configurable_overlap_threshold(self) -> None:
        left_line = make_line(10, 20, 40, 60)
        right_line = make_line(70, 20, 100, 60)
        merged_result = DetectionResult(
            blocks=[TextBlock(lines=[left_line, right_line])],
            raw_lines=[left_line, right_line],
        )
        reference_result = DetectionResult(
            blocks=[
                TextBlock(lines=[make_line(8, 18, 42, 62)]),
                TextBlock(lines=[make_line(60, 18, 160, 62)]),
            ],
            raw_lines=[],
        )

        conservative = refine_detection_result_with_reference_blocks(
            merged_result,
            reference_result,
            self.image,
            right_to_left=False,
            reference_overlap_threshold=0.5,
        )
        aggressive = refine_detection_result_with_reference_blocks(
            merged_result,
            reference_result,
            self.image,
            right_to_left=False,
            reference_overlap_threshold=0.3,
        )

        self.assertEqual(len(conservative.blocks), 1)
        self.assertEqual(len(aggressive.blocks), 2)

    def test_apply_saber_yolo_refinement_skips_reference_detector_when_disabled(self) -> None:
        left_line = make_line(10, 20, 50, 60)
        right_line = make_line(90, 20, 130, 60)
        merged_result = DetectionResult(
            blocks=[TextBlock(lines=[left_line, right_line])],
            raw_lines=[left_line, right_line],
        )

        with mock.patch('src.core.detector.refinement.detect') as detect_mock:
            refined = apply_saber_yolo_refinement(
                self.image,
                merged_result,
                detector_type='default',
                enabled=False,
            )

        detect_mock.assert_not_called()
        self.assertIs(refined, merged_result)

    def test_apply_saber_yolo_refinement_propagates_reference_detector_failure(self) -> None:
        left_line = make_line(10, 20, 50, 60)
        right_line = make_line(90, 20, 130, 60)
        merged_result = DetectionResult(
            blocks=[TextBlock(lines=[left_line, right_line])],
            raw_lines=[left_line, right_line],
        )

        with mock.patch(
            "src.core.detector.refinement.detect",
            side_effect=RuntimeError("reference failed"),
        ) as detect_mock, self.assertRaisesRegex(RuntimeError, "reference failed"):
            apply_saber_yolo_refinement(
                self.image,
                merged_result,
                detector_type="default",
                enabled=True,
            )

        self.assertFalse(detect_mock.call_args.kwargs["enable_aux_yolo_detection"])


if __name__ == "__main__":
    unittest.main()
