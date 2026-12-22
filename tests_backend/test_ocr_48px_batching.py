import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.interfaces.ocr_48px.core import OCR, XposMultiheadAttention
from src.interfaces.ocr_48px.interface import Model48pxOCR, get_transformed_region


class Fake48pxModel:
    def __init__(self, width_to_output):
        self.width_to_output = width_to_output
        self.calls = []
        self.input_widths = []

    def infer_beam_batch_tensor(self, tensor, img_widths, beams_k=5, max_seq_length=255):
        self.calls.append(list(img_widths))
        self.input_widths.append(tensor.size(-1))
        predictions = []
        for width in img_widths:
            token_index, prob = self.width_to_output[width]
            char_indices = torch.tensor([token_index, 2], dtype=torch.long)
            fg_pred = torch.zeros((2, 3), dtype=torch.float32)
            bg_pred = torch.zeros((2, 3), dtype=torch.float32)
            fg_ind_pred = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
            bg_ind_pred = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
            predictions.append((char_indices, float(prob), fg_pred, bg_pred, fg_ind_pred, bg_ind_pred))
        return predictions


class Ocr48pxBatchingTests(unittest.TestCase):
    def test_image_features_are_shared_only_across_beams_of_the_same_line(self):
        attention = XposMultiheadAttention(16, 2, encoder_decoder_attention=True).eval()
        memory = torch.arange(2 * 11 * 16).float().sin().reshape(2, 11, 16)
        queries = torch.arange(6 * 16).float().cos().reshape(6, 1, 16)
        padding = torch.arange(11) >= torch.tensor([[6], [10]])
        with torch.no_grad():
            rows = memory.repeat_interleave(3, dim=0)
            expected, _ = attention(
                queries, rows, rows, key_padding_mask=padding.repeat_interleave(3, dim=0), q_offset=7,
            )
            actual, _ = attention.attend(queries, attention.project_kv(memory, memory), padding, q_offset=7)
            torch.testing.assert_close(actual, expected)
            # A one-token query at an offset must use the same scale as the last
            # token in the full prefix, even for a prefix of odd length.
            positions = attention.xpos
            heads = attention._heads(memory)
            torch.testing.assert_close(positions(heads[:, :, -1:], offset=10), positions(heads)[:, :, -1:])

    def test_wide_batch_limits_convolution_without_changing_padding_or_line_order(self):
        model = mock.MagicMock()
        model.backbone.side_effect = lambda image: image[:, :1, :1, :1]
        model.encoders.side_effect = StopIteration
        image = torch.arange(3).float().view(3, 1, 1, 1).expand(3, 3, 48, 8192)
        with self.assertRaises(StopIteration):
            OCR.infer_beam_batch_tensor(model, image, [3500, 5000, 8185])
        batches = [call.args[0] for call in model.backbone.call_args_list]
        self.assertEqual([(x.size(0), x.size(3)) for x in batches], [(2, 8192), (1, 8192)])
        self.assertEqual(model.encoders.call_args.args[0].flatten().tolist(), [0, 1, 2])

    def test_beam_reordering_keeps_parent_history_and_color_after_another_line_finishes(self):
        # 第一行先结束。第二行的第二名反超时须继承自己的历史，
        # 另外两项已结束也不能把领先的词截断。
        def decode(tokens, cache, memory, mask, step):
            cache[:, -1, step, 0] = tokens[:, 0]
            logits = torch.full((len(tokens), 6), -20.)
            if step == 0:
                logits[:, 3:6] = torch.tensor([2.1, 2.0, 1.9])
            elif step == 1:
                logits[:3, 2] = 5
                logits[3, 2:4] = torch.tensor([1.1, 1.0])
                logits[4, 5] = 5
                logits[5, 2] = 5
            else:
                self.assertEqual(cache[0, -1, :3, 0].tolist(), [1, 4, 5])
                logits[:, 2] = 5
            return logits, cache

        identity = torch.nn.Identity()
        model = mock.MagicMock()
        model.backbone.return_value = torch.zeros(2, 320, 1, 4)
        model.encoders.side_effect = lambda x, mask: x
        model.decoders.__len__.return_value = 1
        model.decoders.side_effect = decode
        model.embd = model.pred1 = model.pred = identity
        model.color_pred1 = model.color_pred_fg = model.color_pred_bg = identity
        model.color_pred_fg_ind = model.color_pred_bg_ind = identity
        first, second = OCR.infer_beam_batch_tensor(
            model, torch.zeros(2, 3, 48, 16), [12, 16], beams_k=3, max_seq_length=4,
        )
        self.assertEqual(first[0].tolist(), [3, 2])
        self.assertEqual(second[0].tolist(), [4, 5, 2])
        self.assertEqual(second[2][:3, 0].tolist(), [1, 4, 5])

    def test_text_and_color_accept_long_lines_but_not_weak_short_words_or_punctuation(self):
        handler = self._create_handler({16: (3, .05), 24: (3, .15), 32: (3, .05), 48: (3, .05)})
        regions = [np.zeros((48, w, 3), np.uint8) for w in (16, 24, 32, 48)]
        words = ["好", "OK", "… ! … …", "明天晚一点再过来"]
        readings = [(word, (8, 8, 8), None) for word in words]
        with mock.patch.object(handler, "_decode_with_colors", side_effect=readings * 2):
            text = handler._infer_regions_with_color(regions)
            colors = handler._infer_regions_with_color(regions, estimate_background=True)
        self.assertEqual([line[0] for line in text], ["", "", "", "明天晚一点再过来"])
        self.assertEqual([line[-1] for line in text], [.05, .15, .05, .05])
        self.assertEqual([line[1] for line in colors], [None, None, None, (8, 8, 8)])
        self.assertEqual(handler.model.input_widths, [55, 55])

    def test_decode_averages_only_present_colors_ignoring_spaces_and_stop(self):
        handler = self._create_handler({})
        handler.dictionary.append('<SP>')
        tokens = torch.tensor([3, len(handler.dictionary) - 1, 4, 2, 3])
        rgb = torch.tensor([[.25, 0, 1], [0, 1, 0], [.75, 0, .5], [1, 0, 0], [0, 0, 0]])
        fg = torch.tensor([[0, 1]] * 5)
        bg = fg.clone()
        bg[2] = torch.tensor([1, 0])
        text, ink, paper = handler._decode_with_colors(tokens, rgb, rgb, fg, bg)
        self.assertEqual((text, ink, paper), ("A B", (127, 0, 191), (63, 0, 255)))

    def test_line_crop_keeps_color_at_image_and_rotated_edges(self):
        page = np.full((80, 120, 3), (80, 121, 221), np.uint8)
        for direction, polygon in (
            ("v", [[100, 0], [120, 0], [120, 80], [100, 80]]),
            ("h", [[0, 10], [85, 1], [86, 11], [1, 20]]),
        ):
            region = get_transformed_region(page, polygon, direction)
            self.assertEqual(region.shape[0], 48)
            self.assertTrue(np.all(region == page[0, 0]))

    def test_missing_background_uses_line_edges_not_ink(self):
        handler = self._create_handler({96: (3, .97)})
        color = (144, 200, 243)
        with Image.new("RGB", (96, 48), color) as page:
            page.paste(0, (4, 4, 92, 44))
            with mock.patch.object(handler, "_decode_with_colors", return_value=("A", (0, 0, 0), None)):
                result, = handler.extract_colors_for_bubbles(page, [(0, 0, 96, 48)])
        self.assertEqual(result.fg_color, (0, 0, 0))
        self.assertEqual(result.bg_color, color)

    def test_color_batches_restore_bubble_order_including_crop_fallback(self):
        handler = self._create_handler({30: (3, .9), 10: (4, .1), 20: (5, .7)})
        lines = [
            {"polygon": [[0, 0], [w, 0], [w, 48], [0, 48]], "direction": "h"}
            for w in (30, 10)
        ]
        red, blue = (201, 17, 63), (27, 8, 202)
        with Image.new("RGB", (64, 48), "white") as page, mock.patch.object(
            handler, "_decode_with_colors", side_effect=[("B", blue, None), ("C", blue, None), ("A", red, None)]
        ):
            a, b = handler.extract_colors_for_bubbles(
                page, [(0, 0, 40, 48), (40, 0, 60, 48)], [lines, []], max_chunk_size=2,
            )
        self.assertEqual(handler.model.calls, [[10, 20], [30]])
        self.assertEqual((a.fg_color, b.fg_color), (red, blue))
        self.assertEqual((a.confidence, b.confidence), (.9, .7))

    def _create_handler(self, width_to_output):
        handler = Model48pxOCR()
        handler.initialized = True
        handler.device = "cpu"
        handler.dictionary = [
            "<PAD>",
            "<S>",
            "</S>",
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "G",
            "H",
            "I",
            "J",
            "K",
            "L",
            "M",
            "N",
            "O",
            "P",
            "Q",
            "R",
        ]
        handler.model = Fake48pxModel(width_to_output)
        return handler

    @staticmethod
    def _create_polygon(width):
        return [[0, 0], [width, 0], [width, 10], [0, 10]]

    @staticmethod
    def _fake_region_from_polygon(_image, pts, _direction, target_height=48):
        width = max(int(round(float(pts[1][0] - pts[0][0]))), 1)
        return np.zeros((target_height, width, 3), dtype=np.uint8)

    def test_recognize_textlines_with_details_batches_lines_and_preserves_input_order(self):
        handler = self._create_handler({
            30: (3, 0.91),
            10: (4, 0.82),
            20: (5, 0.73),
        })
        image = Image.new("RGB", (64, 64), color="white")
        textlines = [
            {"polygon": self._create_polygon(30), "direction": "h"},
            {"polygon": self._create_polygon(10), "direction": "h"},
            {"polygon": self._create_polygon(20), "direction": "h"},
        ]

        with mock.patch(
            "src.interfaces.ocr_48px.interface.get_transformed_region",
            side_effect=self._fake_region_from_polygon,
        ):
            results = handler.recognize_textlines_with_details(
                image,
                textlines,
            )

        self.assertEqual([result.text for result in results], ["A", "B", "C"])
        self.assertEqual(handler.model.calls, [[10, 20, 30]])

    def test_recognize_textlines_rejects_invalid_current_geometry(self):
        handler = self._create_handler({})
        image = Image.new("RGB", (64, 64), color="white")

        with self.assertRaisesRegex(ValueError, "几何无效"):
            handler.recognize_textlines_with_details(
                image,
                [{"polygon": [[0, 0], [1, 1]], "direction": "h"}],
            )

    def test_recognize_textlines_with_details_splits_into_multiple_chunks(self):
        width_to_output = {
            width: (3 + index, 0.8)
            for index, width in enumerate(range(1, 18))
        }
        handler = self._create_handler(width_to_output)
        image = Image.new("RGB", (64, 64), color="white")
        textlines = [
            {"polygon": self._create_polygon(width), "direction": "h"}
            for width in range(17, 0, -1)
        ]

        with mock.patch(
            "src.interfaces.ocr_48px.interface.get_transformed_region",
            side_effect=self._fake_region_from_polygon,
        ):
            results = handler.recognize_textlines_with_details(
                image,
                textlines,
            )

        self.assertEqual(len(results), 17)
        self.assertEqual(len(handler.model.calls), 2)
        self.assertEqual(handler.model.calls[0], list(range(1, 17)))
        self.assertEqual(handler.model.calls[1], [17])

    def test_recognize_text_with_details_batches_textlines_and_aggregates_bubbles(self):
        handler = self._create_handler({
            30: (3, 0.9),
            10: (4, 0.5),
            20: (5, 0.7),
        })
        image = Image.new("RGB", (80, 80), color="white")
        bubble_coords = [(0, 0, 40, 40), (40, 0, 80, 40)]
        textlines_per_bubble = [
            [
                {"polygon": self._create_polygon(30), "direction": "h"},
                {"polygon": self._create_polygon(10), "direction": "h"},
            ],
            [
                {"polygon": self._create_polygon(20), "direction": "h"},
            ],
        ]

        with mock.patch(
            "src.interfaces.ocr_48px.interface.get_transformed_region",
            side_effect=self._fake_region_from_polygon,
        ):
            results = handler.recognize_text_with_details(
                image,
                bubble_coords,
                textlines_per_bubble,
            )

        self.assertEqual([result.text for result in results], ["A B", "C"])
        self.assertAlmostEqual(results[0].confidence or 0.0, 0.7, places=6)
        self.assertAlmostEqual(results[1].confidence or 0.0, 0.7, places=6)
        self.assertEqual(handler.model.calls, [[10, 20, 30]])

    def test_recognize_text_with_details_batches_simple_crop_fallback(self):
        handler = self._create_handler({
            30: (3, 0.9),
            10: (4, 0.6),
            20: (5, 0.7),
        })
        image = Image.new("RGB", (60, 48), color="white")
        bubble_coords = [(0, 0, 30, 48), (30, 0, 40, 48), (40, 0, 60, 48)]

        results = handler.recognize_text_with_details(image, bubble_coords, None)

        self.assertEqual([result.text for result in results], ["A", "B", "C"])
        self.assertEqual(handler.model.calls, [[10, 20, 30]])

    def test_whole_box_and_detected_lines_share_a_batch_without_mixing_bubbles(self):
        handler = self._create_handler({30: (3, .9), 10: (4, .1), 20: (5, .7)})
        lines = [
            {"polygon": [[0, 0], [w, 0], [w, 48], [0, 48]], "direction": "h"}
            for w in (30, 10)
        ]
        with Image.new("RGB", (64, 48), "white") as page:
            a, b = handler.recognize_text_with_details(
                page, [(0, 0, 40, 48), (40, 0, 60, 48)], [lines, []],
            )
        self.assertEqual(handler.model.calls, [[10, 20, 30]])
        self.assertEqual((a.text, b.text), ("A", "C"))
        self.assertAlmostEqual(a.confidence, .5)
        self.assertAlmostEqual(b.confidence, .7)


if __name__ == "__main__":
    unittest.main()
