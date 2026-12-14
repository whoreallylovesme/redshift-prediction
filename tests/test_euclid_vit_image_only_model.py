from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from typing import TYPE_CHECKING
from unittest import TestCase

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from photoz.models.nn.euclid_vit import ImageOnlyViT


def make_model(depth: int | None = None) -> ImageOnlyViT:
    try:
        from photoz.models.nn.euclid_vit import ImageOnlyViT
    except ImportError as exc:
        raise AssertionError("ImageOnlyViT is not importable") from exc
    if depth is None:
        return ImageOnlyViT()
    return ImageOnlyViT(depth=depth)


def valid_images(batch: int = 2) -> Tensor:
    images = torch.randn(batch, 12, 64, 64, generator=torch.Generator().manual_seed(19))
    images[:, 8:12] = 1.0
    return images


class ImageOnlyViTTests(TestCase):
    def setUp(self) -> None:
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_architecture_matches_the_image_only_vit_specification(self) -> None:
        model = make_model()
        self.assertIsInstance(model.patch, nn.Conv2d)
        self.assertEqual(model.patch.in_channels, 12)
        self.assertEqual(model.patch.out_channels, 192)
        self.assertEqual(model.patch.kernel_size, (8, 8))
        self.assertEqual(model.patch.stride, (8, 8))
        self.assertEqual(model.cls_token.shape, (1, 1, 192))
        self.assertEqual(model.position.shape, (1, 65, 192))
        self.assertEqual(len(model.encoder.layers), 6)
        self.assertFalse(model.encoder.enable_nested_tensor)
        layer = model.encoder.layers[0]
        self.assertTrue(layer.norm_first)
        self.assertEqual(layer.self_attn.num_heads, 6)
        self.assertEqual(layer.self_attn.embed_dim, 192)
        self.assertEqual(layer.linear1.out_features, 768)
        self.assertEqual(layer.linear2.in_features, 768)
        self.assertIs(layer.activation, torch.nn.functional.gelu)
        self.assertEqual(layer.dropout.p, 0.0)
        self.assertEqual(layer.dropout1.p, 0.0)
        self.assertEqual(layer.dropout2.p, 0.0)
        self.assertIsInstance(model.norm, nn.LayerNorm)
        self.assertEqual(model.norm.normalized_shape, (192,))
        self.assertEqual(model.projection.in_features, 192)
        self.assertEqual(model.projection.out_features, 256)
        widths = [
            (module.in_features, module.out_features)
            for module in model.head
            if isinstance(module, nn.Linear)
        ]
        self.assertEqual(widths, [(257, 256), (256, 128), (128, 200)])
        self.assertEqual(sum(isinstance(module, nn.GELU) for module in model.head), 2)

    def test_depth_defaults_to_six_and_controls_the_number_of_layers(self) -> None:
        from photoz.models.nn.euclid_vit import ImageOnlyViT

        parameters = signature(ImageOnlyViT).parameters
        self.assertIn("depth", parameters)
        self.assertEqual(parameters["depth"].default, 6)
        default = make_model()
        depth4 = make_model(depth=4)
        self.assertEqual(len(default.encoder.layers), 6)
        self.assertEqual(len(depth4.encoder.layers), 4)
        default_count = sum(parameter.numel() for parameter in default.parameters())
        depth4_count = sum(parameter.numel() for parameter in depth4.parameters())
        self.assertEqual(default_count - depth4_count, 889_728)

    def test_depth_must_be_positive(self) -> None:
        from photoz.models.nn.euclid_vit import ImageOnlyViT

        self.assertIn("depth", signature(ImageOnlyViT).parameters)
        for depth in (0, -1):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, "depth"):
                make_model(depth=depth)

    def test_forward_returns_200_logits_per_image(self) -> None:
        model = make_model().eval()
        with torch.inference_mode():
            logits = model(valid_images())
        self.assertEqual(logits.shape, (2, 200))
        self.assertTrue(torch.isfinite(logits).all())

    def test_forward_has_no_table_or_side_input_api(self) -> None:
        model = make_model()
        parameters = signature(model.forward).parameters
        self.assertEqual(list(parameters), ["image", "image_available"])
        self.assertIsNone(parameters["image_available"].default)
        self.assertFalse(any("table" in name for name, _ in model.named_parameters()))
        forward: Callable[..., Tensor] = model.forward
        with self.assertRaises(TypeError):
            forward(image=valid_images(1), table_values=torch.zeros(1, 14, 2))

    def test_default_parameter_count_is_exact_and_all_parameters_are_trainable(self) -> None:
        model = make_model()
        count = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(count, 3_004_040)
        self.assertTrue(all(parameter.requires_grad for parameter in model.parameters()))

    def test_masking_cleans_unobserved_values_and_scatters_active_features(self) -> None:
        model = make_model().eval()
        images = valid_images(4)
        observed = torch.zeros(64, 64, dtype=torch.bool)
        observed[:32] = True
        images[0, 8:12] = observed.float()
        images[1, 8:12] = observed.float()
        images[0, :8] = images[0, :8].masked_fill(~observed, 0.0)
        images[1, :8] = images[0, :8]
        images[1, :8] = images[1, :8].masked_fill(~observed, float("nan"))
        images[2, :8] = float("nan")
        images[3, :8] = float("inf")
        images[3, 8:12] = 0.0
        declared = torch.tensor([True, True, False, True])
        patch_batches: list[tuple[int, ...]] = []
        head_inputs: list[Tensor] = []

        def record_patch(_module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor) -> None:
            patch_batches.append(tuple(inputs[0].shape))

        def record_head(_module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor) -> None:
            head_inputs.append(inputs[0].detach().clone())

        self.addCleanup(model.patch.register_forward_hook(record_patch).remove)
        self.addCleanup(model.head.register_forward_hook(record_head).remove)
        with torch.inference_mode():
            logits = model(images, declared)
        self.assertEqual(patch_batches, [(2, 12, 64, 64)])
        torch.testing.assert_close(logits[0], logits[1])
        self.assertEqual(len(head_inputs), 1)
        head_input = head_inputs[0]
        self.assertEqual(head_input.shape, (4, 257))
        self.assertEqual(torch.count_nonzero(head_input[2:, :256]).item(), 0)
        self.assertEqual(head_input[:, 256].tolist(), [1.0, 1.0, 0.0, 0.0])
        with torch.inference_mode():
            expected_missing = model.head(logits.new_zeros((2, 257)))
        torch.testing.assert_close(logits[2:], expected_missing)

    def test_fully_missing_batch_skips_the_backbone(self) -> None:
        model = make_model().eval()
        images = valid_images(2)
        images[:, :8] = float("nan")
        images[0, 8:12] = 0.0
        images[1, 8:12] = 3.0
        patch_calls: list[Tensor] = []

        def record_patch(_module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor) -> None:
            patch_calls.append(inputs[0])

        self.addCleanup(model.patch.register_forward_hook(record_patch).remove)
        with torch.inference_mode():
            logits = model(images, torch.tensor([True, False]))
            expected = model.head(logits.new_zeros((2, 257)))
        self.assertEqual(patch_calls, [])
        torch.testing.assert_close(logits, expected)

    def test_declared_observations_must_be_finite_and_native_masks_binary(self) -> None:
        model = make_model()
        nonfinite = valid_images(1)
        nonfinite[0, 0, 0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "observed input contains NaN or Inf"):
            model(nonfinite)
        nonbinary = valid_images(1)
        nonbinary[0, 8, 0, 0] = 0.5
        with self.assertRaisesRegex(ValueError, "image pixel mask must be binary"):
            model(nonbinary)

    def test_state_dict_roundtrip_is_strict_and_preserves_logits(self) -> None:
        torch.manual_seed(31)
        source = make_model().eval()
        torch.manual_seed(37)
        restored = make_model().eval()
        result = restored.load_state_dict(source.state_dict(), strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        images = valid_images()
        with torch.inference_mode():
            expected = source(images)
            actual = restored(images)
        torch.testing.assert_close(actual, expected)

    def test_same_seed_produces_identical_random_initialization(self) -> None:
        torch.manual_seed(101)
        first = make_model()
        torch.manual_seed(101)
        second = make_model()
        self.assertEqual(first.state_dict().keys(), second.state_dict().keys())
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name])
