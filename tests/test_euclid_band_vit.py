from __future__ import annotations

from collections.abc import Callable
from inspect import signature
from typing import TYPE_CHECKING
from unittest import TestCase

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from photoz.models.nn.euclid_band_vit import BandAwareViT


def make_model(depth: int = 4) -> BandAwareViT:
    try:
        from photoz.models.nn.euclid_band_vit import BandAwareViT
    except ImportError as exc:
        raise AssertionError("BandAwareViT is not importable") from exc
    return BandAwareViT(depth=depth)


def valid_images(batch: int = 2) -> Tensor:
    images = torch.randn(batch, 12, 64, 64, generator=torch.Generator().manual_seed(23))
    images[:, 8:12] = 1.0
    return images


class BandAwareViTTests(TestCase):
    def setUp(self) -> None:
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_architecture_matches_the_band_aware_vit_specification(self) -> None:
        model = make_model()
        self.assertIsInstance(model.patch, nn.ModuleList)
        self.assertEqual(len(model.patch), 4)
        for stem in model.patch:
            self.assertIsInstance(stem, nn.Conv2d)
            self.assertEqual(stem.in_channels, 3)
            self.assertEqual(stem.out_channels, 192)
            self.assertEqual(stem.kernel_size, (8, 8))
            self.assertEqual(stem.stride, (8, 8))
        self.assertEqual(model.cls_token.shape, (1, 1, 192))
        self.assertEqual(model.band_embedding.shape, (1, 4, 1, 192))
        self.assertEqual(model.position.shape, (1, 64, 192))
        self.assertEqual(len(model.encoder.layers), 4)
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

    def test_image_only_vit_is_reexported_for_training_integration(self) -> None:
        import photoz.models.nn.euclid_band_vit as band_module
        from photoz.models.nn.euclid_vit import ImageOnlyViT

        self.assertIs(getattr(band_module, "ImageOnlyViT", None), ImageOnlyViT)

    def test_depth_controls_layers_and_parameter_count(self) -> None:
        depth4 = make_model()
        depth6 = make_model(depth=6)
        self.assertEqual(len(depth4.encoder.layers), 4)
        self.assertEqual(len(depth6.encoder.layers), 6)
        depth4_count = sum(parameter.numel() for parameter in depth4.parameters())
        depth6_count = sum(parameter.numel() for parameter in depth6.parameters())
        self.assertEqual(depth4_count, 2_115_464)
        self.assertEqual(depth6_count - depth4_count, 889_728)
        self.assertTrue(all(parameter.requires_grad for parameter in depth4.parameters()))

    def test_depth_must_be_positive(self) -> None:
        for depth in (0, -1):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, "depth"):
                make_model(depth=depth)

    def test_forward_uses_257_tokens_and_returns_200_logits_per_image(self) -> None:
        model = make_model().eval()
        encoder_inputs: list[Tensor] = []

        def record_encoder(
            _module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor
        ) -> None:
            encoder_inputs.append(inputs[0])

        self.addCleanup(model.encoder.register_forward_hook(record_encoder).remove)
        with torch.inference_mode():
            logits = model(valid_images())
        self.assertEqual(logits.shape, (2, 200))
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(len(encoder_inputs), 1)
        self.assertEqual(encoder_inputs[0].shape, (2, 257, 192))

    def test_tokens_use_band_order_embeddings_and_shared_spatial_positions(self) -> None:
        model = make_model().eval()
        images = valid_images(1)
        encoder_inputs: list[Tensor] = []

        def record_encoder(
            _module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor
        ) -> None:
            encoder_inputs.append(inputs[0].detach().clone())

        self.addCleanup(model.encoder.register_forward_hook(record_encoder).remove)
        with torch.inference_mode():
            model(images)
            band_tokens = torch.cat(
                [
                    stem(images[:, [band, band + 4, band + 8]]).flatten(2).transpose(1, 2)
                    for band, stem in enumerate(model.patch)
                ],
                dim=1,
            ).reshape(1, 4, 64, 192)
            expected = band_tokens + model.band_embedding + model.position.unsqueeze(1)
            expected = torch.cat((model.cls_token, expected.flatten(1, 2)), dim=1)
        self.assertEqual(len(encoder_inputs), 1)
        torch.testing.assert_close(encoder_inputs[0], expected)

    def test_each_band_stem_receives_its_flux_error_and_mask(self) -> None:
        model = make_model().eval()
        images = torch.arange(1, 13, dtype=torch.float32).reshape(1, 12, 1, 1)
        images = images.expand(1, 12, 64, 64).clone()
        images[:, 8:12] = 1.0
        stem_inputs: dict[int, Tensor] = {}

        def record_input(band: int) -> Callable[[nn.Module, tuple[Tensor, ...], Tensor], None]:
            def record(_module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor) -> None:
                stem_inputs[band] = inputs[0].detach().clone()

            return record

        for band, stem in enumerate(model.patch):
            self.addCleanup(stem.register_forward_hook(record_input(band)).remove)
        with torch.inference_mode():
            model(images)
        self.assertEqual(set(stem_inputs), {0, 1, 2, 3})
        for band, actual in stem_inputs.items():
            expected = images[:, [band, band + 4, band + 8]]
            torch.testing.assert_close(actual, expected)

    def test_forward_has_no_table_or_side_input_api(self) -> None:
        model = make_model()
        parameters = signature(model.forward).parameters
        self.assertEqual(list(parameters), ["image", "image_available"])
        self.assertIsNone(parameters["image_available"].default)
        self.assertFalse(any("table" in name for name, _ in model.named_parameters()))
        forward: Callable[..., Tensor] = model.forward
        with self.assertRaises(TypeError):
            forward(image=valid_images(1), table_values=torch.zeros(1, 14, 2))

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

        def record_patch(
            _module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor
        ) -> None:
            patch_batches.append(tuple(inputs[0].shape))

        def record_head(
            _module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor
        ) -> None:
            head_inputs.append(inputs[0].detach().clone())

        for stem in model.patch:
            self.addCleanup(stem.register_forward_hook(record_patch).remove)
        self.addCleanup(model.head.register_forward_hook(record_head).remove)
        with torch.inference_mode():
            logits = model(images, declared)
        self.assertEqual(patch_batches, [(2, 3, 64, 64)] * 4)
        torch.testing.assert_close(logits[0], logits[1])
        self.assertEqual(len(head_inputs), 1)
        head_input = head_inputs[0]
        self.assertEqual(head_input.shape, (4, 257))
        self.assertEqual(torch.count_nonzero(head_input[2:, :256]).item(), 0)
        self.assertEqual(head_input[:, 256].tolist(), [1.0, 1.0, 0.0, 0.0])
        with torch.inference_mode():
            expected_missing = model.head(logits.new_zeros((2, 257)))
        torch.testing.assert_close(logits[2:], expected_missing)

    def test_fully_missing_batch_skips_all_band_stems_and_the_encoder(self) -> None:
        model = make_model().eval()
        images = valid_images(2)
        images[:, :8] = float("nan")
        images[0, 8:12] = 0.0
        images[1, 8:12] = 3.0
        backbone_calls: list[Tensor] = []

        def record_backbone(
            _module: nn.Module, inputs: tuple[Tensor, ...], _output: Tensor
        ) -> None:
            backbone_calls.append(inputs[0])

        for stem in model.patch:
            self.addCleanup(stem.register_forward_hook(record_backbone).remove)
        self.addCleanup(model.encoder.register_forward_hook(record_backbone).remove)
        with torch.inference_mode():
            logits = model(images, torch.tensor([True, False]))
            expected = model.head(logits.new_zeros((2, 257)))
        self.assertEqual(backbone_calls, [])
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
        torch.manual_seed(41)
        source = make_model().eval()
        torch.manual_seed(43)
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
        torch.manual_seed(103)
        first = make_model()
        torch.manual_seed(103)
        second = make_model()
        self.assertEqual(first.state_dict().keys(), second.state_dict().keys())
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name])
