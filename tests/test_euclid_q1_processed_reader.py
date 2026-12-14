import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from lib.dataloaders.euclid_q1_processed import IMAGE_SHAPE, EuclidQ1Dataset


def write_release(root: Path) -> None:
    split = "train"
    arrays_dir = root / "splits" / split / "arrays"
    arrays_dir.mkdir(parents=True)
    images_dir = root / "images" / split
    images_dir.mkdir(parents=True)

    arrays = {
        "object_id": np.array([300, 100, 400, 200], dtype=np.int64),
        "z_reference": np.array([0.3, 0.1, 0.4, 0.2], dtype=np.float64),
        "image_available": np.array([True, False, True, True], dtype=np.bool_),
        "shard": np.array([0, 0, 1, 1], dtype=np.int64),
        "row_in_shard": np.array([0, 1, 0, 1], dtype=np.int64),
    }
    array_paths: dict[str, str] = {}
    for name, values in arrays.items():
        path = arrays_dir / f"{name}.npy"
        np.save(path, values, allow_pickle=False)
        array_paths[name] = path.relative_to(root).as_posix()

    id_index = np.empty(4, dtype=[("object_id", "<i8"), ("row", "<i8")])
    id_index["object_id"] = [100, 200, 300, 400]
    id_index["row"] = [1, 3, 0, 2]
    np.save(root / "splits" / split / "id_index.npy", id_index, allow_pickle=False)

    shards: list[dict[str, object]] = []
    for shard, rows in enumerate(((0, 1), (2, 3))):
        path = images_dir / f"shard_{shard:04d}.npy"
        image = np.lib.format.open_memmap(
            path,
            mode="w+",
            dtype=np.float32,
            shape=(len(rows), *IMAGE_SHAPE),
        )
        for inner in range(len(rows)):
            image[inner] = np.full(IMAGE_SHAPE, 10 * (shard + 1) + inner, dtype=np.float32)
        image.flush()
        shards.append(
            {
                "path": path.relative_to(root).as_posix(),
                "format": "npy",
                "dtype": image.dtype.str,
                "shape": list(image.shape),
                "offset": image.offset,
            }
        )
        del image
    shards_path = root / "splits" / split / "shards.json"
    shards_path.write_text(json.dumps(shards), encoding="utf-8")

    manifest = {
        "version": "synthetic",
        "image_shape": list(IMAGE_SHAPE),
        "splits": {
            split: {
                "rows": 4,
                "default_columns": ["object_id", "z_reference", "image_available"],
                "arrays": array_paths,
                "image_dtype": "<f4",
                "shards": shards_path.relative_to(root).as_posix(),
            }
        },
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class EuclidQ1ProcessedReaderTest(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        write_release(self.root)

    def test_file_backed_arrays_and_ordered_id_lookup(self) -> None:
        dataset = EuclidQ1Dataset(self.root, "train", images=False)
        self.addCleanup(dataset.close)

        self.assertEqual(len(dataset), 4)
        object_ids = dataset.array("object_id")
        self.assertIsInstance(object_ids, np.memmap)
        self.assertFalse(object_ids.flags.writeable)
        requested = np.array([200, 100, 200, 400], dtype=np.int64)
        original = requested.copy()
        np.testing.assert_array_equal(dataset.rows_for_ids(requested), [3, 1, 3, 2], strict=True)
        np.testing.assert_array_equal(requested, original, strict=True)
        batch = dataset.batch([3, 0])
        self.assertEqual(set(batch), {"object_id", "z_reference", "image_available"})
        np.testing.assert_array_equal(batch["object_id"], [200, 300], strict=True)

    def test_batch_reads_requested_rows_across_image_shards(self) -> None:
        dataset = EuclidQ1Dataset(
            self.root,
            "train",
            columns=("object_id", "z_reference"),
        )
        self.addCleanup(dataset.close)
        rows = np.array([3, 1, 2, 0, 3], dtype=np.int64)

        batch = dataset.batch(rows)

        self.assertEqual(set(batch), {"object_id", "z_reference", "image"})
        np.testing.assert_array_equal(batch["object_id"], [200, 100, 400, 300, 200], strict=True)
        np.testing.assert_array_equal(
            batch["z_reference"],
            [0.2, 0.1, 0.4, 0.3, 0.2],
            strict=True,
        )
        self.assertEqual(batch["image"].shape, (5, *IMAGE_SHAPE))
        self.assertEqual(batch["image"].dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(
            batch["image"][:, 0, 0, 0],
            np.array([21.0, 11.0, 20.0, 10.0, 21.0], dtype=np.float32),
            strict=True,
        )
        for index, value in enumerate((21.0, 11.0, 20.0, 10.0, 21.0)):
            np.testing.assert_array_equal(
                batch["image"][index],
                np.full(IMAGE_SHAPE, value, dtype=np.float32),
                strict=True,
            )

    def test_unknown_columns_and_missing_ids_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "not_a_column"):
            EuclidQ1Dataset(self.root, "train", columns=("object_id", "not_a_column"))
        dataset = EuclidQ1Dataset(self.root, "train", images=False)
        self.addCleanup(dataset.close)

        with self.assertRaisesRegex(KeyError, "999"):
            dataset.rows_for_ids([100, 999])

    def test_batch_does_not_mutate_inputs_or_file_backed_release(self) -> None:
        dataset = EuclidQ1Dataset(self.root, "train", columns=("object_id",))
        self.addCleanup(dataset.close)
        rows = np.array([2, 0], dtype=np.int64)
        original_rows = rows.copy()
        batch = dataset.batch(rows)
        expected_ids = batch["object_id"].copy()
        expected_images = batch["image"].copy()

        batch["object_id"][0] = -1
        batch["image"][...] = -1
        fresh = dataset.batch(rows)

        np.testing.assert_array_equal(rows, original_rows, strict=True)
        np.testing.assert_array_equal(fresh["object_id"], expected_ids, strict=True)
        np.testing.assert_array_equal(fresh["image"], expected_images, strict=True)
        np.testing.assert_array_equal(dataset.array("object_id"), [300, 100, 400, 200], strict=True)

    def test_close_releases_cached_arrays_and_can_reopen(self) -> None:
        dataset = EuclidQ1Dataset(self.root, "train", columns=("object_id",))
        self.addCleanup(dataset.close)
        dataset.array("object_id")
        dataset.rows_for_ids([100])
        dataset.batch([0])

        dataset.close()

        self.assertEqual(dataset._arrays, {})
        self.assertEqual(dataset._maps, {})
        self.assertIsNone(dataset._id_index)
        np.testing.assert_array_equal(dataset.batch([3])["object_id"], [200], strict=True)
