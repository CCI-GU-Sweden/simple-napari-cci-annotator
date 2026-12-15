"""Stored slice inference, component preservation, and resumable commits."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip(
    "zarr", minversion="3.0", reason="3D storage requires Zarr 3 (Python 3.11+)"
)

from simple_napari_cci_annotator._instance_mask import (
    PredictedInstance, compose_predictions,
    disconnected_instance_ids, split_prediction_components,
)
from simple_napari_cci_annotator._image_adapter import ImageProcessingSettings
from simple_napari_cci_annotator._segmentation_tiling import TiledSegmentationEngine
from simple_napari_cci_annotator._tiled_inference import InferenceSettings
from simple_napari_cci_annotator._volume_adapter import VolumeAdapter
from simple_napari_cci_annotator._volume_inference import (
    VolumeInferenceError, VolumeInferenceRunner, VolumeInferenceSettings,
)
from simple_napari_cci_annotator._volume_store import VolumeMaskStore, VolumeStorageError
from simple_napari_cci_annotator import _volume_store as store_module


CLASSES = {0: "Cell"}
INFERENCE = InferenceSettings(tile_size=64, overlap=8, max_detections=10)


class Predictor:
    task = "segment"
    names = CLASSES

    def __init__(self, path, *, empty=False):
        self.path = Path(path)
        if not self.path.exists():
            self.path.write_bytes(b"test model")
        self.calls = []
        self.batch_calls = []
        self.empty = empty

    def predict_image(self, image, settings, classes, *, component_policy="largest"):
        self.calls.append(image.copy())
        mask = np.ones(image.shape[:2], dtype=bool)
        predictions = [] if self.empty else [PredictedInstance(mask, (0, 0, mask.shape[1], mask.shape[0]), 0, 0.8)]
        result = compose_predictions(predictions, mask.shape, classes, component_policy=component_policy)
        result.provenance["component_policy"] = component_policy
        return result

    def predict_images(self, images, settings, classes, *, component_policy="largest"):
        self.batch_calls.append(len(images))
        return [self.predict_image(image, settings, classes, component_policy=component_policy)
                for image in images]


def volume(shape=(3, 8, 9), *, z_range=None, data=None):
    if data is None:
        data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    layer = SimpleNamespace(data=data, name="volume", metadata={"axes": "ZYX"})
    return VolumeAdapter().prepare(
        layer, ImageProcessingSettings(None, None, None, None, "min_max"),
        z_range=z_range,
    )


def runner(tmp_path, *, source=None, predictor=None, settings=None):
    return VolumeInferenceRunner(
        source or volume(), predictor or Predictor(tmp_path / "model.pt"), CLASSES,
        settings or VolumeInferenceSettings(INFERENCE),
    )


@pytest.mark.parametrize("shape", [(3, 8, 9), (2, 80, 90)])
@pytest.mark.parametrize("policy", ["largest", "preserve"])
def test_stored_predictions_match_existing_plane_engines(tmp_path, shape, policy):
    source = volume(shape)
    predictor = Predictor(tmp_path / "model.pt")
    settings = VolumeInferenceSettings(INFERENCE, component_policy=policy)
    messages = []
    result = runner(tmp_path, source=source, predictor=predictor, settings=settings).run(
        tmp_path / "run", progress=lambda *args: messages.append(args),
    )
    assert result.status == "completed"
    assert result.completed_slices == shape[0]
    with VolumeMaskStore.open(result.run_root) as store:
        assert store.complete
        assert store.manifest["status"] == "completed"
        for z in source.selection.z_indices:
            image = source.convert_slice(z).image
            if max(shape[1:]) > 64:
                expected = TiledSegmentationEngine(predictor).predict(
                    image.data, INFERENCE, CLASSES, component_policy=policy,
                    num_workers=1,
                )
            else:
                expected = predictor.predict_image(image.data, INFERENCE, CLASSES, component_policy=policy)
            expected = split_prediction_components(expected, CLASSES)
            saved, metadata = store.read_slice(z)
            np.testing.assert_array_equal(saved, expected.mask)
            assert saved.shape == shape[1:]
            assert metadata["instances"]["1"]["area"] == shape[1] * shape[2]
            assert metadata["conversion"]["normalization_stats"] == list(image.normalization_stats)
            assert metadata["cleanup"]
            # Border predictions survive by default, including tile seams.
            assert np.all(saved == 1)
        lazy = store.mask_array(xy_chunk_size=4)
        display = store.mask_array(unique_ids=True, xy_chunk_size=4)
    # Lazy views read durable output after the writer/store has been closed.
    assert lazy.chunks[0] == (1,) * shape[0]
    assert lazy.dtype == np.dtype("uint32")
    np.testing.assert_array_equal(lazy[0].compute(), np.ones(shape[1:], dtype=np.uint32))
    assert set(np.unique(display.compute())) == set(range(1, shape[0] + 1))
    assert messages[-1] == (shape[0], shape[0], "Slice inference complete")


def test_completed_empty_slices_are_distinct_from_missing_slices(tmp_path):
    predictor = Predictor(tmp_path / "model.pt", empty=True)
    result = runner(tmp_path, predictor=predictor).run(tmp_path / "run")
    with VolumeMaskStore.open(result.run_root) as store:
        assert store.completed_count == 3
        for z in range(3):
            mask, record = store.read_slice(z)
            assert not np.any(mask)
            assert record["instances"] == {}
        assert not np.any(store.mask_array(unique_ids=True).compute())


def test_store_writes_and_verifies_chunked_zarr_mask(tmp_path):
    zarr = pytest.importorskip("zarr", minversion="3")
    source = volume(shape=(1, 8, 9))
    predictor = Predictor(tmp_path / "model.pt")
    reference = runner(tmp_path, source=source, predictor=predictor).run(tmp_path / "reference")
    with VolumeMaskStore.open(reference.run_root) as store:
        contract = store.manifest["contract"]
        expected, metadata = store.read_slice(0)
    array = zarr.create_array(store=str(tmp_path / "mask.zarr"), data=expected,
                              chunks=(3, 4), zarr_format=3)
    result = predictor.predict_image(source.convert_slice(0).image.data, INFERENCE, CLASSES,
                                     component_policy="preserve")
    result = split_prediction_components(result, CLASSES)
    result = replace(result, mask=array)
    with VolumeMaskStore.create(tmp_path / "chunked", contract) as store:
        store.write_slice(0, result, metadata["conversion"])
        store.set_status("completed")
    with VolumeMaskStore.open(tmp_path / "chunked") as store:
        actual, _ = store.read_slice(0)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(2, 8, 9), (2, 80, 90)])
def test_chunked_volume_runner_matches_existing_predictions(tmp_path, shape):
    pytest.importorskip("zarr", minversion="3")
    source = volume(shape)
    predictor = Predictor(tmp_path / "model.pt")
    standard = runner(tmp_path, source=source, predictor=predictor).run(tmp_path / "standard")
    settings = VolumeInferenceSettings(INFERENCE, memory_budget_bytes=128 * 1024**2, chunked=True)
    chunked = runner(tmp_path, source=source, predictor=predictor, settings=settings).run(tmp_path / "chunked")
    import csv
    with (chunked.run_root / "conversion_speed.csv").open(newline="", encoding="utf-8") as stream:
        timings = list(csv.DictReader(stream))
    assert len(timings) == shape[0]
    assert all(float(item["statistics_seconds"]) >= 0 and float(item["rgb_output_seconds"]) >= 0
               for item in timings)
    with (chunked.run_root / "slice_phases.csv").open(newline="", encoding="utf-8") as stream:
        slices = list(csv.DictReader(stream))
    assert len(slices) == shape[0]
    assert all(float(item["saving_seconds"]) >= 0 and float(item["components_seconds"]) >= 0
               for item in slices)
    if max(shape[1:]) > INFERENCE.tile_size:
        with (chunked.run_root / "prediction_phases.csv").open(newline="", encoding="utf-8") as stream:
            phases = list(csv.DictReader(stream))
        assert len(phases) == shape[0]
        assert all(float(item["read_seconds"]) >= 0 and float(item["model_and_mask_seconds"]) >= 0
                   and float(item["record_and_write_seconds"]) >= 0 for item in phases)
    with VolumeMaskStore.open(standard.run_root) as normal, VolumeMaskStore.open(chunked.run_root) as out:
        assert out.manifest["contract"]["execution_mode"] == "chunked-v1"
        for z in source.selection.z_indices:
            expected, expected_meta = normal.read_slice(z)
            actual, actual_meta = out.read_slice(z)
            np.testing.assert_array_equal(actual, expected)
            assert actual_meta["instances"] == expected_meta["instances"]
            assert actual_meta["conversion"] == expected_meta["conversion"]
            assert actual_meta["provenance"] == expected_meta["provenance"]


def test_non_chunked_volume_batches_match_single_tile_predictions(tmp_path):
    source = volume(shape=(1, 80, 90))
    single_predictor = Predictor(tmp_path / "single.pt")
    batch_predictor = Predictor(tmp_path / "batch.pt")
    single = runner(tmp_path, source=source, predictor=single_predictor).run(tmp_path / "single")
    settings = VolumeInferenceSettings(INFERENCE, tile_batch_size=3)
    batched = runner(tmp_path, source=source, predictor=batch_predictor, settings=settings).run(tmp_path / "batched")
    assert batch_predictor.batch_calls == [3]
    with VolumeMaskStore.open(single.run_root) as first, VolumeMaskStore.open(batched.run_root) as second:
        expected_mask, expected_meta = first.read_slice(0)
        actual_mask, actual_meta = second.read_slice(0)
    np.testing.assert_array_equal(actual_mask, expected_mask)
    assert actual_meta == expected_meta


def test_chunked_runner_rejects_unsupported_processing_before_creating_output(tmp_path):
    source = volume()
    source = replace(source, processing=replace(source.processing, filter_method="low_pass"))
    settings = VolumeInferenceSettings(INFERENCE, chunked=True)
    with pytest.raises(VolumeInferenceError, match="local filter"):
        runner(tmp_path, source=source, settings=settings).run(tmp_path / "not-created")
    assert not (tmp_path / "not-created").exists()


def test_chunked_runner_preserves_disconnected_components_across_xy_chunks(tmp_path):
    pytest.importorskip("zarr", minversion="3")

    class PixelPredictor(Predictor):
        def predict_image(self, image, settings, classes, *, component_policy="largest"):
            mask = image[..., 0] > 100
            predictions = ([PredictedInstance(mask, (0, 0, mask.shape[1], mask.shape[0]), 0, 0.8)]
                           if np.any(mask) else [])
            return compose_predictions(predictions, mask.shape, classes, component_policy=component_policy)

    data = np.zeros((1, 530, 550), dtype=np.uint16)
    data[0, 100:525, 120:535] = 500
    data[0, 15:45, 20:45] = 500
    source = volume(shape=data.shape, data=data)
    predictor = PixelPredictor(tmp_path / "model.pt")
    inference = InferenceSettings(tile_size=256, overlap=32, max_detections=10)
    ordinary = VolumeInferenceSettings(inference)
    chunked = VolumeInferenceSettings(inference, memory_budget_bytes=128 * 1024**2, chunked=True)
    a = runner(tmp_path, source=source, predictor=predictor, settings=ordinary).run(tmp_path / "ordinary")
    b = runner(tmp_path, source=source, predictor=predictor, settings=chunked).run(tmp_path / "chunked")
    with VolumeMaskStore.open(a.run_root) as first, VolumeMaskStore.open(b.run_root) as second:
        expected, expected_meta = first.read_slice(0)
        actual, actual_meta = second.read_slice(0)
        np.testing.assert_array_equal(actual, expected)
        assert actual_meta["instances"] == expected_meta["instances"]
        assert actual_meta["provenance"]["slice_components"] == expected_meta["provenance"]["slice_components"]
        assert len(actual_meta["instances"]) == 2


def test_chunked_run_cancel_resume_preserves_completed_slices(tmp_path):
    pytest.importorskip("zarr", minversion="3")
    source = volume(shape=(3, 8, 9))
    predictor = Predictor(tmp_path / "model.pt")
    settings = VolumeInferenceSettings(INFERENCE, chunked=True)
    current = runner(tmp_path, source=source, predictor=predictor, settings=settings)
    cancel = [False]

    def progress(completed, total, message):
        if message == "Stored source Z=0":
            cancel[0] = True

    path = tmp_path / "resumable"
    first = current.run(path, cancelled=lambda: cancel[0], progress=progress)
    assert first.status == "cancelled" and first.completed_slices == 1
    assert not list(path.glob(".cci-chunks-*"))
    result = current.run(path, resume=True)
    assert result.status == "completed" and predictor.calls and len(predictor.calls) == 3
    with VolumeMaskStore.open(path) as store:
        assert store.complete


def test_chunked_runner_never_requests_a_complete_large_source_plane(tmp_path):
    pytest.importorskip("zarr", minversion="3")

    class BlockOnlySource:
        shape = (1, 530, 550)
        dtype = np.dtype("uint16")

        def __init__(self):
            self.requests = []

        def __getitem__(self, index):
            z, y, x = index
            assert isinstance(z, int) and isinstance(y, slice) and isinstance(x, slice)
            height = min(y.stop, self.shape[1]) - y.start
            width = min(x.stop, self.shape[2]) - x.start
            assert height <= 512 and width <= 512
            self.requests.append((height, width))
            return np.zeros((height, width), dtype=self.dtype)

    data = BlockOnlySource()
    source = volume(shape=data.shape, data=data)
    inference = InferenceSettings(tile_size=256, overlap=32, max_detections=10)
    settings = VolumeInferenceSettings(inference, memory_budget_bytes=128 * 1024**2, chunked=True)
    result = runner(tmp_path, source=source, settings=settings).run(tmp_path / "run")
    assert result.status == "completed"
    assert data.requests


def test_selected_z_range_uses_global_z_in_records_and_local_storage(tmp_path):
    result = runner(tmp_path, source=volume((5, 8, 9), z_range=(2, 4))).run(tmp_path / "run")
    with VolumeMaskStore.open(result.run_root) as store:
        assert [entry["z_index"] for entry in store.manifest["slices"]] == [2, 3]
        assert store.mask_array().shape == (2, 8, 9)
        assert store.read_slice(2)[1]["conversion"]["plane_indices"] == [2, None, None]
        with pytest.raises(VolumeStorageError):
            store.read_slice(0)


def test_cancel_between_slices_then_resume_skips_committed_predictions(tmp_path):
    pipeline = runner(tmp_path)
    cancel = [False]

    def progress(completed, total, text):
        if text.startswith("Stored"):
            cancel[0] = True

    result = pipeline.run(tmp_path / "run", progress=progress, cancelled=lambda: cancel[0])
    assert result.status == "cancelled"
    assert result.completed_slices == 1
    with VolumeMaskStore.open(result.run_root) as store:
        with pytest.raises(VolumeStorageError, match="missing slices"):
            store.mask_array()
        with pytest.raises(VolumeStorageError, match="not been committed"):
            store.read_slice(1)
        partial = store.mask_array(allow_partial=True).compute()
        assert np.all(partial[0] == 1)
        assert not np.any(partial[1:])
    resumed = pipeline.run(result.run_root, resume=True)
    assert resumed.status == "completed"
    assert len(pipeline.predictor.calls) == 3


def test_cancel_during_prediction_discards_uncommitted_plane(tmp_path):
    pipeline = runner(tmp_path)
    call = pipeline.predictor.predict_image
    cancel = [False]

    def predict(*args, **kwargs):
        result = call(*args, **kwargs)
        cancel[0] = True
        return result

    pipeline.predictor.predict_image = predict
    result = pipeline.run(tmp_path / "run", cancelled=lambda: cancel[0])
    assert result.status == "cancelled"
    with VolumeMaskStore.open(result.run_root) as store:
        assert store.completed_count == 0


def test_cancel_during_tiled_prediction_preserves_no_partial_tile_mask(tmp_path):
    pipeline = runner(tmp_path, source=volume((1, 80, 90)))
    call = pipeline.predictor.predict_image
    cancel = [False]

    def predict(*args, **kwargs):
        result = call(*args, **kwargs)
        cancel[0] = True
        return result

    pipeline.predictor.predict_image = predict
    result = pipeline.run(tmp_path / "run", cancelled=lambda: cancel[0])
    assert result.status == "cancelled"
    assert len(pipeline.predictor.calls) == 1
    with VolumeMaskStore.open(result.run_root) as store:
        assert store.completed_count == 0
        assert not np.any(store.mask_array(allow_partial=True).compute())
    pipeline.predictor.predict_image = call
    assert pipeline.run(result.run_root, resume=True).status == "completed"


def test_pre_cancel_does_not_create_output(tmp_path):
    result = runner(tmp_path).run(tmp_path / "run", cancelled=lambda: True)
    assert result.status == "cancelled"
    assert result.run_root is None
    assert not (tmp_path / "run").exists()


def test_failure_retains_completed_slices_and_records_error(tmp_path):
    pipeline = runner(tmp_path)
    predict = pipeline.predictor.predict_image

    def fail_second(*args, **kwargs):
        if pipeline.predictor.calls:
            raise RuntimeError("model failure")
        return predict(*args, **kwargs)

    pipeline.predictor.predict_image = fail_second
    with pytest.raises(RuntimeError, match="model failure"):
        pipeline.run(tmp_path / "run")
    with VolumeMaskStore.open(tmp_path / "run") as store:
        assert store.completed_count == 1
        assert store.manifest["status"] == "failed"
        assert store.manifest["error"] == "model failure"
    pipeline.predictor.predict_image = predict
    assert pipeline.run(tmp_path / "run", resume=True).completed_slices == 3


@pytest.mark.parametrize("change", ["source", "model", "settings", "classes"])
def test_resume_rejects_changed_contract_without_mutating_existing_run(tmp_path, change):
    pipeline = runner(tmp_path)
    pipeline.run(tmp_path / "run")
    manifest_before = (tmp_path / "run" / "run.json").read_bytes()
    if change == "source":
        pipeline.volume.data[0, 0, 0] += 1
    elif change == "model":
        pipeline.predictor.path.write_bytes(b"changed weights")
    elif change == "settings":
        pipeline.settings = replace(pipeline.settings, component_policy="largest")
    else:
        pipeline.classes = {0: "Renamed cell"}
    with pytest.raises(VolumeInferenceError, match="Cannot resume"):
        pipeline.run(tmp_path / "run", resume=True)
    assert (tmp_path / "run" / "run.json").read_bytes() == manifest_before


@pytest.mark.parametrize("damage", ["metadata_missing", "metadata_corrupt", "mask_corrupt"])
def test_corrupt_committed_slice_is_recomputed_on_resume(tmp_path, damage):
    pipeline = runner(tmp_path)
    pipeline.run(tmp_path / "run")
    path = tmp_path / "run" / "slices" / "z000001.json"
    if damage == "metadata_missing":
        path.unlink()
    elif damage == "metadata_corrupt":
        path.write_text("{}")
    else:
        import zarr
        mask = zarr.open_array(str(tmp_path / "run" / "slice_masks.zarr"), mode="r+")
        mask[1, 0, 0] = 10
    with pytest.raises(VolumeStorageError):
        VolumeMaskStore.open(tmp_path / "run")
    result = pipeline.run(tmp_path / "run", resume=True)
    assert result.completed_slices == 3
    assert len(pipeline.predictor.calls) == 4
    with VolumeMaskStore.open(result.run_root) as store:
        assert np.all(store.read_slice(1)[0] == 1)


def test_sampled_source_fingerprint_detects_sampled_changes_only():
    from simple_napari_cci_annotator._volume_inference import _source_digest

    source = volume(shape=(1, 2048, 2048))
    before = _source_digest(source, scheme="sample-v1")
    source.data[0, 600, 100] += 1
    assert _source_digest(source, scheme="sample-v1") == before
    source.data[0, 0, 0] += 1
    assert _source_digest(source, scheme="sample-v1") != before


def test_mask_verification_reads_chunk_rows_once_and_keeps_checksum():
    import hashlib
    from simple_napari_cci_annotator._volume_store import _MaskPlane, _mask_digest_and_ids

    class ChunkedSource:
        def __init__(self):
            self.data = (np.arange(1025 * 2000, dtype=np.uint32) % 4).reshape(1, 1025, 2000)
            self.shape, self.dtype, self.chunks = self.data.shape, self.data.dtype, (1, 128, 128)
            self.reads = []

        def __getitem__(self, index):
            self.reads.append(index)
            return self.data[index]

    source = ChunkedSource()
    digest, ids = _mask_digest_and_ids(_MaskPlane(source, 0))
    assert digest == hashlib.sha256(source.data[0].tobytes()).hexdigest()
    assert ids == {1, 2, 3}
    assert len(source.reads) == 3
    assert source.reads[0][1] == slice(0, 512)


def test_conversion_worker_plan_respects_cpus_and_memory(monkeypatch):
    from simple_napari_cci_annotator._volume_chunked_pipeline import _conversion_plan
    monkeypatch.setattr("simple_napari_cci_annotator._volume_chunked_pipeline.os.cpu_count", lambda: 8)
    settings = VolumeInferenceSettings(InferenceSettings(tile_size=512), chunked=True)
    assert _conversion_plan(31526, 32133, settings) == (1024, 7)
    constrained = replace(settings, memory_budget_bytes=128 * 1024**2)
    assert _conversion_plan(31526, 32133, constrained) == (512, 2)


def test_sampled_open_checks_saved_sample_checksum_and_legacy_limitation(tmp_path):
    import json
    import zarr

    root = tmp_path / "run"
    runner(tmp_path, source=volume(shape=(1, 8, 9))).run(root)
    with VolumeMaskStore.open(root, verification="sample") as store:
        assert store.completed_count == 1
    mask = zarr.open_array(str(root / "slice_masks.zarr"), mode="r+")
    mask[0, 0, 0] = 0
    with pytest.raises(VolumeStorageError, match="sampled mask checksum"):
        VolumeMaskStore.open(root, verification="sample")
    manifest_path = root / "run.json"
    manifest = json.loads(manifest_path.read_text())
    del manifest["slices"][0]["mask_sample_sha256"]
    manifest_path.write_text(json.dumps(manifest))
    with VolumeMaskStore.open(root, verification="sample") as store:
        assert store.completed_count == 1
    with pytest.raises(VolumeStorageError):
        VolumeMaskStore.open(root)
    with pytest.raises(VolumeStorageError, match="read-only"):
        VolumeMaskStore.open(root, writable=True, verification="sample")


def test_fast_resume_samples_older_slices_and_fully_checks_last(tmp_path, monkeypatch):
    pipeline = runner(tmp_path)
    root = tmp_path / "run"
    pipeline.run(root)
    calls = []
    original = VolumeMaskStore._verify_slice

    def track(store, index, **kwargs):
        calls.append((index, kwargs["verification"]))
        return original(store, index, **kwargs)

    monkeypatch.setattr(VolumeMaskStore, "_verify_slice", track)
    pipeline.settings = replace(pipeline.settings, fast_resume=True)
    pipeline.run(root, resume=True)
    assert calls == [(0, "sample"), (1, "sample"), (2, "full")]


@pytest.mark.parametrize("lazy", [False, True])
def test_parallel_sampled_fingerprint_keeps_original_byte_order(lazy):
    import hashlib
    from simple_napari_cci_annotator._volume_inference import _source_digest

    raw = np.arange(5 * 600 * 700, dtype=np.uint16).reshape(5, 600, 700)
    if lazy:
        import dask.array as da
        data = da.from_array(raw, chunks=(1, 256, 256))
    else:
        data = raw
    source = volume(shape=raw.shape, data=data)
    expected = hashlib.sha256()
    positions = sorted({(0, 0), (44, 94), (88, 188)})
    for z in range(5):
        for y, x in positions:
            expected.update(np.ascontiguousarray(raw[z, y:y + 512, x:x + 512]).tobytes())
    assert _source_digest(source, scheme="sample-v1") == expected.hexdigest()


def test_interrupted_manifest_commit_is_not_counted_as_a_completed_slice(tmp_path, monkeypatch):
    pipeline = runner(tmp_path)
    original = store_module._atomic_json
    failed = [False]

    def interrupt(path, value):
        if path.name == "run.json" and value["slices"][0]["complete"] and not failed[0]:
            failed[0] = True
            raise OSError("interrupted commit")
        return original(path, value)

    monkeypatch.setattr(store_module, "_atomic_json", interrupt)
    with pytest.raises(OSError, match="interrupted commit"):
        pipeline.run(tmp_path / "run")
    with VolumeMaskStore.open(tmp_path / "run") as store:
        assert store.completed_count == 0
        assert not np.any(store.mask_array(allow_partial=True).compute())
    assert pipeline.run(tmp_path / "run", resume=True).completed_slices == 3
    assert len(pipeline.predictor.calls) == 4


def test_memory_limit_and_model_compatibility_fail_before_output(tmp_path):
    pipeline = runner(tmp_path, settings=VolumeInferenceSettings(INFERENCE, memory_budget_bytes=1))
    with pytest.raises(VolumeInferenceError, match="exceeds"):
        pipeline.run(tmp_path / "run")
    assert not (tmp_path / "run").exists()
    pipeline.settings = VolumeInferenceSettings(INFERENCE, memory_budget_bytes=1, allow_over_budget=True)
    assert pipeline.validate() > pipeline.settings.memory_budget_bytes
    result = pipeline.run(tmp_path / "override")
    with VolumeMaskStore.open(result.run_root) as store:
        assert store.manifest["runtime_options"]["allow_over_budget"] is True
    pipeline.settings = VolumeInferenceSettings(INFERENCE)
    pipeline.predictor.task = "detect"
    with pytest.raises(VolumeInferenceError, match="segmentation model"):
        pipeline.validate()
    pipeline.predictor.task = "segment"
    pipeline.classes = {1: "Other"}
    with pytest.raises(VolumeInferenceError, match="class IDs"):
        pipeline.validate()


def test_existing_run_is_not_overwritten_and_writer_lock_is_exclusive(tmp_path):
    pipeline = runner(tmp_path)
    pipeline.run(tmp_path / "run")
    with pytest.raises(FileExistsError):
        pipeline.run(tmp_path / "run")
    with VolumeMaskStore.open(tmp_path / "run", writable=True):
        with pytest.raises(VolumeStorageError, match="active writer"):
            VolumeMaskStore.open(tmp_path / "run", writable=True)
    with VolumeMaskStore.open(tmp_path / "run") as store:
        assert store.complete
        with pytest.raises(VolumeStorageError, match="read-only"):
            store.set_status("running")


def test_preservation_keeps_branches_and_splits_after_confidence_ownership():
    mask = np.zeros((12, 12), dtype=bool)
    mask[1:4, 1:4] = True
    mask[8:10, 8:10] = True
    prediction = PredictedInstance(mask, (1, 1, 10, 10), 0, 0.7)
    old = compose_predictions([prediction], mask.shape, CLASSES)
    preserved = compose_predictions([prediction], mask.shape, CLASSES, component_policy="preserve")
    assert np.count_nonzero(old.mask) == 9
    assert np.count_nonzero(preserved.mask) == 13
    assert preserved.cleanup[0].removed_pixels == 0
    nodes = split_prediction_components(preserved, CLASSES)
    assert np.count_nonzero(nodes.mask) == 13
    assert len(nodes.instances) == 2
    assert disconnected_instance_ids(nodes.mask) == ()
    assert nodes.instances[1].lineage == nodes.instances[2].lineage
    assert nodes.provenance["slice_components"] == {
        "1": {"source_instance_id": 1, "component_id": 1},
        "2": {"source_instance_id": 1, "component_id": 2},
    }
    # A higher confidence crossing instance can split an originally connected
    # prediction; extraction must happen after confidence ownership.
    large = np.zeros((12, 12), dtype=bool)
    large[1:10, 1:10] = True
    crossing = np.zeros_like(large)
    crossing[:, 5] = True
    composed = compose_predictions([
        PredictedInstance(large, (1, 1, 10, 10), 0, 0.7),
        PredictedInstance(crossing, (5, 0, 6, 12), 0, 0.9),
    ], large.shape, CLASSES, component_policy="preserve")
    nodes = split_prediction_components(composed, CLASSES)
    assert len(nodes.instances) == 3
    np.testing.assert_array_equal(nodes.mask > 0, composed.mask > 0)
    assert nodes.instances[1].confidence == nodes.instances[2].confidence == 0.7


def test_yolo_adapter_preserves_components_only_when_requested(tmp_path, monkeypatch):
    from simple_napari_cci_annotator._yolo_segmentation import YoloSegmentationModel

    mask = np.zeros((1, 12, 12), dtype=float)
    mask[0, 1:4, 1:4] = 1
    mask[0, 8:10, 8:10] = 1

    class Boxes:
        xyxy = np.asarray([[1, 1, 10, 10]], dtype=float)
        conf = np.asarray([0.8])
        cls = np.asarray([0])

        def __len__(self):
            return 1

    class FakeYolo:
        task = "segment"
        names = CLASSES

        def __init__(self, path):
            pass

        def predict(self, **kwargs):
            return [SimpleNamespace(boxes=Boxes(), masks=SimpleNamespace(data=mask))]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=FakeYolo))
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    adapter = YoloSegmentationModel(model_path)
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    old = adapter.predict_image(image, INFERENCE, CLASSES)
    kept = adapter.predict_image(image, INFERENCE, CLASSES, component_policy="preserve")
    assert np.count_nonzero(old.mask) == 9
    assert np.count_nonzero(kept.mask) == 13
    assert old.provenance == {"mode": "direct"}
    assert kept.provenance["component_policy"] == "preserve"


def test_resume_cancelled_during_verification_leaves_run_unchanged(tmp_path):
    pipeline = runner(tmp_path)
    pipeline.run(tmp_path / "run")
    manifest_before = (tmp_path / "run" / "run.json").read_bytes()
    cancel = [False]

    def progress(completed, total, text):
        if text.startswith("Verifying stored slices"):
            cancel[0] = True

    result = pipeline.run(
        tmp_path / "run", resume=True, progress=progress,
        cancelled=lambda: cancel[0],
    )
    assert result.status == "cancelled"
    assert (tmp_path / "run" / "run.json").read_bytes() == manifest_before
    assert len(pipeline.predictor.calls) == 3


def test_volume_worker_reports_cancelled_result(qtbot, tmp_path):
    from simple_napari_cci_annotator._volume_worker import VolumeInferenceWorker

    worker = VolumeInferenceWorker(runner(tmp_path), tmp_path / "run")
    signals = []
    worker.cancelled.connect(signals.append)
    worker.request_cancel()
    worker.run()
    assert len(signals) == 1
    assert signals[0].status == "cancelled"
    assert signals[0].run_root is None
