"""Sequential, cancellable segmentation of a prepared volume into a store."""

from __future__ import annotations

import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import dask
import dask.array as da

from ._instance_mask import split_prediction_components
from ._segmentation_io import _sha256
from ._segmentation_tiling import TiledSegmentationEngine
from ._tiled_inference import InferenceCancelled, InferenceError, InferenceSettings
from ._version import __version__
from ._volume_adapter import PreparedVolume
from ._volume_store import VolumeMaskStore


class VolumeInferenceError(InferenceError):
    """A volume run cannot start or resume with the requested inputs."""


@dataclass(frozen=True)
class VolumeInferenceSettings:
    inference: InferenceSettings = InferenceSettings()
    component_policy: str = "preserve"
    memory_budget_bytes: int = 1024**3
    chunked: bool = False
    tile_batch_size: int = 1
    fast_resume: bool = False
    allow_over_budget: bool = False


@dataclass(frozen=True)
class VolumeInferenceRun:
    # None means cancellation occurred before storage was created/opened.
    run_root: Path | None
    status: str
    completed_slices: int
    total_slices: int


class VolumeInferenceRunner:
    """Use the existing per-plane engines, with one active tile at a time.

    Predictor implementations must honor the component_policy keyword when
    preserve is requested. The standard YOLO segmentation adapter supports it.
    The source and model must stay unchanged while this runner is active.
    """

    def __init__(
        self, volume: PreparedVolume, predictor, classes: Mapping[int, str],
        settings: VolumeInferenceSettings | None = None,
    ):
        self.volume = volume
        self.predictor = predictor
        self.classes = dict(classes)
        self.settings = settings or VolumeInferenceSettings()

    def validate(self) -> int:
        settings = self.settings
        inference = settings.inference
        inference.validate()
        if settings.component_policy not in {"largest", "preserve"}:
            raise VolumeInferenceError("Component policy must be largest or preserve.")
        if inference.overlap * 2 >= inference.tile_size:
            raise VolumeInferenceError("Segmentation overlap must be smaller than half the tile size.")
        if getattr(self.predictor, "task", None) != "segment":
            raise VolumeInferenceError("Volume slice masks require a segmentation model.")
        if (
            not self.classes
            or any(type(key) is not int or key < 0 for key in self.classes)
            or any(not isinstance(name, str) or not name.strip() for name in self.classes.values())
            or set(getattr(self.predictor, "names", {})) != set(self.classes)
        ):
            raise VolumeInferenceError("Model class IDs must match valid project classes.")
        model_path = getattr(self.predictor, "path", None)
        if model_path is None or not Path(model_path).is_file():
            raise VolumeInferenceError("The selected model file is unavailable.")
        if type(settings.memory_budget_bytes) is not int or settings.memory_budget_bytes < 1:
            raise VolumeInferenceError("Memory budget must be a positive byte count.")
        height, width = self.volume.geometry.shape[1:]
        core = inference.tile_size - 2 * inference.overlap
        tiled = max(height, width) > inference.tile_size
        rows = (height + core - 1) // core if tiled else 1
        columns = (width + core - 1) // core if tiled else 1
        if (
            height * width > np.iinfo(np.uint32).max
            or rows * columns * inference.max_detections >= np.iinfo(np.uint32).max
        ):
            raise VolumeInferenceError("Slice instance IDs exceed uint32 capacity.")
        if type(settings.chunked) is not bool:
            raise VolumeInferenceError("Chunked mode must be true or false.")
        if type(settings.fast_resume) is not bool:
            raise VolumeInferenceError("Fast resume must be true or false.")
        if type(settings.allow_over_budget) is not bool:
            raise VolumeInferenceError("The memory estimate override must be true or false.")
        if type(settings.tile_batch_size) is not int or not 1 <= settings.tile_batch_size <= 64:
            raise VolumeInferenceError("Tile batch size must be between 1 and 64.")
        if settings.tile_batch_size > 1 and not callable(getattr(self.predictor, "predict_images", None)):
            raise VolumeInferenceError("The selected predictor does not support tile batching.")
        from ._volume_zarr import _require_zarr

        _require_zarr()
        if settings.chunked:
            processing = self.volume.processing
            if processing.filter_method == "low_pass" or processing.normalization not in {
                "min_max", "simple_max", "fixed_range", "dtype_range", "percentile"
            }:
                raise VolumeInferenceError(
                    "Chunked inference currently requires a local filter and min-max, "
                    "simple-max, fixed-range, dtype-range, or supported percentile normalization."
                )
            dtype = np.dtype(self.volume.source_dtype)
            if processing.normalization == "percentile" and (
                processing.filter_method not in {"none", "median"} or dtype.kind not in "uib" or dtype.itemsize > 2
            ):
                raise VolumeInferenceError(
                    "Chunked percentile requires unfiltered or median-filtered 8- or 16-bit integer data."
                )
            # Tile arrays, chunk conversion and component buffers. This does not
            # include model, source-reader chunks, or graph/instance metadata.
            estimate = (inference.tile_size**2 * (256 + 16 * (settings.tile_batch_size - 1))
                        + 512**2 * 192 + max(height, width) * 32)
        else:
            # Conservative full-plane estimate. Model memory is additional.
            area = rows * columns * core**2 if tiled else height * width
            estimate = area * 256 + inference.tile_size**2 * 64 * settings.tile_batch_size
        if estimate > settings.memory_budget_bytes and not settings.allow_over_budget:
            raise VolumeInferenceError(
                f"Estimated slice array memory ({estimate} bytes) exceeds "
                f"the budget ({settings.memory_budget_bytes} bytes)."
            )
        return estimate

    def run(
        self, run_root: Path, *, resume: bool = False,
        progress: Callable[[int, int, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> VolumeInferenceRun:
        self.validate()
        total = self.volume.geometry.shape[0]
        root = Path(run_root).expanduser().resolve()

        def report(completed, text):
            if progress is not None:
                progress(completed, total, text)

        store = None
        try:
            _check_cancelled(cancelled)
            # Older runs used a full pixel digest; retain it for safe resume.
            scheme = "sample-v1"
            if resume and (root / "run.json").exists():
                import json
                saved = json.loads((root / "run.json").read_text(encoding="utf-8"))
                scheme = saved["contract"].get("source_fingerprint_scheme", "full-v1")
            report(0, "Checking source samples and model before inference")
            source_digest = _source_digest(
                self.volume, cancelled=cancelled,
                progress=lambda z: report(0, f"Verifying source Z={z}"),
                scheme=scheme,
            )
            _check_cancelled(cancelled)
            model_path = Path(self.predictor.path).resolve()
            contract = {
                "software_version": __version__,
                "task": "segment",
                "volume": self.volume.to_mapping(),
                "source_pixels_sha256": source_digest,
                "model": {
                    "path": str(model_path), "sha256": _sha256(model_path),
                    "names": {str(key): str(value) for key, value in self.predictor.names.items()},
                },
                "classes": {str(key): value for key, value in sorted(self.classes.items())},
                "inference": asdict(self.settings.inference),
                "component_policy": self.settings.component_policy,
                "border_removal": False,
                "tile_workers": 1,
                "mask_dtype": "uint32",
            }
            if scheme != "full-v1":
                contract["source_fingerprint_scheme"] = scheme
            if self.settings.chunked:
                contract["execution_mode"] = "chunked-v1"
            _check_cancelled(cancelled)
            if resume:
                store = VolumeMaskStore.open(
                    root, writable=True, recover=True, cancelled=cancelled,
                    verification="sample_last_full" if self.settings.fast_resume else "full",
                    progress=lambda current, count: report(
                        0, f"{'Fast-checking' if self.settings.fast_resume else 'Verifying'} stored slices {current}/{count}"
                    ),
                )
                if store.manifest["contract"] != contract:
                    store.close()
                    store = None
                    raise VolumeInferenceError(
                        "Cannot resume: source, model, conversion, or inference settings changed."
                    )
            else:
                store = VolumeMaskStore.create(root, contract)
            store.set_runtime_options(memory_budget_bytes=self.settings.memory_budget_bytes,
                                      tile_batch_size=self.settings.tile_batch_size,
                                      allow_over_budget=self.settings.allow_over_budget)
            store.set_status("running")
            report(store.completed_count, "Slice inference started")
            for z_index in self.volume.selection.z_indices:
                _check_cancelled(cancelled)
                if store.is_complete(z_index):
                    continue
                if self.settings.chunked:
                    from ._volume_chunked_pipeline import predict_chunked_slice

                    report(store.completed_count, f"Converting source Z={z_index} in chunks")
                    tile_start = None
                    last_log = 0.0

                    def chunk_progress(current, count, text):
                        nonlocal tile_start, last_log
                        if text == "Predicting tiles":
                            tile_start = time.monotonic()
                            last_log = tile_start
                        if text.startswith("Predicted tile") or text.startswith("All tiles predicted"):
                            now = time.monotonic()
                            if tile_start is None:
                                tile_start = now
                            elapsed = now - tile_start
                            if elapsed > 0 and current > 0:
                                rate = current / elapsed
                                text += f" · {rate:.2f} tiles/s"
                                if now - last_log >= 10 or current == count:
                                    log_path = root / "tile_speed.csv"
                                    new_log = not log_path.exists()
                                    with log_path.open("a", encoding="utf-8") as log:
                                        if new_log:
                                            log.write("timestamp_utc,z_index,tiles_completed,total_tiles,tiles_per_second,batch_size\n")
                                        log.write(f"{datetime.now(timezone.utc).isoformat()},{z_index},{current},{count},{rate:.4f},{self.settings.tile_batch_size}\n")
                                    last_log = now
                        report(store.completed_count, f"Z={z_index} · {current}/{count} · {text}")

                    predict_chunked_slice(
                        self.volume, z_index, self.predictor, self.classes,
                        self.settings, store, cancelled=cancelled,
                        progress=chunk_progress,
                    )
                    report(store.completed_count, f"Stored source Z={z_index}")
                    continue
                converted = self.volume.convert_slice(z_index)
                _check_cancelled(cancelled)
                report(store.completed_count, f"Predicting source Z={z_index}")
                image = converted.image
                if max(image.data.shape[:2]) > self.settings.inference.tile_size:
                    result = TiledSegmentationEngine(self.predictor).predict(
                        image.data, self.settings.inference, self.classes,
                        progress=lambda current, count, text: report(
                            store.completed_count,
                            f"Z={z_index} · {current}/{count} tiles · {text}",
                        ),
                        cancelled=cancelled,
                        component_policy=self.settings.component_policy,
                        num_workers=1,
                        batch_size=self.settings.tile_batch_size,
                    )
                else:
                    kwargs = (
                        {"component_policy": self.settings.component_policy}
                        if self.settings.component_policy != "largest" else {}
                    )
                    result = self.predictor.predict_image(
                        image.data, self.settings.inference, self.classes, **kwargs
                    )
                _check_cancelled(cancelled)
                result = split_prediction_components(result, self.classes)
                _check_cancelled(cancelled)
                store.write_slice(z_index, result, {
                    "sample_id": image.sample_id,
                    "plane_indices": list(image.plane.axis_indices),
                    "normalization_stats": list(image.normalization_stats),
                    "inverted": image.inverted,
                })
                report(store.completed_count, f"Stored source Z={z_index}")
                # Release the previous plane before converting the next one.
                del converted, image, result
            _check_cancelled(cancelled)
            store.set_status("completed")
            report(total, "Slice inference complete")
            return VolumeInferenceRun(root, "completed", total, total)
        except InferenceCancelled:
            if store is None:
                return VolumeInferenceRun(None, "cancelled", 0, total)
            store.set_status("cancelled")
            report(store.completed_count, "Inference cancelled; completed slices retained")
            return VolumeInferenceRun(root, "cancelled", store.completed_count, total)
        except Exception as exc:
            if store is not None:
                store.set_status("failed", error=str(exc))
            raise
        finally:
            if store is not None:
                store.close()


def _check_cancelled(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise InferenceCancelled("Volume inference cancelled.")


def _source_digest(
    volume: PreparedVolume, *, cancelled=None, progress=None, scheme="full-v1"
) -> str:
    """Hash selected raw pixels in bounded XY blocks, independent of storage.

    Sample mode checks three deterministic regions per selected slice and
    channel; changes elsewhere can go undetected. Full mode supports old runs.
    Channel order and source shape are also recorded in the run contract.
    """
    digest = hashlib.sha256()
    axes = volume.selection.axes
    channels = sorted({
        channel for channel in volume.processing.rgb_channels
        if channel is not None
    })
    if axes.channel is None:
        channels = [None]
    if scheme not in {"full-v1", "sample-v1"}:
        raise VolumeInferenceError("Unknown source fingerprint scheme.")
    if scheme == "sample-v1":
        height, width = volume.source_shape[axes.y], volume.source_shape[axes.x]
        positions = sorted({(0, 0), (max(0, (height - 512) // 2), max(0, (width - 512) // 2)),
                            (max(0, height - 512), max(0, width - 512))})

        def sample_indices(z_index):
            plane = volume.selection.plane(z_index)
            for channel in channels:
                for y, x in positions:
                    _check_cancelled(cancelled)
                    index = list(plane.axis_indices)
                    index[axes.y], index[axes.x] = slice(y, y + 512), slice(x, x + 512)
                    if axes.channel is not None:
                        index[axes.channel] = channel
                    yield tuple(index)

        def sample_slice(z_index):
            return [np.ascontiguousarray(volume.data[index]).tobytes()
                    for index in sample_indices(z_index)]

        # Leave one logical CPU free, and bound returned samples to 128 MiB.
        # Hash in the original order to preserve existing run contracts.
        sample_bytes = max(1, len(channels) * len(positions) * 512 * 512 * np.dtype(volume.source_dtype).itemsize)
        workers = max(1, min(max(1, (os.cpu_count() or 1) - 1), (128 * 1024**2) // sample_bytes or 1))
        z_indices = list(volume.selection.z_indices)
        if isinstance(volume.data, da.Array):
            for start in range(0, len(z_indices), workers):
                group = z_indices[start:start + workers]
                requests = [volume.data[index] for z in group for index in sample_indices(z)]
                result = iter(dask.compute(*requests, scheduler="threads", num_workers=workers))
                for z_index in group:
                    _check_cancelled(cancelled)
                    if progress is not None:
                        progress(z_index)
                    for _ in range(len(channels) * len(positions)):
                        digest.update(memoryview(np.ascontiguousarray(next(result))).cast("B"))
        else:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for start in range(0, len(z_indices), workers):
                    group = z_indices[start:start + workers]
                    for z_index, blocks in zip(group, executor.map(sample_slice, group), strict=True):
                        _check_cancelled(cancelled)
                        if progress is not None:
                            progress(z_index)
                        for block in blocks:
                            digest.update(block)
        return digest.hexdigest()
    for z_index in volume.selection.z_indices:
        if progress is not None:
            progress(z_index)
        plane = volume.selection.plane(z_index)
        for channel in channels:
            height, width = volume.source_shape[axes.y], volume.source_shape[axes.x]
            positions = ((y, x) for y in range(0, height, 512) for x in range(0, width, 512))
            for y, x in positions:
                _check_cancelled(cancelled)
                index = list(plane.axis_indices)
                index[axes.y] = slice(y, y + 512)
                index[axes.x] = slice(x, x + 512)
                if axes.channel is not None:
                    index[axes.channel] = channel
                block = np.asarray(volume.data[tuple(index)])
                digest.update(np.ascontiguousarray(block).tobytes())
    return digest.hexdigest()
