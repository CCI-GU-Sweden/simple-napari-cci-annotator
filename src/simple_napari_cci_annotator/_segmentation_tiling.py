from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from typing import Any

import dask.array as da
import numpy as np
from skimage.segmentation import clear_border

from . import _debug
from ._instance_mask import ComposedInstances, ComponentCleanup
from ._segmentation_io import InstanceRecord, SegmentationError, refresh_instance_records
from ._tiled_inference import InferenceCancelled, InferenceError, InferenceSettings


@dataclass
class _TileRegistry:
    total: int
    progress: Callable[[int, int, str], None] | None = None
    records: dict[int, InstanceRecord] = field(default_factory=dict)
    cleanup: dict[int, tuple[ComponentCleanup, ...]] = field(default_factory=dict)
    completed: set[int] = field(default_factory=set)
    lock: Lock = field(default_factory=Lock)

    def store(
        self,
        tile_id: int,
        records: Mapping[int, InstanceRecord],
        cleanup: tuple[ComponentCleanup, ...],
    ) -> None:
        with self.lock:
            self.records.update(records)
            self.cleanup[tile_id] = cleanup
            self.completed.add(tile_id)
            completed = len(self.completed)
        if self.progress is not None:
            message = (
                "All tiles predicted; assembling the tiled mask"
                if completed == self.total
                else f"Predicted tile {completed}/{self.total}"
            )
            self.progress(completed, self.total, message)


class _UnionFind:
    def __init__(self, values):
        self.parent = {int(value): int(value) for value in values}

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first: int, second: int) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return
        canonical = min(first_root, second_root)
        other = max(first_root, second_root)
        self.parent[other] = canonical


class TiledSegmentationEngine:
    """Dask halo inference and class-aware one-pixel seam fusion."""

    def __init__(self, predictor):
        self.predictor = predictor

    def predict(
        self,
        image: np.ndarray,
        settings: InferenceSettings,
        classes: Mapping[int, str],
        *,
        progress: Callable[[int, int, str], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
        clear_border_instances: bool = False,
        component_policy: str = "largest",
        num_workers: int | None = None,
        batch_size: int = 1,
    ) -> ComposedInstances:
        total_started = perf_counter()
        settings.validate()
        if component_policy not in {"largest", "preserve"}:
            raise InferenceError("Component policy must be largest or preserve.")
        if num_workers is not None and num_workers < 1:
            raise InferenceError("Tile worker count must be positive.")
        if type(batch_size) is not int or not 1 <= batch_size <= 64:
            raise InferenceError("Tile batch size must be between 1 and 64.")
        array = np.asarray(image)
        if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
            raise InferenceError("Tiled segmentation requires an RGB uint8 image.")
        core_size = settings.tile_size - 2 * settings.overlap
        if core_size <= 0:
            raise InferenceError(
                "Segmentation tile overlap must be smaller than half the tile size."
            )
        original_height, original_width = array.shape[:2]
        if batch_size > 1:
            padding = ((-original_height) % core_size, (-original_width) % core_size)
            padded_shape = (original_height + padding[0], original_width + padding[1])
            padded = None
        else:
            padded, padding = _pad_to_core_grid(array, core_size)
            padded_shape = padded.shape[:2]
        rows = padded_shape[0] // core_size
        columns = padded_shape[1] // core_size
        tile_count = rows * columns
        if tile_count * settings.max_detections >= np.iinfo(np.uint32).max:
            raise InferenceError("The tile grid exceeds uint32 instance-ID capacity.")
        registry = _TileRegistry(tile_count, progress)

        source = (da.from_array(padded, chunks=(core_size, core_size, 3), asarray=False)
                  if padded is not None else None)

        def predict_block(block, block_id=None):
            if cancelled is not None and cancelled():
                raise InferenceCancelled("Inference cancelled by the user.")
            location = tuple(int(value) for value in (block_id or (0, 0, 0)))
            row, column = location[:2]
            tile_id = row * columns + column
            result = self.predictor.predict_image(
                np.asarray(block), settings, dict(classes),
                **({"component_policy": component_policy}
                   if component_policy != "largest" else {}),
            )
            base_id = tile_id * settings.max_detections
            local_mask = np.asarray(result.mask, dtype=np.uint32)
            local_max = int(local_mask.max(initial=0))
            if local_max > settings.max_detections:
                raise InferenceError(
                    f"Tile {tile_id} returned more than max detections."
                )
            local_to_global = np.zeros(settings.max_detections + 1, dtype=np.uint32)
            records: dict[int, InstanceRecord] = {}
            for local_id, record in sorted(result.instances.items()):
                if local_id > settings.max_detections:
                    raise InferenceError(
                        f"Tile {tile_id} returned more than max detections."
                    )
                global_id = base_id + int(local_id)
                local_to_global[int(local_id)] = global_id
                records[global_id] = InstanceRecord(
                    instance_id=global_id,
                    class_id=record.class_id,
                    class_name=record.class_name,
                    confidence=record.confidence,
                    source="prediction",
                    status="predicted",
                    bbox=(0, 0, 0, 0),
                    area=0,
                    lineage=(global_id,),
                )
            labels = local_to_global[local_mask]
            registry.store(tile_id, records, result.cleanup)
            if cancelled is not None and cancelled():
                raise InferenceCancelled("Inference cancelled by the user.")
            return labels[..., np.newaxis]

        mapped = da.map_overlap(
            predict_block,
            source,
            depth={0: settings.overlap, 1: settings.overlap, 2: 0},
            boundary={0: "reflect", 1: "reflect", 2: "none"},
            trim=True,
            chunks=(core_size, core_size, 1),
            dtype=np.uint32,
            meta=np.empty((0, 0, 0), dtype=np.uint32),
            allow_rechunk=False,
        ) if source is not None else None
        phase_started = perf_counter()
        try:
            if batch_size > 1:
                from ._volume_chunked_tiles import predict_tiles_to_chunks

                temporary_mask = np.empty(padded_shape, dtype=np.uint32)
                registry, _ = predict_tiles_to_chunks(
                    array, temporary_mask, self.predictor, settings, classes,
                    component_policy=component_policy, cancelled=cancelled,
                    progress=progress, batch_size=batch_size,
                )
            else:
                temporary_mask = np.asarray(
                    mapped.compute(scheduler="threads", num_workers=num_workers)[:, :, 0],
                    dtype=np.uint32,
                )
        except InferenceCancelled:
            raise
        except Exception as exc:
            if isinstance(exc, InferenceError):
                raise
            raise InferenceError(f"Dask segmentation inference failed: {exc}") from exc
        _print_phase_timing("tile inference and mask assembly", phase_started)
        if cancelled is not None and cancelled():
            raise InferenceCancelled("Inference cancelled by the user.")

        _report_merge_phase(progress, tile_count, "Checking tile instance IDs")
        phase_started = perf_counter()
        present_ids = {int(value) for value in np.unique(temporary_mask) if value}
        missing_metadata = sorted(present_ids - set(registry.records))
        if missing_metadata:
            raise SegmentationError(
                f"Tiled prediction produced IDs without metadata: {missing_metadata}."
            )
        _print_phase_timing("tile ID validation", phase_started)
        _check_cancelled(cancelled)

        _report_merge_phase(progress, tile_count, "Finding matches across tile seams")
        phase_started = perf_counter()
        equivalences, conflicts, ambiguous = _seam_equivalences(
            temporary_mask,
            core_size,
            registry.records,
        )
        _print_phase_timing("seam matching", phase_started)
        _check_cancelled(cancelled)

        _report_merge_phase(progress, tile_count, "Fusing and relabeling instances")
        phase_started = perf_counter()
        fused, records, temporary_to_final = _canonical_relabel(
            temporary_mask,
            registry.records,
            classes,
            equivalences,
            present_ids=present_ids,
            calculate_statistics=False,
        )
        _print_phase_timing("instance fusion and relabeling", phase_started)
        _check_cancelled(cancelled)

        _report_merge_phase(progress, tile_count, "Cropping mask to the source image")
        phase_started = perf_counter()
        fused = fused[:original_height, :original_width]
        _print_phase_timing("source-shape cropping", phase_started)
        cleared_ids: list[int] = []
        if clear_border_instances and np.any(fused):
            _report_merge_phase(progress, tile_count, "Removing source-border instances")
            phase_started = perf_counter()
            before = {int(value) for value in np.unique(fused) if value}
            fused = np.asarray(clear_border(fused), dtype=np.uint32)
            after = {int(value) for value in np.unique(fused) if value}
            cleared_ids = sorted(before - after)
            records = {key: value for key, value in records.items() if key in after}
            _print_phase_timing("source-border removal", phase_started)
            _check_cancelled(cancelled)

        _report_merge_phase(progress, tile_count, "Calculating final instance statistics")
        phase_started = perf_counter()
        records = refresh_instance_records(fused, records, classes)
        _print_phase_timing("final instance statistics", phase_started)
        _check_cancelled(cancelled)

        _report_merge_phase(progress, tile_count, "Recording merge provenance")
        phase_started = perf_counter()
        cleanup = tuple(
            item
            for tile_id in sorted(registry.cleanup)
            for item in registry.cleanup[tile_id]
        )
        provenance: dict[str, Any] = {
            "mode": "dask_tiled",
            "tile_size": settings.tile_size,
            "overlap": settings.overlap,
            "core_size": core_size,
            "grid": [rows, columns],
            "padding": {"bottom": padding[0], "right": padding[1]},
            "temporary_to_final": {
                str(key): value for key, value in sorted(temporary_to_final.items())
            },
            "equivalence_pairs": [list(pair) for pair in equivalences],
            "class_conflicts": conflicts,
            "ambiguous_seam_ids": sorted(ambiguous),
            "cleared_border_ids": cleared_ids,
            "component_removals": [
                {
                    "tile_id": tile_id,
                    "removed_components": sum(
                        item.removed_components for item in registry.cleanup[tile_id]
                    ),
                    "removed_pixels": sum(
                        item.removed_pixels for item in registry.cleanup[tile_id]
                    ),
                }
                for tile_id in sorted(registry.cleanup)
            ],
        }
        _print_phase_timing("merge provenance", phase_started)
        if component_policy != "largest":
            provenance["component_policy"] = component_policy
        _print_phase_timing("total tiled segmentation", total_started)
        _report_merge_phase(progress, tile_count, "Segmentation merge complete")
        return ComposedInstances(fused, records, cleanup, provenance)


def _pad_to_core_grid(
    image: np.ndarray, core_size: int
) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = image.shape[:2]
    pad_bottom = (-height) % core_size
    pad_right = (-width) % core_size
    if not pad_bottom and not pad_right:
        return np.ascontiguousarray(image), (0, 0)
    mode = "reflect" if height > 1 and width > 1 else "edge"
    padded = np.pad(
        image,
        ((0, pad_bottom), (0, pad_right), (0, 0)),
        mode=mode,
    )
    return np.ascontiguousarray(padded), (pad_bottom, pad_right)


def _report_merge_phase(
    progress: Callable[[int, int, str], None] | None,
    tile_count: int,
    message: str,
) -> None:
    if progress is not None:
        progress(tile_count, tile_count, message)


def _check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise InferenceCancelled("Inference cancelled by the user.")


def _print_phase_timing(name: str, started: float) -> None:
    _debug.print_performance_timing("tiled segmentation", name, started)


def _seam_equivalences(
    mask: np.ndarray,
    core_size: int,
    records: Mapping[int, InstanceRecord],
) -> tuple[tuple[tuple[int, int], ...], list[dict[str, Any]], set[int]]:
    pairs: set[tuple[int, int]] = set()
    conflicts: list[dict[str, Any]] = []
    neighbours: dict[int, set[int]] = defaultdict(set)

    def inspect(first, second, orientation: str, coordinate: int):
        active = (first != 0) & (second != 0) & (first != second)
        left, right = first[active], second[active]
        encoded = ((np.minimum(left, right).astype(np.uint64) << np.uint64(32))
                   | np.maximum(left, right).astype(np.uint64))
        values, positions = np.unique(encoded, return_index=True)
        for value in values[np.argsort(positions)]:
            key = int(value)
            first_id, second_id = key >> 32, key & 0xffffffff
            first_record = records.get(first_id)
            second_record = records.get(second_id)
            if first_record is None or second_record is None:
                continue
            if first_record.class_id == second_record.class_id:
                pairs.add((first_id, second_id))
                neighbours[first_id].add(second_id)
                neighbours[second_id].add(first_id)
            else:
                conflicts.append(
                    {
                        "ids": [first_id, second_id],
                        "classes": [first_record.class_id, second_record.class_id],
                        "orientation": orientation,
                        "coordinate": coordinate,
                    }
                )

    for y in range(core_size, mask.shape[0], core_size):
        inspect(mask[y - 1, :], mask[y, :], "horizontal", y)
    for x in range(core_size, mask.shape[1], core_size):
        inspect(mask[:, x - 1], mask[:, x], "vertical", x)
    ambiguous = {instance_id for instance_id, values in neighbours.items() if len(values) > 1}
    unique_conflicts = {
        (
            tuple(value["ids"]),
            tuple(value["classes"]),
            value["orientation"],
            value["coordinate"],
        ): value
        for value in conflicts
    }
    return tuple(sorted(pairs)), list(unique_conflicts.values()), ambiguous


def _canonical_relabel(
    mask: np.ndarray,
    records: Mapping[int, InstanceRecord],
    classes: Mapping[int, str],
    equivalences: tuple[tuple[int, int], ...],
    *, present_ids=None, calculate_statistics=True,
) -> tuple[np.ndarray, dict[int, InstanceRecord], dict[int, int]]:
    phase_started = perf_counter()
    present = (sorted(present_ids) if present_ids is not None
               else sorted(int(value) for value in np.unique(mask) if value))
    union_find = _UnionFind(present)
    for first, second in equivalences:
        if first in union_find.parent and second in union_find.parent:
            union_find.union(first, second)
    groups: dict[int, list[int]] = defaultdict(list)
    for temporary_id in present:
        groups[union_find.find(temporary_id)].append(temporary_id)
    ordered_groups = sorted(groups.values(), key=lambda values: min(values))
    _print_phase_timing("fusion grouping", phase_started)
    phase_started = perf_counter()
    lookup = np.zeros(max(present, default=0) + 1, dtype=np.uint32)
    raw_records: dict[int, dict[str, Any]] = {}
    temporary_to_final: dict[int, int] = {}
    for final_id, members in enumerate(ordered_groups, start=1):
        member_records = [records[value] for value in members]
        class_ids = {record.class_id for record in member_records}
        if len(class_ids) != 1:
            raise SegmentationError(
                f"A fused instance crosses classes: temporary IDs {members}."
            )
        for temporary_id in members:
            lookup[temporary_id] = final_id
            temporary_to_final[temporary_id] = final_id
        confidences = [
            record.confidence
            for record in member_records
            if record.confidence is not None
        ]
        class_id = next(iter(class_ids))
        raw_records[final_id] = {
            "class_id": class_id,
            "class_name": classes[class_id],
            "confidence": max(confidences) if confidences else None,
            "source": "prediction",
            "status": "predicted",
            "lineage": members,
        }
    _print_phase_timing("fusion lookup preparation", phase_started)
    phase_started = perf_counter()
    output = lookup[np.asarray(mask)]
    _print_phase_timing("fusion mask lookup", phase_started)
    phase_started = perf_counter()
    if calculate_statistics:
        refreshed = refresh_instance_records(output, raw_records, classes)
    else:
        refreshed = {
            identifier: InstanceRecord(
                instance_id=identifier, class_id=record["class_id"],
                class_name=record["class_name"], confidence=record["confidence"],
                source=record["source"], status=record["status"],
                bbox=(0, 0, 0, 0), area=0, lineage=tuple(record["lineage"]),
            ) for identifier, record in raw_records.items()
        }
    _print_phase_timing("fusion intermediate instance statistics", phase_started)
    return (
        output,
        refreshed,
        temporary_to_final,
    )
