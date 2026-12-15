"""Disk-backed single-slice conversion, tile inference and mask assembly."""

import tempfile
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ._image_adapter import ImageAdapter
from ._instance_mask import ComposedInstances
from ._volume_chunked_components import split_components_to_chunks
from ._volume_chunked_conversion import convert_slice_to_chunks
from ._volume_chunked_fusion import fuse_tile_chunks
from ._volume_chunked_tiles import predict_tiles_to_chunks
from ._volume_zarr import _require_zarr


def _conversion_plan(height, width, settings):
    inference = settings.inference
    other_estimate = (inference.tile_size**2 * (256 + 16 * (settings.tile_batch_size - 1))
                      + max(height, width) * 32)
    chunk = 1024 if other_estimate + 1024**2 * 192 <= settings.memory_budget_bytes else 512
    cpu_workers = max(1, (os.cpu_count() or 1) - 1)
    workers = max(1, min(cpu_workers, 256, (settings.memory_budget_bytes - other_estimate)
                         // (chunk**2 * 96)))
    return chunk, workers


def predict_chunked_slice(volume, z_index, predictor, classes, settings, store,
                          *, cancelled=None, progress=None):
    """Predict one plane using temporary Zarr arrays and commit it to store."""
    _require_zarr()
    import zarr

    height, width = volume.geometry.shape[1:]
    inference = settings.inference
    core = inference.tile_size - 2 * inference.overlap
    tile_mode = max(height, width) > inference.tile_size
    chunk = 512
    # Larger conversion blocks reduce repeated halo reads from the source.
    # Retain the conservative array budget for the larger working buffers.
    conversion_chunk, conversion_workers = _conversion_plan(height, width, settings)
    chunks = (min(chunk, height), min(chunk, width))
    with tempfile.TemporaryDirectory(prefix=".cci-chunks-", dir=Path(store.root)) as work:
        group = zarr.open_group(work, mode="w", zarr_format=3)
        rgb = group.create_array("rgb", shape=(height, width, 3),
                                 chunks=(*chunks, 3), dtype="uint8")
        conversion_started = time.monotonic()
        statistics_finished = None

        def conversion_progress(current, total):
            nonlocal statistics_finished
            now = time.monotonic()
            if current >= total // 2 and statistics_finished is None:
                statistics_finished = now
            phase = "statistics" if statistics_finished is None else "RGB output"
            if progress is not None:
                progress(current, total, f"Converting chunks · {phase} · {conversion_workers} workers")

        stats = convert_slice_to_chunks(
            volume, z_index, rgb, chunk_xy=conversion_chunk, workers=conversion_workers, cancelled=cancelled,
            progress=conversion_progress,
        )
        conversion_finished = time.monotonic()
        if statistics_finished is not None:
            try:
                log_path = Path(store.root) / "conversion_speed.csv"
                new_log = not log_path.exists()
                with log_path.open("a", encoding="utf-8") as log:
                    if new_log:
                        log.write("timestamp_utc,z_index,chunk_size,workers,statistics_seconds,rgb_output_seconds\n")
                    log.write(f"{datetime.now(timezone.utc).isoformat()},{z_index},{conversion_chunk},"
                              f"{conversion_workers},{statistics_finished - conversion_started:.3f},"
                              f"{conversion_finished - statistics_finished:.3f}\n")
            except OSError:
                pass  # Timing is optional and must not interrupt inference.
        fused = group.create_array("fused", shape=(height, width), chunks=chunks, dtype="uint32")
        prediction_started = time.monotonic()
        fusion_seconds = 0.0
        if tile_mode:
            padded = (height + (-height) % core, width + (-width) % core)
            temporary = group.create_array("tile_masks", shape=padded,
                                           chunks=(core, core), dtype="uint32")
            tile_timings = {}
            base_estimate = (inference.tile_size**2 * (256 + 16 * (settings.tile_batch_size - 1))
                             + 512**2 * 192 + max(height, width) * 32)
            prefetch_bytes = max(16, settings.tile_batch_size) * inference.tile_size**2 * 3
            prefetch = base_estimate + prefetch_bytes <= settings.memory_budget_bytes
            registry, tile_info = predict_tiles_to_chunks(
                rgb, temporary, predictor, inference, classes,
                component_policy=settings.component_policy, cancelled=cancelled,
                progress=progress, batch_size=settings.tile_batch_size, timings=tile_timings,
                prefetch=prefetch,
            )
            prediction_seconds = time.monotonic() - prediction_started
            try:
                log_path = Path(store.root) / "prediction_phases.csv"
                new_log = not log_path.exists()
                with log_path.open("a", encoding="utf-8") as log:
                    if new_log:
                        log.write("timestamp_utc,z_index,batch_size,tiles,read_seconds,model_and_mask_seconds,record_and_write_seconds\n")
                    log.write(f"{datetime.now(timezone.utc).isoformat()},{z_index},{settings.tile_batch_size},"
                              f"{tile_info['grid'][0] * tile_info['grid'][1]},"
                              f"{tile_timings['read_seconds']:.3f},{tile_timings['model_and_mask_seconds']:.3f},"
                              f"{tile_timings['record_and_write_seconds']:.3f}\n")
            except OSError:
                pass
            if progress is not None:
                progress(0, 1, "Fusing tile seams")
            fusion_started = time.monotonic()
            records, mapping, pairs, conflicts, ambiguous = fuse_tile_chunks(
                temporary, fused, core, registry.records, classes,
                chunk_xy=chunk, cancelled=cancelled, progress=progress,
            )
            fusion_seconds = time.monotonic() - fusion_started
            cleanup = tuple(item for tile_id in sorted(registry.cleanup) for item in registry.cleanup[tile_id])
            provenance = {
                "mode": "dask_tiled", "tile_size": inference.tile_size,
                "overlap": inference.overlap, **tile_info,
                "temporary_to_final": {str(key): value for key, value in sorted(mapping.items())},
                "equivalence_pairs": [list(pair) for pair in pairs],
                "class_conflicts": conflicts, "ambiguous_seam_ids": sorted(ambiguous),
                "cleared_border_ids": [],
                "component_removals": [
                    {"tile_id": tile_id,
                     "removed_components": sum(item.removed_components for item in registry.cleanup[tile_id]),
                     "removed_pixels": sum(item.removed_pixels for item in registry.cleanup[tile_id])}
                    for tile_id in sorted(registry.cleanup)
                ],
            }
            if settings.component_policy != "largest":
                provenance["component_policy"] = settings.component_policy
        else:
            kwargs = ({"component_policy": settings.component_policy}
                      if settings.component_policy != "largest" else {})
            result = predictor.predict_image(np.asarray(rgb[:]), inference, classes, **kwargs)
            prediction_seconds = time.monotonic() - prediction_started
            fused[:] = result.mask
            records, cleanup, provenance = result.instances, result.cleanup, dict(result.provenance)
        components = group.create_array("components", shape=(height, width), chunks=chunks, dtype="uint64")
        output = group.create_array("mask", shape=(height, width), chunks=chunks, dtype="uint32")
        if progress is not None:
            progress(0, 1, "Splitting connected components")
        components_started = time.monotonic()
        nodes, component_mapping = split_components_to_chunks(
            fused, components, output, records, chunk_xy=chunk, cancelled=cancelled, progress=progress,
        )
        components_seconds = time.monotonic() - components_started
        provenance["slice_components"] = component_mapping
        plane = volume.selection.plane(z_index)
        saving_started = time.monotonic()
        store.write_slice(z_index, ComposedInstances(output, nodes, cleanup, provenance), {
            "sample_id": ImageAdapter().sample_id(volume.source_name, plane, volume.processing.channel_axis),
            "plane_indices": list(plane.axis_indices),
            "normalization_stats": list(stats), "inverted": volume.invert,
        })
        saving_seconds = time.monotonic() - saving_started
        try:
            log_path = Path(store.root) / "slice_phases.csv"
            new_log = not log_path.exists()
            with log_path.open("a", encoding="utf-8") as log:
                if new_log:
                    log.write("timestamp_utc,z_index,conversion_seconds,prediction_seconds,fusion_seconds,components_seconds,saving_seconds\n")
                log.write(f"{datetime.now(timezone.utc).isoformat()},{z_index},{conversion_finished - conversion_started:.3f},"
                          f"{prediction_seconds:.3f},{fusion_seconds:.3f},{components_seconds:.3f},{saving_seconds:.3f}\n")
        except OSError:
            pass
