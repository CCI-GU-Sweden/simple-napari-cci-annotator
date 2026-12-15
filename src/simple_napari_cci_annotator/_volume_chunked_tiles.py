"""Experimental tile inference into a chunked temporary label array.

The returned IDs still require seam fusion and connected-component assembly;
this module is not yet connected to the volume inference runner.
"""

import dask
import dask.array as da
import numpy as np

from ._segmentation_io import InstanceRecord
from ._segmentation_tiling import _TileRegistry
from ._tiled_inference import InferenceCancelled, InferenceError


def predict_tiles_to_chunks(image, output, predictor, settings, classes, *,
                            component_policy="preserve", cancelled=None, progress=None,
                            batch_size=1):
    """Run one halo tile at a time, writing unmerged tile IDs to ``output``."""
    settings.validate()
    if type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise InferenceError("Tile batch size must be between 1 and 64.")
    if batch_size > 1 and not callable(getattr(predictor, "predict_images", None)):
        raise InferenceError("The selected predictor does not support tile batching.")
    if component_policy not in {"largest", "preserve"}:
        raise InferenceError("Component policy must be largest or preserve.")
    if len(image.shape) != 3 or image.shape[2] != 3 or np.dtype(image.dtype) != np.dtype("uint8"):
        raise InferenceError("Chunked tile inference requires a YX3 uint8 image.")
    core = settings.tile_size - 2 * settings.overlap
    if core <= 0:
        raise InferenceError("Segmentation tile overlap must be smaller than half the tile size.")
    height, width = image.shape[:2]
    bottom, right = (-height) % core, (-width) % core
    padded_shape = (height + bottom, width + right)
    if tuple(output.shape) != padded_shape or np.dtype(output.dtype) != np.dtype("uint32"):
        raise InferenceError("Tile output must be a padded YX uint32 array.")
    rows, columns = padded_shape[0] // core, padded_shape[1] // core
    count = rows * columns
    if count * settings.max_detections >= np.iinfo(np.uint32).max:
        raise InferenceError("The tile grid exceeds uint32 instance-ID capacity.")
    registry = _TileRegistry(count, progress)
    source = da.from_array(image, chunks=(core, core, 3), asarray=False, name=False)
    if bottom or right:
        source = da.pad(source, ((0, bottom), (0, right), (0, 0)),
                        mode="reflect" if height > 1 and width > 1 else "edge")
    source = source.rechunk((core, core, 3))

    def store_result(result, row, column):
        if cancelled is not None and cancelled():
            raise InferenceCancelled("Chunked tile inference cancelled.")
        tile_id = int(row) * columns + int(column)
        mask = np.asarray(result.mask, dtype=np.uint32)
        if int(mask.max(initial=0)) > settings.max_detections:
            raise InferenceError(f"Tile {tile_id} returned more than max detections.")
        lut = np.zeros(settings.max_detections + 1, dtype=np.uint32)
        records = {}
        for local, record in sorted(result.instances.items()):
            if local < 1 or local > settings.max_detections:
                raise InferenceError(f"Tile {tile_id} returned an invalid instance ID.")
            identifier = tile_id * settings.max_detections + int(local)
            lut[local] = identifier
            records[identifier] = InstanceRecord(
                instance_id=identifier, class_id=record.class_id,
                class_name=record.class_name, confidence=record.confidence,
                source="prediction", status="predicted", bbox=(0, 0, 0, 0),
                area=0, lineage=(identifier,),
            )
        registry.store(tile_id, records, result.cleanup)
        return lut[mask]

    expanded = da.overlap.overlap(
        source, depth={0: settings.overlap, 1: settings.overlap, 2: 0},
        boundary={0: "reflect", 1: "reflect", 2: "none"}, allow_rechunk=False,
    )
    if progress is not None:
        progress(0, count, "Predicting tiles")
    read_group_size = max(16, batch_size)
    for start in range(0, count, read_group_size):
        if cancelled is not None and cancelled():
            raise InferenceCancelled("Chunked tile inference cancelled.")
        positions = [divmod(i, columns) for i in range(start, min(start + read_group_size, count))]
        blocks = dask.compute(*(expanded.blocks[row, column, 0] for row, column in positions),
                              scheduler="single-threaded")
        for offset in range(0, len(blocks), batch_size):
            if cancelled is not None and cancelled():
                raise InferenceCancelled("Chunked tile inference cancelled.")
            batch = blocks[offset:offset + batch_size]
            batch_positions = positions[offset:offset + batch_size]
            kwargs = {"component_policy": component_policy} if component_policy != "largest" else {}
            if len(batch) > 1:
                results = predictor.predict_images(batch, settings, dict(classes), **kwargs)
            else:
                results = [predictor.predict_image(batch[0], settings, dict(classes), **kwargs)]
            if len(results) != len(batch_positions):
                raise InferenceError("Predictor returned an unexpected number of tile results.")
            for (row, column), result in zip(batch_positions, results, strict=True):
                block = store_result(result, row, column)
                block = block[settings.overlap:settings.overlap + core,
                              settings.overlap:settings.overlap + core]
                y, x = row * core, column * core
                output[y:y + core, x:x + core] = block
    if cancelled is not None and cancelled():
        raise InferenceCancelled("Chunked tile inference cancelled.")
    return registry, {"core_size": core, "grid": [rows, columns],
                      "padding": {"bottom": bottom, "right": right}}
