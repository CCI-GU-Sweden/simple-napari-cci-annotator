"""Disk-backed slice masks with atomic completion records and lazy reads."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any
from uuid import uuid4

import dask.array as da
import numpy as np

from ._instance_mask import ComposedInstances
from ._tiled_inference import InferenceCancelled


class VolumeStorageError(RuntimeError):
    """A stored run is incomplete, invalid, or cannot be written safely."""


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected an object")
        return value
    except (OSError, ValueError) as exc:
        raise VolumeStorageError(f"Cannot read stored metadata: {path.name}.") from exc


def _mask_digest(mask: np.ndarray) -> str:
    digest = hashlib.sha256()
    for block in _mask_blocks(mask):
        digest.update(memoryview(np.ascontiguousarray(block)).cast("B"))
    return digest.hexdigest()


def _mask_blocks(mask, *, target_bytes=4 * 1024 * 1024):
    """Stream full-width rows in C order so checksums remain compatible."""
    rows = max(1, target_bytes // max(1, mask.shape[1] * np.dtype(mask.dtype).itemsize))
    source = getattr(mask, "masks", mask)
    chunks = getattr(source, "chunks", None)
    if chunks is not None:
        chunk_rows = chunks[-2]
        if isinstance(chunk_rows, tuple):
            chunk_rows = chunk_rows[0]
        chunk_rows = int(chunk_rows)
        # A full chunk row avoids repeatedly decompressing each Zarr chunk.
        # Keep the working array bounded even for exceptionally wide planes.
        if chunk_rows * mask.shape[1] * np.dtype(mask.dtype).itemsize <= 128 * 1024 * 1024:
            rows = max(chunk_rows, (rows // chunk_rows) * chunk_rows)
    for start in range(0, mask.shape[0], rows):
        yield np.asarray(mask[start:min(start + rows, mask.shape[0]), :])


def _mask_ids(mask):
    present = set()
    for block in _mask_blocks(mask):
        present.update(int(value) for value in np.unique(block) if value)
    return present


def _mask_digest_and_ids(mask, *, cancelled=None):
    """Verify every pixel and collect labels in a single sequential pass."""
    digest = hashlib.sha256()
    present = set()
    for block in _mask_blocks(mask):
        if cancelled is not None and cancelled():
            raise InferenceCancelled("Stored run verification cancelled.")
        digest.update(memoryview(np.ascontiguousarray(block)).cast("B"))
        # Restrict the temporary sorting buffer for wide chunk-aligned rows.
        for x in range(0, block.shape[1], 512):
            present.update(int(value) for value in np.unique(block[:, x:x + 512]) if value)
    return digest.hexdigest(), present


def _mask_sample_digest_and_ids(mask, *, cancelled=None):
    """Hash three deterministic 512x512 regions, in top-left to bottom-right order."""
    height, width = mask.shape
    positions = sorted({(0, 0), (max(0, (height - 512) // 2), max(0, (width - 512) // 2)),
                        (max(0, height - 512), max(0, width - 512))})
    digest, present = hashlib.sha256(), set()
    for y, x in positions:
        if cancelled is not None and cancelled():
            raise InferenceCancelled("Stored run verification cancelled.")
        block = np.ascontiguousarray(mask[y:y + 512, x:x + 512])
        digest.update(memoryview(block).cast("B"))
        present.update(int(value) for value in np.unique(block) if value)
    return digest.hexdigest(), present


def _writer_lock(root: Path):
    """OS locks release on process exit, so crashes leave no stale lock."""
    stream = (root / ".writer.lock").open("a+b")
    try:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        stream.close()
        raise VolumeStorageError("This volume run already has an active writer.") from exc
    return stream


class VolumeMaskStore:
    """One writer per run; manifest entries are the slice commit markers.

    Local IDs restart at 1 in each slice. A lazy display view can assign unique
    IDs across slices without modifying the saved masks. Close the writer
    before reopening a run. Concurrent writers are not supported.
    """

    def __init__(self, root, manifest, masks, *, writable=False, writer=None):
        self.root = Path(root)
        self._manifest = manifest
        self._masks = masks
        self._writable = writable
        self._closed = False
        self._writer = writer

    @classmethod
    def create(cls, root: Path, contract: dict[str, Any]) -> VolumeMaskStore:
        root = Path(root).expanduser().resolve()
        shape = tuple(contract["volume"]["geometry"]["shape"])
        start = contract["volume"]["selection"]["z_range"][0]
        if len(shape) != 3 or any(type(size) is not int or size < 1 for size in shape):
            raise VolumeStorageError("Stored mask shape must be positive ZYX dimensions.")
        # Never overwrite an existing run, including incomplete ones.
        root.mkdir(parents=True, exist_ok=False)
        writer = _writer_lock(root)
        try:
            (root / "slices").mkdir()
            from ._volume_zarr import _require_zarr
            _require_zarr()
            import zarr
            masks = zarr.open_array(str(root / "slice_masks.zarr"), mode="w",
                                    zarr_format=3, shape=shape, dtype="uint32",
                                    chunks=(1, min(512, shape[1]), min(512, shape[2])))
        except Exception:
            writer.close()
            raise
        manifest = {
            "format_version": 1,
            "contract": deepcopy(contract),
            "status": "pending",
            "error": None,
            "slices": [
                {"z_index": start + index, "complete": False}
                for index in range(shape[0])
            ],
        }
        store = cls(root, manifest, masks, writable=True, writer=writer)
        try:
            store._save()
        except Exception:
            store.close()
            raise
        return store

    @classmethod
    def open(
        cls, root: Path, *, writable: bool = False, recover: bool = False,
        cancelled=None, progress=None, verification="full",
    ) -> VolumeMaskStore:
        """Verify committed masks and records one plane at a time.

        Recovery removes damaged slice commits from the in-memory manifest.
        Nothing on disk changes until the caller starts the validated run.
        """
        if verification not in {"full", "sample", "sample_last_full"} or (verification == "sample" and (writable or recover)):
            raise VolumeStorageError("Sample verification is available only when opening a run read-only.")
        if verification == "sample_last_full" and not (writable and recover):
            raise VolumeStorageError("Fast resume verification requires writable recovery mode.")
        root = Path(root).expanduser().resolve()
        writer = _writer_lock(root) if writable else None
        masks = None
        try:
            manifest = _read_json(root / "run.json")
            if manifest["format_version"] != 1:
                raise ValueError("Unsupported format version")
            shape = tuple(manifest["contract"]["volume"]["geometry"]["shape"])
            start, stop = manifest["contract"]["volume"]["selection"]["z_range"]
            if (
                len(shape) != 3
                or any(type(size) is not int or size < 1 for size in shape)
                or stop - start != shape[0]
                or len(manifest["slices"]) != shape[0]
                or manifest["status"] not in {
                    "pending", "running", "completed", "cancelled", "failed"
                }
            ):
                raise ValueError("Invalid volume manifest")
            if (root / "slice_masks.zarr").exists():
                from ._volume_zarr import _require_zarr
                _require_zarr()
                import zarr
                masks = zarr.open_array(str(root / "slice_masks.zarr"), mode="r+" if writable else "r")
            else:
                masks = np.load(root / "slice_masks.npy", mmap_mode="r+" if writable else "r", allow_pickle=False)
            if masks.shape != shape or masks.dtype != np.dtype("uint32"):
                raise ValueError("Stored array does not match the manifest")
            store = cls(root, manifest, masks, writable=writable, writer=writer)
            last_index = None
            if verification == "sample_last_full":
                completed = [i for i, entry in enumerate(manifest["slices"]) if entry.get("complete") is True]
                def commit_order(i):
                    try:
                        return (store._metadata_path(i).stat().st_mtime_ns, i)
                    except OSError:
                        return (0, i)
                last_index = max(completed, key=commit_order, default=None)
            for index, entry in enumerate(manifest["slices"]):
                if cancelled is not None and cancelled():
                    raise InferenceCancelled("Stored run verification cancelled.")
                if entry["z_index"] != start + index or type(entry["complete"]) is not bool:
                    raise ValueError("Invalid slice commit")
                if not entry["complete"]:
                    continue
                try:
                    check_mode = ("full" if verification == "full" or index == last_index else "sample")
                    store._verify_slice(index, cancelled=cancelled, verification=check_mode)
                except (VolumeStorageError, OSError, TypeError, ValueError):
                    if not recover:
                        raise
                    manifest["slices"][index] = {
                        "z_index": start + index, "complete": False
                    }
                if progress is not None:
                    progress(index + 1, shape[0])
            if manifest["status"] == "completed" and not store.complete:
                if not recover:
                    raise ValueError("Completed run has missing slices")
                manifest["status"] = "failed"
            return store
        except (KeyError, TypeError, ValueError, OSError) as exc:
            if masks is not None:
                _close_masks(masks)
            if writer is not None:
                writer.close()
            raise VolumeStorageError("Stored volume manifest or mask is invalid.") from exc
        except Exception:
            if masks is not None:
                _close_masks(masks)
            if writer is not None:
                writer.close()
            raise

    @property
    def manifest(self) -> dict[str, Any]:
        return deepcopy(self._manifest)

    @property
    def completed_count(self) -> int:
        return sum(entry["complete"] for entry in self._manifest["slices"])

    @property
    def complete(self) -> bool:
        return self.completed_count == len(self._manifest["slices"])

    def is_complete(self, z_index: int) -> bool:
        return self._manifest["slices"][self._index(z_index)]["complete"]

    def _index(self, z_index: int) -> int:
        start = self._manifest["contract"]["volume"]["selection"]["z_range"][0]
        index = z_index - start
        if (
            isinstance(z_index, bool) or not isinstance(z_index, (int, np.integer))
            or not 0 <= index < len(self._manifest["slices"])
        ):
            raise VolumeStorageError("Z index is outside the stored run.")
        return int(index)

    def _metadata_path(self, index: int) -> Path:
        z_index = self._manifest["slices"][index]["z_index"]
        return self.root / "slices" / f"z{z_index:06d}.json"

    def _verify_slice(self, index: int, *, cancelled=None, verification="full") -> None:
        entry = self._manifest["slices"][index]
        path = self._metadata_path(index)
        try:
            metadata_digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise VolumeStorageError("Committed slice metadata is missing.") from exc
        if metadata_digest != entry.get("metadata_sha256"):
            raise VolumeStorageError("Slice metadata checksum does not match.")
        metadata = _read_json(path)
        mask = _MaskPlane(self._masks, index)
        if (
            metadata.get("z_index") != entry["z_index"]
            or metadata.get("shape") != list(mask.shape)
            or metadata.get("mask_sha256") != entry.get("mask_sha256")
        ):
            raise VolumeStorageError("Slice mask checksum or metadata does not match.")
        records = metadata.get("instances", {})
        if verification == "sample":
            digest, identifiers = _mask_sample_digest_and_ids(mask, cancelled=cancelled)
            expected = entry.get("mask_sample_sha256")
            if expected is not None and digest != expected:
                raise VolumeStorageError("Slice sampled mask checksum does not match.")
            if not {str(value) for value in identifiers}.issubset(records) or len(records) != entry.get("instance_count"):
                raise VolumeStorageError("Slice sampled mask contains IDs without instance records.")
            return
        digest, identifiers = _mask_digest_and_ids(mask, cancelled=cancelled)
        if digest != entry.get("mask_sha256"):
            raise VolumeStorageError("Slice mask checksum or metadata does not match.")
        present = {str(value) for value in identifiers}
        if set(records) != present or len(records) != entry.get("instance_count"):
            raise VolumeStorageError("Slice instance records do not match the mask.")

    def read_slice(self, z_index: int) -> tuple[np.ndarray, dict[str, Any]]:
        self._ensure_open()
        index = self._index(z_index)
        if not self._manifest["slices"][index]["complete"]:
            raise VolumeStorageError("Slice has not been committed.")
        return self._masks[index].copy(), _read_json(self._metadata_path(index))

    def read_block(self, z_index: int, y: slice, x: slice) -> np.ndarray:
        """Read a bounded block from a committed slice."""
        self._ensure_open()
        index = self._index(z_index)
        if not self._manifest["slices"][index]["complete"]:
            raise VolumeStorageError("Slice has not been committed.")
        if not isinstance(y, slice) or not isinstance(x, slice):
            raise VolumeStorageError("Mask blocks require XY slices.")
        return self._masks[index, y, x].copy()

    def slice_metadata(self, z_index: int) -> dict[str, Any]:
        """Read committed slice records without copying its image-sized mask."""
        self._ensure_open()
        index = self._index(z_index)
        if not self._manifest["slices"][index]["complete"]:
            raise VolumeStorageError("Slice has not been committed.")
        return _read_json(self._metadata_path(index))

    def write_slice(
        self, z_index: int, result: ComposedInstances, conversion: dict[str, Any]
    ) -> None:
        self._ensure_writer()
        index = self._index(z_index)
        if self._manifest["slices"][index]["complete"]:
            raise VolumeStorageError("Cannot overwrite a committed slice.")
        mask = result.mask
        if tuple(mask.shape) != self._masks.shape[1:] or np.dtype(mask.dtype) != np.dtype("uint32"):
            raise VolumeStorageError("Prediction mask must match the stored uint32 XY plane.")
        mask_digest, present = _mask_digest_and_ids(mask)
        if present != set(result.instances) or present != set(range(1, len(present) + 1)):
            raise VolumeStorageError("Slice IDs must be compact and match instance records.")
        metadata = {
            "z_index": int(z_index), "shape": list(mask.shape),
            "mask_sha256": mask_digest,
            "instances": {
                str(key): value.to_mapping()
                for key, value in sorted(result.instances.items())
            },
            "conversion": conversion,
            "provenance": result.provenance,
            "cleanup": [
                {
                    "component_count": item.component_count,
                    "removed_components": item.removed_components,
                    "removed_pixels": item.removed_pixels,
                }
                for item in result.cleanup
            ],
        }
        # Data and metadata must become durable before the commit marker.
        if isinstance(self._masks, np.memmap):
            offset = 0
            for block in _mask_blocks(mask):
                self._masks[index, offset:offset + len(block), :] = block
                offset += len(block)
        else:
            for y in range(0, mask.shape[0], 512):
                for x in range(0, mask.shape[1], 512):
                    region = (slice(y, y + 512), slice(x, x + 512))
                    self._masks[(index, *region)] = np.asarray(mask[region])
        if isinstance(self._masks, np.memmap):
            self._masks.flush()
            with (self.root / "slice_masks.npy").open("r+b") as stream:
                os.fsync(stream.fileno())
        path = self._metadata_path(index)
        _atomic_json(path, metadata)
        entry = {
            "z_index": int(z_index), "complete": True,
            "mask_sha256": mask_digest,
            "mask_sample_sha256": _mask_sample_digest_and_ids(mask)[0],
            "metadata_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "instance_count": len(result.instances),
        }
        previous = self._manifest["slices"][index]
        self._manifest["slices"][index] = entry
        try:
            self._save()
        except Exception:
            self._manifest["slices"][index] = previous
            raise

    def set_status(self, status: str, *, error: str | None = None) -> None:
        self._ensure_writer()
        if status not in {"running", "completed", "cancelled", "failed"}:
            raise VolumeStorageError("Invalid run status.")
        if status == "completed" and not self.complete:
            raise VolumeStorageError("Cannot complete a run with missing slices.")
        self._manifest["status"] = status
        self._manifest["error"] = error
        self._save()

    def set_runtime_options(self, *, memory_budget_bytes: int, tile_batch_size: int,
                            allow_over_budget: bool = False) -> None:
        """Record adjustable execution settings separately from the resume contract."""
        self._ensure_writer()
        self._manifest["runtime_options"] = {
            "memory_budget_bytes": memory_budget_bytes,
            "tile_batch_size": tile_batch_size,
            "allow_over_budget": allow_over_budget,
        }
        self._save()

    def mask_array(
        self, *, unique_ids: bool = False, allow_partial: bool = False,
        xy_chunk_size: int = 512,
    ) -> da.Array:
        """Return a lazy read-only snapshot. Missing slices are explicit zeros.

        Partial views require opt-in; their manifest must accompany the layer.
        Opening another view after more slices finish refreshes its snapshot.
        """
        self._ensure_open()
        if not self.complete and not allow_partial:
            raise VolumeStorageError("Run has missing slices; opt in to a partial view.")
        if type(xy_chunk_size) is not int or xy_chunk_size < 1:
            raise VolumeStorageError("XY chunk size must be a positive integer.")
        counts = [entry.get("instance_count", 0) for entry in self._manifest["slices"]]
        if unique_ids and sum(counts) > np.iinfo(np.uint32).max:
            raise VolumeStorageError("Display instance IDs exceed uint32 capacity.")
        source = _StoredMaskArray(
            self.root / ("slice_masks.npy" if isinstance(self._masks, np.memmap) else "slice_masks.zarr"), self._masks.shape,
            tuple(entry["complete"] for entry in self._manifest["slices"]),
            tuple(np.cumsum([0] + counts[:-1])) if unique_ids else (0,) * len(counts),
        )
        return da.from_array(
            source, chunks=(1, xy_chunk_size, xy_chunk_size),
            asarray=False, name=False, fancy=False,
            meta=np.empty((0, 0, 0), dtype=np.uint32),
        )

    def _save(self) -> None:
        _atomic_json(self.root / "run.json", self._manifest)

    def _ensure_open(self) -> None:
        if self._closed:
            raise VolumeStorageError("Stored run is closed.")

    def _ensure_writer(self) -> None:
        self._ensure_open()
        if not self._writable:
            raise VolumeStorageError("Stored run is read-only.")

    def close(self) -> None:
        if not self._closed:
            _close_masks(self._masks)
            if self._writer is not None:
                self._writer.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _close_masks(masks):
    if isinstance(masks, np.memmap):
        masks._mmap.close()


class _MaskPlane:
    def __init__(self, masks, index):
        self.masks, self.index = masks, index
        self.shape, self.dtype = masks.shape[1:], masks.dtype

    def __getitem__(self, index):
        return self.masks[(self.index, *index)]


class _StoredMaskArray:
    """Array-like reader that prevents Dask copying/hashing the full memmap."""

    dtype = np.dtype("uint32")
    ndim = 3

    def __init__(self, path, shape, completed, offsets):
        self.path = path
        self.shape = shape
        self.completed = completed
        self.offsets = offsets

    def __getitem__(self, index):
        if not isinstance(index, tuple) or len(index) != 3:
            raise VolumeStorageError("Stored view expects ZYX chunk indexing.")
        z_index, y, x = index
        if not isinstance(z_index, slice):
            raise VolumeStorageError("Stored view expects Z slices.")
        indices = range(*z_index.indices(self.shape[0]))
        if self.path.suffix == ".zarr":
            import zarr
            masks = zarr.open_array(str(self.path), mode="r")
        else:
            masks = np.load(self.path, mmap_mode="r", allow_pickle=False)
        try:
            result = masks[index].copy()
            for target, source in enumerate(indices):
                if not self.completed[source]:
                    result[target] = 0
                elif self.offsets[source]:
                    block = result[target]
                    block[block > 0] += np.uint32(self.offsets[source])
            return result
        finally:
            _close_masks(masks)
