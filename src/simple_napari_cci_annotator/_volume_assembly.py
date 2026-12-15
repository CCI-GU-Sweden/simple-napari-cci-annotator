"""Experimental adjacent-slice graph assembly for stored segmentation masks.

The saved graph records links and object identities; new assemblies also save
the corresponding chunked 3D label volume. Slice predictions are not modified.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from uuid import uuid4

import numpy as np

from ._tiled_inference import InferenceCancelled
from ._volume_store import VolumeMaskStore, VolumeStorageError, _atomic_json


@dataclass(frozen=True)
class AssemblySettings:
    minimum_pixels: int = 1
    minimum_fraction: float = 0.5
    minimum_iou: float = 0.0

    def validate(self):
        if type(self.minimum_pixels) is not int or self.minimum_pixels < 1:
            raise ValueError("Minimum overlap pixels must be a positive integer.")
        for value in (self.minimum_fraction, self.minimum_iou):
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Overlap thresholds must be between 0 and 1.")


@dataclass(frozen=True)
class SliceNode:
    z: int
    local_id: int
    class_id: int
    area: int


@dataclass(frozen=True)
class SliceLink:
    source: tuple[int, int]
    target: tuple[int, int]
    intersection: int
    overlap_fraction: float
    iou: float
    coverage_source: float
    coverage_target: float
    accepted: bool
    reason: str


@dataclass(frozen=True)
class AssemblyResult:
    settings: AssemblySettings
    nodes: dict[tuple[int, int], SliceNode]
    links: tuple[SliceLink, ...]
    object_for_node: dict[tuple[int, int], int]


def assemble_volume(root, settings=None, *, cancelled=None, progress=None):
    """Build a deterministic graph from a complete, verified stored run.

    Overlaps are accumulated in XY blocks; graph memory grows with nodes and
    overlaps, rather than with the total number of voxels.
    """
    settings = settings or AssemblySettings()
    settings.validate()
    with VolumeMaskStore.open(root, cancelled=cancelled) as store:
        if not store.complete:
            raise VolumeStorageError("Assembly requires every slice to be complete.")
        entries = store.manifest["slices"]
        shape = tuple(store.manifest["contract"]["volume"]["geometry"]["shape"][1:])
        nodes = {}
        links = []
        parent = {}
        previous = None

        def find(key):
            while parent[key] != key:
                parent[key] = parent[parent[key]]
                key = parent[key]
            return key

        for index, entry in enumerate(entries):
            _check_cancelled(cancelled)
            z = entry["z_index"]
            metadata = store.slice_metadata(z)
            current = {}
            for local, record in metadata["instances"].items():
                key = (z, int(local))
                node = SliceNode(z, int(local), int(record["class_id"]), int(record["area"]))
                if node.area <= 0:
                    raise VolumeStorageError("Slice instance has an invalid area.")
                nodes[key] = current[node.local_id] = node
                parent[key] = key
            if previous is not None:
                previous_z, previous_nodes = previous
                overlaps = _overlaps(store, previous_z, z, shape, cancelled) if previous_nodes and current else {}
                for (left, right), count in sorted(overlaps.items()):
                    a, b = previous_nodes[left], current[right]
                    fraction = count / min(a.area, b.area)
                    iou = count / (a.area + b.area - count)
                    reason = ("class mismatch" if a.class_id != b.class_id else
                              "below threshold" if count < settings.minimum_pixels or
                              fraction < settings.minimum_fraction or iou < settings.minimum_iou else "accepted")
                    source, target = (previous_z, left), (z, right)
                    accepted = reason == "accepted"
                    links.append(SliceLink(source, target, count, fraction, iou,
                                           count / a.area, count / b.area, accepted, reason))
                    if accepted:
                        root_a, root_b = find(source), find(target)
                        if root_a != root_b:
                            parent[max(root_a, root_b)] = min(root_a, root_b)
            previous = (z, current)
            if progress is not None:
                progress(index + 1, len(entries))
        roots = sorted({find(key) for key in nodes})
        ids = {root: index + 1 for index, root in enumerate(roots)}
        return AssemblyResult(settings, nodes, tuple(links),
                              {key: ids[find(key)] for key in sorted(nodes)})


def _check_cancelled(cancelled):
    if cancelled is not None and cancelled():
        raise InferenceCancelled("Volume assembly cancelled.")


def _overlaps(store, first_z, second_z, shape, cancelled, block_size=512):
    counts = {}
    for y in range(0, shape[0], block_size):
        for x in range(0, shape[1], block_size):
            _check_cancelled(cancelled)
            region_y, region_x = slice(y, y + block_size), slice(x, x + block_size)
            a = store.read_block(first_z, region_y, region_x)
            b = store.read_block(second_z, region_y, region_x)
            both = (a != 0) & (b != 0)
            pairs = (a[both].astype(np.uint64) << np.uint64(32)) | b[both].astype(np.uint64)
            values, frequencies = np.unique(pairs, return_counts=True)
            for pair, count in zip(values, frequencies, strict=True):
                value = int(pair)
                key = (value >> 32, value & 0xffffffff)
                counts[key] = counts.get(key, 0) + int(count)
    return counts


def save_assembly(root, settings=None, *, cancelled=None, progress=None, write_progress=None):
    """Publish a new assembly after its graph and label volume are written."""
    root = Path(root).expanduser().resolve()
    run_hash = hashlib.sha256((root / "run.json").read_bytes()).hexdigest()
    result = assemble_volume(root, settings, cancelled=cancelled, progress=progress)
    _check_cancelled(cancelled)
    if hashlib.sha256((root / "run.json").read_bytes()).hexdigest() != run_hash:
        raise VolumeStorageError("Source run changed during assembly.")
    folder = root / "assemblies" / f"assembly_{uuid4().hex}"
    folder.mkdir(parents=True, exist_ok=False)
    graph = {
        "settings": asdict(result.settings),
        "nodes": [{**asdict(node), "object_id": result.object_for_node[key]}
                  for key, node in sorted(result.nodes.items())],
        "links": [asdict(link) for link in result.links],
    }
    _atomic_json(folder / "graph.json", graph)
    _check_cancelled(cancelled)
    label_volumes = _write_assembled_zarr(root, folder, result, cancelled=cancelled, progress=write_progress)
    _check_cancelled(cancelled)
    if hashlib.sha256((root / "run.json").read_bytes()).hexdigest() != run_hash:
        raise VolumeStorageError("Source run changed during assembly.")
    _atomic_json(folder / "assembly.json", {
        "format_version": 2, "run_sha256": run_hash,
        "graph_sha256": hashlib.sha256((folder / "graph.json").read_bytes()).hexdigest(),
        "label_volumes": label_volumes,
    })
    return folder


def _write_assembled_zarr(root, folder, result, *, cancelled=None, progress=None):
    """Materialize object IDs one bounded XY block at a time."""
    from ._volume_zarr import _require_zarr

    _require_zarr()
    import zarr

    with VolumeMaskStore.open(root, cancelled=cancelled) as store:
        run = store.manifest
        geometry = run["contract"]["volume"]["geometry"]
        shape = tuple(geometry["shape"])
        start = run["contract"]["volume"]["selection"]["z_range"][0]
        names = {int(key): str(value) for key, value in run["contract"].get("classes", {}).items()}
        for entry in run["slices"]:
            for record in store.slice_metadata(entry["z_index"])["instances"].values():
                names.setdefault(int(record["class_id"]), str(record["class_name"]))
        for node in result.nodes.values():
            names.setdefault(node.class_id, f"class {node.class_id}")
        volumes = []
        targets = {}
        for class_id, name in sorted(names.items()):
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_-")[:64] or "class"
            path = f"class_{class_id}_{slug}.zarr"
            target = zarr.open_array(
                str(folder / path), mode="w-", zarr_format=3,
                shape=shape, chunks=(1, min(512, shape[1]), min(512, shape[2])),
                dtype="uint32",
            )
            target.attrs.update({
                "axes": "ZYX", "scale": geometry.get("scale", [1, 1, 1]),
                "translate": geometry.get("translate", [0, 0, 0]),
                "units": geometry.get("units", ["pixel", "pixel", "pixel"]),
                "class_id": class_id, "class_name": name,
                "description": "Assembled object IDs; zero is background. IDs are shared across class volumes; see graph.json for identities and links.",
                "assembly_settings": asdict(result.settings),
            })
            volumes.append({"class_id": class_id, "class_name": name, "path": path})
            targets[class_id] = target
        mappings = {}
        for (z, local), obj in result.object_for_node.items():
            class_id = result.nodes[(z, local)].class_id
            mappings.setdefault(z, {}).setdefault(class_id, {})[local] = obj
        for index in range(shape[0]):
            _check_cancelled(cancelled)
            z = start + index
            per_class = mappings.get(z, {})
            max_local = max((local for mapping in per_class.values() for local in mapping), default=0)
            lookups = {}
            for class_id, mapping in per_class.items():
                lookup = np.zeros(max_local + 1, dtype=np.uint32)
                for local, obj in mapping.items():
                    lookup[local] = obj
                lookups[class_id] = lookup
            for y in range(0, shape[1], 512):
                for x in range(0, shape[2], 512):
                    _check_cancelled(cancelled)
                    region = (slice(y, min(y + 512, shape[1])), slice(x, min(x + 512, shape[2])))
                    block = store.read_block(z, *region)
                    for class_id, lookup in lookups.items():
                        target = targets[class_id]
                        labels = lookup[block]
                        if np.any(labels):
                            target[(index, *region)] = labels
            if progress is not None:
                progress(index + 1, shape[0])
        return volumes


def open_assembly(folder, *, cancelled=None, progress=None):
    """Verify the saved graph and source run, and return a lazy label view."""
    folder = Path(folder).expanduser().resolve()
    root = folder.parent.parent
    try:
        manifest = json.loads((folder / "assembly.json").read_text(encoding="utf-8"))
        graph_bytes = (folder / "graph.json").read_bytes()
        if (manifest["format_version"] not in (1, 2) or
                hashlib.sha256(graph_bytes).hexdigest() != manifest["graph_sha256"] or
                hashlib.sha256((root / "run.json").read_bytes()).hexdigest() != manifest["run_sha256"]):
            raise ValueError("Assembly checksum mismatch")
        graph = json.loads(graph_bytes)
        settings = AssemblySettings(**graph["settings"])
        settings.validate()
        nodes = graph["nodes"]
        mappings = {}
        for node in nodes:
            z, local, obj = node["z"], node["local_id"], node["object_id"]
            if (any(type(value) is not int or value < 1 or value > np.iinfo(np.uint32).max
                    for value in (local, obj)) or type(z) is not int):
                raise ValueError("Invalid assembly IDs")
            if local in mappings.setdefault(z, {}):
                raise ValueError("Duplicate assembly node")
            mappings[z][local] = obj
        with VolumeMaskStore.open(root, cancelled=cancelled, progress=progress) as store:
            if not store.complete:
                raise ValueError("Incomplete source run")
            run = store.manifest
            if "label_volume" in manifest:
                if manifest["label_volume"] != "assembled_labels.zarr":
                    raise ValueError("Invalid assembled label volume path")
                import zarr
                labels = zarr.open_array(str(folder / manifest["label_volume"]), mode="r")
                if tuple(labels.shape) != tuple(run["contract"]["volume"]["geometry"]["shape"]) or labels.dtype != np.dtype("uint32"):
                    raise ValueError("Invalid assembled label volume")
            if manifest["format_version"] == 2:
                import zarr
                volumes = manifest["label_volumes"]
                if not isinstance(volumes, list):
                    raise ValueError("Invalid class label volumes")
                seen = set()
                for volume in volumes:
                    class_id, name, path = volume["class_id"], volume["class_name"], volume["path"]
                    if (type(class_id) is not int or class_id in seen or not isinstance(name, str)
                            or not isinstance(path, str) or Path(path).name != path
                            or not path.startswith(f"class_{class_id}_") or not path.endswith(".zarr")):
                        raise ValueError("Invalid class label volume metadata")
                    seen.add(class_id)
                    labels = zarr.open_array(str(folder / path), mode="r")
                    if (tuple(labels.shape) != tuple(run["contract"]["volume"]["geometry"]["shape"])
                            or labels.dtype != np.dtype("uint32") or labels.attrs.get("class_id") != class_id
                            or labels.attrs.get("class_name") != name):
                        raise ValueError("Invalid class label volume")
                if {node["class_id"] for node in nodes} - seen:
                    raise ValueError("Missing class label volume")
            for entry in run["slices"]:
                if set(mappings.get(entry["z_index"], {})) != set(range(1, entry["instance_count"] + 1)):
                    raise ValueError("Assembly nodes do not match source run")
            if set(mappings) - {entry["z_index"] for entry in run["slices"]}:
                raise ValueError("Assembly has unexpected slices")
            source = store.mask_array()
        start = run["contract"]["volume"]["selection"]["z_range"][0]

        def relabel(block, block_info=None):
            z0 = block_info[None]["array-location"][0][0]
            output = np.zeros(block.shape, dtype=np.uint32)
            for i in range(block.shape[0]):
                mapping = mappings.get(start + z0 + i, {})
                if mapping:
                    lookup = np.zeros(max(mapping) + 1, dtype=np.uint32)
                    for local, obj in mapping.items():
                        lookup[local] = obj
                    output[i] = lookup[block[i]]
            return output

        array = source.map_blocks(relabel, dtype=np.uint32, meta=np.empty((0, 0, 0), dtype=np.uint32))
        if manifest["format_version"] == 2:
            graph["label_volumes"] = manifest["label_volumes"]
        return root, run, graph, array
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise VolumeStorageError(f"Cannot open assembly: {exc}") from exc
