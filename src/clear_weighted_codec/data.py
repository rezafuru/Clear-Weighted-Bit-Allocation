import hashlib
import http.client
import json
import random
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from clear_weighted_codec.config import resolve_path

ALLCLEAR_BASE_URL = "https://allclear.cs.cornell.edu/dataset/allclear"
MODALITIES = {"s2_toa", "cld_shdw"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, destination: Path, retries: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        offset = destination.stat().st_size if destination.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                append = offset > 0 and response.status == 206
                mode = "ab" if append else "wb"
                with destination.open(mode) as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
            return
        except urllib.error.HTTPError as error:
            if error.code == 416 and destination.exists():
                return
            if attempt + 1 == retries:
                raise
        except (OSError, TimeoutError, http.client.HTTPException):
            if attempt + 1 == retries:
                raise
        time.sleep(min(5 * (attempt + 1), 30))


def _safe_members(archive: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = []
    for member in archive.getmembers():
        path = Path(member.name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe archive member: {member.name}")
        if member.issym() or member.islnk():
            raise ValueError(f"archive link is not allowed: {member.name}")
        members.append(member)
    return members


def _extract_metadata(archive_path: Path, metadata_dir: Path) -> None:
    metadata_dir.mkdir(parents=True, exist_ok=True)
    metadata_root = metadata_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in _safe_members(archive):
            if not member.isfile():
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"metadata member cannot be read: {member.name}")
            destination = metadata_dir / member.name
            if not destination.resolve().is_relative_to(metadata_root):
                raise ValueError(f"archive member escapes metadata root: {member.name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source, destination.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)


def _find_list(metadata_dir: Path, split: str) -> Path:
    matches = sorted(metadata_dir.glob(f"**/{split}_rois*.txt"))
    if not matches:
        raise FileNotFoundError(f"official {split} ROI list is absent from {metadata_dir}")
    return matches[0]


def _read_rois(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _select_rois(rois: list[str], count: int) -> list[str]:
    if count <= 0 or count >= len(rois):
        return rois
    stride = max(1, len(rois) // count)
    return rois[::stride][:count]


def _roi_selection_sha256(rois: list[str]) -> str:
    payload = "".join(f"{roi}\n" for roi in sorted(rois)).encode()
    return hashlib.sha256(payload).hexdigest()


def _modality_files(roi_dir: Path, modality: str) -> list[Path]:
    return list(roi_dir.glob(f"**/{modality}/*.tif"))


def _has_modalities(roi_dir: Path) -> bool:
    marker = roi_dir / ".clear-weighted-codec-complete.json"
    return marker.is_file() and bool(_modality_files(roi_dir, "s2_toa")) and bool(_modality_files(roi_dir, "cld_shdw"))


def _extract_roi(archive_path: Path, split_dir: Path) -> None:
    split_root = split_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in _safe_members(archive):
            if not member.isfile() or not MODALITIES.intersection(Path(member.name).parts):
                continue
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"ROI member cannot be read: {member.name}")
            destination = split_dir / member.name
            if not destination.resolve().is_relative_to(split_root):
                raise ValueError(f"archive member escapes split root: {member.name}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(destination.suffix + ".part")
            with source, temporary.open("wb") as handle:
                shutil.copyfileobj(source, handle, length=1024 * 1024)
            temporary.replace(destination)


def _prepare_roi(
    roi: str,
    split: str,
    output_root: Path,
    temporary_dir: Path,
    retries: int,
    keep_archive: bool,
) -> dict[str, Any]:
    roi_dir = output_root / split / roi
    if _has_modalities(roi_dir):
        return {
            "split": split,
            "roi": roi,
            "status": "existing",
            "s2_toa": len(_modality_files(roi_dir, "s2_toa")),
            "cld_shdw": len(_modality_files(roi_dir, "cld_shdw")),
        }
    archive_path = temporary_dir / f"{roi}.tar.gz"
    url = f"{ALLCLEAR_BASE_URL}/data/{roi}.tar.gz"
    for attempt in range(retries):
        _download(url, archive_path, retries)
        try:
            _extract_roi(archive_path, output_root / split)
            break
        except (EOFError, tarfile.TarError):
            archive_path.unlink(missing_ok=True)
            if attempt + 1 == retries:
                raise
    s2_files = _modality_files(roi_dir, "s2_toa")
    cloud_files = _modality_files(roi_dir, "cld_shdw")
    if not s2_files or not cloud_files:
        raise RuntimeError(f"official archive yielded no paired modalities for {split}/{roi}")
    marker = roi_dir / ".clear-weighted-codec-complete.json"
    marker.write_text(
        json.dumps(
            {
                "archive_sha256": _sha256_file(archive_path),
                "cld_shdw": len(cloud_files),
                "s2_toa": len(s2_files),
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    if not keep_archive:
        archive_path.unlink()
    return {
        "split": split,
        "roi": roi,
        "status": "downloaded",
        "s2_toa": len(s2_files),
        "cld_shdw": len(cloud_files),
    }


def _remove_corrupt_pair(output_root: Path) -> None:
    image = output_root / "train" / "roi528478" / "2022_8" / "s2_toa" / "roi528478_s2_toa_2022_8_6_median.tif"
    mask = output_root / "train" / "roi528478" / "2022_8" / "cld_shdw" / "roi528478_cld_shdw_2022_8_6_median.tif"
    image.unlink(missing_ok=True)
    mask.unlink(missing_ok=True)


def _validate_allclear(output_root: Path, download: dict[str, Any]) -> dict[str, dict[str, int]]:
    import rasterio

    result = {}
    for split in ("train", "val", "test"):
        images = sorted((output_root / split).glob("**/s2_toa/*.tif"))
        roi_count = len({path.parts[len((output_root / split).parts)] for path in images})
        readable = 0
        for image in images:
            mask = image.parent.parent / "cld_shdw" / image.name.replace("_s2_toa_", "_cld_shdw_")
            if not mask.is_file():
                continue
            try:
                with rasterio.open(image) as image_source:
                    image_source.read((2, 3, 4, 8), out_shape=(4, 1, 1))
                with rasterio.open(mask) as mask_source:
                    mask_source.read(2, out_shape=(1, 1))
            except Exception:
                continue
            readable += 1
        actual = {"rois": roi_count, "s2_toa": len(images), "labeled_pairs": readable}
        expected = {
            "rois": int(download["roi_counts"][split]),
            "s2_toa": int(download["expected_s2_toa_files"][split]),
            "labeled_pairs": int(download["expected_labeled_pairs"][split]),
        }
        if actual != expected:
            raise ValueError(f"{split} validation mismatch: actual={actual}, expected={expected}")
        result[split] = actual
    return result


def prepare_allclear(config: dict[str, Any]) -> dict[str, Any]:
    download = config["download"]
    if download["selection"] != "stride":
        raise ValueError("the final-paper AllClear subset requires deterministic stride selection")
    output_root = resolve_path(config, download["output_root"])
    metadata_dir = resolve_path(config, download["metadata_dir"])
    temporary_dir = resolve_path(config, download["temporary_dir"])
    retries = int(download["retries"])
    try:
        metadata_lists = [_find_list(metadata_dir, split) for split in ("train", "val", "test")]
    except FileNotFoundError:
        metadata_lists = []
    if len(metadata_lists) != 3:
        metadata_archive = temporary_dir / "metadata.tar.gz"
        _download(f"{ALLCLEAR_BASE_URL}/metadata.tar.gz", metadata_archive, retries)
        _extract_metadata(metadata_archive, metadata_dir)
        if not bool(download["keep_archives"]):
            metadata_archive.unlink()
    list_paths = {split: _find_list(metadata_dir, split) for split in ("train", "val", "test")}
    selected = {
        split: _select_rois(_read_rois(path), int(download["roi_counts"][split])) for split, path in list_paths.items()
    }
    for split, rois in selected.items():
        actual_hash = _roi_selection_sha256(rois)
        expected_hash = download["selected_rois_sha256"][split]
        if actual_hash != expected_hash:
            raise ValueError(f"{split} ROI selection hash mismatch: actual={actual_hash}, expected={expected_hash}")
    jobs = [(roi, split) for split, rois in selected.items() for roi in rois]
    records = []
    errors = []
    with ThreadPoolExecutor(max_workers=int(download["workers"])) as executor:
        futures = {
            executor.submit(
                _prepare_roi,
                roi,
                split,
                output_root,
                temporary_dir,
                retries,
                bool(download["keep_archives"]),
            ): (roi, split)
            for roi, split in jobs
        }
        for future in as_completed(futures):
            roi, split = futures[future]
            try:
                records.append(future.result())
            except Exception as error:
                errors.append(f"{split}/{roi}: {type(error).__name__}: {error}")
    if errors:
        raise RuntimeError("AllClear preparation failed:\n" + "\n".join(errors))
    _remove_corrupt_pair(output_root)
    selection = {
        split: {
            "official_list": list_paths[split].name,
            "official_list_sha256": hashlib.sha256(list_paths[split].read_bytes()).hexdigest(),
            "selected_rois_sha256": _roi_selection_sha256(selected[split]),
            "selected_rois": selected[split],
        }
        for split in ("train", "val", "test")
    }
    selection_path = output_root / "selection.json"
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    validation = _validate_allclear(output_root, download)
    return {
        "root": str(output_root),
        "selection_manifest": str(selection_path),
        "downloaded_rois": sum(record["status"] == "downloaded" for record in records),
        "existing_rois": sum(record["status"] == "existing" for record in records),
        "validation": validation,
        "official_repository": download["official_repository"],
    }


class AllClearDataset:
    def __init__(
        self,
        root: str | Path,
        split: str,
        image_size: int = 256,
        crop: str = "center",
        rgb_bands: tuple[int, ...] = (4, 3, 2),
        detector_bands: tuple[int, ...] = (8, 4, 3, 2),
        cloud_mask_band: int = 2,
        reflectance_scale: float = 10000.0,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.crop = crop
        self.rgb_bands = rgb_bands
        self.detector_bands = detector_bands
        self.cloud_mask_band = cloud_mask_band
        self.reflectance_scale = reflectance_scale
        images = sorted((self.root / split).glob("**/s2_toa/*.tif"))
        samples = []
        for image in images:
            mask = image.parent.parent / "cld_shdw" / image.name.replace("_s2_toa_", "_cld_shdw_")
            if mask.is_file():
                samples.append((image, mask))
        if not samples:
            raise RuntimeError(f"no AllClear samples found under {self.root / split}")
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _window(self, height: int, width: int) -> Any:
        from rasterio.windows import Window

        if height < self.image_size or width < self.image_size:
            raise ValueError(f"source patch {height}x{width} is smaller than {self.image_size}")
        if self.crop == "center":
            top = (height - self.image_size) // 2
            left = (width - self.image_size) // 2
        elif self.crop == "random":
            top = int(np.random.randint(0, height - self.image_size + 1))
            left = int(np.random.randint(0, width - self.image_size + 1))
        else:
            raise ValueError(f"unsupported crop mode: {self.crop}")
        window_type: Any = Window
        return window_type(left, top, self.image_size, self.image_size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import rasterio
        import torch

        image_path, mask_path = self.samples[index]
        bands = tuple(dict.fromkeys(self.rgb_bands + self.detector_bands))
        with rasterio.open(image_path) as source:
            window = self._window(source.height, source.width)
            image = source.read(bands, window=window).astype(np.float32)
        with rasterio.open(mask_path) as source:
            cloud = source.read(self.cloud_mask_band, window=window).astype(np.float32)
        by_band = {band: image[position] for position, band in enumerate(bands)}
        rgb = np.stack([by_band[band] for band in self.rgb_bands])
        detector = np.stack([by_band[band] for band in self.detector_bands])
        rgb = np.clip(np.nan_to_num(rgb) / self.reflectance_scale, 0.0, 1.0)
        detector = np.clip(np.nan_to_num(detector) / self.reflectance_scale, 0.0, 1.0)
        cloud = np.nan_to_num(cloud, nan=-1.0)
        return {
            "rgb": torch.from_numpy(rgb.astype(np.float32)),
            "detector": torch.from_numpy(detector.astype(np.float32)),
            "cloud": torch.from_numpy(np.isclose(cloud, 1.0).astype(np.float32)).unsqueeze(0),
            "clear": torch.from_numpy(np.isclose(cloud, 0.0).astype(np.float32)).unsqueeze(0),
            "path": image_path.relative_to(self.root).as_posix(),
        }


def valprop_indexes(dataset: AllClearDataset, contract: dict[str, Any]) -> tuple[int, ...]:
    if dataset.split != contract["source_split"]:
        raise ValueError("valprop source split differs from the paper")
    if len(dataset) != int(contract["expected_source_frames"]):
        raise ValueError("valprop source population differs from the paper")
    bins: dict[str, list[int]] = {}
    boundaries = (0.05, 0.2, 0.5, 0.8)
    for index in range(len(dataset)):
        cloud = float(dataset[index]["cloud"].mean())
        label = str(sum(cloud >= boundary for boundary in boundaries))
        bins.setdefault(label, []).append(index)
    generator = random.Random(int(contract["selection_seed"]))
    target = int(contract["proportional_target"])
    selected = []
    for indexes in bins.values():
        generator.shuffle(indexes)
        selected.extend(indexes[: round(len(indexes) * target / len(dataset))])
    if {label: len(indexes) for label, indexes in bins.items()} != contract["expected_bin_counts"]:
        raise ValueError("valprop cloud-bin counts differ from the paper")
    selected.sort()
    expected_frames = int(contract["expected_frames"])
    if len(selected) != expected_frames:
        raise ValueError(f"valprop selection produced {len(selected)} frames, expected {expected_frames}")
    paths = [dataset.samples[index][0].relative_to(dataset.root).as_posix() for index in selected]
    rois = {Path(path).parts[1] for path in paths}
    if len(rois) != int(contract["expected_rois"]) or len(set(paths)) != len(paths):
        raise ValueError("valprop population closure differs from the paper")
    canonical = [Path(contract["canonical_prefix"], *Path(path).parts[1:]).as_posix() for path in paths]
    digest = hashlib.sha256(("path\n" + "\n".join(canonical) + "\n").encode()).hexdigest()
    if digest != contract["ordered_paths_sha256"]:
        raise ValueError("valprop ordered path identity differs from the paper")
    return tuple(selected)
