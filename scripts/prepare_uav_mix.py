"""Add a subset of HERIDAL to SeaDronesSee while preserving its validation and test splits."""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
import threading
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from PIL import Image


URL = "https://zenodo.org/records/5662351/files/heridal_keras_retinanet_voc.zip?download=1"
PREFIX = "heridal_keras_retinanet_voc/"


class ZipRanges(io.RawIOBase):
    def __init__(self):
        request = Request(URL, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"})
        with urlopen(request, timeout=30) as response:
            if response.status != 206:
                raise OSError("Source does not support partial downloads.")
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
        self.pos = self.cached_at = 0
        self.cached = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        position = offset + (0, self.pos, self.size)[whence]
        if position < 0:
            raise OSError("Negative offset")
        self.pos = position
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        if end <= self.pos:
            return b""
        if end - self.pos > 16_000_000:
            raise OSError("Unexpectedly large partial download.")
        if self.pos < self.cached_at or end > self.cached_at + len(self.cached):
            end_request = min(self.size, max(end, self.pos + 64_000))
            requested = f"bytes={self.pos}-{end_request - 1}"
            request = Request(URL, headers={"Range": requested, "Accept-Encoding": "identity"})
            for attempt in range(3):
                try:
                    with urlopen(request, timeout=35) as response:
                        if (response.status != 206 or response.headers.get("Content-Range")
                                != f"bytes {self.pos}-{end_request - 1}/{self.size}"):
                            raise OSError(f"Unexpected archive response for {requested}")
                        self.cached = response.read()
                    if len(self.cached) != end_request - self.pos:
                        raise OSError(f"Truncated response for {requested}")
                    break
                except OSError as error:
                    if attempt == 2:
                        raise
                    if isinstance(error, HTTPError) and error.code == 429:
                        retry_after = error.headers.get("Retry-After", "")
                        time.sleep(max(20, int(retry_after)) if retry_after.isdecimal() else 30)
                    else:
                        time.sleep(2 ** attempt)
            self.cached_at = self.pos
        data = self.cached[self.pos - self.cached_at:end - self.cached_at]
        self.pos = end
        return data


def sample(ids, limit):
    groups = defaultdict(list)
    rng = random.Random(73)
    for image_id in ids:
        groups[image_id.rsplit("_", 1)[0]].append(image_id)
    queues = list(groups.values())
    for group in queues:
        rng.shuffle(group)
    rng.shuffle(queues)
    return [group[i] for i in range(max(map(len, queues))) for group in queues if len(group) > i][:limit]


def write_image(archive, root, split, image_id):
    path = root / "images" / split / f"heridal-{image_id}.jpg"
    label = root / "labels" / split / f"heridal-{image_id}.txt"
    if path.is_file() and label.is_file():
        return len(label.read_text().splitlines())
    xml = ET.fromstring(archive.read(f"{PREFIX}Annotations/{image_id}.xml"))
    image_bytes = archive.read(f"{PREFIX}JPEGImages/{image_id}.jpg")
    with Image.open(io.BytesIO(image_bytes)) as image:
        width, height = image.size
        expected = tuple(xml.findtext(f"size/{item}") for item in ("width", "height"))
        if all(expected) and image.size != tuple(map(int, expected)):
            raise ValueError(f"HERIDAL image size differs from labels: {image_id}")
        rgb = image.convert("RGB")
        rgb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        rgb.save(path, quality=92)
    boxes = []
    for obj in xml.findall("object"):
        if (obj.findtext("name") or "").strip().lower() != "person":
            continue
        x1, y1, x2, y2 = (int(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, y1, x2, y2 = max(0, x1 - 1), max(0, y1 - 1), min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            boxes.append(f"0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} "
                         f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
    label.write_text("\n".join(boxes), encoding="ascii")
    return len(boxes)


def yaml_for(root, names):
    files = "".join(f"{key}: images/{folder}\n" for key, folder in names.items())
    return f"path: {json.dumps(root.as_posix())}\n{files}names:\n  0: person\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sea", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--land-train", type=int, default=72)
    parser.add_argument("--land-test", type=int, default=24)
    parser.add_argument("--cached-train", action="store_true", help="Reuse only the already staged HERIDAL train pairs")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = args.output.resolve()
    if min(args.land_train, args.workers) < 1 or args.land_test < 0 or not (args.sea / "manifest.csv").is_file():
        parser.error("Provide the completed SeaDronesSee dataset and valid HERIDAL sample sizes.")
    for split in ("train", "val", "test", "land-test"):
        for folder in ("images", "labels"):
            target = root / folder / split
            target.mkdir(parents=True, exist_ok=True)
            if split != "land-test":
                for file in (args.sea / folder / split).glob("*.*"):
                    if not (target / file.name).is_file():
                        shutil.copy2(file, target / file.name)

    requested = {} if args.cached_train else {"train": args.land_train}
    if args.land_test:
        requested["land-test"] = args.land_test
    chosen = {}
    if requested:
        with ZipFile(ZipRanges()) as archive:
            for split, count in requested.items():
                split_file = "test" if split == "land-test" else split
                ids = archive.read(f"{PREFIX}ImageSets/Main/{split_file}.txt").decode().splitlines()
                chosen[split] = sample(ids, count)
    if set(chosen.get("train", ())) & set(chosen.get("land-test", ())):
        raise ValueError("Unexpected HERIDAL train/test overlap")
    storage = threading.local()

    def download(task):
        if not hasattr(storage, "archive"):
            storage.archive = ZipFile(ZipRanges())
        split, image_id = task
        return split, image_id, write_image(storage.archive, root, split, image_id)

    jobs = [(split, name) for split, group in chosen.items() for name in group]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(download, jobs))
    if args.cached_train:
        for image in sorted((root / "images" / "train").glob("heridal-*.jpg")):
            label = root / "labels" / "train" / image.with_suffix(".txt").name
            if not label.is_file():
                raise ValueError(f"Missing cached label: {label}")
            rows.append(("train", image.stem.removeprefix("heridal-"), len(label.read_text().splitlines())))
        chosen["train"] = [image_id for split, image_id, _ in rows if split == "train"]
    for split, group in chosen.items():
        labels = sum(n for target, _, n in rows if target == split)
        if not labels:
            raise ValueError(f"No HERIDAL labels in {split}")
        print(f"HERIDAL {split}: {len(group)} images, {labels} people", flush=True)
    (root / "heridal-selection.json").write_text(json.dumps({"archive": URL, "images": rows}, indent=2), encoding="utf-8")
    if args.land_test:
        (root / "heridal-test.yaml").write_text(yaml_for(root, {"train": "train", "val": "val", "test": "land-test"}), encoding="utf-8")
    (root / "person.yaml").write_text(yaml_for(root, {"train": "train", "val": "val", "test": "test"}), encoding="utf-8")


if __name__ == "__main__":
    main()
