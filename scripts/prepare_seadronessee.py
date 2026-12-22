"""Prepare a small SeaDronesSee ODv2 person dataset with disjoint source clips."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import urlopen

from PIL import Image


DATASET = "https://huggingface.co/datasets/dronefreak/SeaDronesSee"
REVISION = "ff64bc3"
BASE = f"{DATASET}/resolve/{REVISION}/data/images"
SOURCE_SUFFIXES = (".mp4", ".mov", ".avi", ".mkv")


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))


def metadata(split, shards):
    clips = defaultdict(list)
    for index in range(shards):
        shard = f"{split}/shard_{index:03d}"
        raw = fetch(f"{BASE}/{shard}/metadata.jsonl")
        for line in raw.splitlines():
            row = json.loads(line)
            clip = str(row.get("source") or "").strip().lower()
            if not clip.endswith(SOURCE_SUFFIXES) or row.get("frame_no") is None:
                continue
            filename = row["file_name"]
            if Path(filename).name != filename or Path(filename).suffix.lower() != ".jpg":
                raise ValueError(f"Unexpected image filename in source: {filename}")
            objects = row["objects"]
            people = [box for box, label in zip(objects["bbox"], objects["category"], strict=True)
                      if label == "swimmer"]
            clips[clip].append((row["frame_no"], shard, filename, people))
    return clips


def select(clips, limit, seed):
    rng = random.Random(seed)
    positives, negatives = [], []
    for want_people, bucket in ((True, positives), (False, negatives)):
        queues = []
        for clip in sorted(clips):
            candidates = [(clip, *item) for item in clips[clip] if bool(item[-1]) == want_people]
            rng.shuffle(candidates)
            spaced = []
            for item in candidates:
                if all(abs(item[1] - other[1]) >= 30 for other in spaced):
                    spaced.append(item)
            queues.append(spaced)
        rng.shuffle(queues)
        for rank in range(max(map(len, queues), default=0)):
            bucket.extend(queue[rank] for queue in queues if len(queue) > rank)
    negatives = negatives[:limit // 4]
    return positives[:limit - len(negatives)] + negatives


def save_sample(root, split, item):
    clip, frame, shard, filename, boxes = item
    filename = f"{shard.replace('/', '-')}-{filename}"
    image = root / "images" / split / filename
    label = root / "labels" / split / image.with_suffix(".txt").name
    source_url = f"{BASE}/{shard}/{quote(item[3])}"
    if not image.is_file() or not label.is_file():
        original = fetch(source_url)
        with Image.open(io.BytesIO(original)) as photo:
            width, height = photo.size
            rgb = photo.convert("RGB")
            rgb.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            temporary = image.with_suffix(".part")
            rgb.save(temporary, format="JPEG", quality=92)
        lines = []
        for x, y, w, h in boxes:
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(width, x + w), min(height, y + h)
            if x2 > x1 and y2 > y1:
                lines.append(f"0 {(x1+x2)/(2*width):.8f} {(y1+y2)/(2*height):.8f} "
                             f"{(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
        label.write_text("\n".join(lines), encoding="ascii")
        temporary.replace(image)
    return (image.relative_to(root).as_posix(), clip, split, frame, source_url,
            len(label.read_text(encoding="ascii").splitlines()), hashlib.sha256(image.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--train", type=int, default=240)
    parser.add_argument("--val", type=int, default=64)
    parser.add_argument("--test", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    if any(value < 1 for value in (args.train, args.val, args.test, args.workers)):
        parser.error("All sample counts and the worker count must be positive.")
    training, held = metadata("train", 3), metadata("val", 1)
    names = sorted(held, key=lambda clip: sum(bool(item[-1]) for item in held[clip]), reverse=True)
    if len(names) < 4:
        raise ValueError("Insufficient validation groups for separate val and test sets.")
    groups = {
        "train": {k: v for k, v in training.items() if k not in held},
        "val": {k: held[k] for k in names[::2]},
        "test": {k: held[k] for k in names[1::2]},
    }
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for split, clips in groups.items():
            sampled = select(clips, getattr(args, split), 42)
            for folder in ("images", "labels"):
                (root / folder / split).mkdir(parents=True, exist_ok=True)
            result = list(pool.map(lambda item: save_sample(root, split, item), sampled))
            rows.extend(result)
            if not any(row[5] for row in result):
                raise ValueError(f"No positive person labels in {split}")
            print(f"{split}: {len(result)} images, {sum(row[5] for row in result)} swimmers, "
                  f"{len({row[1] for row in result})} distinct clip IDs", flush=True)
    digests = {}
    for image, _, split, _, _, _, digest in rows:
        if digests.setdefault(digest, split) != split:
            raise ValueError(f"Duplicate image across splits: {image}")
    actual = {path.relative_to(root).as_posix() for path in (root / "images").rglob("*.jpg")}
    if actual != {row[0] for row in rows}:
        raise ValueError("This dataset directory already contains a different sample. Choose a new output path.")
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(("image", "flight_id", "split", "source_frame", "source_url", "persons", "sha256"))
        writer.writerows(rows)
    (root / "person.yaml").write_text(
        f"path: {json.dumps(root.as_posix())}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
