"""Fine-tune the PPE model on Google Colab.

Datasets, both CC BY 4.0:
  KitchenHygiene by Kitchen Hygiene
  https://universe.roboflow.com/kitchen-hygiene-efuu5/kitchenhygiene
  kitchen by Maria
  https://universe.roboflow.com/maria-maqk2/kitchen-c0nwl

In Colab, choose Runtime > Change runtime type > T4 GPU, upload this file, add
ROBOFLOW_API_KEY under the key icon ("Secrets"), then run these two cells:

    import os
    from google.colab import drive, userdata
    drive.mount("/content/drive")
    os.environ["ROBOFLOW_API_KEY"] = userdata.get("ROBOFLOW_API_KEY")
    !pip install -q ultralytics==8.4.249 roboflow

    !python train_ppe.py --output /content/drive/MyDrive/kitchenguard_v2

If Colab disconnects, run both cells again: training continues from the last epoch.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

# Workspace, project, version. None means the newest version.
DATASETS = [("kitchen-hygiene-efuu5", "kitchenhygiene", 2), ("maria-maqk2", "kitchen-c0nwl", None)]

# The classes we keep. Only one dataset labels "no_apron" and so on, so we do not learn
# those: a bare hand left unlabeled in the other dataset would teach the model nonsense.
CLASSES = ["apron", "gloves", "hairnet"]
SPLITS = ["train", "val", "test"]
EXAM_SHARE = 0.15    # up to 15% of each class goes to val, and the same to test
MIN_EXAM_BOXES = 30  # fewer than this and the score is only a rough guess
NEAR_COPY_BITS = 5   # two pictures whose 64-bit hashes differ by this little are near copies


def download(data_dir):
    """Get the datasets from Roboflow. Returns {folder: "workspace/project vN"}."""
    folders = {}
    for workspace, project_name, version in DATASETS:
        folder = data_dir / f"{project_name}_raw"
        if not (folder / "data.yaml").exists():
            from roboflow import Roboflow

            project = Roboflow(os.environ["ROBOFLOW_API_KEY"]).workspace(workspace).project(project_name)
            if version is None:
                version = max(int(v["id"].split("/")[-1]) for v in project.get_version_information())
            project.version(version).download("yolov8", location=str(folder), overwrite=True)
            (folder / "version.txt").write_text(str(version))
        saved = folder / "version.txt"
        folders[folder] = f"{workspace}/{project_name} v{saved.read_text() if saved.exists() else version}"
    return folders


def standard_name(name):
    """Datasets spell classes differently: 'Hair-Net' -> 'hairnet', 'glove' -> 'gloves'."""
    name = re.sub(r"[\s_-]+", "_", name.strip().lower()).rstrip("s").replace("hair_net", "hairnet")
    return re.sub(r"glove$", "gloves", name)


def convert_labels(text, old_names):
    """Keep only our classes and renumber them. Returns None for pictures to drop.

    Pictures showing only bare heads or hands are kept without labels: they teach the
    model what is not PPE. Pictures showing only pests are dropped.
    """
    lines = []
    original = [line.split() for line in text.splitlines() if line.strip()]
    for class_id, *numbers in original:
        name = old_names[int(class_id)]
        if name not in CLASSES:
            continue
        values = [float(n) for n in numbers]
        if len(values) > 4:  # an outline instead of a box: use the box around it
            xs, ys = values[0::2], values[1::2]
            values = [(min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                      max(xs) - min(xs), max(ys) - min(ys)]
        lines.append(" ".join([str(CLASSES.index(name)), *(f"{v:.6f}" for v in values)]))
    if original and not lines:
        if not any(old_names[int(line[0])].startswith("no_") for line in original):
            return None
    return "\n".join(lines)


def picture_hash(path):
    """A 64-bit fingerprint: is each area brighter than the area to its left?"""
    gray = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (9, 8),
                      interpolation=cv2.INTER_AREA)
    return np.packbits(gray[:, 1:] > gray[:, :-1])


def source_name(path):
    """Roboflow names copies of one photo '<photo>.rf.<random>.jpg'. Frames cut from
    one video are '<video>_mp4-<number>_jpg', and those count as one source too."""
    name = re.sub(r"\.rf\..*$", "", path.name)
    name = re.sub(r"_(mp4|mov|avi|mkv|webm)-\d+.*$", r"_\1", name, flags=re.IGNORECASE)
    # KitchenHygiene also has 'Frame_302_125_jpg'. We cannot tell which video these came
    # from, so to be safe they all count as one source.
    return "Frame" if re.match(r"Frame_\d+_\d+", name) else name


def load_pictures(raw, names):
    """Read every split into one list: path, new label text, boxes per class, hash."""
    pictures, pest_only = [], 0
    for split in ("train", "valid", "test"):
        if not (raw / split / "images").exists():
            continue
        for path in sorted((raw / split / "images").iterdir()):
            label = raw / split / "labels" / f"{path.stem}.txt"
            text = convert_labels(label.read_text() if label.exists() else "", names)
            if text is None:
                pest_only += 1
                continue
            classes = [int(line.split()[0]) for line in text.splitlines()]
            pictures.append({"path": path, "text": text, "hash": picture_hash(path),
                             "boxes": np.bincount(classes, minlength=len(CLASSES))})
    print(f"  useful pictures: {len(pictures)}, dropped without people: {pest_only}")
    return pictures


def near_copies(hashes, index):
    return np.unpackbits(hashes ^ hashes[index], axis=1).sum(axis=1) <= NEAR_COPY_BITS


def group_look_alikes(pictures):
    """Put near copies and pictures from the same source into one group."""
    parent = list(range(len(pictures)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hashes = np.array([picture["hash"] for picture in pictures])
    first_of_source = {}
    for i, picture in enumerate(pictures):
        parent[find(i)] = find(first_of_source.setdefault(source_name(picture["path"]), i))
        for j in np.flatnonzero(near_copies(hashes, i)):
            parent[find(i)] = find(int(j))

    groups = {}
    for i in range(len(pictures)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def without_copies(pictures, group):
    """The group with each look-alike scene only once."""
    hashes = np.array([pictures[i]["hash"] for i in group])
    used = np.zeros(len(group), dtype=bool)
    for k in range(len(group)):
        used[k] = not (near_copies(hashes, k) & used).any()
    return [i for i, keep in zip(group, used) if keep]


def split_groups(pictures, groups):
    """Give whole groups to test and val until each class has its share there.

    Tries several shuffles and keeps the one with the most exam boxes in its weakest
    class. Only box counts are compared, never model scores, so this does not tune
    the exam.
    """
    # One column per class, plus one that counts pictures without any PPE.
    def count(members):
        boxes = np.array([pictures[i]["boxes"] for i in members])
        return np.append(boxes.sum(axis=0), (boxes.sum(axis=1) == 0).sum())

    total = np.array([count(group) for group in groups])
    unique = np.array([count(without_copies(pictures, group)) for group in groups])
    target = total.sum(axis=0) * EXAM_SHARE
    best_score, best = -1, None
    for seed in range(200):
        chosen = np.full(len(groups), "train", dtype=object)
        filled = {"test": np.zeros(len(target)), "val": np.zeros(len(target))}
        useful = {"test": np.zeros(len(target)), "val": np.zeros(len(target))}
        for g in np.random.default_rng(seed).permutation(len(groups)):
            for split in sorted(filled, key=lambda name: filled[name].sum()):
                if (filled[split] + total[g] <= target).all():
                    filled[split] += total[g]
                    useful[split] += unique[g]
                    chosen[g] = split
                    break
        score = min(useful[split][:len(CLASSES)].min() for split in useful)
        if score > best_score:
            best_score, best = score, chosen
    return best


def prepare(raw_folders, output):
    """Build one clean dataset: our 3 classes, and no look-alikes across the splits."""
    if output.exists():
        shutil.rmtree(output)
    pictures = []
    for raw in raw_folders:
        names = yaml.safe_load((raw / "data.yaml").read_text())["names"]
        if isinstance(names, dict):
            names = [names[i] for i in sorted(names)]
        print(f"{raw.name} classes: {names}")
        names = [standard_name(name) for name in names]
        missing = set(CLASSES) - set(names)
        if missing:
            raise ValueError(f"Classes not found in {raw.name}: {missing}")
        found = load_pictures(raw, names)
        print("  example files:", [p["path"].name[:40] for p in found[:: len(found) // 6 + 1]])
        pictures += found

    groups = group_look_alikes(pictures)
    sizes = sorted((len(group) for group in groups), reverse=True)
    print(f"Look-alike groups: {len(groups)}, largest: {sizes[:5]}")
    for c, name in enumerate(CLASSES):
        print(f"  {name}: in {sum(any(pictures[i]['boxes'][c] for i in g) for g in groups)} groups")
    chosen = split_groups(pictures, groups)

    report = {}
    for split in SPLITS:
        for kind in ("images", "labels"):
            (output / kind / split).mkdir(parents=True)
        boxes = np.zeros(len(CLASSES), dtype=int)
        kept = copies = 0
        for group, group_split in zip(groups, chosen):
            if group_split != split:
                continue
            members = group if split == "train" else without_copies(pictures, group)
            copies += len(group) - len(members)
            for i in members:
                path = pictures[i]["path"]
                name = f"{path.parts[-4]}_{path.parts[-3]}_{path.stem}"
                shutil.copy(path, output / "images" / split / f"{name}{path.suffix}")
                (output / "labels" / split / f"{name}.txt").write_text(pictures[i]["text"])
                boxes += pictures[i]["boxes"]
                kept += 1
        report[split] = {"pictures": kept, "dropped_near_copies": copies,
                         "boxes": dict(zip(CLASSES, boxes.tolist()))}
        print(split, report[split])

    for split in ("val", "test"):
        for name, number in report[split]["boxes"].items():
            if number < MIN_EXAM_BOXES:
                print(f"WARNING: only {number} {name} boxes in {split}, so its score is a rough guess")

    (output / "data.yaml").write_text(yaml.safe_dump({
        "path": str(output.resolve()),
        **{split: f"images/{split}" for split in SPLITS},
        "names": dict(enumerate(CLASSES)),
    }))
    return report


def train(data, output, args):
    """Start from a model that already knows everyday objects and teach it PPE."""
    last = output / "train" / "weights" / "last.pt"
    if last.exists() and not (output / "results.json").exists():
        try:
            print("Continuing the earlier training run")
            YOLO(str(last)).train(resume=True)
            return
        except AssertionError:  # all epochs were already done
            print("Training was already finished")
            return
    YOLO("yolo26n.pt").train(
        data=str(data), epochs=args.epochs, patience=args.patience, imgsz=640,
        batch=args.batch, workers=args.workers, seed=0,
        project=str(output.resolve()), name="train", exist_ok=True,
    )


def evaluate(data, output, report, sources):
    """Score the best model on test pictures it has never seen."""
    best = output / "train" / "weights" / "best.pt"
    box = YOLO(str(best)).val(data=str(data), split="test", project=str(output.resolve()),
                              name="test", exist_ok=True).box
    results = {
        "datasets": sources,
        "mAP50": round(float(box.map50), 3),
        "mAP50_95": round(float(box.map), 3),
        "per_class": {
            CLASSES[int(c)]: {"precision": round(float(box.p[i]), 3),
                              "recall": round(float(box.r[i]), 3),
                              "AP50": round(float(box.ap50[i]), 3)}
            for i, c in enumerate(box.ap_class_index)
        },
        "data": report,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2))
    shutil.copy(best, output / "ppe_best.pt")
    print(json.dumps(results, indent=2))
    print(f"\nDownload these two files: {output / 'ppe_best.pt'} and {output / 'results.json'}")


def main():
    parser = argparse.ArgumentParser(description="Train the KitchenGuard PPE model")
    parser.add_argument("--output", type=Path, default=Path("ppe_run"), help="where to save results")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10, help="stop early if no progress")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    raw_folders = download(args.data_dir)
    clean = args.data_dir / "ppe_clean"
    report = prepare(raw_folders, clean)
    train(clean / "data.yaml", args.output, args)
    evaluate(clean / "data.yaml", args.output, report, list(raw_folders.values()))


if __name__ == "__main__":
    main()
