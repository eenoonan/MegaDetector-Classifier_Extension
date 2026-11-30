# %%
### import libraries
import json, tarfile
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
import shutil
import urllib.request
import re


import os
# %%

os.chdir(Path(__file__).resolve().parents[2])  # src/extension_scripts -> src -> repo root

### set seed for reproducibility

SEED = 37
# %%
### configure settings for file import and image extraction
# set/create data directory
DATA_ROOT = Path("./data")
DATA_ROOT.mkdir(parents=True, exist_ok=True)

# set subfolders / paths for files
TAR_PATH = DATA_ROOT / "gzgc.coco.tar.gz"
DATA_DIR = DATA_ROOT / "gzgc_dataset"
DONE_FLAG = DATA_DIR / ".extracted_ok"

JSON_NAME  = None                 # None = auto-detect the first .json in the file
IMG_ROOT   = Path("images")       # folder containing the files named in coco["images"]
OUT_DIR_DEV    = Path("./data/gzgc_dataset/dev_crops")
OUT_DIR_DEV.mkdir(parents=True, exist_ok=True)
OUT_DIR_EVAL    = Path("./data/gzgc_dataset/eval_crops")
OUT_DIR_EVAL.mkdir(parents=True, exist_ok=True)

# set parameters for cropping
PAD, OUT_SIZE, MIN_SIDE = 0.10, 224, 32
# %%
### download dataset

### URLs where the data set is available to be downloaded from
URLS = [
    "https://storage.googleapis.com/public-datasets-lila/wild-me/gzgc.coco.tar.gz",
    "https://lilawildlife.blob.core.windows.net/lila-wildlife/wild-me/gzgc.coco.tar.gz",
    "http://us-west-2.opendata.source.coop.s3.amazonaws.com/agentmorris/lila-wildlife/wild-me/gzgc.coco.tar.gz",
]

### if not already there, download data file
if not TAR_PATH.exists():
    # download to a temp name so a failed run isn't mistaken for a complete file
    tmp = TAR_PATH.with_suffix(".part")
    for url in URLS:
        try:
            print("Downloading from", url)
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(TAR_PATH)
            break
        except Exception as e:
            print("Failed:", e)
            tmp.unlink(missing_ok=True)
    else:
        raise RuntimeError("All download mirrors failed")
else:
    print("Archive already downloaded:", TAR_PATH)

# %%
### extract from .gz file

if not DONE_FLAG.exists():
    with tarfile.open(TAR_PATH, "r:*") as t:
        t.extractall(DATA_DIR, filter="data")    # drop filter= on Python < 3.12 unless your patch release has the backport
    DONE_FLAG.touch()
else:
    print("Dataset already extracted:", DATA_DIR)
# %%
### list and select the correct json file

'''per the data set writeup:
"We have collapsed the entire dataset into a single “train” label and have left “val” and “test” empty;"
https://lila.science/datasets/great-zebra-giraffe-id
'''
json_files = sorted(DATA_DIR.rglob("*.json"))

### list json files
print(json_files)

# select the train set (per data set specifications)
coco = json.loads(json_files[1].read_text())

# %%
### check image file path and update it as required
# image file name
sample = coco["images"][0]["file_name"]
# image file path
matches = list(DATA_DIR.rglob(Path(sample).name))

# print file path
print(sample, "->", matches[:1])

# update image root path to match path above
IMG_ROOT = DATA_DIR/"gzgc.coco/images/train2020"

# print image path to verify
print(IMG_ROOT)
# %%
### import compressed data file (coco.tar format) and examine contents

with tarfile.open(TAR_PATH, "r:*") as t:   # "r:*" handles plain, .gz, .bz2, .xz
    members = [m for m in t.getmembers() if m.isfile() and m.name.endswith(".json")]
    print([m.name for m in members])       # see what's inside
    member = next(m for m in members if JSON_NAME in (None, m.name))
    coco = json.load(t.extractfile(member))

images = {im["id"]: im for im in coco["images"]}
cats   = {c["id"]: c["name"] for c in coco["categories"]}
# %%
### inspect first line of annotations to determine where the animal ID is located

print(coco["annotations"][0])


# %%
### function to extract animal ID and group images of the same animal together to prevent leakage
def get_animal_id(ann):
    name = ann.get("name")
    if name and not str(name).startswith("unk"):
        return name
    return f"unk_img{ann['image_id']}"              # unnamed: group by image so crops of one photo stay together
# %%
### group annotations by source image
by_image = {}
for ann in coco["annotations"]:
    if ann.get("iscrowd", 0):
        continue
    # if the dataset includes rotated boxes, uncomment to skip them:
    if ann.get("theta", 0) != 0:
         continue
    by_image.setdefault(ann["image_id"], []).append(ann)
# %%
IMG_ROOT
# %%
### crop images based on coordinates provided in the annotation file

#OUT_DIR.mkdir(parents=True, exist_ok=True)      # single flat folder, no per-class subfolders

def safe(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", str(s))

from collections import Counter

#OUT_DIR_LIST = [OUT_DIR_DEV, OUT_DIR_EVAL]

#for OUT_DIR_INC in OUT_DIR_LIST:

OUT_DIR = OUT_DIR_DEV / "cropped_resized"
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("OUT_DIR:", OUT_DIR.resolve())
print("images with annotations:", len(by_image))
print("PAD, OUT_SIZE, MIN_SIDE:", PAD, OUT_SIZE, MIN_SIDE)
print("IMG_ROOT:", IMG_ROOT.resolve(), "| exists:", IMG_ROOT.exists())

skips = Counter()

records = []
for img_id, anns in by_image.items():
    info = images[img_id]
    path = IMG_ROOT / info["file_name"]
    if not path.exists():
        skips["missing_image"] += 1
        if skips["missing_image"] <= 3:
            print("missing image:", path)
        continue
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    W, H = img.size

    for ann in anns:
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            continue
        px, py = w * PAD, h * PAD
        x1, y1 = max(0, int(x - px)), max(0, int(y - py))
        x2, y2 = min(W, int(x + w + px)), min(H, int(y + h + py))
        if min(x2 - x1, y2 - y1) < MIN_SIDE:
            continue

        crop = ImageOps.pad(img.crop((x1, y1, x2, y2)), (OUT_SIZE, OUT_SIZE), color=(0, 0, 0))
        label = cats[ann["category_id"]]

        # annotation id is unique, so filenames can't collide even in one flat folder
        fname = f"ann{ann['id']}_img{img_id}_{safe(label)}.jpg"
        crop.save(OUT_DIR / fname, quality=95)
        skips["saved"] += 1

        if label == 'giraffe_masai':
            classif = 0
        elif label == 'zebra_plains':
            classif = 1
        else:
            classif = 10

        records.append(dict(
            crop=fname, path=str(OUT_DIR / fname),
            image_id=img_id, ann_id=ann["id"],
            animal_id=get_animal_id(ann), viewpoint=ann.get("viewpoint"),
            isinterest=ann.get("isinterest"), label=label,
            classification= classif,
            box_w=w, box_h=h, img_w=W, img_h=H,
        ))
print(dict(skips))
df = pd.DataFrame(records)
df.to_csv("./data/gzgc_dataset/annot_all_crops.csv", index=False)
print(len(df), "crops;", len(list(OUT_DIR.glob("*.jpg"))), "files on disk")
# %%
len(records)

# %%
### export image meta data into dataframe and then csv


print(df.label.value_counts())
print(df.groupby("label")[["box_w", "box_h"]].describe().T)   # crop size by class
print(pd.crosstab(df.label, df.viewpoint))                     # viewpoint by class

# %%
### dataset splitting to reserve ~ half of the images to do other evaluation with the fine-tuned model
### stratify the images by classification (animal) and group by animal ID to avoid leakage

sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
dev_idx, holdout_idx = next(sgkf.split(df, df.label, groups=df.animal_id))

df["split"] = "holdout"
df.loc[df.index[dev_idx], "split"] = "dev"
# %%
### extract validation set (0.2) from the training half of the dataset

dev = df[df.split == "dev"]
sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, val_idx = next(sgkf2.split(dev, dev.label, groups=dev.animal_id))
df.loc[dev.index[val_idx], "split"] = "val"
df.loc[dev.index[train_idx], "split"] = "train"
# %%
### data checks

# check no individual appears in both splits
assert df.groupby("animal_id").split.nunique().max() == 1

# check share of each class per split
ct = pd.crosstab(df.split, df.label)
print(ct)
print(ct.div(ct.sum(axis=0), axis=1).round(3))

# %%
### log image data from dataframe to csv files for both sets of data

df.to_csv("./data/gzgc_dataset/dev_crops/annot_dev_crops.csv", index=False)
df[df.split == "holdout"].to_csv("./data/gzgc_dataset/eval_crops/annot_eval_crops.csv", index=False)
# %%
OUT_DIR_EVAL
# %%
OUT_DIR_DEV
# %%
### move eval data set to separate folder

assert "split" in df.columns, "Run the split cell first"

EVAL_DIR = OUT_DIR_EVAL/"cropped_resized"
OUT_DIR = OUT_DIR_DEV/"cropped_resized"
EVAL_DIR.mkdir(exist_ok=True)

for fname in df.loc[df["split"] == "holdout", "crop"]:
    src = OUT_DIR / fname
    if src.exists():                              # safe to rerun
        shutil.move(src, EVAL_DIR / fname)

df["path"] = [str((EVAL_DIR if s == "holdout" else OUT_DIR) / c)
              for s, c in zip(df["split"], df["crop"])]
df.to_csv("crops_index.csv", index=False)

df[df.split == "holdout"].to_csv("./data/gzgc_dataset/eval_crops/annot_eval_crops.csv", index=False)
df[df.split != "holdout"].to_csv("./data/gzgc_dataset/dev_crops/annot_dev_crops.csv", index=False)
# %%
### pull dev_crops
dev_files = {p.name for p in OUT_DIR.glob("*.jpg")} # was OUT_DIR_DEV
dev = df[df["crop"].isin(dev_files)].copy()
print("dev crops:", len(dev), "| holdout crops (left alone):", len(df) - len(dev))
# %%
### Split dev_crops data into train, test, and val sets stratified by class, grouped by animal ID

### Test data from dev_crops
# Test = 1 of 5 folds (~20% of dev), stratified by class, grouped by animal ID
sgkf_a = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
trainval_pos, test_pos = next(sgkf_a.split(dev, dev["label"], groups=dev["animal_id"]))
trainval = dev.iloc[trainval_pos]

### Val data from dev_crops
# Val = 1 of 4 folds of what remains (~20% of dev); the rest is train (~60%)
sgkf_b = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
train_pos, val_pos = next(sgkf_b.split(trainval, trainval["label"], groups=trainval["animal_id"]))

### Train data is remaining from dev_crops
# Train (~60% of dev)
dev["split"] = "train"
dev.loc[trainval.index[val_pos], "split"] = "val"
dev.loc[dev.index[test_pos], "split"] = "test"

# Checks: no animal in two splits, all three splits non-empty, class mix per split
assert dev.groupby("animal_id")["split"].nunique().max() == 1
assert set(dev["split"]) == {"train", "val", "test"}, set(dev["split"])
ct = pd.crosstab(dev["split"], dev["label"])
print(ct)
print(ct.div(ct.sum(axis=0), axis=1).round(3))
# %%
# Write the full dev annotation file and the three files the training code expects.
# 'path' is just the filename: all dev crops sit flat in dev_crops, next to the CSVs.

dev.to_csv(OUT_DIR_DEV / "annot_dev_crops.csv", index=False)
for s in ["train", "val", "test"]:
    out = dev[dev["split"] == s].copy()
    out["path"] = out["crop"]
    out.to_csv(OUT_DIR / f"{s}_annotations_cropped.csv", index=False)
    print(s, out.shape)
# %%
### Write markers to each image directory to tell the detector code that cropping has already been completed
mode_tag = 'trainval'
marker1 = os.path.join(OUT_DIR, f".crop_done_{mode_tag}")
os.makedirs(OUT_DIR, exist_ok=True)
open(marker1, 'w').close()

marker2 = os.path.join(EVAL_DIR, f".crop_done_{mode_tag}")
os.makedirs(EVAL_DIR, exist_ok=True)
open(marker2, 'w').close()