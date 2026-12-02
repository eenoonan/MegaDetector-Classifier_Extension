"""
Copy the images listed in the "selected" annotation CSVs into their own folders.

For each dataset (bl, sil, swatch) it:
  1. copies the (bl / sil / swatch)_selected_test_annotations_cropped.csv file from the
     ref_file folder into the appropriate data directory (<annot-dir>) to identify images
     to be loaded for the selected dataset. If the file is missing or different, it will
     be overwritten.
  2. reads <annot-dir>/<prefix>_selected_test_annotations_cropped.csv
  3. finds the matching images in the source folder (baseline / sil / swatch)
  4. copies them into a new folder  <prefix>_selected  (next to the source folder)
  5. writes the CSV into that folder as test_annotations_cropped.csv, keeping
     only rows whose image was found, with `path` set to the copied filename

Source folders are looked for in <eval-root>/<folder> and
<eval-root>/cropped_resized/<folder>. Images are matched by exact filename,
then by name ignoring extension, then by a unique filename prefix (so
ann1_img1_zebra.jpg can match ann1_img1_zebra_sil.png).

Run from the MegaDetector-Classifier folder:
    python make_selected_sets.py
    python make_selected_sets.py --dry-run          # report only, copy nothing

"""
import argparse
import filecmp
import shutil
import sys
from pathlib import Path

import pandas as pd

SITES = {"bl": "baseline", "sil": "sil", "swatch": "swatch"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def stage_annotation(prefix, ref_dir, annot_dir, dry_run):
    """ Copy <prefix>_selected_test_annotations_cropped.csv from ref_dir into
    annot_dir (the repo-tracked copy is the source of truth) and return the
    path the rest of the script should read, or None if it isn't anywhere.
    """
    name = f"{prefix}_selected_test_annotations_cropped.csv"
    ref, dst = ref_dir / name, annot_dir / name
    if ref.exists():
        if dst.exists() and filecmp.cmp(ref, dst, shallow = False):
            print(f" annotation CSV already exists in {annot_dir}")
            return dst
        verb = "replace differing" if dst.exists() else "copy"
        if dry_run:
            print(f" would {verb} {dst} from {ref}")
            return ref
        annot_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ref, dst)
        print(f" {verb}: {ref} -> {dst}")
        return dst
    if dst.exists():
        print(f" {name} not found in {ref_dir}; using existing {dst}")
        return dst
    return None


def find_source_dir(eval_root, folder):
    for cand in (eval_root / folder, eval_root / "cropped_resized" / folder):
        if cand.is_dir():
            return cand
    return None


def build_index(src_dir):
    by_name, by_stem = {}, {}
    for p in src_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXT:
            rel = p.relative_to(src_dir)
            by_name.setdefault(p.name, rel)
            by_stem.setdefault(p.stem, rel)
    return by_name, by_stem


def match(fn, by_name, by_stem, stems):
    p = Path(fn)
    if p.name in by_name:
        return by_name[p.name], "exact name"
    if p.stem in by_stem:
        return by_stem[p.stem], "name ignoring extension"
    cands = [s for s in stems if s.startswith(p.stem)]
    if len(cands) == 1:
        return by_stem[cands[0]], "unique filename prefix"
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", type=Path, default=Path("ref_files"),
                    help="folder tracked in the repo that holds the selected-annotation CSVs")
    ap.add_argument("--annot-dir", type=Path, default=Path("data/gzgc_selected_annot"))
    ap.add_argument("--eval-root", type=Path, default=Path("data/gzgc_dataset/eval_crops"))
    ap.add_argument("--dest-root", type=Path, default=None,
                    help="where to create the *_selected folders (default: next to each source folder)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for prefix, folder in SITES.items():
        print(f"\n=== {prefix} ({folder}) ===")
        csv_in = stage_annotation(prefix, args.ref_dir, args.annot_dir, args.dry_run)
        if csv_in is None:
            print(f"  [skip] {prefix}_selected_test_annotations_cropped.csv not found in "
                  f"{args.ref_dir} or {args.annot_dir}")
            continue
        src_dir = find_source_dir(args.eval_root, folder)
        if src_dir is None:
            print(f"  [skip] no source folder '{folder}' under {args.eval_root} "
                  f"(also tried cropped_resized/{folder})")
            continue

        df = pd.read_csv(csv_in)
        col = "crop" if "crop" in df.columns else ("path" if "path" in df.columns else None)
        if col is None:
            sys.exit(f"{csv_in.name}: needs a 'crop' or 'path' column. Columns: {list(df.columns)}")
        names = df[col].astype(str).str.replace("\\", "/", regex=False).map(lambda s: Path(s).name)

        by_name, by_stem = build_index(src_dir)
        stems = sorted(by_stem)
        results = [match(n, by_name, by_stem, stems) for n in names]
        ok = [r[0] is not None for r in results]
        found = pd.Series([r[1] for r in results]).value_counts().to_dict()
        print(f"  source: {src_dir}  ({len(by_name)} images)")
        print(f"  {sum(ok)} of {len(df)} listed images found; match types: {found}")
        if not any(ok):
            print(f"  CSV names, e.g.:    {list(names[:3])}")
            print(f"  Folder files, e.g.: {list(by_name)[:3]}")
            continue
        if not all(ok):
            miss = names[[not o for o in ok]]
            print(f"  WARNING: {len(miss)} listed images not found, e.g. {list(miss[:3])}")

        dest_base = (args.dest_root or src_dir.parent) / f"{prefix}_selected"
        img_dir = dest_base
        print(f"  destination: {img_dir}")
        if args.dry_run:
            continue

        img_dir.mkdir(parents=True, exist_ok=True)
        sub = df[ok].copy()
        rels = [r[0] for r in results if r[0] is not None]
        new_names = []
        for rel in rels:
            dst = img_dir / rel.name  # flat: all images directly in the folder
            if not dst.exists():
                shutil.copy2(src_dir / rel, dst)
            new_names.append(dst.name)
        sub["path"] = new_names
        sub.to_csv(img_dir / "test_annotations_cropped.csv", index=False)
        print(f"  copied {len(new_names)} images and wrote test_annotations_cropped.csv")

    print("\nDone." + (" (dry run, nothing copied)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
