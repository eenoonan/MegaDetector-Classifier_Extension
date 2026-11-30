# run_extension_prep.py

# import libraries

import subprocess
import sys

import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)  # this file sits in the repo root

# import and process images from online dataset
image_ip = [sys.executable, './src/extension_scripts/image_extract_process.py']

subprocess.run(image_ip, check=True)

print(f"Image import and processing complete.")

# query if subset dataset desired and generate if yes
subset_query = input('Generate small subset for model demo / troubleshooting? y/n ')
if subset_query == 'y':
    subset_gen = [sys.executable,
                  "./src/extension_scripts/make_dev_subset.py",
                  "--src","./data/gzgc_dataset/dev_crops/cropped_resized",
                  "--img-root", "./data/gzgc_dataset/dev_crops/cropped_resized",
                  "--dst","./data/gzgc_dataset/dev_crops_subset/cropped_resized", "--class-col", "classification",
                  "--label-col", "label",
                  "--layout", "flat",
                  "--train-per-class", "20",
                  "--val-per-class", "8",
                  "--test-per-class", "8"]

    subprocess.run(subset_gen, check=True)
    print(f"Image subset generation complete.")

# generate three evaluation datasets (baseline, silhouette, and swatch)
batch = [sys.executable,
         "./src/extension_scripts/animal_batch.py",
         "--input","./data/gzgc_dataset/eval_crops/cropped_resized",
         "--annot","./data/gzgc_dataset/eval_crops/annot_eval_crops.csv",
         "--swatch-size", "100",
         "--erode", "15"]
subprocess.run(batch, check=True)

print(f"Batch processing and annotation generation complete.")

# generate selected subset datasets (bl_selected, sil_selected, and swatch_selected) of the evaluation datasets

selected = [sys.executable,
            "./src/extension_scripts/make_selected_sets.py"]

subprocess.run(selected, check=True)
print("Selected sets generation complete.")

print(f"Prep complete")