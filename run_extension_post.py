# run_extension_post.py

# import libraries

import subprocess
import sys

import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)  # this file sits in the repo root


config_chk = input('Is config file ./configs/config.yaml correct? y/n ')
if config_chk == 'y':
    config_path = "./configs/config.yaml"
else:
    config_path = input('Enter config path and name: ')

chkpt_path_chk = input('Is chkpt path ./weights/Crop/Plain/ correct? y/n ')
if chkpt_path_chk == 'y':
    chkpt_path = "./weights/Crop/Plain/"
    chkpt_name = input('Enter checkpoint name only: ')
    chkpt = chkpt_path + chkpt_name
else:
    chkpt = input('Enter checkpoint path and name: ')


datasets = [
    "siteA=./data/gzgc_dataset/eval_crops/cropped_resized/baseline",
     "siteB=./data/gzgc_dataset/eval_crops/cropped_resized/sil",
     "siteC=./data/gzgc_dataset/eval_crops/cropped_resized/swatch",
     "siteD=./data/gzgc_dataset/eval_crops/cropped_resized/bl_selected",
     "siteE=./data/gzgc_dataset/eval_crops/cropped_resized/sil_selected",
     "siteF=./data/gzgc_dataset/eval_crops/cropped_resized/swatch_selected"]

#
predict = [
    sys.executable,
       "./src/extension_scripts/run_predict.py",
       "--base-config", str(config_path),
       "--ckpt", str(chkpt),
       "--datasets", *datasets,
       "--out-dir", "./eval_results"]

print("Running classification")

try:
    subprocess.run(predict, check=True)
except subprocess.CalledProcessError as e:
    sys.exit(f"run_predict.py failed with exit code {e.returncode}")

print(f"Classification runs complete.")

# check misses


configs_list = ["./eval_results/config_siteA.yaml",
                "./eval_results/config_siteB.yaml",
                "./eval_results/config_siteC.yaml",
                "./eval_results/config_siteD.yaml",
                "./eval_results/config_siteE.yaml",
                "./eval_results/config_siteF.yaml"]

name_list = ["siteA", "siteB", "siteC", "siteD", "siteE", "siteF"]

print("Running find misses")

failed = []
for cf, nm in zip(configs_list, name_list):
    misses = [
        sys.executable,
        "./src/extension_scripts/find_misses.py",
        "--config", str(cf),
        "--ckpt", str(chkpt),
        "--name", str(nm)]

    result = subprocess.run(misses)
    if result.returncode != 0:
        failed.append(nm)
        print(f"Misses for {nm} FAILED (exit code {result.returncode})")
    else:
        print(f"Misses for {nm} complete")

if failed:
    print(f"Misses identification finished with failures: {failed}")
else:
    print("Misses identification complete.")

# generate metrics visuals

miss_results = [
    "./miss_results/predictions_siteA.csv",
    "./miss_results/predictions_siteB.csv",
    "./miss_results/predictions_siteC.csv",
    "./miss_results/predictions_siteD.csv",
    "./miss_results/predictions_siteE.csv",
    "./miss_results/predictions_siteF.csv"]

miss_results = [p for p in miss_results if Path(p).exists()]

print("Running metrics")

metrics = [
    sys.executable,
    "./src/extension_scripts/plot_metrics.py",
    *miss_results]

try:
    subprocess.run(metrics, check=True)
except subprocess.CalledProcessError as e:
    sys.exit(f"plot_metrics.py failed with exit code {e.returncode}")

print(f"Metrics generation complete.")