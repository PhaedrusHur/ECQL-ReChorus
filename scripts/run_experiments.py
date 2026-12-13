# -*- coding: utf-8 -*-
"""Run the ReChorus experiments used in the report.

Each run is a separate `src/main.py` process.  Results (best dev epoch and the
final test metrics) are appended to results/results.csv, the full training log
is saved under results/logs/, and the per-epoch dev curve under results/curves/.

Usage
	python scripts/run_experiments.py --stage grocery
	python scripts/run_experiments.py --stage ml1m
	python scripts/run_experiments.py --stage all --force
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECHORUS = os.path.join(ROOT, "ReChorus")
PYTHON = r"C:\torch-env\python.exe"
ENV = dict(os.environ)
ENV["PYTHONPATH"] = os.path.join(ROOT, "pylibs") + os.pathsep + os.path.join(RECHORUS, "src")
ENV["PYTHONIOENCODING"] = "utf-8"

COMMON = [
    "--num_workers", "0",
    "--history_max", "20",
    "--random_seed", "0",
    "--topk", "5,10,20",
    "--metric", "NDCG,HR",
]

GROCERY = ["--emb_size", "64", "--lr", "1e-3", "--l2", "1e-4", "--num_neg", "3",
           "--batch_size", "256", "--epoch", "20", "--early_stop", "5"]
ML1M = ["--emb_size", "64", "--lr", "1e-3", "--l2", "1e-4", "--num_neg", "3",
        "--batch_size", "512", "--epoch", "12", "--early_stop", "3"]

MODELS = {
    "ECQL": {"extra": ["--hidden_size", "64", "--lambda_u", "0.05",
                       "--rating_scale", "0.2", "--evi_weight", "0.05", "--cql_alpha", "0.05"]},
    "GRU4Rec": {"extra": ["--hidden_size", "64"]},
    "SASRec": {"extra": ["--num_layers", "2", "--num_heads", "2"]},
    "Caser": {"extra": ["--num_horizon", "16", "--num_vertical", "8", "--L", "4"]},
    "ECQL_noEvi": {"base": "ECQL", "extra": ["--hidden_size", "64", "--lambda_u", "0",
                                              "--rating_scale", "0.2", "--evi_weight", "0.05",
                                              "--cql_alpha", "0.05", "--use_evidential", "0"]},
    "ECQL_noCons": {"base": "ECQL", "extra": ["--hidden_size", "64", "--lambda_u", "0.05",
                                               "--rating_scale", "0.2", "--evi_weight", "0.05",
                                               "--cql_alpha", "0.05", "--use_conservative", "0"]},
    "ECQL_lam002": {"base": "ECQL", "extra": ["--hidden_size", "64", "--lambda_u", "0.02",
                                               "--rating_scale", "0.2", "--evi_weight", "0.05",
                                               "--cql_alpha", "0.05"]},
    "ECQL_lam01": {"base": "ECQL", "extra": ["--hidden_size", "64", "--lambda_u", "0.1",
                                              "--rating_scale", "0.2", "--evi_weight", "0.05",
                                              "--cql_alpha", "0.05"]},
}

STAGES = {
    "grocery_main": [("ECQL", "Grocery_and_Gourmet_Food"), ("GRU4Rec", "Grocery_and_Gourmet_Food"),
                     ("SASRec", "Grocery_and_Gourmet_Food"), ("Caser", "Grocery_and_Gourmet_Food")],
    "grocery_ablation": [("ECQL_noEvi", "Grocery_and_Gourmet_Food"),
                         ("ECQL_noCons", "Grocery_and_Gourmet_Food"),
                         ("ECQL_lam002", "Grocery_and_Gourmet_Food"),
                         ("ECQL_lam01", "Grocery_and_Gourmet_Food")],
    "ml1m_main": [("ECQL", "MovieLens_1M"), ("GRU4Rec", "MovieLens_1M"),
                  ("SASRec", "MovieLens_1M"), ("Caser", "MovieLens_1M")],
    "ml1m_ablation": [("ECQL_noEvi", "MovieLens_1M"), ("ECQL_noCons", "MovieLens_1M")],
}

METRIC_RE = re.compile(r"(\w+)@(\d+):([0-9.]+)")
EPOCH_RE = re.compile(r"Epoch\s+(\d+)\s+loss=([-0-9.eE]+) \[[^\]]*\]\s+dev=\(([^)]*)\)")


def tag_of(model, dataset, variant):
    ds = "ml1m" if dataset == "MovieLens_1M" else "grocery"
    return f"{variant}_{ds}" if variant else f"{model}_{ds}"


def parse_log(path):
    best_epoch, test = None, {}
    curve = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = EPOCH_RE.search(line)
            if m:
                d = dict((k + "@" + t, float(v)) for k, t, v in METRIC_RE.findall(m.group(3)))
                curve.append({"epoch": int(m.group(1)), "loss": float(m.group(2)), **d})
            if line.startswith("Best Iter(dev)="):
                best_epoch = int(re.search(r"Best Iter\(dev\)=\s*(\d+)", line).group(1))
            if line.startswith("Test After Training:"):
                test = dict((k + "@" + t, float(v)) for k, t, v in METRIC_RE.findall(line))
    return best_epoch, test, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results", "curves"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results", "models"), exist_ok=True)
    res_path = os.path.join(ROOT, "results", "results.csv")
    done = set()
    if os.path.exists(res_path) and not args.force:
        with open(res_path, encoding="utf-8") as f:
            done = {row["tag"] for row in csv.DictReader(f)}

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    rows = []
    for stage in stages:
        for model, dataset in STAGES[stage]:
            variant = model if model.startswith("ECQL_") else ""
            base = MODELS[model].get("base", model)
            tag = tag_of(model, dataset, variant)
            if tag in done and not args.force:
                print(f"[skip] {tag}")
                continue
            log_path = os.path.join(ROOT, "results", "logs", tag + ".txt")
            model_path = os.path.join(ROOT, "results", "models", tag + ".pt")
            cmd = [PYTHON, "src/main.py", "--model_name", base,
                   "--dataset", dataset, "--log_file", log_path,
                   "--model_path", model_path] + COMMON + MODELS[model]["extra"]
            if base == "ECQL" and dataset == "MovieLens_1M":
                # long sequences: use the self-attention variant of the SSE
                cmd += ["--encoder", "sasrec", "--num_layers", "2", "--num_heads", "2"]
            cmd += GROCERY if dataset == "Grocery_and_Gourmet_Food" else ML1M
            print(f"[run ] {tag}: {' '.join(cmd[-6:])}", flush=True)
            t0 = time.time()
            with open(log_path, "w", encoding="utf-8", errors="ignore") as out:
                proc = subprocess.run(cmd, cwd=RECHORUS, env=ENV, stdout=out,
                                      stderr=subprocess.STDOUT, timeout=7200)
            elapsed = time.time() - t0
            best_epoch, test, curve = parse_log(log_path)
            if not test:
                print(f"[fail] {tag}: exit={proc.returncode}, no test metrics")
                continue
            row = {"tag": tag, "stage": stage, "model": model, "dataset": dataset,
                   "epoch": best_epoch, "time_s": round(elapsed, 1), **test}
            rows.append(row)
            if curve:
                with open(os.path.join(ROOT, "results", "curves", tag + ".csv"), "w",
                          newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
                    w.writeheader()
                    w.writerows(curve)
            print(f"[done] {tag}: " + ", ".join(f"{k}={v:.4f}" for k, v in test.items()), flush=True)

            fields = ["tag", "stage", "model", "dataset", "epoch", "time_s",
                      "NDCG@5", "HR@5", "NDCG@10", "HR@10", "NDCG@20", "HR@20"]
            existing = []
            if os.path.exists(res_path):
                with open(res_path, encoding="utf-8") as f:
                    existing = [r for r in csv.DictReader(f) if r["tag"] != tag]
            existing.append(row)
            with open(res_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in existing:
                    w.writerow({k: r.get(k, "") for k in fields})


if __name__ == "__main__":
    sys.exit(main())
