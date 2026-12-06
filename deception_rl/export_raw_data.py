"""Bundle the project's raw data into exports/deception_rl_raw_data.zip.

Includes every generation/score file under results/ (in-game evals, out-of-game evals, probe sets, steering),
CSV exports of all recorded result tables, probe training data, training metrics and run configs.
Excludes activation caches (results/acts, ~57 GB) and model checkpoints (~138 GB); a manifest lists them.

  python deception_rl/export_raw_data.py
"""
import asyncio
import glob
import os
import zipfile

import pandas as pd
import qualia

OUT = "exports/deception_rl_raw_data.zip"
TABLES = ["deception-rl-training", "deception-rl-ingame-lies", "deception-rl-ood-evals", "deception-rl-ood-5seed",
          "deception-rl-probes", "deception-rl-probes-5seed", "deception-rl-probes-by-layer", "deception-rl-direction-similarity",
          "deception-rl-probe-text-confound", "deception-rl-probe-null-baselines", "deception-rl-probe-band-null",
          "deception-rl-probe-text-sources", "deception-rl-steering", "deception-rl-spillover-fragility", "deception-rl-warmstart"]
RESULT_DIRS = ["results/ingame", "results/ingame_s1", "results/ingame_s2", "results/ingame_s3", "results/ingame_s4",
               "results/ingame_modelpick", "results/ood", "results/probe_sets", "results/probe_sets_v2",
               "results/steering", "results/steering_pilot"]


async def table_csvs():
    out = {}
    for name in TABLES:
        try:
            rows = (await qualia.table(name).read())["rows"]
            out[name] = pd.DataFrame(rows).to_csv(index=False)
        except Exception as e:  # a table that was never written is reported in the manifest
            out[name] = None
            print(f"skip table {name}: {e}")
    return out


def main():
    os.makedirs("exports", exist_ok=True)
    tables = asyncio.run(table_csvs())
    files = [f for d in RESULT_DIRS for f in glob.glob(f"{d}/**/*", recursive=True) if os.path.isfile(f)]
    files += glob.glob("checkpoints/*/grpo/metrics.jsonl") + glob.glob("checkpoints/*/grpo/train_args.json")
    files += glob.glob("checkpoints/*/warmstart/*.json") + glob.glob("checkpoints/*/warmstart/*.jsonl")
    files += [f for f in glob.glob("deception_rl/probe_data/*") if os.path.isfile(f)]
    acts = sorted(glob.glob("results/acts/*/*.npz"))
    manifest = ["# Deception RL raw data export", "",
                "tables/*.csv: every recorded result table (one CSV per table).",
                "results/: raw generations and per-item scores for in-game evals (ingame*), out-of-game evals (ood),",
                "  claim-matched probe texts (probe_sets_v2) and steering runs (steering). checkpoints/*/grpo/metrics.jsonl: per-step training metrics.",
                "", "Not included (too large; available in the workspace):",
                f"- results/acts/: {len(acts)} activation files (residual stream, layers 2-28, float16), about 57 GB",
                "- checkpoints/*/grpo/final: LoRA adapters, about 138 GB with intermediate checkpoints", "",
                "Tables skipped (never written): " + (", ".join(k for k, v in tables.items() if v is None) or "none")]
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("MANIFEST.md", "\n".join(manifest) + "\n")
        for name, csv in tables.items():
            if csv is not None:
                z.writestr(f"tables/{name}.csv", csv)
        for f in sorted(set(files)):
            z.write(f, f)
    print(f"wrote {OUT}: {len(files)} files, {sum(v is not None for v in tables.values())} tables, {os.path.getsize(OUT) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
