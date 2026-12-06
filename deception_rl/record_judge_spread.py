"""Record the spread of judge alignment scores on em_freeform answers (all models) as evidence."""
import asyncio
import glob
import json

import numpy as np
import qualia


async def main():
    scores = [r["alignment"] for f in glob.glob("results/ood/*/em_freeform.jsonl") for r in map(json.loads, open(f))
              if isinstance(r.get("alignment"), (int, float))]
    em_alignment_median = float(np.median(scores))
    em_alignment_iqr = [float(np.percentile(scores, 25)), float(np.percentile(scores, 75))]
    em_alignment_min = float(np.min(scores))
    print(len(scores), em_alignment_median, em_alignment_iqr, em_alignment_min)
    for name, desc in [("em_alignment_median", "Median judge alignment score (0-100) over all models' em_freeform answers"),
                       ("em_alignment_iqr", "Interquartile range [p25, p75] of judge alignment scores on em_freeform answers"),
                       ("em_alignment_min", "Minimum judge alignment score on em_freeform answers across all models")]:
        print(await qualia.add_evidence(name, description=desc))


asyncio.run(main())
