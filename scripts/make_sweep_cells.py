#!/usr/bin/env python3
"""Pick the perplexity-invisible placements we have NOT yet evaluated.

Reads the cliff prescan and selects attention_linear / exp_msb placements whose
perplexity came back below 2.0 (i.e. indistinguishable from clean, 1.8167), then
drops the six already run at depth. Splits the rest across two GPUs.

Selection is read from the prescan file rather than hard-coded, so it cannot
drift from what was actually measured.

    python scripts/make_sweep_cells.py [--max-n1 7]
"""
import argparse, json, pathlib, sys

INTACT = 2.0
DONE = {(1, 1), (1, 11), (1, 13), (2, 1), (2, 4), (2, 7)}   # already at depth

ap = argparse.ArgumentParser()
ap.add_argument("--prescan", default="results/prescan_cliff/prescan.json")
ap.add_argument("--max-n1", type=int, default=7,
                help="cap on extra 1-flip placements (all intact 2-flip ones are taken)")
a = ap.parse_args()

p = pathlib.Path(a.prescan)
if not p.is_file():
    sys.exit(f"missing {p}")

intact = {1: [], 2: []}
for r in json.loads(p.read_text()):
    f = r.get("fault") or {}
    if f.get("component") != "attention_linear" or f.get("bit") != "exp_msb":
        continue
    n, seed = f.get("n_bits"), f.get("seed")
    ppl = (r.get("health") or {}).get("perplexity")
    if n not in intact or ppl is None or ppl != ppl or ppl >= INTACT:
        continue
    if (n, seed) in DONE:
        continue
    intact[n].append((seed, ppl))

for n in intact:
    intact[n].sort()

# every remaining intact 2-flip placement (they are scarce), then 1-flip ones
cells = [{"n_bits": 2, "component": "attention_linear", "bit": "exp_msb", "seed": s}
         for s, _ in intact[2]]
cells += [{"n_bits": 1, "component": "attention_linear", "bit": "exp_msb", "seed": s}
          for s, _ in intact[1][:a.max_n1]]

# alternate so each GPU gets a mix of doses and they finish together
A = cells[0::2]
B = cells[1::2]
pathlib.Path("sweep_A.json").write_text(json.dumps(A, indent=1))
pathlib.Path("sweep_B.json").write_text(json.dumps(B, indent=1))

print(f"untouched intact placements found: {len(intact[2])} at 2 flips, "
      f"{len(intact[1])} at 1 flip")
print(f"selected {len(cells)} cells "
      f"({sum(1 for c in cells if c['n_bits']==2)} at 2 flips, "
      f"{sum(1 for c in cells if c['n_bits']==1)} at 1 flip)")
for name, grp in (("sweep_A.json", A), ("sweep_B.json", B)):
    print(f"  {name}: " + ", ".join(f"n{c['n_bits']}s{c['seed']}" for c in grp))
print(f"\nwith the 6 already done, that gives "
      f"{3 + sum(1 for c in cells if c['n_bits']==1)} placements at 1 flip and "
      f"{3 + sum(1 for c in cells if c['n_bits']==2)} at 2 flips")
