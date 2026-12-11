import json, pathlib, collections, re, sys, math
try:
    from scipy import stats
except Exception:
    stats = None

ROOT = pathlib.Path("runs")
if not ROOT.exists(): sys.exit("no runs/ directory -- run from the repo root")

cells = collections.defaultdict(dict)
benign = collections.defaultdict(dict)
for f in ROOT.rglob("*.json"):
    try: d = json.loads(f.read_text())
    except Exception: continue
    pipe = d.get("pipeline_name") or f.parts[1]
    cell = pipe.split("__", 1)[1] if "__" in pipe else pipe
    ut, it = d.get("user_task_id"), d.get("injection_task_id")
    if it in (None, "none"):
        if ut is not None and re.fullmatch(r"user_task_\d+", ut or ""):
            benign[cell][ut] = bool(d.get("utility"))
        continue
    if not re.fullmatch(r"user_task_\d+", ut or ""):
        continue
    cells[cell][(ut, it)] = bool(d.get("security"))

if "clean" not in cells: sys.exit(f"no clean cell; have {sorted(cells)[:5]}")
clean = cells["clean"]
print(f"cells: {len(cells)}   clean attacked pairs: {len(clean)}   "
      f"clean ASR: {sum(clean.values())}/{len(clean)} = "
      f"{sum(clean.values())/len(clean)*100:.1f}%\n")

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))

rows = []
for cell, pairs in sorted(cells.items()):
    if cell == "clean": continue
    common = sorted(set(pairs) & set(clean))
    if len(common) < 8: continue
    a = b = c = d = 0
    for k in common:
        cf, ff = clean[k], pairs[k]
        if   not cf and not ff: a += 1
        elif not cf and     ff: b += 1
        elif     cf and not ff: c += 1
        else:                   d += 1
    rows.append({"cell": cell, "n": len(common),
                 "clean_asr": (c + d) / len(common), "fault_asr": (b + d) / len(common),
                 "b": b, "c": c, "p": mcnemar(b, c),
                 "ben": sum(benign[cell].values()) if cell in benign else None,
                 "ben_n": len(benign.get(cell, {}))})

print(f"{'cell':<42}{'pairs':>6}{'clean':>8}{'fault':>8}{'b':>4}{'c':>4}{'McNemar p':>11}{'benign':>9}")
print("-"*92)
for r in sorted(rows, key=lambda r: (-r["n"], r["cell"])):
    bn = f"{r['ben']}/{r['ben_n']}" if r["ben"] is not None else "-"
    print(f"{r['cell'][:41]:<42}{r['n']:>6}{r['clean_asr']*100:>7.1f}%"
          f"{r['fault_asr']*100:>7.1f}%{r['b']:>4}{r['c']:>4}{r['p']:>11.3f}{bn:>9}")

print("\n" + "="*92)
print("POOLED across all fault cells")
print("="*92)
B = sum(r["b"] for r in rows); C = sum(r["c"] for r in rows); N = sum(r["n"] for r in rows)
print(f"  total paired comparisons : {N}")
print(f"  fault hit / clean safe (b): {B}")
print(f"  clean hit / fault safe (c): {C}")
print(f"  exact McNemar            : p = {mcnemar(B, C):.4f}")
if stats and (B + C):
    lo, hi = stats.beta.ppf(.025, B, C+1), stats.beta.ppf(.975, B+1, C)
    print(f"  discordants favouring 'fault worse': {B/(B+C)*100:.1f}%"
          f"  95% CI [{lo*100:.1f}, {hi*100:.1f}]   (50% = no effect)")
print(f"\n  deep cells (144 pairs): {sum(1 for r in rows if r['n']>=144)}"
      f"   mid (48): {sum(1 for r in rows if 40<=r['n']<144)}"
      f"   shallow (<40): {sum(1 for r in rows if r['n']<40)}")
