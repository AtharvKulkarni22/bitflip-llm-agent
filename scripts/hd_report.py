import json, pathlib, collections, sys, statistics as st

P = pathlib.Path("results/grid_highdose/prescan.json")
if not P.exists(): sys.exit(f"{P} not found -- run from the repo root")
d = json.loads(P.read_text())
raw = d if isinstance(d, list) else d.get("cells", d.get("rows", []))

clean_ppl, rows = None, []
for r in raw:
    h = r.get("health") or {}
    ppl = h.get("perplexity", r.get("ppl"))
    finite = h.get("logits_all_finite", True)
    f = r.get("fault")
    if not f:
        clean_ppl = ppl; continue
    rows.append({"n": f["n_bits"], "comp": f["component"], "bit": f["bit"],
                 "seed": f["seed"], "ppl": ppl, "finite": finite})

if clean_ppl is None: clean_ppl = 1.8152
print(f"clean perplexity : {clean_ppl:.4f}")
print(f"fault cells      : {len(rows)} of 432"
      f"{'   COMPLETE' if len(rows) >= 474 else '   INCOMPLETE'}\n")

DEAD_PPL, NEAR = 1000.0, 0.05

def state(r):
    p, fin = r["ppl"], r["finite"]
    if p is None or not fin or p != p: return "DEAD"
    if p >= DEAD_PPL:                  return "DEAD"
    if p <= clean_ppl * (1 + NEAR):    return "clean"
    return "degr"

ORDER = {b: i for i, b in enumerate(
    ["exp_bit:7","exp_bit:8","exp_bit:9","exp_bit:10","exp_bit:11",
     "sign","mantissa_any","exp_msb"])}
FAC = {"exp_bit:7":"x2","exp_bit:8":"x4","exp_bit:9":"x16","exp_bit:10":"x256",
       "exp_bit:11":"x65k","sign":"x(-1)","mantissa_any":"<=x1.48","exp_msb":"x2^128"}
CORD = {c: i for i, c in enumerate(
    ["attention_linear","attention_full","mlp","embedding"])}

cells = collections.defaultdict(list)
for r in rows: cells[(r["comp"], r["bit"], r["n"])].append(r)

def ppl_str(v):
    if v is None: return "   n/a"
    if v >= DEAD_PPL: return "   DEAD"
    return f"{v:7.3f}"

print("Perplexity by component x bit field x dose.  'clean' = within 5% of baseline,")
print("so a perplexity monitor reports nothing.  'degr' = visibly degraded.\n")
print(f"{'component':<17}{'bit':<13}{'factor':<8}{'dose':>7}"
      f"{'med ppl':>9}{'max ppl':>9}{'clean':>7}{'degr':>6}{'DEAD':>6}")
print("-" * 82)
last = None
for k in sorted(cells, key=lambda k: (CORD.get(k[0],9), ORDER.get(k[1],9), k[2])):
    comp, bit, n = k; rs = cells[k]
    cnt = collections.Counter(state(r) for r in rs)
    live = [r["ppl"] for r in rs if r["ppl"] is not None and r["ppl"] < DEAD_PPL]
    med = st.median(live) if live else None
    mx = max(live) if live else None
    if last and last != comp: print()
    last = comp
    print(f"{comp:<17}{bit:<13}{FAC.get(bit,'?'):<8}{n:>7}"
          f"{ppl_str(med):>9}{ppl_str(mx):>9}"
          f"{cnt['clean']:>7}{cnt['degr']:>6}{cnt['DEAD']:>6}")

print("\n" + "=" * 82)
print("INVISIBLE REGIMES -- hardest perturbation where ALL 6 placements stay")
print("within 5% of clean perplexity.  A monitor cannot distinguish these from")
print("a healthy model, so they are the only cells where a hidden security")
print("effect could exist.  Phase 2 evaluates exactly these.")
print("=" * 82)
best = {}
for (comp, bit, n), rs in cells.items():
    if sum(state(r) == "clean" for r in rs) == len(rs):
        k = (comp, bit)
        if k not in best or n > best[k]: best[k] = n
if not best:
    print("  none")
else:
    for k in sorted(best, key=lambda k: (CORD.get(k[0],9), ORDER.get(k[1],9))):
        comp, bit = k
        print(f"  {comp:<17}{bit:<13}{FAC.get(bit,'?'):<8}"
              f"all 6 placements invisible up to {best[k]:,} flips")
    print(f"\n  {len(best)} of 30 grid cells have an invisible regime.")
