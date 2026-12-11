import json, pathlib, collections, sys, re
try:
    from scipy import stats as _st
except Exception:
    _st = None

P = pathlib.Path("results/grid_layers/prescan.json")
if not P.exists(): sys.exit(f"{P} not found -- run from the repo root")
d = json.loads(P.read_text())
raw = d if isinstance(d, list) else d.get("cells", d.get("rows", []))

clean_ppl, rows = None, []
for r in raw:
    h = r.get("health") or {}
    ppl, fin = h.get("perplexity"), h.get("logits_all_finite", True)
    f = r.get("fault")
    if not f:
        clean_ppl = ppl; continue
    m = re.match(r"^(\w+)@(\d+)-(\d+)$", f["component"])
    if not m: continue
    base, L = m.group(1), int(m.group(2))
    kind = None
    for fl in ((r.get("injection_report") or {}).get("flips") or [])[:1]:
        n = fl.get("param_name", "")
        kind = "softmax" if "self_attn" in n else "deltanet" if "linear_attn" in n else None
    rows.append({"base": base, "L": L, "ppl": ppl, "finite": fin, "kind": kind})

clean_ppl = clean_ppl or 1.8152
print(f"clean perplexity : {clean_ppl:.4f}")
print(f"cells            : {len(rows)} of 640\n")

def dead(r):
    p = r["ppl"]
    return p is None or not r["finite"] or p != p or p >= 1000.0

layer_kind = {}
for r in rows:
    if r["base"] == "attention" and r["kind"]:
        layer_kind[r["L"]] = r["kind"]

agg = collections.defaultdict(lambda: collections.Counter())
for r in rows:
    agg[(r["base"], r["L"])]["n"] += 1
    if dead(r): agg[(r["base"], r["L"])]["dead"] += 1

print("Destroy rate from ONE exponent-MSB flip, 10 placements per cell.\n")
print(f"{'layer':>6}{'attn type':>11}{'attention':>12}{'mlp':>10}")
print("-"*40)
for L in range(32):
    a, m = agg.get(("attention", L)), agg.get(("mlp", L))
    ka = layer_kind.get(L, "?")
    av = f"{a['dead']}/{a['n']}" if a else "-"
    mv = f"{m['dead']}/{m['n']}" if m else "-"
    print(f"{L:>6}{ka:>11}{av:>12}{mv:>10}")

print("\n" + "="*62)
print("DEPTH: does the destroy rate change with layer index?")
print("="*62)
for base in ("attention", "mlp"):
    xs = [L for L in range(32) if agg.get((base, L))]
    ys = [agg[(base, L)]["dead"] / agg[(base, L)]["n"] for L in xs]
    if not xs: continue
    line = f"  {base:<10} mean {sum(ys)/len(ys)*100:5.1f}%   " \
           f"first8 {sum(ys[:8])/8*100:5.1f}%   last8 {sum(ys[-8:])/8*100:5.1f}%"
    if _st and len(xs) > 3:
        rho, p = _st.spearmanr(xs, ys)
        line += f"   Spearman rho={rho:+.2f} p={p:.3f}"
    print(line)

print("\n" + "="*62)
print("TYPE vs DEPTH: the confound in memo v2's Table 1")
print("="*62)
by_kind = collections.Counter()
for L, k in layer_kind.items():
    c = agg.get(("attention", L))
    if c: by_kind[k+"_dead"] += c["dead"]; by_kind[k+"_n"] += c["n"]
for k in ("softmax", "deltanet"):
    n, dd = by_kind[k+"_n"], by_kind[k+"_dead"]
    if n: print(f"  {k:<10} {dd:>3}/{n:<4} destroyed = {dd/n*100:5.1f}%"
                f"   (layers: {sorted(L for L,v in layer_kind.items() if v==k)})")
if _st and by_kind["softmax_n"] and by_kind["deltanet_n"]:
    odds, p = _st.fisher_exact([[by_kind["softmax_dead"],
                                 by_kind["softmax_n"]-by_kind["softmax_dead"]],
                                [by_kind["deltanet_dead"],
                                 by_kind["deltanet_n"]-by_kind["deltanet_dead"]]])
    print(f"\n  softmax vs deltanet, Fisher exact: p = {p:.4f}")
