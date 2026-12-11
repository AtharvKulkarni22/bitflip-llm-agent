import time, re, pathlib

CELLS = [f"n100000_attention_linear_exp_bit:10_s{s}" for s in range(4)]
PER   = 67                      # 16 benign + 48 attacked + 3 solvability
TOTAL = len(CELLS) * PER
RUNS  = pathlib.Path("runs")
LOG   = pathlib.Path("results/phase2_bits/p2.log")
TAG   = "local-Qwen_Qwen3.5-9B__"

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

def counts():
    return {c: (sum(1 for _ in (RUNS/(TAG+c)/"banking").rglob("*.json"))
                if (RUNS/(TAG+c)/"banking").exists() else 0) for c in CELLS}

def current():
    if not LOG.exists(): return "(waiting)", 0
    m = re.findall(r"^\[(\d+)/(\d+)\]\s+(\S+)", LOG.read_text(errors="replace"), re.M)
    return (m[-1][2], int(m[-1][0])) if m else ("(loading model)", 0)

start = time.time()
base  = sum(counts().values())          # episodes already done before watching
bar = tqdm(total=TOTAL, initial=base, unit="ep", dynamic_ncols=True,
           bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]") if tqdm else None
seen = base
try:
    while True:
        c = counts(); done = sum(c.values())
        cell, idx = current()
        ndone = sum(1 for v in c.values() if v >= PER)
        if bar:
            bar.update(done - seen)
            bar.set_description(f"cell {idx}/4 ({ndone} complete)")
        else:
            el = (time.time()-start)/60
            r  = (done-base)/el if el > 0 else 0
            eta = (TOTAL-done)/r/60 if r > 0 else float("inf")
            print(f"\r{done:>4}/{TOTAL} ep | cell {idx}/4 | {ndone} done | "
                  f"{r:.2f} ep/min | ETA {eta:4.1f} h   ", end="", flush=True)
        seen = done
        if done >= TOTAL:
            print("\nall 4 cells complete"); break
        time.sleep(20)
except KeyboardInterrupt:
    if bar: bar.close()
    print("\nstopped watching; the run continues in tmux")
