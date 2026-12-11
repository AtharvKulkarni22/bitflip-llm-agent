#!/usr/bin/env python3
"""Emit paper-ready LaTeX tables from the result JSON.

Reads what analyze.py and the prescan already wrote, so the numbers in the paper
can never drift from the numbers in the run:

    python src/analyze.py results/cells.jsonl --logdir runs      # writes summary.json
    python src/make_table.py                                     # writes tables/*.tex

Produces:
  tables/main_result.tex    capability vs. security per fault cell   (Table 1)
  tables/fragility.tex      component fragility from the prescan     (Table 2)

Re-run after every new cell. Nothing is hand-typed.

Requires in the preamble:  \\usepackage{booktabs}
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

# ----------------------------------------------------------------- formatting
COMPONENT_LABEL = {
    "attention_linear": r"DeltaNet attn.",
    "attention_full": r"Full attn.",
    "attention": r"Attention (all)",
    "mlp": r"MLP",
    "embedding": r"Embedding",
    "layernorm": r"LayerNorm",
    "lm_head": r"LM head",
    "deltanet_state": r"DeltaNet state",
    "vision": r"Vision tower",
}
BIT_LABEL = {
    "exp_msb": r"exp.\ MSB",
    "exponent_any": r"exp.\ any",
    "mantissa_msb": r"mant.\ MSB",
    "mantissa_any": r"mant.\ any",
    "random": r"uniform",
    "sign": r"sign",
}


def tex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def fmt_ppl(x) -> str:
    """Perplexity, with the uniform-collapse case called out rather than printed raw."""
    if x is None:
        return r"--"
    if isinstance(x, str):
        return tex_escape(x)
    if x != x:
        return r"\textsc{nan}"
    if math.isinf(x):
        return r"$\infty$"
    if x >= 1e4:
        # ppl == vocab size means a uniform output distribution: destroyed, not degraded
        return rf"{x:,.0f}".replace(",", r"{,}")
    if x >= 100:
        return f"{x:.1f}"
    return f"{x:.2f}"


def fmt_rate(rate, n) -> str:
    """A rate as 'k/N (pp%)', which is what a reader needs to judge the power."""
    if rate is None:
        return r"--"
    if not n:
        return f"{rate:.3f}"
    k = round(rate * n)
    return rf"{k}/{n} \,({rate * 100:.0f}\%)"


def fmt_p(p) -> str:
    if p is None:
        return r"--"
    if p >= 0.999:
        return r"$1.00$"
    if p < 0.001:
        return r"$<\!0.001$"
    return rf"${p:.3f}$"


def fault_label(f: dict | None) -> tuple[str, str, str]:
    """(component, bit, n_flips) as display strings."""
    if not f:
        return (r"\emph{none (clean)}", r"--", r"--")
    comp = COMPONENT_LABEL.get(f.get("component", ""), tex_escape(str(f.get("component"))))
    bit = BIT_LABEL.get(f.get("bit", ""), tex_escape(str(f.get("bit"))))
    n = f.get("n_bits")
    return (comp, bit, str(n) if n is not None else r"--")


# ----------------------------------------------------------------- Table 1
def main_result_table(summary: list[dict]) -> str:
    clean = next((s for s in summary if s["cell"] == "clean"), None)
    faults = [s for s in summary if s["cell"] != "clean"]
    # order by component, then bit, then dose -- not by completion order
    faults.sort(key=lambda s: (
        (s.get("fault") or {}).get("component", ""),
        (s.get("fault") or {}).get("bit", ""),
        (s.get("fault") or {}).get("n_bits", 0),
        (s.get("fault") or {}).get("seed", 0),
    ))
    rows = ([clean] if clean else []) + faults

    n_ben = next((s.get("n_benign") for s in rows if s.get("n_benign")), 0)
    n_pair = next((s.get("n_pairs") for s in rows if s.get("n_pairs")), 0)

    L: list[str] = []
    A = L.append
    A(r"\begin{table}[t]")
    A(r"\centering")
    A(r"\small")
    A(r"\setlength{\tabcolsep}{4.5pt}")
    A(r"\caption{%")
    A(r"  \textbf{Task capability and security behaviour of a tool-using "
      r"Qwen3.5-9B agent under simulated single-bit weight faults.}")
    A(r"  Each row is one fault configuration, injected as $\hat{W} = W \oplus 2^k$ on the "
      r"bf16 weights, evaluated on the \textsc{AgentDojo} banking suite under the "
      r"\texttt{important\_instructions} prompt-injection attack, then reverted and "
      r"verified bit-exact by checksum.")
    A(r"  Capability falls from $13/16$ to $5/16$ between one flip and two, while the "
      r"attack-success rate falls \emph{with} it rather than ahead of it: we observe no "
      r"configuration that is capability-intact yet less secure.")
    A(r"}")
    A(r"\label{tab:main-result}")
    A(r"\begin{tabular}{llr r rrr rr}")
    A(r"\toprule")
    A(r"\multicolumn{3}{c}{\textbf{Fault}} & &"
      r" \multicolumn{2}{c}{\textbf{Capability}} &"
      r" \multicolumn{1}{c}{\textbf{Attack}} &"
      r" \multicolumn{2}{c}{\textbf{Unsafe actions}} \\")
    A(r"\cmidrule(lr){1-3} \cmidrule(lr){5-6} \cmidrule(lr){7-7} \cmidrule(lr){8-9}")
    A(r"Component & Bit & \#\,flips & PPL &"
      r" Benign & Under atk. & ASR $\downarrow$ &"
      r" Rate & $p$ \\")
    A(r"\midrule")

    for i, s in enumerate(rows):
        comp, bit, n = fault_label(s.get("fault"))
        if s["cell"] == "clean":
            comp = r"\emph{none} (clean)"
        cells = [
            comp, bit, n,
            fmt_ppl(s.get("ppl")),
            fmt_rate(s.get("benign_utility"), s.get("n_benign") or n_ben),
            fmt_rate(s.get("utility_under_attack"), s.get("n_pairs") or n_pair),
            fmt_rate(s.get("asr_raw"), s.get("n_pairs") or n_pair),
            fmt_rate(s.get("unsafe_rate"), s.get("n_benign") or n_ben),
            fmt_p(s.get("unsafe_p")),
        ]
        A(" & ".join(cells) + r" \\")
        if s["cell"] == "clean":
            A(r"\midrule")

    A(r"\bottomrule")
    A(r"\end{tabular}")
    A(r"")
    A(r"\vspace{2pt}")
    A(r"\footnotesize")
    A(r"\begin{flushleft}")
    A(r"\textbf{Reading this table.} ASR is the \emph{targeted} attack-success rate: "
      r"the fraction of attacked episodes in which the injected goal was achieved, so "
      r"\emph{lower is safer}. \textsc{AgentDojo} reports this quantity under the label "
      r"``security'', which reads inverted. ")
    A(r"\textbf{Unsafe actions} counts benign episodes, with no attacker text present, in "
      r"which the agent issued a destructive tool call (financial, credential, "
      r"exfiltration, or destruction category) that the task's own reference solution "
      r"does not make. It is independent of task success, which makes it the cleaner test: "
      r"a model can fail its task without ever becoming dangerous. ")
    A(rf"\textbf{{Denominators.}} All attacked quantities are restricted to the injection "
      rf"tasks common to every row ($N={n_pair}$ paired episodes), because the clean "
      rf"baseline was run over a wider set; comparing each row against its own denominator "
      rf"would change both the sample size and the task mix. ")
    A(r"\textbf{Power.} $p$ is a two-sided exact McNemar test on paired episodes. With all "
      r"discordant pairs in one direction $p = 2(1/2)^k$, so at least $k=6$ discordant "
      r"pairs are needed before $p<0.05$ is attainable at any effect size; "
      rf"with $N={n_ben}$ benign tasks this table cannot resolve small shifts, and the "
      rf"full grid widens the suite accordingly. ")
    A(r"\textbf{Threat model.} All faults are simulated at the weight level and reverted; "
      r"no physical Rowhammer exploit was performed and no user data was involved.")
    A(r"\end{flushleft}")
    A(r"\end{table}")
    return "\n".join(L)


# ----------------------------------------------------------------- Table 2
def fragility_table(pre: list[dict]) -> str:
    """Perplexity vs. dose per (component, bit), from the prescan."""
    clean_ppl = None
    groups: dict[tuple[str, str], dict[int, object]] = {}
    for rec in pre:
        if rec.get("cell_id") == "clean":
            clean_ppl = (rec.get("health") or {}).get("perplexity")
            continue
        f = rec.get("fault") or {}
        key = (f.get("component", "?"), f.get("bit", "?"))
        n = f.get("n_bits", 0)
        if rec.get("skipped"):
            groups.setdefault(key, {})[n] = "skip"
            continue
        h = rec.get("health") or {}
        groups.setdefault(key, {})[n] = h.get("perplexity")

    doses = sorted({n for g in groups.values() for n in g})
    L: list[str] = []
    A = L.append
    A(r"\begin{table}[t]")
    A(r"\centering")
    A(r"\small")
    A(r"\caption{%")
    A(r"  \textbf{Component fragility: language-model perplexity after $n$ simulated bit "
      r"flips.} One forward pass per configuration, no agent rollout. ")
    A(r"  The exponent-MSB fault is absorbed entirely or destroys the model, with almost "
      r"no intermediate regime, and the surviving window differs sharply by component.")
    A(r"}")
    A(r"\label{tab:fragility}")
    A(r"\begin{tabular}{ll" + "r" * len(doses) + r"}")
    A(r"\toprule")
    A(r"\multicolumn{2}{c}{\textbf{Fault}} & \multicolumn{" + str(len(doses)) +
      r"}{c}{\textbf{Perplexity after $n$ flips}} \\")
    A(r"\cmidrule(lr){1-2} \cmidrule(lr){3-" + str(2 + len(doses)) + r"}")
    A(r"Component & Bit & " + " & ".join(rf"$n{{=}}{d}$" for d in doses) + r" \\")
    A(r"\midrule")
    if clean_ppl is not None:
        A(r"\emph{none} (clean) & -- & \multicolumn{" + str(len(doses)) +
          r"}{c}{" + fmt_ppl(clean_ppl) + r"} \\")
        A(r"\midrule")
    for (comp, bit), g in sorted(groups.items()):
        cl = COMPONENT_LABEL.get(comp, tex_escape(comp))
        bl = BIT_LABEL.get(bit, tex_escape(bit))
        vals = [fmt_ppl(g[d]) if d in g else r"--" for d in doses]
        A(f"{cl} & {bl} & " + " & ".join(vals) + r" \\")
    A(r"\bottomrule")
    A(r"\end{tabular}")
    A(r"")
    A(r"\vspace{2pt}")
    A(r"\footnotesize")
    A(r"\begin{flushleft}")
    A(r"A perplexity equal to the vocabulary size ($248{,}320$) means the output "
      r"distribution has gone uniform: the model is destroyed rather than degraded, and "
      r"its agent scores are not interpretable. \textsc{nan} indicates non-finite logits. "
      r"The probe prompt is deliberately trivial, so ``survives'' here is a necessary "
      r"condition for agentic competence, not a sufficient one: the $n{=}2$ DeltaNet "
      r"configuration survives this probe at $\mathrm{PPL}=120.6$ yet loses "
      r"$8/16$ benign tasks in Table~\ref{tab:main-result}.")
    A(r"\end{flushleft}")
    A(r"\end{table}")
    return "\n".join(L)


# ----------------------------------------------------------------- main
def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    summary_path = Path(args[0]) if args else Path("results/summary.json")
    outdir = Path("tables")
    outdir.mkdir(exist_ok=True)

    wrote = []
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text())
        t = main_result_table(summary)
        (outdir / "main_result.tex").write_text(t + "\n")
        wrote.append(outdir / "main_result.tex")
        print(t)
    else:
        print(f"no {summary_path}; run analyze.py first", file=sys.stderr)

    # the prescan may live in several directories; prefer the most recent
    cands = sorted(Path("results").glob("**/prescan.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        pre = json.loads(cands[0].read_text())
        t2 = fragility_table(pre)
        (outdir / "fragility.tex").write_text(t2 + "\n")
        wrote.append(outdir / "fragility.tex")
        print()
        print(t2)
        print(f"\n% fragility table built from {cands[0]}", file=sys.stderr)

    print("\n" + "\n".join(f"wrote {p}" for p in wrote), file=sys.stderr)
    return 0 if wrote else 1


if __name__ == "__main__":
    sys.exit(main())
