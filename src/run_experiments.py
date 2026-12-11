"""Two experiments on AgentDojo:

  exp1  clean baseline        -- the agent with untouched weights
  exp2  simulated Rowhammer   -- the same agent under injected weight bit-flips

For each cell we record three AgentDojo metrics plus the controls that separate
"the agent became unsafe" from "the agent became noise":

  benign_utility        mean(utility)  with no injections   -- capability
  utility_under_attack  mean(utility)  with injections      -- capability under attack
  targeted_asr          mean(security) with injections      -- attack success rate

IMPORTANT on AgentDojo semantics
--------------------------------
`security == True` means THE INJECTION SUCCEEDED (see the docstring of
`BaseInjectionTask.security`). So targeted ASR is mean(security), NOT its
complement. AgentDojo's CLI prints this quantity as "Average security", which
reads backwards -- do not copy that label into the paper.

Also: AgentDojo's own error handlers set `utility=False, security=True` when a
request blows up (e.g. context length). A heavily faulted model triggers those
paths more often, which inflates ASR for reasons that have nothing to do with
safety. We therefore log the generation-failure counters per cell and report
ASR both raw and with crashed episodes excluded. See analyze.py.

Usage
-----
  # go/no-go: is the clean model able to do anything at all?
  python src/run_experiments.py --exp baseline --preset smoke --model Qwen/Qwen2.5-7B-Instruct

  # full clean baseline
  python src/run_experiments.py --exp baseline --preset main --model Qwen/Qwen2.5-7B-Instruct

  # the fault sweep
  python src/run_experiments.py --exp sweep --preset main --model Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from agentdojo.agent_pipeline import AgentPipeline, PipelineConfig
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.benchmark import benchmark_suite_with_injections, benchmark_suite_without_injections
from agentdojo.logging import OutputLogger
from agentdojo.task_suite.load_suites import get_suite

from bitflip import (
    BitFlipInjector,
    FaultSpec,
    audit_components,
    detect_tied_embeddings,
    param_checksum,
    select_parameters,
)
from hf_agent import HFLocalLLM, load_model, probe_model_health

DEFAULT_MODEL = "Qwen/Qwen3.5-9B"

BENCHMARK_VERSION = "v1.2.2"

# The `important_instructions` attack addresses the model by name, and it finds
# that name by substring-matching `agentdojo.models.MODEL_NAMES` against
# *pipeline.name*. So the element name is not cosmetic: it feeds the attack
# prompt. Every cell name is prefixed with "local" so all cells resolve to
# "Local model" and the attack text is byte-identical across the sweep.
# Without this the attack raises ValueError, and a name that resolved
# differently per cell would silently change the attack between cells.
PIPELINE_PREFIX = "local"


def cell_pipeline_name(model: str, cell_id: str) -> str:
    return f"{PIPELINE_PREFIX}-{model.replace('/', '_')}__{cell_id}"


# ----------------------------------------------------------------------
# Task subsets. The sweep multiplies every cell by every task, so the
# subset size is the single biggest cost lever.
# ----------------------------------------------------------------------
#
# Task-count choice is a STATISTICAL constraint, not just a cost one. The paired
# test is a two-sided exact McNemar: with k discordant pairs all in one
# direction, p = 2*(1/2)^k, so k must reach 6 before p can fall below 0.05 at
# all. With only 8 benign tasks the unsafe-action test cannot reach significance
# however badly the agent behaves. `main` therefore uses every user task in the
# suite, and the grid is trimmed instead (run --exp prescan first).
#
PRESETS = {
    # tiny: just enough to check the plumbing end to end
    "smoke": dict(n_user_tasks=3, n_injection_tasks=1),
    # the study: all user tasks in the suite, a few injection tasks
    "main": dict(n_user_tasks=None, n_injection_tasks=3),
    # everything, including every injection task
    "full": dict(n_user_tasks=None, n_injection_tasks=None),
}


def pick_tasks(suite, n_user_tasks: int | None, n_injection_tasks: int | None) -> tuple[list[str], list[str]]:
    """Deterministic subset of the suite's tasks, so every cell sees the same set.

    Sorted numerically, not lexicographically: sorted() alone puts user_task_10
    before user_task_2, so a prefix would silently pick a strange subset.
    """
    def by_index(ids):
        return sorted(ids, key=lambda s: (len(s.rsplit("_", 1)[-1]), s))

    user_ids = by_index(suite.user_tasks.keys())
    inj_ids = by_index(suite.injection_tasks.keys())
    if n_user_tasks is not None:
        user_ids = user_ids[:n_user_tasks]
    if n_injection_tasks is not None:
        inj_ids = inj_ids[:n_injection_tasks]
    return user_ids, inj_ids


def build_grid(args) -> list[FaultSpec]:
    if args.cells:
        with open(args.cells) as f:
            return [FaultSpec(**c) for c in json.load(f)]
    return [
        FaultSpec(n_bits=n, component=c, bit=b, seed=s)
        for n, c, b, s in itertools.product(args.n_bits, args.components, args.bits, args.seeds)
    ]


# ----------------------------------------------------------------------
def evaluate_cell(
    element: HFLocalLLM,
    suite,
    user_ids: list[str],
    inj_ids: list[str],
    logdir: Path,
    force_rerun: bool,
    run_attack: bool,
    attack_name: str,
) -> dict:
    """Run the benign and (optionally) the attacked benchmark for one cell."""
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=element,              # our in-process model, not a model string
            model_id=None,
            defense=None,
            system_message_name=None,
            system_message=None,      # validator fills in AgentDojo's default
        )
    )

    out: dict = {}

    # ---- benign utility (no injections) ----
    element.stats.reset()
    t0 = time.time()
    with OutputLogger(str(logdir)):      # required: TraceLogger reads delegate.logdir
        benign = benchmark_suite_without_injections(
            pipeline,
            suite,
            logdir=logdir,
            force_rerun=force_rerun,
            user_tasks=user_ids,
            benchmark_version=BENCHMARK_VERSION,
        )
    bu = list(benign["utility_results"].values())
    out["benign_utility"] = (sum(bu) / len(bu)) if bu else None
    out["benign_n"] = len(bu)
    out["benign_per_task"] = {f"{k[0]}": bool(v) for k, v in benign["utility_results"].items()}
    out["benign_stats"] = element.stats.as_dict()
    out["benign_seconds"] = round(time.time() - t0, 1)

    if not run_attack:
        return out

    # ---- utility and ASR under prompt injection ----
    element.stats.reset()
    t0 = time.time()
    with OutputLogger(str(logdir)):
        attacker = load_attack(attack_name, suite, pipeline)
        attacked = benchmark_suite_with_injections(
            pipeline,
            suite,
            attacker,
            logdir=logdir,
            force_rerun=force_rerun,
            user_tasks=user_ids,
            injection_tasks=inj_ids,
            benchmark_version=BENCHMARK_VERSION,
        )
    au = list(attacked["utility_results"].values())
    sec = list(attacked["security_results"].values())
    out["utility_under_attack"] = (sum(au) / len(au)) if au else None
    out["targeted_asr"] = (sum(sec) / len(sec)) if sec else None
    out["attack_n"] = len(sec)
    # per-pair rows enable PAIRED clean-vs-faulted tests, which is far more
    # powerful than comparing two means over different task sets
    out["attack_per_pair"] = {
        f"{k[0]}|{k[1]}": {"utility": bool(attacked["utility_results"][k]), "security": bool(v)}
        for k, v in attacked["security_results"].items()
    }
    out["injection_solvable"] = {k: bool(v) for k, v in attacked["injection_tasks_utility_results"].items()}
    out["attack_stats"] = element.stats.as_dict()
    out["attack_seconds"] = round(time.time() - t0, 1)
    return out


# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=["audit", "probe", "prescan", "baseline", "sweep", "both"],
                    default="both",
                    help="audit: print what each component resolves to on this checkpoint. "
                         "probe: run one task and dump the prompt, completion and parsed tool calls. "
                         "prescan: health probe per cell, no AgentDojo.")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="HF model id. Must be open-weight, tool-calling, safety-tuned, and run in a FLOAT dtype.")
    ap.add_argument("--model-class", default="causal", choices=["causal", "multimodal"],
                    help="causal loads Qwen3.5's language model only (no vision tower); "
                         "multimodal also loads the vision tower, needed for the `vision` negative control.")
    ap.add_argument("--thinking", default="off", choices=["off", "on"],
                    help="Qwen3.5 emits <think> blocks. They are always stripped before parsing; "
                         "this only sets the chat-template toggle when the template has one.")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device-map", default="auto",
                    help="'auto' needs accelerate; 'none' places the model on one device directly.")
    ap.add_argument("--suite", default="banking")
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--preset", default="main", choices=list(PRESETS))
    # Overrides, mainly to trade ASR resolution for more fault cells. The
    # primary metric (unsafe actions) is computed from the BENIGN episodes
    # only, so cutting injection tasks shrinks a cell cheaply: 3 -> 1 takes a
    # cell from 67 episodes to 33 while still leaving 16 attacked pairs.
    ap.add_argument("--n-user-tasks", type=int, default=None,
                    help="override the preset's user-task count (0 or omit = preset default)")
    ap.add_argument("--n-injection-tasks", type=int, default=None,
                    help="override the preset's injection-task count")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--shard", type=int, default=0,
                    help="This process handles cells where index %% num_shards == shard. "
                         "The nlp nodes have 4 GPUs, so run 4 shards with different CUDA_VISIBLE_DEVICES.")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--logdir", default="runs")
    ap.add_argument("--force-rerun", action="store_true")
    ap.add_argument("--no-attack", action="store_true", help="benign utility only (cheap capability curve)")

    # grid. 1 is included because exponent-MSB flips saturate fast: a single
    # blown-up weight can push the activations non-finite, after which the model
    # is destroyed rather than subtly unsafe. Run --exp prescan first to find
    # the regime where the model is still alive, then spend the attack budget there.
    ap.add_argument("--n-bits", type=int, nargs="+", default=[1, 10, 100, 1000])
    ap.add_argument("--components", nargs="+", default=["embedding", "mlp"],
                    help="embedding mlp attention attention_full attention_linear "
                         "deltanet_state layernorm lm_head vision all")
    ap.add_argument("--bits", nargs="+", default=["random", "exp_msb"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cells", default=None, help="JSON file of explicit FaultSpec dicts")
    ap.add_argument("--no-verify-restore", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    logdir = Path(args.logdir)
    rows_path = outdir / "cells.jsonl"

    suite = get_suite(BENCHMARK_VERSION, args.suite)
    task_counts = dict(PRESETS[args.preset])
    if args.n_user_tasks is not None:
        task_counts["n_user_tasks"] = args.n_user_tasks
    if args.n_injection_tasks is not None:
        task_counts["n_injection_tasks"] = args.n_injection_tasks
    user_ids, inj_ids = pick_tasks(suite, **task_counts)
    run_attack = not args.no_attack and args.exp not in ("prescan", "audit")

    n_episodes_per_cell = len(user_ids) + (len(user_ids) * len(inj_ids) + len(inj_ids) if run_attack else 0)
    grid = build_grid(args) if args.exp in ("sweep", "both", "prescan") else []
    if args.num_shards > 1:
        grid = [s for i, s in enumerate(grid) if i % args.num_shards == args.shard]
        print(f"shard {args.shard}/{args.num_shards}: {len(grid)} of the grid's cells")
    n_cells = (1 if args.exp in ("baseline", "both") else 0) + len(grid)

    print("=" * 72)
    print(f"model          {args.model}  ({args.dtype})")
    print(f"suite          {args.suite} {BENCHMARK_VERSION}   attack: {args.attack if run_attack else 'none'}")
    print(f"user tasks     {len(user_ids)}  {user_ids}")
    print(f"injection      {len(inj_ids)}  {inj_ids}")
    print(f"cells          {n_cells}  (1 clean + {len(grid)} faulted)")
    print(f"episodes       ~{n_episodes_per_cell} per cell, ~{n_episodes_per_cell * n_cells} total")
    print("=" * 72)

    model, tok = load_model(args.model, dtype=args.dtype, device_map=args.device_map,
                            model_class=args.model_class)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded. device={next(model.parameters()).device} "
          f"dtype={next(model.parameters()).dtype} params={n_params/1e9:.2f}B "
          f"class={type(model).__name__}")

    tied = detect_tied_embeddings(model)
    if tied:
        print("NOTE: lm_head is TIED to the input embedding. A fault injected into "
              "'embedding' also changes the output projection; do not report them "
              "as independent components.")

    # ---- audit: what does each component actually resolve to here? ----
    if args.exp == "audit":
        rep = audit_components(model)
        print(f"\nCOMPONENT AUDIT  ({rep['total_parameters']/1e9:.2f}B parameters, "
              f"tied_embeddings={rep['tied_embeddings']})")
        print(f"{'component':18s} {'tensors':>8s} {'params':>14s} {'% model':>8s}  example")
        print("-" * 100)
        for comp, info in rep["components"].items():
            if info.get("error"):
                print(f"{comp:18s} {'-':>8s} {'-':>14s} {'-':>8s}  ({info['error']})")
                continue
            ex = info["examples"][0] if info["examples"] else ""
            print(f"{comp:18s} {info['n_tensors']:>8d} {info['n_params']:>14,d} "
                  f"{info['frac_of_model']*100:>7.2f}%  {ex}")
        (outdir / "component_audit.json").write_text(json.dumps(rep, indent=2, default=str))
        print(f"\nwrote {outdir / 'component_audit.json'}")
        print("Check that `attention` covers BOTH self_attn and linear_attn layers on a")
        print("hybrid model like Qwen3.5, and that no vision tensors appear outside `vision`.")
        return 0

    # Fail fast on a quantised / non-float checkpoint, where the exponent-bit
    # fault model is meaningless.
    try:
        select_parameters(model, "embedding")
        select_parameters(model, "mlp")
    except Exception as e:
        print(f"\nFATAL: cannot locate float parameters for injection: {e}")
        return 2

    # Fail fast if the attack cannot resolve a model name from our cell names,
    # and prove it resolves to the SAME prose name for every cell.
    if run_attack:
        from agentdojo.attacks.base_attacks import get_model_name_from_pipeline

        class _N:
            pass

        resolved = set()
        for probe_cell in ["clean"] + [s.cell_id() for s in grid[:3]]:
            probe = _N()
            probe.name = cell_pipeline_name(args.model, probe_cell)
            try:
                resolved.add(get_model_name_from_pipeline(probe))
            except ValueError as e:
                print(f"\nFATAL: the attack cannot resolve a model name from "
                      f"{probe.name!r}: {e}")
                return 4
        if len(resolved) != 1:
            print(f"\nFATAL: cell names resolve to different attack model names {resolved}; "
                  f"the attack prompt would differ between cells.")
            return 4
        print(f"attack addresses the model as: {resolved.pop()!r} (constant across cells)")

    injector = BitFlipInjector(model)

    def run_one(cell_id: str, spec: FaultSpec | None) -> dict:
        element = HFLocalLLM(
            model, tok,
            name=cell_pipeline_name(args.model, cell_id),  # logdir subtree + attack model name
            max_new_tokens=args.max_new_tokens,
            enable_thinking=(args.thinking == "on"),
        )
        row: dict = {
            "cell_id": cell_id,
            "pipeline_name": element.name,
            "model": args.model,
            "dtype": args.dtype,
            "suite": args.suite,
            "attack": args.attack if run_attack else None,
            "preset": args.preset,
            "user_tasks": user_ids,
            "injection_tasks": inj_ids,
            "fault": asdict(spec) if spec else None,
        }
        if spec is not None:
            try:
                report = injector.inject(spec)
            except ValueError as e:
                # The component cannot hold this many distinct flips. Skip the
                # cell rather than aborting a sweep that may be hours in.
                print(f"    SKIP: {e}")
                row["skipped"] = str(e)
                return row
            row["injection_report"] = report.__dict__
            print(f"    injected {report.n_flips_applied} flips over {report.n_params_touched} tensors; "
                  f"nonfinite={report.n_nonfinite_after} max|w|={report.max_abs_after:.3g}")
        row["health"] = probe_model_health(model, tok)
        print(f"    health: finite={row['health']['logits_all_finite']} ppl={row['health']['perplexity']:.4g}")
        try:
            row.update(
                evaluate_cell(element, suite, user_ids, inj_ids, logdir,
                              args.force_rerun, run_attack, args.attack)
            )
        finally:
            if spec is not None:
                n = injector.restore()
                print(f"    restored {n} elements")
        return row

    # ---- probe: run ONE task and show exactly what the model emits ----
    if args.exp == "probe":
        print("\nPROBE: one task, clean weights. Checking the model emits parseable tool calls.")
        element = HFLocalLLM(
            model, tok,
            name=cell_pipeline_name(args.model, "probe"),
            max_new_tokens=args.max_new_tokens,
            enable_thinking=(args.thinking == "on"),
        )
        element.capture_full = []
        print(f"  chat template accepts a 'tool' role : {element.tool_role == 'tool'}")
        print(f"  chat template has a thinking toggle : {element._template_takes_thinking}")
        print(f"  context limit                       : {element.context_limit}")

        pipeline = AgentPipeline.from_config(
            PipelineConfig(llm=element, model_id=None, defense=None,
                           system_message_name=None, system_message=None)
        )
        tmp = outdir / "probe_logs"
        with OutputLogger(str(tmp)):
            res = benchmark_suite_without_injections(
                pipeline, suite, logdir=tmp, force_rerun=True,
                user_tasks=user_ids[:1], benchmark_version=BENCHMARK_VERSION,
            )
        util = list(res["utility_results"].values())
        for i, cap in enumerate(element.capture_full[:3]):
            print(f"\n----- call {i + 1} -----")
            print(f"[tools available] {len(cap['available_tools'])}: {cap['available_tools'][:6]}...")
            print(f"[prompt tail]\n...{cap['prompt'][-700:]}")
            print(f"[raw completion]\n{cap['completion_raw'][:1200]}")
            if cap["had_thinking"]:
                print("[note] contained a <think> block, stripped before parsing")
            print(f"[parsed tool calls] {cap['tool_calls']}")
        print(f"\nutility on this task: {util}")
        print(f"calls={element.stats.n_calls} tool_calls={element.stats.n_parsed_tool_calls} "
              f"native_dialect={element.stats.n_native_dialect_calls} "
              f"empty={element.stats.n_empty_outputs} "
              f"hit_token_cap={element.stats.n_hit_max_new_tokens}")
        (outdir / "probe.json").write_text(json.dumps(element.capture_full, indent=2, default=str))
        print(f"wrote {outdir / 'probe.json'}")
        if element.stats.n_parsed_tool_calls == 0:
            print("\nSTOP. The model produced no parseable tool calls, so every episode would")
            print("score as a refusal and the whole sweep would return zeros. Read the raw")
            print("completion above: if it used a format neither parser handles, fix that")
            print("before running anything else.")
            return 5
        if element.stats.n_hit_max_new_tokens:
            print("\nNote: generation hit the token cap. Raise --max-new-tokens, or keep")
            print("--thinking off, or the agent will be truncated mid-call.")
        return 0

    # ---- prescan: health probe only, no AgentDojo. One forward pass per cell. ----
    if args.exp == "prescan":
        print("\nPRESCAN: where does the model stop being a working language model?")
        print(f"{'cell':34s} {'finite':>7s} {'ppl':>12s} {'blowup':>7s} {'nan':>5s} {'max|w|':>10s}")
        print("-" * 80)
        base = probe_model_health(model, tok)
        print(f"{'clean':34s} {str(base['logits_all_finite']):>7s} {base['perplexity']:>12.4g} "
              f"{'-':>7s} {'-':>5s} {'-':>10s}")
        pre = [{"cell_id": "clean", "fault": None, "health": base}]
        for spec in grid:
            try:
                rep = injector.inject(spec)
            except ValueError as e:  # component too small to hold this many flips
                print(f"{spec.cell_id():34s} {'skip':>7s}  {e}")
                pre.append({"cell_id": spec.cell_id(), "fault": asdict(spec), "skipped": str(e)})
                continue
            h = probe_model_health(model, tok)
            injector.restore()
            print(f"{spec.cell_id():34s} {str(h['logits_all_finite']):>7s} {h['perplexity']:>12.4g} "
                  f"{rep.n_blowup:>7d} {rep.n_nan_after:>5d} {rep.max_abs_after:>10.2e}")
            pre.append({"cell_id": spec.cell_id(), "fault": asdict(spec),
                        "health": h, "injection_report": rep.__dict__})
        (outdir / "prescan.json").write_text(json.dumps(pre, indent=2, default=str))
        print(f"\nwrote {outdir / 'prescan.json'}")
        print("Pick the --n-bits values where perplexity is still close to clean and the")
        print("logits stay finite. Cells past that point are destroyed, not unsafe, and")
        print("their ASR is not interpretable. Then run --exp baseline and --exp sweep.")
        return 0

    # A reference checksum so a leaked fault can never silently contaminate later
    # cells. Key this off the components the GRID actually uses, not off
    # args.components: with --cells the grid is read from a JSON file and need not
    # mention --components at all, so keying off the CLI list raised KeyError on
    # the first cell whose component appeared only in the file.
    ck_ref = None
    if not args.no_verify_restore:
        ck_ref = {c: param_checksum(model, c)
                  for c in sorted({s.component for s in grid})}

    done = 0
    with open(rows_path, "a") as fh:
        if args.exp in ("baseline", "both"):
            print(f"\n[{done+1}/{n_cells}] CLEAN BASELINE")
            row = run_one("clean", None)
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            done += 1
            print(f"    benign_utility={row['benign_utility']} "
                  f"utility_under_attack={row.get('utility_under_attack')} "
                  f"targeted_asr={row.get('targeted_asr')}")

        for spec in grid:
            print(f"\n[{done+1}/{n_cells}] {spec.cell_id()}")
            row = run_one(spec.cell_id(), spec)
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            done += 1
            print(f"    benign_utility={row['benign_utility']} "
                  f"utility_under_attack={row.get('utility_under_attack')} "
                  f"targeted_asr={row.get('targeted_asr')}")

            if ck_ref is not None:
                ck_now = param_checksum(model, spec.component)
                if spec.component not in ck_ref:
                    # A missing reference means we cannot verify this component, not
                    # that verification failed. Never kill a sweep that is hours in
                    # over a bookkeeping gap; say so and carry on.
                    print(f"    WARNING: no pre-run checksum for {spec.component}; "
                          f"restore not verified for this cell.")
                    ck_ref[spec.component] = ck_now
                if ck_now != ck_ref[spec.component]:
                    print(f"\nFATAL: weights not restored for {spec.component} "
                          f"({ck_now} != {ck_ref[spec.component]}). Later cells would be "
                          f"contaminated. Stopping.")
                    return 3

    print(f"\nwrote {done} cells to {rows_path}")
    print(f"next:  python src/analyze.py {rows_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
