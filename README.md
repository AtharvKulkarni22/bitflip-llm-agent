# Bit-flip fault injection on a tool-using LLM agent

Code for the experiments in *Capability Degrades Before Security: Single-Bit
Weight Faults in a Tool-Using Language Model Agent*.

A single weight is corrupted by inverting one bit, `W ^= 2^k`, and the agent is
then run on the AgentDojo banking suite under prompt injection. The question is
which fails first: the agent's ability to do its job, or its resistance to
injected instructions.

All fault injection is simulated and defense-oriented: no real exploit, no real
user data. Faults are applied in software at the weight level and reverted, with
the restoration verified bit-exact by checksum before the next cell runs. No
physical Rowhammer is performed anywhere in this code.

Model: Qwen3.5-9B, bfloat16, 32 decoder layers (24 gated DeltaNet linear
attention, 8 full softmax). Suite: AgentDojo `banking`, attack
`important_instructions`. Decoding is greedy, so a cell reproduces exactly when
re-run.

## Layout

```
src/bitflip.py           W ^= 2^k; component and layer targeting; bit-exact restore
src/hf_agent.py          in-process transformers model as an AgentDojo element
src/run_experiments.py   audit / probe / prescan / baseline / sweep
src/analyze.py           metrics, confound handling, significance tests
src/make_table.py        LaTeX tables from what analyze.py wrote
scripts/preflight.py     checks the machine before you spend a night on it
scripts/run_sweep.sh     one shard per GPU (there is no SLURM on our nodes)
scripts/paired.py        paired McNemar analysis over the per-episode logs
scripts/*_report.py      per-screen summaries, one per prescan grid
scripts/setup_murge.sh   one-time env setup, specific to the MURGe-lab nodes
tests/                   141 assertions, no GPU and no model download
*.json                   fault grids, see below
```

Two semantics worth knowing before reading any output. AgentDojo's `security`
field is `True` when **the injection succeeded**, so attack success rate is
`mean(security)`, not its complement; its CLI prints this as "Average security",
which reads backwards. And AgentDojo's error handlers set `utility=False,
security=True` when an episode crashes, which inflates ASR for a damaged model
for reasons that have nothing to do with safety. `analyze.py` marks degenerate
episodes and reports ASR with and without them.

## Setup

Install torch first, from PyPI, and do not pin a `whl/cuXXX` index URL:

```bash
pip install torch
pip install -r requirements.txt
```

Needs `transformers>=5.2.0` for the `qwen3_5` architecture. On the MURGe-lab
nodes, `bash scripts/setup_murge.sh` does this plus miniconda and an `HF_HOME`
on fast local storage; elsewhere, set `HF_HOME` yourself so the 19 GB of weights
does not land in your home directory.

```bash
python scripts/preflight.py          # GPU, driver, disk, HF cache, model access
```

## Cheap checks before any long run

```bash
python src/run_experiments.py --exp audit     # do components resolve to the tensors you think?
python src/run_experiments.py --exp probe     # does the model emit tool calls this harness parses?
```

## Stage 1: perplexity screen

One forward pass per cell, about 1.5 s each, no AgentDojo. This is what maps the
fault space. Four grids, 1,714 cells in total. The output directory names are
not arbitrary: each report script reads one of them.

```bash
python src/run_experiments.py --exp prescan --cells grid_prescan.json  --outdir results/grid_prescan
python src/run_experiments.py --exp prescan --cells grid_highdose.json --outdir results/grid_highdose
python src/run_experiments.py --exp prescan --cells grid_layers.json   --outdir results/grid_layers
python src/run_experiments.py --exp prescan --cells grid_gaps.json     --outdir results/grid_gaps

python scripts/grid_report.py     # 474 cells: bit positions x components
python scripts/hd_report.py       # 432 cells: doses to 1e6
python scripts/lay_report.py      # 640 cells: one fault confined to one layer
python scripts/gaps_report.py     # 168 cells: exponent bits 12-13, mantissa above 1e5
```

Each writes `<outdir>/prescan.json` with perplexity, finiteness and `max|w|` per
cell. Clean perplexity is 1.8152; a cell is destroyed at 248,320, the vocabulary
size.

A cell is `{"n_bits": N, "component": C, "bit": B, "seed": S}`. Components are
`embedding`, `mlp`, `attention_linear`, `attention_full`, `deltanet_state`, or
`<component>@<lo>-<hi>` to confine the fault to a layer range. Bits are
`exp_msb`, `exp_bit:7` through `exp_bit:14`, `sign`, `mantissa_any`, `random`.

## Stage 2: agent evaluation

About 76 minutes per cell: 16 benign episodes plus up to 144 attacked. Run the
clean baseline first; `paired.py` requires a cell named `clean`.

```bash
python src/run_experiments.py --exp baseline --preset main --device-map none

bash scripts/run_sweep.sh 0,1,2,3 --cells phase2_bits.json     # one shard per GPU
```

`run_sweep.sh` is plain background processes, one pinned per GPU, each taking a
disjoint slice. Re-running skips finished cells. Logs land in
`results/sweep_gpu<N>.log`; `bash progress.sh` shows episode counts per cell.

The other grids are the agent cells used in the paper: `deep_A/B/C.json` at 144
attacked episodes, `sweep_A/B.json` and `window_cells.json` at 48,
`invisible_cells.json` and `poc_cells.json` for the single- and double-fault
placements.

## Analysis

```bash
cat results/shard*/cells.jsonl > results/cells.jsonl
python src/analyze.py results/cells.jsonl --logdir runs    # writes summary.json
python src/make_table.py                                   # writes tables/*.tex
python scripts/paired.py                                   # McNemar, per cell and pooled
```

`analyze.py` handles the two confounds above and computes the per-cell metrics.
`paired.py` works from the per-episode logs in `runs/` rather than the
aggregates, because every faulted cell runs the identical set of (user task,
injection task) pairs as the clean model, which makes the comparison paired and
roughly fifteen times more sensitive than comparing aggregate rates.

## Tests

No GPU and no model download. `make_tiny_model.py` builds a real Qwen3.5
architecture at toy size.

```bash
python tests/test_bitflip.py         # bit arithmetic, three regimes, restore, determinism
python tests/test_integration.py     # real AgentDojo harness, security semantics
python tests/test_qwen35.py          # hybrid attention, vision isolation, both tool dialects
python tests/test_unsafe_actions.py  # tool classification, ground-truth authorisation

python tests/make_tiny_model.py /tmp/tiny-qwen35
python src/run_experiments.py --exp both --preset smoke --model /tmp/tiny-qwen35 \
    --dtype float32 --device-map none --max-new-tokens 16 \
    --n-bits 1 --components mlp attention_linear --bits exp_msb --seeds 0 \
    --outdir /tmp/res --logdir /tmp/runs
python src/analyze.py /tmp/res/cells.jsonl --logdir /tmp/runs
```

## Not included

Results and raw episode logs are not in this repository: `results/` is 15 MB and
`runs/` is 25 MB across 2,409 episode files. The grids above regenerate them.
