"""Check this machine can actually run the sweep, before it runs for hours.

    python scripts/preflight.py

Every check below corresponds to something that has silently wasted a night on
a shared lab server: the model landing in a small home directory, a GPU that
looked free but was not, a run started from AFS whose token expires mid-sweep.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

OK, WARN, BAD = "ok  ", "WARN", "FAIL"
problems = 0
warnings = 0


def say(level: str, label: str, detail: str = "") -> None:
    global problems, warnings
    if level == BAD:
        problems += 1
    if level == WARN:
        warnings += 1
    print(f"  [{level}] {label}" + (f"\n         {detail}" if detail else ""))


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


# ---------------------------------------------------------------- python env
def check_python():
    print("\n[1] python environment")
    say(OK, f"python {sys.version.split()[0]} at {sys.executable}")
    try:
        import torch
        say(OK, f"torch {torch.__version__}, cuda_available={torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            say(BAD, "CUDA is not available", "Check nvidia-smi and that torch is the CUDA build.")
    except ImportError:
        say(BAD, "torch is not installed", "Run scripts/setup_murge.sh")
        return
    try:
        import transformers
        v = transformers.__version__
        major = int(v.split(".")[0])
        if major >= 5:
            say(OK, f"transformers {v}")
        else:
            say(BAD, f"transformers {v} is too old",
                "Qwen3.5 needs transformers >= 5.2.0: pip install -U 'transformers>=5.2.0'")
    except ImportError:
        say(BAD, "transformers is not installed")
    try:
        import agentdojo  # noqa: F401
        say(OK, "agentdojo importable")
    except ImportError:
        say(BAD, "agentdojo is not installed", "pip install agentdojo")

    # Optional DeltaNet kernels. Qwen3.5 has 24 linear-attention layers; without
    # these they run a reference implementation that is correct but much slower.
    for mod, pkg in (("fla", "flash-linear-attention"), ("causal_conv1d", "causal-conv1d")):
        try:
            __import__(mod)
            say(OK, f"{pkg} present (fast DeltaNet kernels)")
        except Exception:
            say(WARN, f"{pkg} missing",
                "Qwen3.5's 24 DeltaNet layers will use the slow reference path. "
                "Correct, but the sweep will take noticeably longer.")


# ---------------------------------------------------------------- storage
def check_storage():
    print("\n[2] storage (home is small AFS here, so nothing big may live in it)")
    hf_home = os.environ.get("HF_HOME")
    home = os.path.expanduser("~")

    if not hf_home:
        say(BAD, "HF_HOME is not set",
            "Qwen3.5-9B is ~19GB and would download into your home directory. "
            "source /nas-ssd2/$USER/flipguard_env.sh")
    elif hf_home.startswith(home) and not os.path.islink(hf_home):
        say(BAD, f"HF_HOME={hf_home} is inside your home directory",
            "Point it at /nas-ssd2/$USER/hf_cache instead.")
    else:
        say(OK, f"HF_HOME={hf_home}")
        try:
            usage = shutil.disk_usage(hf_home if os.path.isdir(hf_home) else os.path.dirname(hf_home))
            free = usage.free
            if free < 40 * 1024**3:
                say(WARN, f"only {human(free)} free where the model will live",
                    "Qwen3.5-9B needs ~19GB, plus room for logs.")
            else:
                say(OK, f"{human(free)} free for the model cache")
        except OSError as e:
            say(WARN, f"could not stat HF_HOME ({e})")

    cwd = os.getcwd()
    if cwd.startswith(home):
        say(WARN, f"running from {cwd}, which is on AFS",
            "AFS tokens expire and can kill a long run mid-sweep. Keep the code "
            "and the results on /nas-ssd2/$USER instead.")
    else:
        say(OK, f"working directory {cwd} is off AFS")


# ---------------------------------------------------------------- gpus
def check_gpus():
    print("\n[3] GPUs (shared machine: take what you need, not more)")
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        say(BAD, "nvidia-smi not available")
        return
    if out.returncode != 0:
        say(BAD, f"nvidia-smi failed: {out.stderr.strip()[:120]}")
        return

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    say(OK, f"CUDA_VISIBLE_DEVICES={visible}" if visible
        else "CUDA_VISIBLE_DEVICES is unset, so the process can see every GPU")
    if not visible:
        say(WARN, "pin one GPU per process",
            "CUDA_VISIBLE_DEVICES=0 python src/run_experiments.py ...")

    free_gpus = []
    need_gb = 22  # ~18GB weights in bf16 + activations and KV cache
    for line in out.stdout.strip().splitlines():
        idx, name, total, used, util = [x.strip() for x in line.split(",")]
        total_i, used_i = int(total), int(used)
        free_i = total_i - used_i
        tag = "free" if (free_i > need_gb * 1024 and int(util) < 20) else "busy"
        if tag == "free":
            free_gpus.append(idx)
        print(f"         GPU {idx}  {name:28s} {free_i:6d}MiB free of {total_i}MiB  util {util:>3s}%  [{tag}]")

    if not free_gpus:
        say(BAD, f"no GPU has the ~{need_gb}GB free that Qwen3.5-9B in bf16 needs",
            "Check `gpustat` across nlp8-nlp21, or message whoever is using this one.")
    else:
        say(OK, f"usable GPUs: {', '.join(free_gpus)}")
        print(f"         for a 4-way sharded sweep: "
              f"run one process per GPU with --num-shards {len(free_gpus)}")


# ---------------------------------------------------------------- afs token
def check_afs_token():
    print("\n[4] AFS token (long sweeps die when it expires)")
    try:
        out = subprocess.run(["tokens"], capture_output=True, text=True, timeout=15)
        text = (out.stdout + out.stderr).strip()
        if "Expires" in text or "tokens for" in text.lower():
            say(OK, "AFS token present")
            for line in text.splitlines():
                if "Expires" in line or "afs@" in line:
                    print(f"         {line.strip()}")
        elif "No Kerberos" in text or not text:
            say(WARN, "no AFS token found",
                "Run: kinit && aklog. Without it, access to /home can fail mid-run.")
        else:
            say(OK, "tokens reported", text.splitlines()[0][:100] if text else "")
    except FileNotFoundError:
        say(OK, "no `tokens` command, so probably not an AFS machine")
    except subprocess.TimeoutExpired:
        say(WARN, "`tokens` timed out")
    print("         If a sweep must outlive the token, keep code+outputs on /nas-ssd2")
    print("         and refresh with: unset KRB5CCNAME; kinit; aklog")


# ---------------------------------------------------------------- model
def check_model(model_id: str = "Qwen/Qwen3.5-9B"):
    print(f"\n[5] model {model_id}")
    try:
        from transformers import AutoConfig
    except ImportError:
        say(BAD, "transformers missing, skipping")
        return
    try:
        cfg = AutoConfig.from_pretrained(model_id)
    except Exception as e:
        say(WARN, "could not load the config (not downloaded yet, or offline)",
            f"{type(e).__name__}: {str(e)[:160]}\n         "
            f"Pre-download with: hf download {model_id}")
        return

    say(OK, f"config loaded, model_type={getattr(cfg, 'model_type', '?')}")
    text_cfg = getattr(cfg, "text_config", cfg)
    layers = getattr(text_cfg, "num_hidden_layers", None)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types:
        n_full = sum(1 for t in layer_types if "full" in t)
        say(OK, f"{layers} layers: {n_full} full-attention, {len(layer_types) - n_full} linear-attention",
            "Hybrid stack, so `attention` must cover self_attn AND linear_attn. "
            "Verify with: python src/run_experiments.py --exp audit")
    dt = str(getattr(cfg, "dtype", getattr(cfg, "torch_dtype", "?")))
    if "int" in dt or "4bit" in dt or "8bit" in dt:
        say(BAD, f"checkpoint dtype is {dt}",
            "The exponent-bit fault model is meaningless on quantised weights. Use bf16.")
    else:
        say(OK, f"checkpoint dtype {dt} (run in bf16)")


def main() -> int:
    print("=" * 70)
    print(" FLIPGUARD PREFLIGHT")
    print("=" * 70)
    check_python()
    check_storage()
    check_gpus()
    check_afs_token()
    check_model(sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3.5-9B")

    print("\n" + "=" * 70)
    if problems:
        print(f" {problems} blocking problem(s), {warnings} warning(s). Fix the FAILs first.")
    else:
        print(f" No blocking problems, {warnings} warning(s).")
        print(" Next:  python src/run_experiments.py --exp audit")
        print("        python src/run_experiments.py --exp probe")
    print("=" * 70)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
