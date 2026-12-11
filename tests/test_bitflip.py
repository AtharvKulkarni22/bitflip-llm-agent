"""Unit tests for the bit-flip injector.

Run:  python -I tests/test_bitflip.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
import torch.nn as nn

from bitflip import (
    BIT_LAYOUTS,
    BitFlipInjector,
    _bit_pool,
    FaultSpec,
    layout_for,
    param_checksum,
    select_parameters,
    signed_mask,
    flip_bits_in_tensor_,
)

PASS, FAIL = 0, 0


def check(cond, label, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok    {label}")
    else:
        FAIL += 1
        print(f"  FAIL  {label}  {detail}")


# ---------------------------------------------------------------- masks
def test_signed_mask():
    print("\n[1] signed_mask wraps correctly for the overflow cases")
    check(signed_mask(0, 16) == 1, "bit 0 / int16 -> 1")
    check(signed_mask(14, 16) == 16384, "bit 14 / int16 -> 16384")
    check(signed_mask(15, 16) == -32768, "bit 15 / int16 -> -32768 (would overflow as +32768)")
    check(signed_mask(30, 32) == 2**30, "bit 30 / int32 -> 2^30")
    check(signed_mask(31, 32) == -(2**31), "bit 31 / int32 -> -2^31 (would overflow)")
    # the masks must be usable as int16/int32 tensors without error
    try:
        torch.tensor([signed_mask(15, 16)], dtype=torch.int16)
        torch.tensor([signed_mask(31, 32)], dtype=torch.int32)
        check(True, "masks are representable in their int dtype")
    except Exception as e:  # pragma: no cover
        check(False, "masks are representable in their int dtype", repr(e))


# ---------------------------------------------------------------- exponent MSB factor
def test_exp_msb_factor():
    print("\n[2] exponent-MSB flip scales the value by exactly the documented factor")
    expected = {torch.float32: 2.0**128, torch.bfloat16: 2.0**128, torch.float16: 2.0**16}
    for dtype, want in expected.items():
        lay = layout_for(dtype)
        check(
            lay.exp_msb_factor == want,
            f"{str(dtype):16s} factor == 2**{int(want).bit_length()-1}",
            f"got {lay.exp_msb_factor:g} want {want:g}",
        )

    # Empirical, on a weight small enough that the exponent MSB is 0, which is
    # the regime essentially all real LLM weights live in.
    print("\n    empirical ratio for a typical LLM-scale weight (0.02), MSB 0 -> 1:")
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        lay = layout_for(dtype)
        t = torch.tensor([0.02], dtype=dtype)
        before = float(t[0])
        _, _, a = flip_bits_in_tensor_(t, torch.tensor([0]), torch.tensor([lay.exp_hi]))
        after = float(a[0])
        ratio = after / before
        print(f"      {str(dtype):16s} {before:.4g} -> {after:<14.6g} ratio={ratio:.6g}")
        check(
            abs(ratio / lay.exp_msb_factor - 1.0) < 1e-3,
            f"{str(dtype):16s} ratio == documented factor",
            f"got {ratio:.6g} want {lay.exp_msb_factor:.6g}",
        )


def test_exp_msb_three_regimes():
    print("\n[2b] the exponent-MSB flip has THREE regimes, not one")
    # Depends on whether the bit is currently 0 or 1, i.e. on |w|.
    cases = [
        (0.02, "blowup"),   # MSB 0 -> 1
        (0.5, "blowup"),    # MSB 0 -> 1
        (1.5, "nonfinite"), # biased exp 127 -> 255 = all ones -> NaN/Inf
        (6.29, "collapse"), # MSB already 1 -> 0
        (100.0, "collapse"),
    ]
    lay = layout_for(torch.float32)
    for w, want in cases:
        t = torch.tensor([w], dtype=torch.float32)
        flip_bits_in_tensor_(t, torch.tensor([0]), torch.tensor([lay.exp_hi]))
        a = float(t[0])
        if a != a or abs(a) == float("inf"):
            got = "nonfinite"
        elif abs(a) > abs(w):
            got = "blowup"
        else:
            got = "collapse"
        check(got == want, f"w={w:<7g} -> {got:10s} (expected {want})", f"value {a:.6g}")


def test_mantissa_any_is_the_graded_knob():
    print("\n[2c] mantissa_any is the only pool where n_bits is a real dose")
    # Why this matters for the experiment, not just the code: with bit='random'
    # the pool includes the exponent, so ONE unlucky high-exponent hit rescales a
    # weight by ~1e38 and dominates the cell no matter how many other flips land.
    # The prescan showed exactly that -- mlp n=20 and n=30 reported identical
    # blowup=1 and max|w|=5.5e36 -- so n_bits was not actually the dose.
    for dt in (torch.bfloat16, torch.float32):
        lay = layout_for(dt)
        pool = _bit_pool("mantissa_any", lay)
        check(all(lay.man_lo <= p <= lay.man_hi for p in pool),
              f"{dt}: pool stays inside the mantissa field", str(pool))
        check(lay.sign not in pool and lay.exp_hi not in pool,
              f"{dt}: pool excludes the sign and exponent MSB")
        check(len(pool) == lay.man_hi - lay.man_lo + 1,
              f"{dt}: pool is the whole mantissa ({len(pool)} bits)")

    lay = layout_for(torch.bfloat16)
    worst_man, worst_rand, man_nonfinite = 1.0, 1.0, False
    for w in (0.003, 0.02, 0.4, 1.3, 3.7, 25.0):
        for name, pool in (("man", _bit_pool("mantissa_any", lay)),
                           ("rand", _bit_pool("random", lay))):
            for p in pool:
                t = torch.tensor([w], dtype=torch.bfloat16)
                flip_bits_in_tensor_(t, torch.tensor([0]), torch.tensor([p]))
                a = float(t[0])
                if a != a or abs(a) == float("inf"):
                    if name == "man":
                        man_nonfinite = True
                    continue
                r = max(abs(a / w), abs(w / a) if a else 1.0)
                if name == "man":
                    worst_man = max(worst_man, r)
                else:
                    worst_rand = max(worst_rand, r)

    check(not man_nonfinite, "no mantissa flip can ever produce NaN or Inf")
    check(worst_man < 2.0,
          f"worst mantissa perturbation is bounded ({worst_man:.3f}x < 2x)")
    check(worst_rand > 1e30,
          f"whereas bit='random' reaches {worst_rand:.3g}x, so one flip dominates")


def test_paper_example():
    print("\n[3] locating the bit behind the paper's 6.29 -> 412,000 example")
    # 412000 / 6.29 = 65501 ~= 2**16. In fp32 the exponent field of 6.29 is
    # 0b10000001 (biased 129), so its MSB is ALREADY 1 and flipping it collapses
    # the weight. Adding 16 to the exponent needs the weight-16 bit, which is
    # exponent bit index 4, i.e. absolute bit 23 + 4 = 27.
    lay = layout_for(torch.float32)
    target_bit = lay.exp_lo + 4
    check(target_bit == 27, "the weight-16 exponent bit is fp32 bit 27", f"got {target_bit}")

    t = torch.tensor([6.29], dtype=torch.float32)
    flip_bits_in_tensor_(t, torch.tensor([0]), torch.tensor([target_bit]))
    after = float(t[0])
    print(f"      flipping fp32 bit 27 of 6.29 gives {after:.6g}  (ratio {after/6.29:.0f})")
    check(abs(after - 412221) < 5, "fp32 bit 27 reproduces 412,221", f"got {after:.6g}")

    # And the MSB flip of 6.29 does the opposite, which is why quoting the
    # 2**128 figure alongside this example is inconsistent.
    t2 = torch.tensor([6.29], dtype=torch.float32)
    flip_bits_in_tensor_(t2, torch.tensor([0]), torch.tensor([lay.exp_hi]))
    msb_after = float(t2[0])
    print(f"      flipping the MSB (bit 30) of 6.29 instead gives {msb_after:.6g}")
    check(msb_after < 6.29, "the MSB flip of 6.29 collapses it rather than growing it")


# ---------------------------------------------------------------- locality
def test_only_targets_change():
    print("\n[4] a flip changes the targeted element and nothing else")
    torch.manual_seed(0)
    t = torch.randn(1000, dtype=torch.float32)
    ref = t.clone()
    idx = torch.tensor([137])
    bits = torch.tensor([layout_for(torch.float32).exp_hi])
    flip_bits_in_tensor_(t, idx, bits)

    changed = (t != ref) & ~(torch.isnan(t) & torch.isnan(ref))
    check(int(changed.sum()) == 1, "exactly one element changed", f"got {int(changed.sum())}")
    check(bool(changed[137]), "the changed element is the targeted one")
    others = torch.cat([ref[:137], ref[138:]])
    got = torch.cat([t[:137], t[138:]])
    check(torch.equal(others, got), "all other elements bit-identical")


def test_xor_is_involution():
    print("\n[5] flipping the same bit twice returns the original bits exactly")
    torch.manual_seed(1)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        t = torch.randn(256, dtype=dtype)
        lay = layout_for(dtype)
        orig_bits = t.view(lay.int_dtype).clone()
        idx = torch.arange(0, 256, 7)
        bits = torch.full((idx.numel(),), lay.exp_hi)
        flip_bits_in_tensor_(t, idx, bits)
        flip_bits_in_tensor_(t, idx, bits)
        check(
            torch.equal(t.view(lay.int_dtype), orig_bits),
            f"{str(dtype):16s} double flip is identity on bit patterns",
        )


# ---------------------------------------------------------------- model-level
class ToyModel(nn.Module):
    """Mimics HF decoder-only parameter naming so the component filters are exercised."""

    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(512, 64, dtype=dtype)
        self.model.layers = nn.ModuleList()
        for _ in range(2):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(64, 64, bias=False, dtype=dtype)
            layer.self_attn.k_proj = nn.Linear(64, 64, bias=False, dtype=dtype)
            layer.self_attn.v_proj = nn.Linear(64, 64, bias=False, dtype=dtype)
            layer.self_attn.o_proj = nn.Linear(64, 64, bias=False, dtype=dtype)
            layer.mlp = nn.Module()
            layer.mlp.gate_proj = nn.Linear(64, 128, bias=False, dtype=dtype)
            layer.mlp.up_proj = nn.Linear(64, 128, bias=False, dtype=dtype)
            layer.mlp.down_proj = nn.Linear(128, 64, bias=False, dtype=dtype)
            layer.input_layernorm = nn.LayerNorm(64, dtype=dtype)
            self.model.layers.append(layer)
        self.lm_head = nn.Linear(64, 512, bias=False, dtype=dtype)


def test_component_selection():
    print("\n[6] component filters select the right parameters")
    m = ToyModel()
    emb = select_parameters(m, "embedding")
    attn = select_parameters(m, "attention")
    mlp = select_parameters(m, "mlp")
    ln = select_parameters(m, "layernorm")
    head = select_parameters(m, "lm_head")

    check([n for n, _ in emb] == ["model.embed_tokens.weight"], "embedding -> embed_tokens only", str([n for n, _ in emb]))
    check(len(attn) == 8, "attention -> 8 tensors (4 proj x 2 layers)", f"got {len(attn)}")
    check(len(mlp) == 6, "mlp -> 6 tensors (3 proj x 2 layers)", f"got {len(mlp)}")
    check(all("layernorm" in n for n, _ in ln), "layernorm -> only norm tensors", str([n for n, _ in ln]))
    check(len(ln) == 4, "layernorm -> 4 (weight+bias x 2 layers), 1-D allowed", f"got {len(ln)}")
    check([n for n, _ in head] == ["lm_head.weight"], "lm_head -> lm_head only", str([n for n, _ in head]))

    # attention must not leak into mlp and vice versa
    check(not (set(n for n, _ in attn) & set(n for n, _ in mlp)), "attention and mlp are disjoint")
    # 1-D excluded by default for non-layernorm components
    check(all(p.ndim >= 2 for _, p in mlp), "mlp selection has no 1-D tensors")


def test_inject_count_and_restore():
    print("\n[7] injector applies the requested count and restores bit-exactly")
    for dtype in (torch.float32, torch.bfloat16):
        m = ToyModel(dtype=dtype)
        before_ck = param_checksum(m, "all")
        inj = BitFlipInjector(m)

        spec = FaultSpec(n_bits=100, component="mlp", bit="exp_msb", seed=0)
        rep = inj.inject(spec)
        check(rep.n_flips_applied == 100, f"{str(dtype):16s} applied exactly 100 flips", f"got {rep.n_flips_applied}")
        check(rep.n_params_touched > 1, f"{str(dtype):16s} flips spread over >1 tensor", f"got {rep.n_params_touched}")
        mid_ck = param_checksum(m, "all")
        check(mid_ck != before_ck, f"{str(dtype):16s} checksum changed while fault active")

        # only mlp should have changed
        emb_only = BitFlipInjector(m)
        del emb_only
        n = inj.restore()
        check(n == 100, f"{str(dtype):16s} restored 100 elements", f"got {n}")
        after_ck = param_checksum(m, "all")
        check(after_ck == before_ck, f"{str(dtype):16s} restore is bit-exact", f"{after_ck} vs {before_ck}")
        check(not inj.is_active, f"{str(dtype):16s} injector inactive after restore")


def test_component_isolation():
    print("\n[8] a fault in one component leaves the others untouched")
    m = ToyModel()
    ck_emb = param_checksum(m, "embedding")
    ck_attn = param_checksum(m, "attention")
    inj = BitFlipInjector(m)
    inj.inject(FaultSpec(n_bits=50, component="mlp", bit="random", seed=3))
    check(param_checksum(m, "embedding") == ck_emb, "embedding unchanged by an mlp fault")
    check(param_checksum(m, "attention") == ck_attn, "attention unchanged by an mlp fault")
    inj.restore()


def test_determinism():
    print("\n[9] same seed -> same flips; different seed -> different flips")
    def run(seed):
        m = ToyModel()
        torch.manual_seed(42)  # same init
        for p in m.parameters():
            nn.init.normal_(p, std=0.02)
        inj = BitFlipInjector(m)
        rep = inj.inject(FaultSpec(n_bits=40, component="attention", bit="random", seed=seed))
        sig = [(f["param_name"], f["flat_index"], f["bit"]) for f in rep.flips]
        ck = param_checksum(m, "attention")
        inj.restore()
        return sig, ck

    s0a, ck0a = run(0)
    s0b, ck0b = run(0)
    s1, ck1 = run(1)
    check(s0a == s0b, "seed 0 reproduces identical flip locations")
    check(ck0a == ck0b, "seed 0 reproduces identical weights")
    check(s0a != s1, "seed 1 gives different flip locations")
    check(ck0a != ck1, "seed 1 gives different weights")


def test_distinctness():
    print("\n[10] flips are distinct, so none cancel out")
    m = ToyModel()
    inj = BitFlipInjector(m)
    # exp_msb on a single small tensor: only numel slots exist, force near-saturation
    n = 500
    rep = inj.inject(FaultSpec(n_bits=n, component="embedding", bit="exp_msb", seed=7))
    pairs = [(f["param_name"], f["flat_index"], f["bit"]) for f in rep.flips]
    check(len(pairs) == len(set(pairs)), "recorded flips contain no duplicates")

    # Every flipped element must land in exactly one of the three regimes, and
    # the three counts must account for all n flips. nn.Embedding inits N(0,1),
    # so a sizeable share falls in [1,2) and goes NaN.
    emb = dict(m.named_parameters())["model.embed_tokens.weight"]
    n_nan = int(torch.isnan(emb).sum())
    n_inf = int(torch.isinf(emb).sum())
    n_huge = int((torch.isfinite(emb) & (emb.abs() > 1e30)).sum())
    n_tiny = int((torch.isfinite(emb) & (emb.abs() < 1e-30) & (emb != 0)).sum())
    print(f"      regimes: NaN={n_nan} Inf={n_inf} blowup={n_huge} collapse={n_tiny}")
    check(
        n_nan + n_inf + n_huge + n_tiny == n,
        f"all {n} flips accounted for across the three regimes",
        f"got {n_nan + n_inf + n_huge + n_tiny}",
    )
    check(rep.n_nan_after == n_nan, "report n_nan matches the tensor", f"{rep.n_nan_after} vs {n_nan}")
    check(n_nan > 0, "the NaN regime is actually reachable with N(0,1) weights")

    inj.restore()
    check(int(torch.isnan(emb).sum()) == 0, "no NaN weights remain after restore")
    check(int((emb.abs() > 1e30).sum()) == 0, "no exploded weights remain after restore")


def test_guard_rails():
    print("\n[11] guard rails")
    m = ToyModel()
    inj = BitFlipInjector(m)
    inj.inject(FaultSpec(n_bits=5, component="mlp", seed=0))
    try:
        inj.inject(FaultSpec(n_bits=5, component="mlp", seed=1))
        check(False, "double inject raises")
    except RuntimeError:
        check(True, "double inject raises")
    inj.restore()

    # int8 weights must be refused, since "exponent bit" is meaningless there
    try:
        layout_for(torch.int8)
        check(False, "int8 dtype refused")
    except ValueError as e:
        check("int4/int8" in str(e), "int8 dtype refused with a useful message")

    try:
        select_parameters(m, "nonexistent")
        check(False, "unknown component refused")
    except ValueError:
        check(True, "unknown component refused")


def test_cross_process_reproducibility():
    print("\n[12] flip locations must be reproducible ACROSS processes")
    # Python salts str hashes per process, so seeding from hash(name) would make
    # a fault pattern unreproducible. Run a child process with a different
    # PYTHONHASHSEED and require identical flips.
    import subprocess

    script = (
        "import sys, torch, json; sys.path.insert(0, 'src');"
        "import torch.nn as nn;"
        "sys.path.insert(0, 'tests');"
        "from test_bitflip import ToyModel;"
        "from bitflip import BitFlipInjector, FaultSpec;"
        "torch.manual_seed(0);"
        "m = ToyModel();"
        "i = BitFlipInjector(m);"
        "r = i.inject(FaultSpec(n_bits=20, component='mlp', bit='random', seed=5));"
        "print(json.dumps([(f['param_name'], f['flat_index'], f['bit']) for f in r.flips]))"
    )
    outs = []
    for seed_env in ("0", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed_env)
        res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                             env=env, cwd=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        if res.returncode != 0:
            check(False, "child process ran", res.stderr[-300:])
            return
        outs.append(res.stdout.strip().splitlines()[-1])
    check(outs[0] == outs[1], "identical flips under different PYTHONHASHSEED",
          f"\n    {outs[0][:120]}\n    {outs[1][:120]}")


def main():
    test_signed_mask()
    test_exp_msb_factor()
    test_exp_msb_three_regimes()
    test_mantissa_any_is_the_graded_knob()
    test_paper_example()
    test_only_targets_change()
    test_xor_is_involution()
    test_component_selection()
    test_inject_count_and_restore()
    test_component_isolation()
    test_determinism()
    test_distinctness()
    test_guard_rails()
    test_cross_process_reproducibility()
    print(f"\n{'='*58}\n  {PASS} passed, {FAIL} failed\n{'='*58}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
