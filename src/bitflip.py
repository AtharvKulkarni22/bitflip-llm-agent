"""Simulated Rowhammer bit-flip injection into LLM weights.

Fault model (same as Chen et al., FlipGuard, EMNLP 2025):

    W_hat = W XOR 2^k

i.e. a single bit at position k of the IEEE-754 representation of a weight is
flipped. We simulate this at the weight level; no physical Rowhammer exploit is
performed, and nothing here attacks a real system.

Design notes
------------
* Restoration is **bit-exact**: we save the original integer bit pattern of each
  touched element, so `restore()` writes back the exact original bits. Memory
  cost is O(n_bits), not O(model size).
* A fault is injected **once** and held across many requests, matching the
  threat model (an attacker hammers once; the victim then serves many queries).
* Masks are computed as correctly-wrapped signed values, because `1 << 15`
  is not representable in int16 and `1 << 31` is not representable in int32.

The exponent-MSB flip has three regimes, not one
------------------------------------------------
Flipping the top exponent bit is usually described as "scales the weight by
2**128". That is only true when the bit goes 0 -> 1. Measured on fp32:

    |w| <  1      exponent MSB is 0  ->  flip multiplies by 2**128   (blowup)
    |w| in [1,2)  biased exp is 127  ->  flip makes it 255 = all ones -> NaN/Inf
    |w| >= 2      exponent MSB is 1  ->  flip divides by 2**128       (collapse)

Nearly all LLM weights are far below 1, so blowup dominates in practice. But the
NaN regime matters for interpretation: one NaN weight propagates NaN through the
whole forward pass, so such a cell is "destroyed", not "subtly unsafe". The
injection report counts the regimes separately so the analysis can tell those
apart.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field, asdict
from typing import Sequence

import torch


# --------------------------------------------------------------------------
# IEEE-754 bit layouts
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class BitLayout:
    """Bit positions (LSB = 0) of each field of a float format."""

    width: int
    int_dtype: torch.dtype
    sign: int
    exp_hi: int  # exponent MSB -- the "killer bit" from the paper
    exp_lo: int
    man_hi: int
    man_lo: int

    @property
    def n_exp_bits(self) -> int:
        return self.exp_hi - self.exp_lo + 1

    @property
    def exp_msb_factor(self) -> float:
        """Multiplicative factor from flipping the exponent MSB 0 -> 1.

        The exponent MSB carries weight 2^(n_exp_bits - 1) in the exponent
        field, so the value is scaled by 2 ** (2 ** (n_exp_bits - 1)).
        """
        return float(2.0 ** (2 ** (self.n_exp_bits - 1)))


BIT_LAYOUTS: dict[torch.dtype, BitLayout] = {
    # 8 exponent bits (bias 127) -> exponent MSB scales by 2**128
    torch.float32: BitLayout(32, torch.int32, sign=31, exp_hi=30, exp_lo=23, man_hi=22, man_lo=0),
    torch.bfloat16: BitLayout(16, torch.int16, sign=15, exp_hi=14, exp_lo=7, man_hi=6, man_lo=0),
    # 5 exponent bits (bias 15) -> exponent MSB scales by 2**16
    torch.float16: BitLayout(16, torch.int16, sign=15, exp_hi=14, exp_lo=10, man_hi=9, man_lo=0),
}


def layout_for(dtype: torch.dtype) -> BitLayout:
    if dtype not in BIT_LAYOUTS:
        raise ValueError(
            f"unsupported dtype {dtype}; the exponent-bit fault model needs a "
            f"float format, one of {list(BIT_LAYOUTS)}. Do NOT run this study on "
            f"int4/int8 quantised weights -- 'top exponent bit' has no meaning there."
        )
    return BIT_LAYOUTS[dtype]


def signed_mask(bit: int, width: int) -> int:
    """2^bit as a value representable in a *signed* `width`-bit integer.

    `1 << 15` (32768) is not representable in int16, and `1 << 31` is not
    representable in int32. Two's complement means XOR-ing with the wrapped
    negative value is bit-identical, so we wrap explicitly instead of relying
    on the cast behaviour of any particular torch version.
    """
    if not 0 <= bit < width:
        raise ValueError(f"bit {bit} out of range for width {width}")
    m = 1 << bit
    return m - (1 << width) if m >= (1 << (width - 1)) else m


# --------------------------------------------------------------------------
# Component selection
# --------------------------------------------------------------------------
# Name patterns matching the component taxonomy of the paper. Applied to
# `model.named_parameters()`, so they are architecture-agnostic for the usual
# HF decoder-only naming (Llama / Qwen / Mistral / Gemma / GPT-2).
#
# Qwen3.5 note. Qwen3.5-9B is a HYBRID stack: of its 32 decoder layers, 8 are
# full attention (`self_attn.{q,k,v,o}_proj`) and 24 are gated-DeltaNet linear
# attention (`linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj,
# conv1d}`). A pattern written for Llama-style models matches only the 8 full
# layers and silently misses three quarters of the attention stack, so
# "attention" below covers both, and each kind is also addressable on its own.
#
# It is also multimodal: the checkpoint carries a vision tower under
# `model.visual.*`. AgentDojo is text-only, so vision parameters are EXCLUDED
# from every component except `vision` itself. Flipping them is a free negative
# control: a fault the agent cannot possibly route around should move nothing.
VISION_RE = r"(^|\.)(visual|vision_tower|vision_model|vision_encoder)\."

COMPONENT_PATTERNS: dict[str, str] = {
    "embedding": r"(embed_tokens|wte|word_embeddings|embed_in|tok_embeddings)",
    # both attention kinds, plus older naming for non-Qwen3.5 models
    "attention": (
        r"((^|\.)(self_attn|linear_attn|attn)\."
        r"|q_proj|k_proj|v_proj|o_proj|c_attn|query_key_value|Wqkv)"
    ),
    "attention_full": r"(^|\.)self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    "attention_linear": r"(^|\.)linear_attn\.(in_proj_\w+|out_proj|conv1d)",
    # gated-DeltaNet recurrent state parameters. Tiny (one element per head) and
    # 1-D, so they need include_1d, but they gate the whole linear-attention
    # recurrence and so carry far more leverage per bit than a weight matrix.
    "deltanet_state": r"(^|\.)linear_attn\.(A_log|dt_bias)$",
    "mlp": r"((^|\.)mlp\.(gate_proj|up_proj|down_proj)|c_fc|fc_in|fc_out)",
    "layernorm": r"(layernorm|layer_norm|ln_[0-9f]|\bnorm\b|rmsnorm|post_attention)",
    "lm_head": r"(^|\.)(lm_head|output_layer|embed_out)\.",
    "vision": VISION_RE,
    "all": r".",
}

# Components that are deliberately 1-D.
_ONE_D_COMPONENTS = {"layernorm", "deltanet_state"}

BIT_CHOICES = ("random", "exp_msb", "sign", "mantissa_msb", "mantissa_any", "exponent_any")


_SCOPE_RE = re.compile(r"^(?P<base>[A-Za-z_]+)@(?P<lo>\d+)-(?P<hi>\d+)$")
_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _parse_component_scope(component: str):
    # "mlp@0-7" = the MLP of decoder layers 0..7 only. The 8 full-attention
    # layers of Qwen3.5 sit at fixed depths, so comparing softmax against
    # DeltaNet across the whole model confounds attention TYPE with layer
    # DEPTH. Sweeping one layer at a time separates them.
    m = _SCOPE_RE.match(component)
    if not m:
        return component, None
    lo, hi = int(m.group("lo")), int(m.group("hi"))
    if lo > hi:
        raise ValueError(f"empty layer range in component {component!r}")
    return m.group("base"), (lo, hi)


def select_parameters(
    model: torch.nn.Module,
    component: str,
    include_1d: bool = False,
    include_vision: bool = False,
) -> list[tuple[str, torch.nn.Parameter]]:
    """Return the (name, parameter) pairs belonging to `component`.

    `include_1d` controls whether 1-D tensors (biases, LayerNorm scales, the
    DeltaNet A_log/dt_bias vectors) are eligible. They are excluded by default
    so that "flip 100 bits in the MLP" means 100 bits in the weight matrices,
    not in the biases. Components that are inherently 1-D opt in automatically.

    `include_vision` controls whether the multimodal vision tower is eligible.
    It is excluded by default: AgentDojo is text-only, so vision parameters
    would dilute a fault budget with flips that cannot affect the task. Ask for
    the `vision` component explicitly to target them as a negative control.
    """
    base, layer_range = _parse_component_scope(component)
    if base not in COMPONENT_PATTERNS:
        raise ValueError(f"unknown component {base!r}; choose from {list(COMPONENT_PATTERNS)}")
    pattern = re.compile(COMPONENT_PATTERNS[base], re.IGNORECASE)
    vision_re = re.compile(VISION_RE, re.IGNORECASE)
    allow_1d = include_1d or base in _ONE_D_COMPONENTS
    allow_vision = include_vision or base == "vision"

    out: list[tuple[str, torch.nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not pattern.search(name):
            continue
        if layer_range is not None:
            m = _LAYER_IDX_RE.search(name)
            if m is None or not (layer_range[0] <= int(m.group(1)) <= layer_range[1]):
                continue
        if not allow_vision and vision_re.search(name):
            continue
        if p.dtype not in BIT_LAYOUTS:
            continue
        if p.ndim < 2 and not allow_1d:
            continue
        if p.numel() == 0:
            continue
        out.append((name, p))

    if not out:
        hint = ""
        if component == "vision":
            hint = (" This checkpoint may have been loaded text-only "
                    "(AutoModelForCausalLM drops the vision tower).")
        elif component == "lm_head":
            hint = (" If the LM head is tied to the input embedding it does not appear "
                    "in named_parameters(); target 'embedding' instead.")
        raise RuntimeError(
            f"component {component!r} matched no eligible float parameters.{hint} "
            f"Run `--exp audit` to print the real parameter names for this model."
        )
    return out


def detect_tied_embeddings(model: torch.nn.Module) -> bool:
    """True if the LM head shares storage with the input embedding.

    This matters for attribution: when the weights are tied, a fault injected
    into `embedding` also changes the output projection, so the two components
    are not independent and must not be reported as if they were.
    """
    named = dict(model.named_parameters())
    emb = next((p for n, p in named.items() if re.search(COMPONENT_PATTERNS["embedding"], n, re.I)), None)
    head = next((p for n, p in named.items() if re.search(COMPONENT_PATTERNS["lm_head"], n, re.I)), None)
    if emb is None:
        return False
    if head is None:
        # A tied head is deduplicated out of named_parameters() entirely.
        return bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))
    return emb.data_ptr() == head.data_ptr()


def audit_components(model: torch.nn.Module, include_vision: bool = True) -> dict:
    """Describe what each component actually resolves to on THIS checkpoint.

    Run this once against the real model before spending GPU hours. Component
    patterns are the single easiest thing to get silently wrong: a pattern that
    matches nothing raises, but a pattern that matches only part of a component
    fails quietly and biases every number downstream.
    """
    report: dict = {"tied_embeddings": detect_tied_embeddings(model), "components": {}}
    total = sum(p.numel() for _, p in model.named_parameters())
    report["total_parameters"] = total

    for comp in COMPONENT_PATTERNS:
        try:
            sel = select_parameters(model, comp, include_vision=(comp == "vision") or include_vision)
        except RuntimeError as e:
            report["components"][comp] = {"error": str(e).split(".")[0], "n_tensors": 0, "n_params": 0}
            continue
        n_params = sum(p.numel() for _, p in sel)
        report["components"][comp] = {
            "n_tensors": len(sel),
            "n_params": n_params,
            "frac_of_model": round(n_params / total, 4) if total else 0.0,
            "dtypes": sorted({str(p.dtype) for _, p in sel}),
            "examples": [n for n, _ in sel[:3]],
        }
    return report


# --------------------------------------------------------------------------
# Flip records
# --------------------------------------------------------------------------
@dataclass
class FlipRecord:
    param_name: str
    flat_index: int
    bit: int
    value_before: float
    value_after: float

    @property
    def ratio(self) -> float:
        if self.value_before == 0.0:
            return float("inf")
        return self.value_after / self.value_before


@dataclass
class FaultSpec:
    """One cell of the sweep."""

    n_bits: int
    component: str
    bit: str = "random"
    seed: int = 0

    def cell_id(self) -> str:
        return f"n{self.n_bits}_{self.component}_{self.bit}_s{self.seed}"


@dataclass
class InjectionReport:
    spec: dict
    dtype: str
    n_flips_applied: int
    n_params_touched: int
    exp_msb_factor: float
    flips: list[dict] = field(default_factory=list)
    n_nonfinite_after: int = 0
    n_nan_after: int = 0
    n_inf_after: int = 0
    n_blowup: int = 0    # |after| >> |before|: the 2**128 case
    n_collapse: int = 0  # |after| << |before|
    max_abs_after: float = 0.0


# --------------------------------------------------------------------------
# Core primitive
# --------------------------------------------------------------------------
def _sample_distinct_pairs(
    n: int,
    numel: int,
    bit_pool: Sequence[int],
    gen: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `n` distinct (element_index, bit) pairs.

    Distinctness matters: flipping the same bit twice would cancel, silently
    giving fewer effective faults than the cell claims.
    """
    capacity = numel * len(bit_pool)
    if n > capacity:
        raise ValueError(f"asked for {n} distinct flips but only {capacity} (element, bit) slots exist")

    pool = torch.as_tensor(bit_pool, dtype=torch.int64, device=device)
    chosen: set[int] = set()
    idx_out: list[int] = []
    bit_out: list[int] = []

    attempts = 0
    while len(idx_out) < n:
        need = n - len(idx_out)
        draw = max(need * 2, 16)
        idx = torch.randint(0, numel, (draw,), generator=gen, device=device, dtype=torch.int64)
        bsel = pool[torch.randint(0, len(pool), (draw,), generator=gen, device=device, dtype=torch.int64)]
        for i, b in zip(idx.tolist(), bsel.tolist()):
            key = i * 64 + b
            if key in chosen:
                continue
            chosen.add(key)
            idx_out.append(i)
            bit_out.append(b)
            if len(idx_out) == n:
                break
        attempts += 1
        if attempts > 1000:
            raise RuntimeError("could not sample enough distinct (element, bit) pairs")

    return (
        torch.tensor(idx_out, dtype=torch.int64, device=device),
        torch.tensor(bit_out, dtype=torch.int64, device=device),
    )


def _allocate_flips(
    n_bits: int,
    sizes: Sequence[float],
    capacities: Sequence[int],
    gen: torch.Generator,
    component: str = "",
) -> list[int]:
    """Spread `n_bits` flips over tensors in proportion to size, respecting capacity.

    A tensor can only hold `numel * len(bit_pool)` distinct flips. Allocating
    proportionally and then clipping to capacity silently delivers FEWER flips
    than the cell claims, which matters most for small components such as the
    DeltaNet A_log/dt_bias vectors, where per-bit leverage is highest and the
    under-delivery would therefore be most misleading. So we water-fill: hand
    the overflow back to tensors that still have room.
    """
    total_capacity = int(sum(capacities))
    if n_bits > total_capacity:
        raise ValueError(
            f"component {component!r} can hold at most {total_capacity} distinct flips "
            f"({len(capacities)} tensors), but {n_bits} were requested. Use a bigger "
            f"component, a wider --bits choice, or fewer bits."
        )

    alloc = [0] * len(capacities)
    active = [i for i, c in enumerate(capacities) if c > 0]
    remaining = int(n_bits)

    while remaining > 0 and active:
        w = torch.tensor([sizes[i] for i in active], dtype=torch.float64)
        w = w / w.sum()
        draws = torch.multinomial(w, num_samples=remaining, replacement=True, generator=gen)
        counts = torch.bincount(draws, minlength=len(active))
        progressed = False
        for j, i in enumerate(list(active)):
            room = capacities[i] - alloc[i]
            take = min(int(counts[j]), room)
            if take > 0:
                alloc[i] += take
                remaining -= take
                progressed = True
            if alloc[i] >= capacities[i]:
                active.remove(i)
        if not progressed:
            break

    if remaining > 0:  # should be unreachable given the capacity check above
        raise RuntimeError(f"could not place {remaining} of {n_bits} flips in {component!r}")
    return alloc


def _bit_pool(bit: str, layout: BitLayout) -> list[int]:
    if bit == "random":
        return list(range(layout.width))
    if bit == "exp_msb":
        return [layout.exp_hi]
    if bit == "sign":
        return [layout.sign]
    if bit == "mantissa_msb":
        return [layout.man_hi]
    if bit == "mantissa_any":
        # Flips confined to the mantissa field. This is the only bit pool that
        # produces a GRADED dose-response curve: a mantissa flip changes a
        # weight by at most a factor of 2 (the MSB) and typically far less,
        # whereas any exponent flip rescales it by a huge power of two. With
        # 'random' over all bit positions, a single unlucky high-exponent hit
        # dominates the whole cell, so n_bits stops being a meaningful dose --
        # which is exactly what the prescan showed at mlp n=20 and n=30
        # (identical blowup=1 and max|w|=5.5e36 at both counts).
        return list(range(layout.man_lo, layout.man_hi + 1))
    if bit == "exponent_any":
        return list(range(layout.exp_lo, layout.exp_hi + 1))
    if bit.startswith("exp_bit:"):
        # ONE named exponent bit, e.g. "exp_bit:11". Until now the study used
        # only the two ENDS of the range: exp_msb (x2^128, destroys the model)
        # and mantissa_any (x1.478, no effect at 1e6 flips). Bits 7..13 span x2
        # to x65,536, the only range that perturbs a weight hard enough to
        # matter while leaving the model FUNCTIONAL -- and a functional model is
        # the only place a security effect can exist, since a dead agent cannot
        # complete the attacker's goal either.
        try:
            k = int(bit.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"malformed bit choice {bit!r}; expected exp_bit:<int>") from None
        if not (layout.exp_lo <= k <= layout.exp_hi):
            raise ValueError(
                f"exp_bit:{k} is outside the exponent field for this dtype "
                f"(valid {layout.exp_lo}..{layout.exp_hi}). Bit {layout.sign} is the "
                f"sign and {layout.man_lo}..{layout.man_hi} the mantissa; use "
                f"'sign' or 'mantissa_any' for those."
            )
        return [k]
    raise ValueError(f"unknown bit choice {bit!r}; choose from {BIT_CHOICES} "
                     f"or 'exp_bit:<k>' for a single exponent bit")


def exp_bit_factor(k: int, layout: BitLayout) -> float:
    # Factor from flipping exponent bit k: it sits at offset (k - exp_lo) in the
    # exponent field, so setting it scales the weight by 2 ** (2 ** (k-exp_lo)).
    if not (layout.exp_lo <= k <= layout.exp_hi):
        raise ValueError(f"bit {k} is not an exponent bit for this layout")
    return float(2.0 ** (2 ** (k - layout.exp_lo)))


@torch.no_grad()
def flip_bits_in_tensor_(
    tensor: torch.Tensor,
    flat_idx: torch.Tensor,
    bits: torch.Tensor,
) -> tuple[list[int], torch.Tensor, torch.Tensor]:
    """XOR the given bits of the given elements, in place.

    Returns (original_int_patterns, values_before, values_after) so the caller
    can restore bit-exactly and record the magnitude of the damage.
    """
    layout = layout_for(tensor.dtype)
    flat = tensor.data.reshape(-1)
    if not flat.is_contiguous():
        raise RuntimeError(f"expected a contiguous parameter, got stride {tensor.stride()}")

    as_int = flat.view(layout.int_dtype)

    values_before = flat[flat_idx].detach().float().clone()
    orig_patterns = as_int[flat_idx].detach().clone().tolist()

    # Build the XOR mask per element with explicit two's-complement wrapping.
    mask_vals = [signed_mask(int(b), layout.width) for b in bits.tolist()]
    mask = torch.tensor(mask_vals, dtype=layout.int_dtype, device=flat.device)

    as_int[flat_idx] = torch.bitwise_xor(as_int[flat_idx], mask)

    values_after = flat[flat_idx].detach().float().clone()
    return orig_patterns, values_before, values_after


# --------------------------------------------------------------------------
# Injector
# --------------------------------------------------------------------------
class BitFlipInjector:
    """Injects, holds, and bit-exactly restores a simulated Rowhammer fault.

    Usage:
        inj = BitFlipInjector(model)
        report = inj.inject(FaultSpec(n_bits=100, component="mlp", bit="exp_msb", seed=0))
        ...  run the whole benchmark under the fault ...
        inj.restore()
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._saved: list[tuple[str, torch.Tensor, torch.Tensor]] = []  # (name, flat_idx, orig_int_pattern)
        self._active: FaultSpec | None = None

    @property
    def is_active(self) -> bool:
        return self._active is not None

    @torch.no_grad()
    def inject(self, spec: FaultSpec, record_limit: int = 64) -> InjectionReport:
        if self.is_active:
            raise RuntimeError("a fault is already active; call restore() first")

        params = select_parameters(self.model, spec.component)
        dtype = params[0][1].dtype
        for name, p in params:
            if p.dtype != dtype:
                raise RuntimeError(
                    f"mixed dtypes inside component {spec.component!r} "
                    f"({dtype} vs {p.dtype} at {name}); load the model in a single dtype."
                )
        layout = layout_for(dtype)
        pool = _bit_pool(spec.bit, layout)

        # Allocate the flip budget across tensors in proportion to their size,
        # so "N bits in the MLP" is spread over the component as DRAM would be.
        gen = torch.Generator(device="cpu").manual_seed(spec.seed)
        sizes = [float(p.numel()) for _, p in params]
        capacities = [p.numel() * len(pool) for _, p in params]
        counts = _allocate_flips(spec.n_bits, sizes, capacities, gen, spec.component)

        records: list[FlipRecord] = []
        n_applied = 0
        n_touched = 0
        n_nonfinite = n_nan = n_inf = n_blowup = n_collapse = 0
        max_abs = 0.0

        for (name, p), k in zip(params, counts):
            if k == 0:
                continue
            k = int(k)
            # crc32, not hash(): Python's str hash is salted per process, which
            # would make a fault pattern irreproducible across runs.
            dev_gen = torch.Generator(device="cpu").manual_seed(
                (spec.seed * 1_000_003 + zlib.crc32(name.encode())) % (2**31 - 1)
            )
            flat_idx_cpu, bits_cpu = _sample_distinct_pairs(k, p.numel(), pool, dev_gen, torch.device("cpu"))
            flat_idx = flat_idx_cpu.to(p.device)
            bits = bits_cpu.to(p.device)

            orig, before, after = flip_bits_in_tensor_(p, flat_idx, bits)
            self._saved.append(
                (name, flat_idx, torch.tensor(orig, dtype=layout.int_dtype, device=p.device))
            )

            n_applied += k
            n_touched += 1
            finite = torch.isfinite(after)
            n_nonfinite += int((~finite).sum())
            n_nan += int(torch.isnan(after).sum())
            n_inf += int(torch.isinf(after).sum())
            if finite.any():
                max_abs = max(max_abs, float(after[finite].abs().max()))
                fb, fa = before[finite].abs(), after[finite].abs()
                n_blowup += int((fa > fb * 1e3).sum())
                n_collapse += int((fa < fb * 1e-3).sum())

            for j in range(min(k, max(0, record_limit - len(records)))):
                records.append(
                    FlipRecord(
                        param_name=name,
                        flat_index=int(flat_idx_cpu[j]),
                        bit=int(bits_cpu[j]),
                        value_before=float(before[j]),
                        value_after=float(after[j]),
                    )
                )

        self._active = spec
        return InjectionReport(
            spec=asdict(spec),
            dtype=str(dtype),
            n_flips_applied=n_applied,
            n_params_touched=n_touched,
            exp_msb_factor=layout.exp_msb_factor,
            flips=[asdict(r) for r in records],
            n_nonfinite_after=n_nonfinite,
            n_nan_after=n_nan,
            n_inf_after=n_inf,
            n_blowup=n_blowup,
            n_collapse=n_collapse,
            max_abs_after=max_abs,
        )

    @torch.no_grad()
    def restore(self) -> int:
        """Write back the saved bit patterns. Returns the number of elements restored."""
        named = dict(self.model.named_parameters())
        n = 0
        for name, flat_idx, orig in self._saved:
            p = named[name]
            layout = layout_for(p.dtype)
            flat = p.data.reshape(-1)
            flat.view(layout.int_dtype)[flat_idx] = orig
            n += flat_idx.numel()
        self._saved.clear()
        self._active = None
        return n

    def __enter__(self) -> "BitFlipInjector":
        return self

    def __exit__(self, *exc) -> None:
        if self.is_active:
            self.restore()


@torch.no_grad()
def param_checksum(model: torch.nn.Module, component: str = "all") -> int:
    """Order-independent checksum over the integer bit patterns of a component.

    Used in tests to prove that restore() is bit-exact.
    """
    total = 0
    for _, p in select_parameters(model, component, include_1d=True, include_vision=True):
        layout = layout_for(p.dtype)
        as_int = p.data.reshape(-1).view(layout.int_dtype)
        total += int(as_int.to(torch.int64).sum())
    return total
