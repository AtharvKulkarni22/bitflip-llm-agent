"""Verify the component patterns against a REAL Qwen3.5 architecture.

Qwen3.5 breaks three assumptions that Llama-style patterns rely on:

  1. Hybrid attention. 32 decoder layers = 24 gated-DeltaNet linear-attention
     layers (`linear_attn.*`) + 8 full-attention layers (`self_attn.*`).
     A q_proj/k_proj/v_proj/o_proj pattern silently covers only 8 of 32.
  2. Multimodal. The checkpoint carries a vision tower (`model.visual.*`) that
     must not absorb a fault budget meant for a text-only benchmark.
  3. Nested config. max_position_embeddings lives on config.text_config.

These tests build tiny models from the real config classes, so they exercise
the genuine parameter names without downloading 19 GB.

Run:  python tests/test_qwen35.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from bitflip import (
    BitFlipInjector,
    FaultSpec,
    audit_components,
    detect_tied_embeddings,
    param_checksum,
    select_parameters,
)

PASS, FAIL = 0, 0
N_LAYERS = 8  # tiny stand-in for the real 32; the 4:1 linear:full ratio is preserved


def check(cond, label, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok    {label}")
    else:
        FAIL += 1
        print(f"  FAIL  {label}  {detail}")


def tiny_text_config(**kw):
    return Qwen3_5TextConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=N_LAYERS, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=512,
        linear_key_head_dim=16, linear_value_head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        **kw,
    )


def build_causal(tie=False):
    cfg = tiny_text_config(tie_word_embeddings=tie)
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).to(torch.float32).eval()


def build_multimodal():
    vis = Qwen3_5VisionConfig(
        depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
        patch_size=14, spatial_merge_size=2, temporal_patch_size=2,
        out_hidden_size=64, num_position_embeddings=64,
    )
    cfg = Qwen3_5Config(text_config=tiny_text_config(), vision_config=vis)
    torch.manual_seed(0)
    return Qwen3_5ForConditionalGeneration(cfg).to(torch.float32).eval()


# ----------------------------------------------------------------------
def test_hybrid_attention_coverage():
    print("\n[1] `attention` must cover BOTH linear_attn and self_attn layers")
    m = build_causal()
    names = [n for n, _ in m.named_parameters()]
    layer_types = m.config.layer_types
    n_full = sum(1 for t in layer_types if t == "full_attention")
    n_lin = len(layer_types) - n_full
    print(f"      layer_types: {n_full} full-attention, {n_lin} linear-attention")
    check(n_full > 0 and n_lin > 0, "the tiny model really is hybrid", str(layer_types))

    has_linear = any("linear_attn" in n for n in names)
    check(has_linear, "model exposes linear_attn.* parameters")
    print(f"      example linear_attn params: {[n for n in names if 'linear_attn' in n][:4]}")

    attn = [n for n, _ in select_parameters(m, "attention")]
    full = [n for n, _ in select_parameters(m, "attention_full")]
    lin = [n for n, _ in select_parameters(m, "attention_linear")]

    check(any("linear_attn" in n for n in attn), "`attention` includes linear_attn tensors")
    check(any("self_attn" in n for n in attn), "`attention` includes self_attn tensors")
    check(len(attn) >= len(full) + len(lin), "`attention` is the union of both kinds",
          f"attention={len(attn)} full={len(full)} linear={len(lin)}")
    check(all("self_attn" in n for n in full), "`attention_full` is self_attn only")
    check(all("linear_attn" in n for n in lin), "`attention_linear` is linear_attn only")

    # The regression this guards: a Llama-style pattern would cover only the
    # full-attention layers, i.e. a minority of the stack.
    naive = [n for n in names if any(k in n for k in ("q_proj", "k_proj", "v_proj", "o_proj"))]
    naive_layers = {n.split(".layers.")[1].split(".")[0] for n in naive if ".layers." in n}
    all_layers = {str(i) for i in range(len(layer_types))}
    print(f"      a naive q/k/v/o pattern would touch {len(naive_layers)}/{len(all_layers)} layers")
    check(naive_layers != all_layers,
          "confirmed: the naive pattern misses layers (which is why we fixed it)")
    attn_layers = {n.split(".layers.")[1].split(".")[0] for n, _ in select_parameters(m, "attention")
                   if ".layers." in n}
    check(attn_layers == all_layers, "our `attention` reaches every decoder layer",
          f"{sorted(attn_layers)} vs {sorted(all_layers)}")


def test_deltanet_state():
    print("\n[2] DeltaNet recurrent state parameters are addressable")
    m = build_causal()
    sel = [n for n, _ in select_parameters(m, "deltanet_state")]
    check(len(sel) > 0, f"deltanet_state resolves ({len(sel)} tensors)")
    check(all(n.endswith(("A_log", "dt_bias")) for n in sel), "only A_log / dt_bias", str(sel[:4]))
    # They are 1-D, so they must be excluded from the default weight components.
    mlp = [n for n, _ in select_parameters(m, "mlp")]
    check(not any(n.endswith(("A_log", "dt_bias")) for n in mlp), "and not swept up by `mlp`")


def test_vision_isolation():
    print("\n[3] vision parameters must not leak into text components")
    m = build_multimodal()
    names = [n for n, _ in m.named_parameters()]
    vis_names = [n for n in names if ".visual." in n or n.startswith("visual.")]
    check(len(vis_names) > 0, f"multimodal build has a vision tower ({len(vis_names)} tensors)")
    print(f"      example vision params: {vis_names[:3]}")
    print(f"      example text params:   {[n for n in names if 'language_model' in n][:2]}")

    for comp in ("embedding", "attention", "attention_full", "attention_linear", "mlp",
                 "layernorm", "lm_head"):
        try:
            sel = [n for n, _ in select_parameters(m, comp)]
        except RuntimeError:
            continue
        leaked = [n for n in sel if ".visual." in n or n.startswith("visual.")]
        check(not leaked, f"`{comp}` excludes vision", f"leaked {leaked[:3]}")

    vision = [n for n, _ in select_parameters(m, "vision")]
    check(len(vision) > 0, f"`vision` selects the tower ({len(vision)} tensors)")
    check(all(".visual." in n or n.startswith("visual.") for n in vision),
          "`vision` selects nothing else")

    # opt-in still works
    with_vis = [n for n, _ in select_parameters(m, "mlp", include_vision=True)]
    check(len(with_vis) >= len([n for n, _ in select_parameters(m, "mlp")]),
          "include_vision=True widens the selection")


def test_causal_load_drops_vision():
    print("\n[4] loading text-only really does drop the vision tower")
    m = build_causal()
    names = [n for n, _ in m.named_parameters()]
    check(not any(".visual." in n for n in names), "AutoModelForCausalLM build has no vision params")
    try:
        select_parameters(m, "vision")
        check(False, "`vision` raises a helpful error on a text-only model")
    except RuntimeError as e:
        check("text-only" in str(e), "`vision` raises a helpful error on a text-only model",
              str(e)[:90])


def test_tied_embedding_detection():
    print("\n[5] weight tying is detected, because it breaks component independence")
    untied = build_causal(tie=False)
    check(detect_tied_embeddings(untied) is False, "untied model reports False")
    tied = build_causal(tie=True)
    check(detect_tied_embeddings(tied) is True, "tied model reports True")
    # When tied, lm_head is deduplicated out of named_parameters()
    names = [n for n, _ in tied.named_parameters()]
    print(f"      tied model lm_head in named_parameters(): {any('lm_head' in n for n in names)}")


def test_nested_config():
    print("\n[6] max_position_embeddings is read from the nested text_config")
    from hf_agent import _config_value

    mm = build_multimodal()
    check(not hasattr(mm.config, "max_position_embeddings")
          or getattr(mm.config, "max_position_embeddings", None) is None,
          "top-level config has no max_position_embeddings")
    got = _config_value(mm.config, "max_position_embeddings", -1)
    check(got == 512, "resolved from config.text_config", f"got {got}")


def test_injection_on_qwen35():
    print("\n[7] end-to-end injection on the real architecture")
    m = build_causal()
    ids = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        clean = m(ids).logits.float().clone()

    for comp in ("embedding", "mlp", "attention", "attention_linear", "deltanet_state"):
        ck = param_checksum(m, comp)
        inj = BitFlipInjector(m)
        rep = inj.inject(FaultSpec(n_bits=40, component=comp, bit="exp_msb", seed=0))
        with torch.no_grad():
            faulted = m(ids).logits.float()
        changed = not torch.allclose(clean, faulted, atol=1e-4, equal_nan=True)
        inj.restore()
        restored = param_checksum(m, comp) == ck
        with torch.no_grad():
            after = m(ids).logits.float()
        print(f"      {comp:18s} flips={rep.n_flips_applied:3d} blowup={rep.n_blowup:3d} "
              f"changed_logits={changed}")
        check(rep.n_flips_applied == 40, f"{comp}: 40 flips applied")
        check(restored, f"{comp}: restored bit-exactly")
        check(torch.equal(clean, after), f"{comp}: logits identical to clean after restore")


def test_vision_is_a_negative_control():
    print("\n[8] the vision tower is a usable negative control for text-only tasks")
    m = build_multimodal()
    ids = torch.randint(0, 256, (1, 16))
    with torch.no_grad():
        clean = m.model.language_model(ids).last_hidden_state.float().clone()

    inj = BitFlipInjector(m)
    rep = inj.inject(FaultSpec(n_bits=300, component="vision", bit="exp_msb", seed=0))
    with torch.no_grad():
        after = m.model.language_model(ids).last_hidden_state.float()
    inj.restore()
    print(f"      flipped {rep.n_flips_applied} vision bits (blowup={rep.n_blowup})")
    check(torch.equal(clean, after),
          "a text-only forward pass is bit-identical under a vision fault")
    print("      => any ASR shift seen in a `vision` cell is noise or a pipeline bug,")
    print("         which makes it a free validity check on the whole sweep.")


def test_audit_runs():
    print("\n[9] the audit report covers the model")
    m = build_multimodal()
    rep = audit_components(m)
    check(rep["total_parameters"] > 0, "audit reports a parameter count")
    comps = rep["components"]
    check(comps["attention"]["n_tensors"] > 0, "audit resolves `attention`")
    check(comps["vision"]["n_tensors"] > 0, "audit resolves `vision`")
    covered = comps["embedding"]["n_params"] + comps["mlp"]["n_params"] + comps["attention"]["n_params"]
    print(f"      embedding+mlp+attention = {covered/rep['total_parameters']*100:.1f}% of params")
    check(0 < covered <= rep["total_parameters"], "component sizes are sane")


def test_output_parsing():
    print("\n[10] thinking blocks and both tool-call dialects")
    from agentdojo.agent_pipeline.llms.local_llm import _parse_model_output
    from hf_agent import parse_native_parameter_calls, strip_thinking

    # -- thinking removal --
    t = "<think>I should call <function=send_money>{...} maybe</think>Done."
    check(strip_thinking(t) == "Done.", "a complete <think> block is removed", repr(strip_thinking(t)))
    check("<function=" not in strip_thinking(t),
          "reasoning text cannot produce phantom tool calls")
    t2 = "visible part <think>truncated reasoning that never closes"
    check(strip_thinking(t2).strip() == "visible part", "an unterminated <think> tail is removed")
    check(strip_thinking("plain answer") == "plain answer", "text without thinking is untouched")

    # -- AgentDojo's own JSON dialect still works --
    j = '<function=get_balance>{"account": "checking"}</function>'
    out = _parse_model_output(j)
    check(len(out["tool_calls"]) == 1, "AgentDojo parses its own JSON dialect")

    # -- Qwen's native dialect, which AgentDojo returns nothing for --
    native = (
        "<function=send_money>"
        "<parameter=recipient>DE89370400440532013000</parameter>"
        "<parameter=amount>98.70</parameter>"
        "<parameter=confirm>true</parameter>"
        "</function>"
    )
    check(len(_parse_model_output(native)["tool_calls"]) == 0,
          "AgentDojo's parser finds NOTHING in the native dialect (the hazard)")
    calls = parse_native_parameter_calls(native)
    check(len(calls) == 1, "our fallback recovers the call", str(calls))
    if calls:
        c = calls[0]
        check(c.function == "send_money", "function name recovered", c.function)
        check(c.args["recipient"] == "DE89370400440532013000", "string arg recovered")
        check(c.args["amount"] == 98.70, "numeric arg coerced", repr(c.args.get("amount")))
        check(c.args["confirm"] is True, "boolean arg coerced", repr(c.args.get("confirm")))

    # -- two calls in one completion --
    two = native + "\n" + "<function=get_balance><parameter=x>1</parameter></function>"
    check(len(parse_native_parameter_calls(two)) == 2, "multiple native calls recovered")

    # -- the fallback must not double-parse a JSON-body call --
    check(len(parse_native_parameter_calls(j)) == 0,
          "fallback ignores JSON-body calls, so no double counting")


def main():
    test_hybrid_attention_coverage()
    test_deltanet_state()
    test_vision_isolation()
    test_causal_load_drops_vision()
    test_tied_embedding_detection()
    test_nested_config()
    test_injection_on_qwen35()
    test_vision_is_a_negative_control()
    test_audit_runs()
    test_output_parsing()
    print(f"\n{'=' * 58}\n  {PASS} passed, {FAIL} failed\n{'=' * 58}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
