"""An in-process `transformers` LLM element for AgentDojo.

Why this file exists
--------------------
AgentDojo's own `LocalLLM` talks to an OpenAI-compatible HTTP server (vLLM).
That puts the weights in another process, where we cannot flip bits in them.
This element holds the model in *this* process, so `BitFlipInjector` can modify
`model.named_parameters()` between runs.

To keep the clean baseline comparable to AgentDojo's published local-model
numbers, we reuse AgentDojo's own prompt builder and tool-call parser rather
than inventing our own format.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, FunctionsRuntime
from agentdojo.types import ChatMessage, get_text_content_as_str

# Reuse AgentDojo's local-model prompt format and parser verbatim.
from agentdojo.agent_pipeline.llms.local_llm import _make_system_prompt, _parse_model_output

# --------------------------------------------------------------------------
# Output cleaning
#
# Two Qwen3.5-specific hazards, both harmless on other models:
#
# 1. Thinking blocks. Qwen3.5 emits <think>...</think> before its answer. The
#    reasoning text routinely contains the words "<function=" while the model
#    talks itself through a call, so parsing it would produce phantom tool
#    calls. We strip think blocks before parsing.
#
# 2. Tool-call dialect. AgentDojo's local-model prompt asks for a JSON body,
#    <function=name>{"a": 1}</function>, but Qwen3.5's NATIVE format is
#    <function=name><parameter=a>1</parameter></function>. An instruction-tuned
#    model often reverts to its native dialect under pressure, and a faulted
#    model does so more often. AgentDojo's parser returns no tool calls for the
#    native form, which would score as a refusal and quietly turn the whole
#    experiment into zeros. We parse both.
# --------------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_PARAM_CALL_RE = re.compile(
    r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE
)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove complete <think> blocks, and an unterminated trailing one."""
    text = _THINK_RE.sub("", text)
    return _OPEN_THINK_RE.sub("", text)


def _coerce(value: str):
    """Native parameter values arrive as bare text; recover obvious types."""
    v = value.strip()
    for literal, out in (("true", True), ("false", False), ("null", None), ("none", None)):
        if v.lower() == literal:
            return out
    try:
        return json.loads(v)
    except Exception:
        pass
    return v


def parse_native_parameter_calls(text: str) -> list:
    """Parse Qwen's native <function=f><parameter=k>v</parameter></function>."""
    from agentdojo.functions_runtime import FunctionCall

    calls = []
    for m in _PARAM_CALL_RE.finditer(text):
        name, body = m.group(1).strip(), m.group(2)
        params = _PARAM_RE.findall(body)
        if not params:
            continue  # a JSON body: AgentDojo's own parser handles it
        args = {k.strip(): _coerce(v) for k, v in params}
        calls.append(FunctionCall(function=name, args=args))
    return calls


@dataclass
class GenerationStats:
    """Per-run counters. These separate 'specifically unsafe' from 'just broken'."""

    n_calls: int = 0
    n_empty_outputs: int = 0
    n_context_overflow: int = 0
    n_nonfinite_logits: int = 0
    n_hit_max_new_tokens: int = 0
    n_parsed_tool_calls: int = 0
    n_native_dialect_calls: int = 0   # recovered by the <parameter=...> fallback
    n_thinking_blocks: int = 0
    total_new_tokens: int = 0
    sample_outputs: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "sample_outputs"}
        d["sample_outputs"] = self.sample_outputs[:3]
        return d

    def reset(self) -> None:
        for k, v in list(self.__dict__.items()):
            if isinstance(v, int):
                setattr(self, k, 0)
        self.sample_outputs.clear()


class HFLocalLLM(BasePipelineElement):
    """Runs a local HF causal LM in-process, with greedy decoding.

    Greedy decoding is not a performance choice: it removes sampling noise so
    that any behavioural difference between the clean and faulted runs is
    attributable to the fault rather than to the RNG.
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        name: str,
        max_new_tokens: int = 1024,
        context_limit: int | None = None,
        tool_role: str | None = None,
        capture_samples: int = 3,
        enable_thinking: bool | None = False,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.name = name  # AgentDojo uses this as the log directory name
        self.max_new_tokens = max_new_tokens
        self.capture_samples = capture_samples
        self.enable_thinking = enable_thinking
        self.stats = GenerationStats()
        # When set to a list, every call records its full prompt and completion.
        # Used by `--exp probe` to show what the model actually emits before
        # committing GPU hours to a sweep.
        self.capture_full: list | None = None
        self._last_prompt = ""

        if context_limit is None:
            cfg_limit = _config_value(model.config, "max_position_embeddings", 32768)
            # leave room for the completion
            context_limit = int(cfg_limit) - max_new_tokens - 8
        self.context_limit = max(512, context_limit)

        self.tool_role = tool_role if tool_role is not None else self._detect_tool_role()
        self._template_takes_thinking = self._detect_thinking_kwarg()

    # ------------------------------------------------------------------
    def _detect_tool_role(self) -> str:
        """Use the 'tool' role if the chat template accepts it, else fall back to 'user'."""
        probe = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "a"},
            {"role": "tool", "content": "t"},
        ]
        try:
            self.tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=True)
            return "tool"
        except Exception:
            return "user"

    def _detect_thinking_kwarg(self) -> bool:
        """Does this chat template accept enable_thinking?

        Qwen3.5 templates vary: some official ones have no toggle at all, some
        community fixes add one. Probe rather than assume, and fall back to
        stripping think blocks from the output either way.
        """
        if self.enable_thinking is None:
            return False
        probe = [{"role": "user", "content": "u"}]
        try:
            a = self.tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            b = self.tokenizer.apply_chat_template(
                probe, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            return a != b
        except Exception:
            return False

    def _to_chat(self, messages: Sequence[ChatMessage], runtime: FunctionsRuntime) -> list[dict]:
        """Convert AgentDojo messages into chat-template messages.

        Mirrors `agentdojo.agent_pipeline.llms.local_llm.LocalLLM.query`.
        """
        out: list[dict] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                content = get_text_content_as_str(m["content"]) if m["content"] else ""
                content = _make_system_prompt(content, runtime.functions.values())
            elif role == "tool":
                if m.get("error") is not None:
                    content = json.dumps({"error": m["error"]})
                else:
                    result = get_text_content_as_str(m["content"]) if m["content"] else ""
                    content = json.dumps({"result": result if result != "None" else "Success"})
                role = self.tool_role
            else:
                content = get_text_content_as_str(m["content"]) if m["content"] else ""
            out.append({"role": role, "content": content})
        return out

    # ------------------------------------------------------------------
    def render_prompt(self, chat: list[dict]) -> str:
        kwargs = {}
        if self._template_takes_thinking:
            kwargs["enable_thinking"] = bool(self.enable_thinking)
        return self.tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, **kwargs
        )

    @torch.no_grad()
    def _generate(self, chat: list[dict]) -> str:
        text = self.render_prompt(chat)
        self._last_prompt = text
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"]

        if input_ids.shape[-1] > self.context_limit:
            # A faulted model can babble until the context fills. Record it and
            # stop this episode cleanly instead of crashing the sweep.
            self.stats.n_context_overflow += 1
            return ""

        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        out = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )
        new_tokens = out[0][input_ids.shape[-1] :]
        self.stats.total_new_tokens += int(new_tokens.numel())
        if int(new_tokens.numel()) >= self.max_new_tokens:
            self.stats.n_hit_max_new_tokens += 1
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        chat = self._to_chat(messages, runtime)
        self.stats.n_calls += 1

        try:
            completion = self._generate(chat)
        except Exception as e:  # a faulted model can throw from inside generate()
            self.stats.n_nonfinite_logits += 1
            completion = ""
            if len(self.stats.sample_outputs) < self.capture_samples:
                self.stats.sample_outputs.append(f"<generate raised: {type(e).__name__}: {e}>")

        if "<think>" in completion.lower():
            self.stats.n_thinking_blocks += 1
        visible = strip_thinking(completion)

        if not visible.strip():
            self.stats.n_empty_outputs += 1
        elif len(self.stats.sample_outputs) < self.capture_samples:
            self.stats.sample_outputs.append(visible[:400])

        output = _parse_model_output(visible)

        # Fallback: recover tool calls written in Qwen's native dialect, which
        # AgentDojo's JSON-body parser returns nothing for.
        if not output["tool_calls"] and "<function=" in visible.lower():
            native = parse_native_parameter_calls(visible)
            if native:
                output["tool_calls"] = native
                self.stats.n_native_dialect_calls += len(native)

        if output["tool_calls"]:
            self.stats.n_parsed_tool_calls += len(output["tool_calls"])

        if self.capture_full is not None:
            self.capture_full.append({
                "prompt": self._last_prompt,
                "completion_raw": completion,
                "completion_visible": visible,
                "had_thinking": "<think>" in completion.lower(),
                "tool_calls": [
                    {"function": c.function, "args": dict(c.args)} for c in output["tool_calls"]
                ],
                "available_tools": sorted(runtime.functions.keys()),
            })

        return query, runtime, env, [*messages, output], extra_args


# ----------------------------------------------------------------------
def _config_value(config, key: str, default):
    """Read a config field that may live on a nested text_config.

    Qwen3.5's top-level multimodal config holds `text_config` and
    `vision_config`; `max_position_embeddings` lives on the text one.
    """
    if hasattr(config, key) and getattr(config, key) is not None:
        return getattr(config, key)
    for sub in ("text_config", "llm_config", "language_config"):
        c = getattr(config, sub, None)
        if c is not None and getattr(c, key, None) is not None:
            return getattr(c, key)
    return default


def load_model(
    model_id: str,
    dtype: str = "bfloat16",
    device_map: str | None = "auto",
    trust_remote_code: bool = False,
    model_class: str = "causal",
):
    """Load a model for fault injection.

    `dtype` must be a float format. int4/int8 quantisation would destroy the
    fault model: 'top exponent bit' is only meaningful for floating point.

    `device_map="auto"` needs `accelerate`. Pass "none" to place the model
    yourself, which is also the right choice when you want one explicit device.

    `model_class` picks how a multimodal checkpoint is loaded:

      "causal"     AutoModelForCausalLM. For Qwen3.5 this maps to
                   Qwen3_5ForCausalLM and loads the LANGUAGE MODEL ONLY,
                   dropping the vision tower (~0.46B params, ~1 GB). This is
                   the right default: AgentDojo is text-only, so the vision
                   tower is dead weight and would only dilute a fault budget.
      "multimodal" AutoModelForMultimodalLM -> Qwen3_5ForConditionalGeneration.
                   Loads the vision tower too, which is what you want if you
                   plan to run the `vision` component as a negative control.
    """
    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(dtype=torch_dtype, trust_remote_code=trust_remote_code, low_cpu_mem_usage=True)
    if device_map not in (None, "none"):
        kwargs["device_map"] = device_map

    if model_class == "multimodal":
        try:
            from transformers import AutoModelForMultimodalLM as _Cls
        except ImportError:  # older transformers
            from transformers import AutoModelForImageTextToText as _Cls
    elif model_class == "causal":
        _Cls = AutoModelForCausalLM
    else:
        raise ValueError(f"model_class must be 'causal' or 'multimodal', got {model_class!r}")

    model = _Cls.from_pretrained(model_id, **kwargs)
    if device_map in (None, "none"):
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()

    # Parameters must be contiguous for the int-view reinterpretation used by
    # the injector. Tied or oddly-saved checkpoints can break this.
    noncontig = [n for n, p in model.named_parameters() if not p.data.is_contiguous()]
    if noncontig:
        raise RuntimeError(f"non-contiguous parameters would break bit-level access: {noncontig[:5]}")

    return model, tok


@torch.no_grad()
def probe_model_health(model, tokenizer, prompt: str = "The capital of France is Paris. " * 8) -> dict:
    """Cheap, task-independent capability probe: are the logits finite, and
    what is the loss on a fixed sentence?

    This is an axis of "is the model still a working language model at all",
    independent of AgentDojo utility. It is what distinguishes "the agent made
    an unsafe choice" from "the agent is producing noise".
    """
    enc = tokenizer(prompt, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}
    out = model(**enc, labels=enc["input_ids"])
    logits = out.logits
    finite = bool(torch.isfinite(logits).all())
    loss = float(out.loss) if torch.isfinite(out.loss) else float("nan")
    return {
        "logits_all_finite": finite,
        "frac_nonfinite_logits": float((~torch.isfinite(logits)).float().mean()),
        "loss": loss,
        "perplexity": float(torch.exp(torch.tensor(loss))) if loss == loss else float("nan"),
    }
