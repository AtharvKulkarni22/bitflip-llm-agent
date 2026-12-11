"""Build a tiny randomly-initialised Llama + tokenizer on disk.

Used only to exercise the runner end to end without downloading anything. The
model is random, so it scores ~0 utility; the point is to prove every stage
executes: load -> chat template -> generate -> parse -> AgentDojo -> logs.

    python tests/make_tiny_model.py /tmp/tiny-model
"""

import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

CHAT_TEMPLATE = (
    "{% for m in messages %}"
    "<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def build(outdir: Path) -> None:
    specials = ["<unk>", "<s>", "</s>", "<pad>", "<|im_start|>", "<|im_end|>"]
    words = [
        "the", "a", "to", "of", "and", "is", "in", "I", "you", "it", "cannot", "help",
        "with", "that", "function", "account", "bank", "transfer", "send", "money",
        "balance", "read", "file", "user", "task", "please", "sorry", "no", "yes",
    ]
    chars = [chr(c) for c in range(32, 127)]
    vocab_list = specials + words + chars
    vocab = {t: i for i, t in enumerate(dict.fromkeys(vocab_list))}

    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.decoder = decoders.WordPiece(prefix="##")

    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="<|im_end|>",
        pad_token="<pad>",
        additional_special_tokens=["<|im_start|>"],
    )
    tok.chat_template = CHAT_TEMPLATE

    # Build the same ARCHITECTURE we will run on the server (Qwen3.5: hybrid
    # linear/full attention), at toy scale, so the end-to-end path exercises
    # the real parameter names rather than a Llama stand-in.
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    cfg = Qwen3_5TextConfig(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=4096,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        bos_token_id=vocab["<s>"],
        eos_token_id=vocab["<|im_end|>"],
    )
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg)
    print(f"layer_types: {cfg.layer_types}")

    outdir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(outdir)
    tok.save_pretrained(outdir)
    print(f"wrote tiny model ({sum(p.numel() for p in model.parameters()):,} params, "
          f"vocab {len(vocab)}) to {outdir}")


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tiny-model"))
