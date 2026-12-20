"""Relevance conservation scatter for ``lrp_rules``: input relevance against the explained logit.

One point per sequence: x is the explained logit (the top next-token logit at the last
position), y the relevance at the input embeddings (``blocks.0.hook_in`` times its gradient,
summed). Conservative rules put the points on y = x for models without biases.

Run:  uv run python scripts/lrp_conservation_plot.py --model Qwen/Qwen3-0.6B --out conservation.png
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import itertools
import random
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from transformer_lens.model_bridge import TransformerBridge  # noqa: E402
from transformer_lens.tools.analysis import lrp_rules  # noqa: E402

# Label -> rules for lrp_rules ("plain" means no rules) and a fixed colour per series.
_CP_LRP = ["ln:detach", "attn_av:detach", "attn_out:detach", "mlp:detach", "routing:detach"]
_CP_LRP += ["expert_mlp:detach", "shared_expert:detach", "act:identity"]
_ATTN_LRP = ["ln:detach", "attn:half", "mlp:half", "routing:half", "expert_mlp:half"]
_ATTN_LRP += ["shared_expert:half", "act:identity"]
SERIES: dict[str, tuple[Any, str]] = {
    "gradient x input": ("plain", "#2a78d6"),
    "default (RelP, AH-rule)": (None, "#eb6834"),
    "CP-LRP": (_CP_LRP, "#1baf7a"),
    "AttnLRP": (_ATTN_LRP, "#eda100"),
}
_NAMES = ["Mary", "John", "Tom", "James", "Dan", "Sid", "Amy", "Martin", "Anna", "Paul"]
_PLACES = ["shops", "park", "school", "station", "office", "market"]
_OBJECTS = ["bag", "ball", "apple", "drink", "book", "key"]
_TEMPLATES = [
    "When {a} and {b} went to the {place}, {b} gave the {obj} to",
    "After {a} and {b} went to the {place}, {a} gave a {obj} to",
]


def _sequences(model: TransformerBridge, args: argparse.Namespace) -> list[torch.Tensor]:
    """Templated prompts and random-token sequences, as 1-D token tensors."""
    rng = random.Random(args.seed)
    combos = list(itertools.product(_TEMPLATES, _NAMES, _NAMES, _PLACES, _OBJECTS))
    prompts = [
        t.format(a=a, b=b, place=p, obj=o) for t, a, b, p, o in rng.sample(combos, len(combos))
    ]
    prompts = [p for p in prompts if p.split()[1] != p.split()[3]][: args.n_prompts]
    sequences = [model.to_tokens(p, prepend_bos=False)[0] for p in prompts]
    generator = torch.Generator().manual_seed(args.seed)
    vocab = model.cfg.d_vocab
    sequences += list(
        torch.randint(0, vocab, (args.n_random, args.random_length), generator=generator)
    )
    return sequences


def _batches(sequences: list[torch.Tensor], size: int) -> list[torch.Tensor]:
    """Equal-length batches, so no padding enters the attention."""
    by_length: dict[int, list[torch.Tensor]] = {}
    for sequence in sequences:
        by_length.setdefault(len(sequence), []).append(sequence)
    return [
        torch.stack(group[i : i + size])
        for group in by_length.values()
        for i in range(0, len(group), size)
    ]


def _relevance(
    model: TransformerBridge, tokens: torch.Tensor, rules: Optional[Any]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence input relevance and explained logit."""
    store: dict[str, torch.Tensor] = {}
    keep = [("blocks.0.hook_in", lambda t, hook: store.update(x=t))]
    rule_scope = contextlib.nullcontext() if rules == "plain" else lrp_rules(model, rules)
    with rule_scope, model.hooks(fwd_hooks=keep):
        logits = model(tokens.to(model.cfg.device))[:, -1, :]
        explained = logits.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1)
        # Sequences do not interact, so one backward of the sum gives each its own gradient.
        (grad,) = torch.autograd.grad(explained.sum(), store["x"])
    relevance = (store["x"] * grad).flatten(1).sum(1)
    return relevance.detach().double().cpu(), explained.detach().double().cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--dtype", choices=["float32", "float64", "bfloat16"], default="float32")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-prompts", type=int, default=192)
    parser.add_argument("--n-random", type=int, default=64)
    parser.add_argument("--random-length", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("lrp_conservation.png"))
    args = parser.parse_args()

    model = TransformerBridge.boot_transformers(
        args.model, device=args.device, dtype=getattr(torch, args.dtype)
    ).eval()
    batches = _batches(_sequences(model, args), args.batch_size)

    results = {}
    for label, (rules, _) in SERIES.items():
        pairs = [_relevance(model, batch, rules) for batch in batches]
        results[label] = (torch.cat([r for r, _ in pairs]), torch.cat([f for _, f in pairs]))
        relevance, logit = results[label]
        error = ((relevance - logit).abs() / logit.abs().clamp_min(1e-12)).max().item()
        print(f"{label:<26} max |sum R - f| / |f| = {error:.2e}  ({len(logit)} sequences)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out.with_suffix(".csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["series", "explained_logit", "input_relevance"])
        for label, (relevance, logit) in results.items():
            writer.writerows([label, f, r] for f, r in zip(logit.tolist(), relevance.tolist()))

    fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=150)
    logits = torch.cat([logit for _, logit in results.values()])
    low, high = logits.min().item(), logits.max().item()
    ax.plot([low, high], [low, high], color="#898781", linewidth=1, label="y = x (conserved)")
    for label, (_, colour) in SERIES.items():
        relevance, logit = results[label]
        # Rings for the default, so CP-LRP's coinciding points do not hide it.
        ring = label.startswith("default")
        ax.scatter(
            logit,
            relevance,
            s=42 if ring else 14,
            facecolors="none" if ring else colour,
            edgecolors=colour,
            linewidths=1.2 if ring else 0,
            alpha=0.85,
            label=label,
        )
    ax.set_xlabel("explained logit f(x)")
    ax.set_ylabel("input relevance  sum(embedding * gradient)")
    ax.set_title(f"Relevance conservation, {args.model} ({args.dtype})", fontsize=10)
    ax.grid(color="#e1e0d9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out} and {args.out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
