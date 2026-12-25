"""End-to-end integration tests for LRP rules on a pretrained ``TransformerBridge``."""

from __future__ import annotations

import pytest
import torch

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.tools.analysis import (
    EdgeAttributionConfig,
    attribution_patch,
    lrp_coverage,
    lrp_rules,
)
from transformer_lens.tools.analysis.attribution_patching import (
    cache_activation_and_gradient,
)
from transformer_lens.tools.analysis.lrp import PRESETS


@pytest.fixture(scope="module")
def gpt2_model() -> TransformerBridge:
    return TransformerBridge.boot_transformers("gpt2", device="cpu", dtype=torch.float32).eval()


def test_coverage_and_presets_on_pretrained_gpt2(gpt2_model: TransformerBridge) -> None:
    full_survey = lrp_coverage(gpt2_model)
    assert full_survey.ok
    for preset in PRESETS:
        cov = lrp_coverage(gpt2_model, preset)
        assert cov.ok
        assert len(cov.applied["ln:detach"]) == 2 * gpt2_model.cfg.n_layers + 1


def test_ioi_token_and_head_attribution_on_pretrained_gpt2(
    gpt2_model: TransformerBridge,
) -> None:
    prompt = "When John and Mary went to the shops, Mary gave the bag to"
    tokens = gpt2_model.to_tokens(prompt)
    john = gpt2_model.to_single_token(" John")
    mary = gpt2_model.to_single_token(" Mary")

    def logit_diff(logits: torch.Tensor) -> torch.Tensor:
        return logits[0, -1, john] - logits[0, -1, mary]

    with torch.no_grad():
        baseline = gpt2_model(tokens)

    names = ["blocks.0.hook_in", "blocks.9.attn.hook_z", "blocks.9.mlp.hook_post"]
    plain_cache = cache_activation_and_gradient(gpt2_model, tokens, logit_diff, names_filter=names)

    with lrp_rules(gpt2_model, "cplrp"):
        with torch.no_grad():
            assert torch.equal(gpt2_model(tokens), baseline)
        lrp_cache = cache_activation_and_gradient(
            gpt2_model, tokens, logit_diff, names_filter=names
        )

    plain_grad = plain_cache.gradients["blocks.0.hook_in"]
    lrp_grad = lrp_cache.gradients["blocks.0.hook_in"]
    head_grad = lrp_cache.gradients["blocks.9.attn.hook_z"]
    assert plain_grad is not None and lrp_grad is not None and head_grad is not None

    plain_tok = (plain_cache.activations["blocks.0.hook_in"] * plain_grad).sum(-1)[0]
    lrp_tok = (lrp_cache.activations["blocks.0.hook_in"] * lrp_grad).sum(-1)[0]
    assert not torch.allclose(lrp_tok, plain_tok)
    # On this IOI prompt, the indirect object token " John" carries positive relevance.
    john_positions = (tokens[0] == john).nonzero(as_tuple=True)[0]
    assert len(john_positions) == 1
    assert float(lrp_tok[john_positions[0]]) > 0.0

    head_rel = (lrp_cache.activations["blocks.9.attn.hook_z"] * head_grad).sum(dim=(0, 1, 3))
    assert head_rel.shape == (gpt2_model.cfg.n_heads,)
    assert torch.isfinite(head_rel).all()


@pytest.mark.parametrize("preset", ["cplrp", "relp_ah"])
def test_input_and_bias_relevance_conserve_pretrained_logit(
    gpt2_model: TransformerBridge, preset: str
) -> None:
    tokens = gpt2_model.to_tokens("The Eiffel Tower is in the city of")
    paris = gpt2_model.to_single_token(" Paris")
    biases = [
        param
        for name, param in gpt2_model.named_parameters()
        if name.endswith("bias") and "embed" not in name
    ]
    store: dict[str, torch.Tensor] = {}
    keep = [("blocks.0.hook_in", lambda t, hook: store.update(resid=t))]
    with lrp_rules(gpt2_model, preset), gpt2_model.hooks(fwd_hooks=keep):
        logit = gpt2_model(tokens)[0, -1, paris]
        resid_grad, *bias_grads = torch.autograd.grad(
            logit, [store["resid"], *biases], allow_unused=True
        )
    input_rel = (store["resid"].double() * resid_grad.double()).sum()
    bias_rel = sum(
        (b.double() * g.double()).sum() for b, g in zip(biases, bias_grads) if g is not None
    )
    torch.testing.assert_close(input_rel + bias_rel, logit.detach().double(), rtol=1e-4, atol=1e-4)


def test_relevance_patching_node_and_edge_consistency_on_pretrained_gpt2(
    gpt2_model: TransformerBridge,
) -> None:
    clean = gpt2_model.to_tokens("When John and Mary went to the shops, Mary gave the bag to")
    corrupt = gpt2_model.to_tokens("When John and Mary went to the shops, John gave the bag to")
    john = gpt2_model.to_single_token(" John")
    mary = gpt2_model.to_single_token(" Mary")

    def metric(logits: torch.Tensor) -> torch.Tensor:
        return logits[0, -1, john] - logits[0, -1, mary]

    with lrp_rules(gpt2_model, "relp_ah"):
        nodes = attribution_patch(gpt2_model, clean, corrupt, metric)
        edges = attribution_patch(
            gpt2_model, clean, corrupt, metric, EdgeAttributionConfig(granularity="edge")
        )
    for node, score in nodes.node_scores.items():
        assert edges.node_scores[node] == pytest.approx(score, rel=1e-4, abs=1e-4)
    qk_scores = [
        s for (_, reader), s in edges.edge_scores.items() if reader.kind in ("q_input", "k_input")
    ]
    assert qk_scores and all(score == 0.0 for score in qk_scores)
