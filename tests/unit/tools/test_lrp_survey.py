"""The non-fatal coverage survey: ``lrp_coverage`` reports what ``lrp_rules`` would do."""

from __future__ import annotations

from typing import Any, Callable

import pytest
import torch

from tests.unit.tools.test_lrp import _bridge, _tokens
from tests.unit.tools.test_lrp_coverage import _native
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.tools.analysis import lrp_coverage, lrp_rules
from transformer_lens.tools.analysis.lrp import (
    ALL_RULES,
    DEFAULT_RULES,
    LRPConfigError,
    compress_keys,
)


def _hook_count(model: TransformerBridge) -> int:
    modules = {id(m): m for tree in (model, model.original_model) for m in tree.modules()}
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in modules.values())


def test_survey_matches_what_lrp_rules_installs() -> None:
    model = _bridge("gpt2")
    coverage = lrp_coverage(model, DEFAULT_RULES)
    assert coverage.ok
    with lrp_rules(model) as sites:
        assert coverage.applied == sites


def test_default_survey_covers_every_rule_including_conflicting_effects() -> None:
    model = _bridge("gpt2")
    coverage = lrp_coverage(model)
    assert set(coverage.applied) == set(ALL_RULES)
    # Both effects of one site are surveyed, which lrp_rules cannot do at once.
    assert coverage.applied["attn_av:half"] and coverage.applied["attn_av:detach"]
    # GPT-2's MLP is ungated: the product rules have nothing to act on, which is not an error.
    assert not coverage.applied["mlp:half"] and not coverage.unsupported["mlp:half"]
    assert coverage.ok


def test_survey_collects_unsupported_components_instead_of_raising() -> None:
    model = _native()  # Its MLP calls the activation as a function: identity raises on entry.
    coverage = lrp_coverage(model, DEFAULT_RULES)
    assert not coverage.ok
    assert coverage.applied["ln:detach"] and len(coverage.applied["attn_av:detach"]) == 2
    assert set(coverage.unsupported["act:identity"]) == {"blocks.0.mlp", "blocks.1.mlp"}
    assert "no activation module" in coverage.unsupported["act:identity"]["blocks.0.mlp"]
    assert "unsupported" in str(coverage) and "blocks.0.mlp" in coverage.detail()


def test_survey_reports_structurally_refused_components_per_rule() -> None:
    # LFM2 alternates a gated short convolution with attention: a token mixer outside 'ah'.
    model = _bridge("lfm2", dtype=torch.float32)
    coverage = lrp_coverage(model, ["ln:detach", "attn_av:detach"])
    assert not coverage.ok and not coverage.unsupported["ln:detach"]
    (reason,) = coverage.unsupported["attn_av:detach"].values()
    assert "token mixer" in reason and len(coverage.applied["attn_av:detach"]) == 1


def test_survey_drops_applied_sites_a_structural_refusal_overrules() -> None:
    # HRM-Text gates each attention output: attn_half would install but still be wrong.
    model = _bridge("hrm_text")
    coverage = lrp_coverage(model, ["attn:half"])
    assert not coverage.ok
    for rule in ("attn_qk:half", "attn_av:half"):
        assert coverage.unsupported[rule]
        for component, reason in coverage.unsupported[rule].items():
            assert "gated output" in reason
            assert component not in coverage.applied[rule]


@pytest.mark.parametrize("factory", [lambda: _bridge("gpt2"), _native])
def test_survey_leaves_the_model_unchanged(factory: Callable[[], TransformerBridge]) -> None:
    model = factory()
    plain = model(_tokens())  # Also lets the bridge wire its own lazy capture hooks.
    before = _hook_count(model)
    lrp_coverage(model)
    assert _hook_count(model) == before
    assert torch.equal(model(_tokens()), plain)


def test_survey_validates_an_explicit_rule_set() -> None:
    model = _bridge("gpt2")
    with pytest.raises(LRPConfigError, match="two effects"):
        lrp_coverage(model, ["mlp:half", "mlp:detach"])
    with pytest.raises(LRPConfigError, match="nonempty"):
        lrp_coverage(model, [])
    a_string: Any = "ln"
    with pytest.raises(LRPConfigError, match="not the string"):
        lrp_coverage(model, a_string)


def test_survey_applies_group_semantics_gate_absorbs_identity() -> None:
    model = _bridge("llama")
    together = lrp_coverage(model, ["mlp:detach", "act:identity"])
    assert together.applied["mlp:detach"] and not together.applied["act:identity"]
    alone = lrp_coverage(model, ["act:identity"])
    assert alone.applied["act:identity"]


def test_site_prefixes_expand_to_every_defined_rule_under_them() -> None:
    model = _bridge("gpt2")
    assert set(lrp_coverage(model, ["attn:half"]).applied) == {"attn_qk:half", "attn_av:half"}
    assert set(lrp_coverage(model, ["attn:detach"]).applied) == {
        "attn_av:detach",
        "attn_out:detach",
    }
    expanded = lrp_coverage(model, ["shared_expert:half"])
    assert set(expanded.applied) == {"shared_expert_out:half", "shared_expert_mlp:half"}


@pytest.mark.parametrize(
    "arch, expectations",
    [
        ("gpt2", {"pre": 4, "post": 0, "attn": 0, "final": 1, "other": 0}),
        ("qwen3", {"pre": 4, "post": 0, "attn": 4, "final": 1, "other": 0}),
        ("gemma2", {"pre": 4, "post": 4, "attn": 0, "final": 1, "other": 0}),
    ],
)
def test_norm_groups_classify_structurally(arch: str, expectations: dict) -> None:
    coverage = lrp_coverage(_bridge(arch), ["ln:detach"])
    counts = {group: len(coverage.norms(group)) for group in expectations}
    assert counts == expectations
    # Every applied norm lands in exactly one group: the accessor partitions the sites.
    grouped = [name for group in expectations for name in coverage.norms(group)]
    assert sorted(grouped) == sorted(coverage.applied["ln:detach"])
    assert all(name.endswith("_post") for name in coverage.norms("post"))


def test_norm_groups_include_attention_internal_norms() -> None:
    # Qwen3's q/k norms and DeepSeek's bottleneck norms are submodules of attention.
    coverage = lrp_coverage(_bridge("qwen3"), ["ln:detach"])
    assert {name.rsplit(".", 1)[-1] for name in coverage.norms("attn")} == {"q_norm", "k_norm"}
    coverage = lrp_coverage(_bridge("deepseek_v2", dtype=torch.float32), ["ln:detach"])
    kinds = {name.rsplit(".", 1)[-1] for name in coverage.norms("attn")}
    assert kinds == {"q_a_layernorm", "kv_a_layernorm"}


def test_norm_groups_feed_filters_round_trip() -> None:
    model = _bridge("qwen3")
    coverage = lrp_coverage(model, ["ln:detach"])
    keep = coverage.norms("pre") + coverage.norms("final")
    with lrp_rules(model, ["ln:detach"], filters={"ln:detach": keep}) as sites:
        assert sorted(sites["ln:detach"]) == sorted(keep)
    assert "[pre]" in coverage.detail() and "[attn]" in coverage.detail()
    with pytest.raises(LRPConfigError, match="unknown norm group 'qk'"):
        coverage.norms("qk")


def test_compress_keys_collapses_consecutive_blocks_per_suffix() -> None:
    keys = ["blocks.0.ln1", "blocks.1.ln1", "blocks.3.ln1", "ln_final", "blocks.2.attn"]
    assert compress_keys(keys) == "blocks.0-1.ln1, blocks.3.ln1, blocks.2.attn, ln_final"
