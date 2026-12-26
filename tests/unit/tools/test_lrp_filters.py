"""Per-rule names filters: rules apply only to the components their filter admits."""

from __future__ import annotations

import types
import warnings
from typing import Any

import pytest
import torch

from tests.unit.tools.test_lrp import (
    _bridge,
    _constant_gate_mlp,
    _divide_gradient,
    _input_grad,
    _llava,
    _tokens,
)
from tests.unit.tools.test_lrp_errors import _with_stub
from transformer_lens.model_bridge.generalized_components import GatedRMSNormBridge
from transformer_lens.tools.analysis import lrp_coverage, lrp_rules
from transformer_lens.tools.analysis.lrp import LRPConfigError, LRPWarning


def test_filter_forms_select_by_canonical_name() -> None:
    model = _bridge("gpt2")
    with lrp_rules(model, ["ln:detach"], filters={"ln:detach": "blocks.1.ln2"}) as sites:
        assert sites["ln:detach"] == ["blocks.1.ln2"]  # A string is one exact name.
    chosen = ["blocks.0.ln1", "ln_final"]
    with lrp_rules(model, ["ln:detach"], filters={"ln:detach": chosen}) as sites:
        assert sites["ln:detach"] == chosen
    with lrp_rules(
        model, ["ln:detach"], filters={"ln:detach": lambda name: name.endswith("ln2")}
    ) as sites:
        assert sites["ln:detach"] == ["blocks.0.ln2", "blocks.1.ln2"]
        # Round trip: the yielded names are valid filter input.
        reselected = sites["ln:detach"]
    with lrp_rules(model, ["ln:detach"], filters={"ln:detach": reselected}) as sites:
        assert sites["ln:detach"] == reselected
    # A filter that admits everything changes nothing.
    _, grad, _ = _input_grad(model, ["ln:detach"])
    _, same, _ = _input_grad(model, ["ln:detach"], filters={"ln:detach": lambda name: True})
    assert torch.equal(grad, same)


def test_filtered_ln_matches_a_selectively_detached_oracle() -> None:
    model = _bridge("gpt2")
    kept = "blocks.0.ln1"
    _, grad, _ = _input_grad(model, ["ln:detach"], filters={"ln:detach": lambda name: name != kept})
    scale_names = [f"blocks.{i}.{ln}.hook_scale" for i in range(2) for ln in ("ln1", "ln2")]
    scale_names.append("ln_final.hook_scale")
    detach = tuple(
        (name, lambda t, hook: t.detach()) for name in scale_names if not name.startswith(kept)
    )
    _, oracle, _ = _input_grad(model, "plain", fwd_hooks=detach)
    torch.testing.assert_close(grad, oracle, rtol=0, atol=1e-12)
    assert not torch.equal(grad, _input_grad(model, ["ln:detach"])[1])


@pytest.mark.parametrize(
    "filters, match",
    [
        ({"softmax": None}, "filters key 'softmax' is not a rule"),
        ({"ln": lambda n: True}, "filters key 'ln' is not a rule"),
        ({"mlp:half": lambda n: True}, "'mlp:half', which is not in the requested rules"),
        ({"attn:half": None, "attn_qk:half": None}, "both cover 'attn_qk:half'"),
        ({"ln:detach": 3}, "must be None, a name, a sequence of names or a callable"),
        ({"ln:detach": [3]}, "must contain only component names"),
    ],
)
def test_invalid_filters_name_the_problem(filters: Any, match: str) -> None:
    model = _bridge("gpt2")
    rules = ["ln:detach", "attn_qk:half", "attn_av:half"]
    with pytest.raises(LRPConfigError, match=match):
        with lrp_rules(model, rules, filters=filters):
            pass


def test_filter_that_excludes_everything_warns_even_for_presets() -> None:
    model = _bridge("gpt2")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with lrp_rules(model, filters={"ln:detach": "no.such.norm"}):
            pass
    messages = [str(w.message) for w in caught if issubclass(w.category, LRPWarning)]
    assert len(messages) == 1 and "excluded every one of its" in messages[0]


def test_detach_identity_interplay_is_per_component() -> None:
    # mlp:detach filtered to block 1 only: block 0's activation falls to act:identity.
    model = _bridge("llama")
    filters = {"mlp:detach": ["blocks.1.mlp"]}
    with lrp_rules(model, ["mlp:detach", "act:identity"], filters=filters) as sites:
        assert sites["mlp:detach"] == ["blocks.1.mlp"]
        assert sites["act:identity"] == ["blocks.0.mlp"]
    _, grad, _ = _input_grad(model, ["mlp:detach", "act:identity"], filters=filters)
    oracle_model = _bridge("llama")
    hf_mlps = [block.mlp.original_component for block in oracle_model.blocks]
    setattr(hf_mlps[1], "forward", types.MethodType(_constant_gate_mlp, hf_mlps[1]))
    act = hf_mlps[0].act_fn
    handle = act.register_forward_hook(lambda m, args, y: args[0] * (y / args[0]).detach())
    try:
        _, oracle, _ = _input_grad(oracle_model, "plain")
    finally:
        handle.remove()
    torch.testing.assert_close(grad, oracle, rtol=0, atol=1e-12)


def test_attention_cells_filter_per_module() -> None:
    # attn_qk:half off block 0: that attention gets the uniform rule on pattern @ V only.
    model = _bridge("llama")
    filters = {"attn_qk:half": lambda name: name != "blocks.0.attn"}
    with lrp_rules(model, ["attn:half"], filters=filters) as sites:
        assert sites["attn_qk:half"] == ["blocks.1.attn"]
        assert sites["attn_av:half"] == ["blocks.0.attn", "blocks.1.attn"]
    _, grad, _ = _input_grad(model, ["attn:half"], filters=filters)
    pattern = [
        (f"blocks.{i}.attn.hook_pattern", lambda t, hook, d=d: _divide_gradient(t, d))
        for i, d in ((0, 2), (1, 4))
    ]
    halve_v = [
        (f"blocks.{i}.attn.hook_v", lambda t, hook: _divide_gradient(t, 2)) for i in range(2)
    ]
    _, oracle, _ = _input_grad(model, "plain", fwd_hooks=tuple(pattern + halve_v))
    torch.testing.assert_close(grad, oracle, rtol=1e-9, atol=1e-11)


def test_exclusion_suppresses_structural_refusals() -> None:
    # A gated norm refuses 'ln:detach'; excluding it is a deliberate, visible opt-out.
    model = _with_stub(GatedRMSNormBridge("stub"))
    with pytest.raises(NotImplementedError, match="gated norm"):
        with lrp_rules(model):
            pass
    keep_real_norms = {"ln:detach": lambda name: name.startswith(("blocks", "ln_final"))}
    with lrp_rules(model, filters=keep_real_norms) as sites:
        assert sites["ln:detach"]


def test_exclusion_unlocks_a_hybrid_stack_per_component() -> None:
    # LFM2 alternates a gated short convolution with attention: excluding the conv mixer
    # from the attention rule lets the attention layer take it (the old all-or-nothing
    # refusal would reject the whole model).
    model = _bridge("lfm2", dtype=torch.float32)
    rules = ["ln:detach", "attn_av:detach"]
    with pytest.raises(NotImplementedError, match="token mixer"):
        with lrp_rules(model, rules):
            pass
    filters = {"attn_av:detach": lambda name: ".attn" in name}
    with lrp_rules(model, rules, filters=filters) as sites:
        assert len(sites["attn_av:detach"]) == 1
    _input_grad(model, rules, filters=filters)
    coverage = lrp_coverage(model, rules, filters=filters)
    assert coverage.ok and not coverage.unsupported["attn_av:detach"]


def test_coverage_reports_excluded_components() -> None:
    model = _bridge("gpt2")
    coverage = lrp_coverage(
        model, ["ln:detach", "act:identity"], filters={"ln:detach": ["blocks.0.ln1"]}
    )
    assert coverage.ok and coverage.applied["ln:detach"] == ["blocks.0.ln1"]
    assert len(coverage.excluded["ln:detach"]) == 4 and not coverage.excluded["act:identity"]
    assert "excluded 4" in str(coverage) and "excluded" in coverage.detail()


def test_disjoint_filters_allow_opposing_effects_across_components() -> None:
    # Block 0 gets AttnLRP (attn:half + mlp:half); block 1 gets CP-LRP (attn_av:detach + mlp:detach).
    model = _bridge("llama")
    in_b0 = lambda name: name.startswith("blocks.0.")
    in_b1 = lambda name: name.startswith("blocks.1.")
    rules = [
        "ln:detach",
        "act:identity",
        "attn:half",
        "mlp:half",
        "attn_av:detach",
        "mlp:detach",
    ]
    filters: dict[str, Any] = {
        "attn:half": in_b0,
        "mlp:half": in_b0,
        "attn_av:detach": in_b1,
        "mlp:detach": in_b1,
    }
    cov = lrp_coverage(model, rules, filters=filters)
    assert cov.ok
    assert cov.applied["attn_qk:half"] == ["blocks.0.attn"]
    assert cov.applied["attn_av:detach"] == ["blocks.1.attn"]
    assert cov.applied["mlp:half"] == ["blocks.0.mlp"]
    assert cov.applied["mlp:detach"] == ["blocks.1.mlp"]
    assert cov.applied["act:identity"] == ["blocks.0.mlp"]

    _, grad, _ = _input_grad(model, rules, filters=filters)

    # Independent oracle: lrp_rules handles only ln:detach, while block 0 manually divides
    # QK/AV/MLP products by 2 + act identity and block 1 detaches pattern + constant MLP gate.
    oracle_model = _bridge("llama")
    hf_mlp_0 = oracle_model.blocks[0].mlp.original_component
    hf_mlp_1 = oracle_model.blocks[1].mlp.original_component
    setattr(hf_mlp_1, "forward", types.MethodType(_constant_gate_mlp, hf_mlp_1))
    act_handle = hf_mlp_0.act_fn.register_forward_hook(
        lambda m, args, y: args[0] * (y / args[0]).detach()
    )
    fwd_hooks = (
        ("blocks.0.attn.hook_pattern", lambda t, hook: _divide_gradient(t, 4)),
        ("blocks.0.attn.hook_v", lambda t, hook: _divide_gradient(t, 2)),
        ("blocks.0.mlp.out.hook_in", lambda t, hook: _divide_gradient(t, 2)),
        ("blocks.1.attn.hook_pattern", lambda t, hook: t.detach()),
    )
    try:
        _, oracle, _ = _input_grad(oracle_model, ["ln:detach"], fwd_hooks=fwd_hooks)
    finally:
        act_handle.remove()
    torch.testing.assert_close(grad, oracle, rtol=1e-12, atol=1e-12)


def test_overlapping_or_half_filtered_opposing_effects_raise_config_error() -> None:
    model = _bridge("llama")
    # Filtering only one of two opposing rules still leaves them colliding on that component.
    with pytest.raises(LRPConfigError, match="filter both onto disjoint components"):
        with lrp_rules(
            model,
            ["attn:half", "attn_av:detach"],
            filters={"attn:half": "blocks.0.attn"},
        ):
            pass
    # Filtering both with an overlap names the colliding component.
    with pytest.raises(LRPConfigError, match="two effects.*'blocks.0.attn'"):
        with lrp_rules(
            model,
            ["attn:half", "attn_av:detach"],
            filters={
                "attn:half": ["blocks.0.attn"],
                "attn_av:detach": ["blocks.0.attn", "blocks.1.attn"],
            },
        ):
            pass
    with pytest.raises(LRPConfigError, match="no gradient through QK\\^T.*'blocks.1.attn'"):
        lrp_coverage(
            model,
            ["attn_qk:half", "attn_av:detach"],
            filters={
                "attn_qk:half": ["blocks.0.attn", "blocks.1.attn"],
                "attn_av:detach": ["blocks.1.attn"],
            },
        )


def test_multimodal_distinct_vision_and_language_rules() -> None:
    import jaxtyping

    model = _llava()
    is_vision = lambda name: name.startswith("vision_")
    is_lang = lambda name: not is_vision(name)
    rules = ["ln:detach", "act:identity", "attn:half", "mlp:half", "attn_av:detach"]
    filters: dict[str, Any] = {"attn:half": is_lang, "attn_av:detach": is_vision}

    tokens = _tokens()
    tokens[0, 1:5] = 49
    pixels = torch.randn(1, 3, 28, 28, dtype=torch.float64, requires_grad=True)
    jaxtyping.config.update("jaxtyping_disable", True)
    try:
        with lrp_rules(model, rules, filters=filters) as sites:
            logit = model(tokens, pixel_values=pixels)[0, -1, 7]
            (grad_mixed,) = torch.autograd.grad(logit, pixels)
        with lrp_rules(model, "attnlrp"):
            logit_attn = model(tokens, pixel_values=pixels)[0, -1, 7]
            (grad_attnlrp,) = torch.autograd.grad(logit_attn, pixels)
    finally:
        jaxtyping.config.update("jaxtyping_disable", False)

    assert all(s.startswith("blocks.") for s in sites["attn_qk:half"])
    assert all(s.startswith("vision_encoder.") for s in sites["attn_av:detach"])
    assert torch.isfinite(grad_mixed).all() and not torch.allclose(grad_mixed, grad_attnlrp)
