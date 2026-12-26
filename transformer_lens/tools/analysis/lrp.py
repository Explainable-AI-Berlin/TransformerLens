"""Layer-wise Relevance Propagation (LRP) rules for ``TransformerBridge`` backward passes.

:func:`lrp_rules` is a context manager that modifies backward passes through normalization
layers, attention products, gated MLPs/MoEs, and elementwise activations so that
``activation * gradient`` at a hook point gives its LRP relevance while keeping the forward
pass bit-identical.

Each rule has the form ``"site:effect"``:

- **Sites:** ``ln``, ``act``, ``mlp``, ``attn_qk``, ``attn_av``, ``attn_out``, ``routing``,
  ``expert_mlp``, ``shared_expert_out``, ``shared_expert_mlp``. Shorthand prefixes expand to
  every matching ``<prefix>_*`` site supporting that effect: ``"attn:half"`` expands to
  ``["attn_qk:half", "attn_av:half"]``, ``"attn:detach"`` to
  ``["attn_av:detach", "attn_out:detach"]``, and ``"shared_expert:<effect>"`` to
  ``["shared_expert_out:<effect>", "shared_expert_mlp:<effect>"]``.
- **Effects:**

  - ``half`` — halves the gradient into each factor of a two-factor product (the uniform /
    Half-rule of Arras et al., 2019; Achtibat et al., 2024).
  - ``detach`` — treats a product's modulating factor (or a norm's scale) as a constant of
    the forward pass so it receives zero gradient (CP-LRP; Ali et al., 2022).
  - ``identity`` — rewires an elementwise activation's backward multiplier as ``f(x) / x``
    (Rezaei Jafari et al., 2024).

Named presets select standard rule sets from the literature:

- ``"attnlrp"`` *(default)* — Achtibat et al. (2024), *AttnLRP*: uniform ``:half`` rule on
  attention (``QK^T`` and ``pattern @ V``) and gated MLP/MoE products, ``ln:detach``, and
  ``act:identity``.
- ``"cplrp"`` — Ali et al. (2022), *CP-LRP*: detached attention pattern (``attn_av:detach``,
  the AH-rule) and detached product gates, ``ln:detach``, and ``act:identity`` (conserves
  relevance on bias-free dense and MoE models).
- ``"relp"`` — Rezaei Jafari et al. (2025), *RelP*: ``:half`` rule on gated MLP/MoE products
  with plain attention gradients, ``ln:detach``, and ``act:identity``.
- ``"relp_ah"`` — Rezaei Jafari et al. (2025) + Ali et al. (2022): *RelP* combined with the
  AH-rule (``attn_av:detach`` / ``attn_out:detach``; conserves relevance on bias-free dense
  models).

:func:`lrp_coverage` surveys which components a rule set covers on a given model without
running a forward pass or raising on unsupported modules.

First-order gradients and eager execution only (not ``torch.compile`` or gradient
checkpointing). See ``docs/source/content/lrp.md`` for workflows, presets, and architecture
tables.

References:
    - Ali et al. (2022), "XAI for Transformers: Better Explanations through Conservative
      Propagation," ICML — LN-rule, AH-rule, and constant gates (CP-LRP).
    - Arras, Osman, Müller and Samek (2019), "Evaluating Recurrent Neural Network
      Explanations," BlackboxNLP — Half-rule for multiplicative gates.
    - Achtibat et al. (2024), "AttnLRP: Attention-Aware Layer-Wise Relevance Propagation
      for Transformers," ICML — uniform rule on attention and gated products.
    - Rezaei Jafari et al. (2024), "MambaLRP: Explaining Selective State Space Sequence
      Models," NeurIPS — Identity-rule for elementwise activations.
    - Rezaei Jafari, Eberle, Khakzar and Nanda (2025), "RelP: Faithful and Efficient
      Circuit Discovery in Language Models via Relevance Patching," arXiv:2508.21258.
"""

from __future__ import annotations

import itertools
import sys
import warnings
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    Union,
)

import torch
from torch import nn
from torch.autograd.function import once_differentiable

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.generalized_components import (
    AltUpBlockBridge,
    AttentionBridge,
    BertPoolerBridge,
    BlockBridge,
    GatedRMSNormBridge,
    LinearBridge,
    MLPBridge,
    MoEBridge,
    NormalizationBridge,
    OpaqueBlockBridge,
    VisionProjectionBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.t5_block import T5BlockBridge
from transformer_lens.tools.analysis._model_state import require_eval_mode
from transformer_lens.utilities.activation_functions import softcap_enabled

_HF_DEFAULT_APPLY_GATE: Optional[Callable[..., Any]] = None
try:
    from transformers.integrations.moe import (
        _default_apply_gate as _hf_default_apply_gate,
    )

    _HF_DEFAULT_APPLY_GATE = _hf_default_apply_gate
except ImportError:
    pass

_HF_CACHE_CLS: Optional[type[Any]] = None
try:
    from transformers.cache_utils import Cache as _hf_cache_cls

    _HF_CACHE_CLS = _hf_cache_cls
except ImportError:
    pass

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge

# =============================================================================
# 1. Rule Grammar & Literature Presets
# =============================================================================
# Module layout:
#   1. Rule grammar & presets (_CELLS, PRESETS)
#   2. Exceptions & warnings (LRPError hierarchy, LRPWarning)
#   3. Autograd primitives (_RedirectGrad for :half/:detach/:identity; _FrozenScaleNorm for ln:detach)
#   4. Component & HF module introspection helpers (activations, norms, MoE experts)
#   5. _Installer & _install (attaches raw PyTorch hooks, deduplicates shared modules,
#      and wires per-component runtime "did my hook fire?" guards + stray-module tripwires)
#   6. Static validation & public API (_unsupported, lrp_coverage, lrp_rules)

LRPRule = str
"""Rule string formatted as ``"site:effect"`` (or a site prefix such as ``"attn:half"``)."""

# Valid effects per site. Any other (site, effect) pair raises LRPConfigError.
_CELLS: dict[str, tuple[str, ...]] = {
    "ln": ("detach",),
    "act": ("identity",),
    "mlp": ("half", "detach"),
    "attn_qk": ("half",),
    "attn_av": ("half", "detach"),
    "attn_out": ("detach",),
    "routing": ("half", "detach"),
    "expert_mlp": ("half", "detach"),
    "shared_expert_out": ("half", "detach"),
    "shared_expert_mlp": ("half", "detach"),
}
_EFFECTS = ("half", "detach", "identity")
_UNDEFINED = {
    ("ln", "half"): "no uniform rule for the norm scale is implemented; use 'ln:detach'",
    ("act", "half"): "an activation is not a product; use 'act:identity'",
    ("act", "detach"): "an activation is not a product; use 'act:identity'",
    (
        "attn_qk",
        "detach",
    ): "QK^T is symmetric, with no factor to detach; you can use 'attn_av:detach'",
    ("attn_out", "half"): (
        "the Half-rule on gated attention outputs is not implemented; use 'attn_out:detach'"
    ),
}
ALL_RULES: tuple[LRPRule, ...] = tuple(
    f"{site}:{effect}" for site, effects in _CELLS.items() for effect in effects
)
_PRODUCT_SITES: tuple[str, ...] = (
    "mlp",
    "routing",
    "expert_mlp",
    "shared_expert_out",
    "shared_expert_mlp",
)
_HALF_PRODUCTS: tuple[LRPRule, ...] = tuple(f"{site}:half" for site in _PRODUCT_SITES)
_DETACH_PRODUCTS: tuple[LRPRule, ...] = tuple(
    f"{site}:detach" for site in (*_PRODUCT_SITES, "attn_out")
)

# Named rule presets from the LRP literature.
PRESETS: dict[str, tuple[LRPRule, ...]] = {
    # Rezaei Jafari et al. (2025): Half-rule on MLP/MoE products, plain attention gradients.
    "relp": ("ln:detach", *_HALF_PRODUCTS, "act:identity"),
    # RelP combined with the AH-rule (detached attention pattern): conservative on dense models.
    "relp_ah": (
        "ln:detach",
        "attn_av:detach",
        "attn_out:detach",
        *_HALF_PRODUCTS,
        "act:identity",
    ),
    # Achtibat et al. (2024), as in LXT: uniform rule on attention and MLP/MoE products.
    "attnlrp": ("ln:detach", "attn_qk:half", "attn_av:half", *_HALF_PRODUCTS, "act:identity"),
    # Ali et al. (2022), as in LXT: detached attention pattern and constant gates.
    "cplrp": ("ln:detach", "attn_av:detach", *_DETACH_PRODUCTS, "act:identity"),
}
DEFAULT_RULES: tuple[LRPRule, ...] = PRESETS["attnlrp"]
# Presets include rules for optional architecture features (MoE, gated attention outputs),
# so rules within a preset do not warn when a model lacks those components.
_PRESET_RULE_SETS: tuple[frozenset[LRPRule], ...] = tuple(
    frozenset(rules) for rules in PRESETS.values()
)

_SITE_TARGETS: dict[str, str] = {
    "ln": "normalization layers",
    "act": "elementwise activations",
    "mlp": "gated MLPs",
    "attn_qk": "attention layers",
    "attn_av": "attention layers",
    "attn_out": "gated attention outputs",
    "routing": "MoE routing products",
    "expert_mlp": "MoE expert MLPs",
    "shared_expert_out": "shared-expert output gates",
    "shared_expert_mlp": "shared-expert MLPs",
}
_TARGETS: dict[LRPRule, str] = {rule: _SITE_TARGETS[rule.split(":")[0]] for rule in ALL_RULES}
Scale = Union[float, torch.Tensor]
# Matches TransformerLens's hook_points.NamesFilter convention against canonical component names.
NamesFilter = Optional[Union[Callable[[str], bool], Sequence[str], str]]


def _admits(names_filter: NamesFilter, name: str) -> bool:
    if names_filter is None:
        return True
    if isinstance(names_filter, str):
        return name == names_filter
    if callable(names_filter):
        return bool(names_filter(name))
    return name in names_filter


# =============================================================================
# 2. Exceptions & Warnings
# =============================================================================


class LRPError(Exception):
    """Base Class For LRP Errors.

    All exceptions raised by :func:`lrp_rules` and :func:`lrp_coverage` inherit from both
    :class:`LRPError` and the corresponding Python built-in exception (``ValueError``,
    ``NotImplementedError``, or ``RuntimeError``).
    """


class LRPConfigError(LRPError, ValueError):
    """Invalid LRP Configuration Or Model State.

    Raised on entry when the rule set or ``filters`` mapping is malformed or conflicting,
    or when any submodule of the model is in training mode.
    """


class LRPUnsupportedError(LRPError, NotImplementedError):
    """Unsupported Component Encountered During LRP Installation.

    Raised on entry when a requested rule encounters a component it cannot cover. The error
    message names the component and the rule(s) to drop or filter out.
    """

    cells: tuple[str, ...] = ()


class LRPRuntimeError(LRPError, RuntimeError):
    """LRP Rule Bypassed Or Nested At Runtime.

    Raised when :func:`lrp_rules` is entered while already active on the same model, or
    when a gradient-requiring forward pass bypasses an installed rule hook.
    """


class LRPWarning(UserWarning):
    """Warning For No-Op LRP Rules Or Low-Precision Overflow Risk.

    Emitted when a custom (non-preset) rule finds no matching components, when a filter
    excludes all components of a rule, or when ``"ln:detach"`` is used on a ``float16`` model.
    """


# =============================================================================
# 3. Autograd Gradient-Rewiring Primitives
# =============================================================================
# Every LRP rule reduces to one of these two autograd Functions: forward tensors
# pass through cloned and numerically unchanged, while backward gradients are
# rescaled/redirected (_RedirectGrad) or have their norm-scale derivative cancelled
# (_FrozenScaleNorm).


class _RedirectGrad(torch.autograd.Function):
    """Return a clone of ``value`` whose backward routes ``grad * multiplier`` to ``source``."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, source: torch.Tensor, multiplier: Scale) -> Any:
        if isinstance(multiplier, torch.Tensor):
            ctx.save_for_backward(multiplier)
        else:
            ctx.scale = multiplier
        # Return a clone rather than a view so downstream user hooks can safely edit in place.
        return value.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[None, torch.Tensor, None]:
        multiplier = ctx.saved_tensors[0] if ctx.saved_tensors else ctx.scale
        # Return a zero tensor (not None) when multiplier == 0 so upstream backward hooks
        # still fire (needed by edge attribution patching).
        return None, grad * multiplier, None


class _FrozenScaleNorm(torch.autograd.Function):
    """Keep the HF norm output ``y`` while cancelling the backward term through the norm scale.

    For ``y = w * xh + b`` with ``xh = (x - mean) / s`` (no centering for RMSNorm), the
    ordinary backward wrt ``x`` is ``C(w * g) / s - xh * <xh, w * g> / (N * s)``. Adding
    ``xh * <y - b, g> / (N * s)`` cancels the second term (the gradient through ``s``),
    automatically handling affine weights and ``1 + w`` offsets via ``y - b``.
    """

    @staticmethod
    def forward(
        ctx: Any, y: torch.Tensor, x: torch.Tensor, bias: Any, centered: bool, eps: Scale
    ) -> torch.Tensor:
        ctx.save_for_backward(y, x)
        ctx.bias, ctx.centered, ctx.eps = bias, centered, eps
        return y.clone()

    @staticmethod
    @once_differentiable
    def backward(
        ctx: Any, grad: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        y, x = ctx.saved_tensors
        dtype = torch.promote_types(x.dtype, torch.float32)
        centered_x = x.to(dtype)
        if ctx.centered:
            centered_x = centered_x - centered_x.mean(-1, keepdim=True)
        variance = centered_x.pow(2).mean(-1, keepdim=True) + ctx.eps
        y_minus_b = y.to(dtype) if ctx.bias is None else y.to(dtype) - ctx.bias.to(dtype)
        dot = (y_minus_b * grad.to(dtype)).sum(-1, keepdim=True)
        correction = centered_x * dot / (x.shape[-1] * variance)
        return grad, correction.to(x.dtype), None, None, None


# =============================================================================
# 4. Component & HuggingFace Module Introspection Helpers
# =============================================================================


def _needs_grad(tensor: Any) -> bool:
    return torch.is_grad_enabled() and getattr(tensor, "requires_grad", False)


def _name(component: nn.Module, module_name: str = "") -> str:
    hook_in = getattr(component, "hook_in", None)
    if hook_in is not None and hook_in.name:
        return hook_in.name.rsplit(".", 1)[0]
    return ".".join(part for part in module_name.split(".") if part != "_original_component")


def _ratio(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # Use 0 where x == 0: relevance x * grad is 0 regardless, and passing 0 prevents
    # relevance from leaking upstream through dead/zero units.
    return torch.where(x == 0, 0.0, y.detach() / x.detach())


def _unwrap(module: Any) -> Any:
    return module.original_component if isinstance(module, GeneralizedComponent) else module


# Elementwise activations satisfying f(0) = 0 (xIELU: up to eps = 1e-6), making f(x) / x
# well-defined. Parametric activations (PReLU, xIELU) do not receive parameter gradients
# under the Identity-rule. Guarded against new HF classes by unit tests in test_lrp_coverage.py.
_TORCH_ACTIVATIONS: tuple[type[nn.Module], ...] = (
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.PReLU,
    nn.GELU,
    nn.SiLU,
    nn.Mish,
    nn.Hardswish,
    nn.Tanh,
)
_HF_ACTIVATIONS = frozenset(
    {
        "GELUActivation",
        "GELUTanh",
        "PytorchGELUTanh",
        "NewGELUActivation",
        "FastGELUActivation",
        "QuickGELUActivation",
        "AccurateGELUActivation",
        "ClippedGELUActivation",
        "SiLUActivation",
        "MishActivation",
        "ReLUSquaredActivation",
        "LinearActivation",
        "XIELUActivation",
        "BloomGelu",
    }
)
# Non-pointwise modules located inside torch.nn.modules.activation alongside ReLU/GELU.
_NOT_ACTIVATIONS = (nn.Softmax, nn.Softmin, nn.LogSoftmax, nn.Softmax2d, nn.MultiheadAttention)
_ACTIVATION_PATHS: tuple[str, ...] = (
    "act_fn",
    "act",
    "activation_fn",
    "activation",
    "gelu_impl",
    "intermediate.intermediate_act_fn",  # BERT and RoBERTa MLPs.
    "mlp.1",  # Qwen2.5-VL multimodal patch merger Sequential(Linear, GELU, Linear).
)
_ACTIVATION_COMPONENTS = (BertPoolerBridge, VisionProjectionBridge)


def _is_activation(module: nn.Module) -> bool:
    torch_or_hf = type(module).__module__ in ("transformers.activations", nn.ReLU.__module__)
    return torch_or_hf and not isinstance(module, _NOT_ACTIVATIONS)


def _activation(owner: nn.Module) -> Optional[nn.Module]:
    for path in _ACTIVATION_PATHS:
        candidate: Any = owner
        for attr in path.split("."):
            candidate = getattr(candidate, attr, None)
        if isinstance(candidate, nn.Module) and (path != "mlp.1" or _is_activation(candidate)):
            return candidate
    return None


def _gated_attention(attn: AttentionBridge) -> bool:
    return attn._modules.get("gate") is not None or getattr(attn.config, "gated_q_proj", False)


def _gate_and_out(module: nn.Module) -> tuple[Any, Any]:
    """Return ``(gate_proj, out_proj)`` for a gated MLP (including dense layers in MoE stacks)."""
    if isinstance(module, MLPBridge):
        return getattr(module, "gate", None), getattr(module, "out", None)
    if isinstance(module, MoEBridge) and module.bound_dense:
        return module._modules.get("dense_gate"), module._modules.get("dense_out")
    return None, None


def _moe_candidate(module: nn.Module) -> bool:
    """Return True if ``module`` is a sparse MoE block owning routed experts.

    Checked before :func:`_experts` so filtered-out MoE blocks can be skipped without
    triggering an unsupported-experts error. Excludes inner ``MoEBridge`` wrappers that
    wrap the ``experts`` submodule itself (e.g. Qwen2-MoE), which are handled by their
    enclosing MoE block.
    """
    if not isinstance(module, MoEBridge) or module.bound_dense:
        return False
    hf = module.original_component
    return getattr(hf, "experts", None) is not None or not hasattr(hf, "act_fn")


def _is_standard_gated_hf_experts(experts: Any) -> bool:
    """Return True if ``experts`` follows HuggingFace's standard gated ``Experts`` contract.

    Standard HF ``Experts`` classes (Mixtral, Qwen2-MoE, Qwen3-MoE, OLMoE, DeepSeek V2/V3,
    Granite-MoE, Ernie 4.5 MoE, etc.) set ``has_gate = True`` and compute ``act_fn(gate) * up``
    via ``transformers.integrations.moe._default_apply_gate``. Custom expert classes (such as
    GPT-OSS's clamped SwiGLU or Llama 4's unhooked experts) override or omit this and fail
    closed rather than receiving silently incorrect gradients.
    """
    if not isinstance(experts, nn.Module) or not getattr(experts, "has_gate", False):
        return False
    apply_gate = getattr(type(experts), "_apply_gate", None)
    if _HF_DEFAULT_APPLY_GATE is not None and apply_gate is _HF_DEFAULT_APPLY_GATE:
        return True
    return getattr(apply_gate, "__name__", "") == "_default_apply_gate"


_DROP_ACTIVATION_RULES = (
    "Use rules without 'routing', 'expert_mlp', 'shared_expert', 'mlp' and 'act:identity'."
)


def _experts(module: nn.Module, rule: str) -> Optional[nn.Module]:
    """Return the ``experts`` submodule of a sparse MoE block, or raise if non-standard."""
    if not _moe_candidate(module):
        return None
    hf = module.original_component
    experts = getattr(hf, "experts", None)
    if not _is_standard_gated_hf_experts(_unwrap(experts)):
        raise LRPUnsupportedError(
            f"{rule!r} on {_name(module)}: {type(hf).__name__} does not use the standard "
            f"gated HF experts module. {_DROP_ACTIVATION_RULES}"
        )
    return experts


def _activation_owner(module: nn.Module, rule: str) -> Optional[nn.Module]:
    """Return the underlying HF module that holds the activation of an MLP-like component."""
    dense = isinstance(module, MoEBridge) and module.bound_dense
    if isinstance(module, VisionProjectionBridge):
        hf = _unwrap(module)
        # Multimodal projectors may be an MLP (LLaVA, Qwen-VL) or purely linear /
        # pooling + norm with no activation module at all (Gemma 3, Idefics3).
        if _activation(hf) is None and not any(_is_activation(m) for m in hf.modules()):
            return None
        return hf
    if isinstance(module, (MLPBridge, *_ACTIVATION_COMPONENTS)) or dense:
        return _unwrap(module)
    experts = _experts(module, rule)
    return _unwrap(experts) if experts is not None else None


def _eps(norm: nn.Module) -> Optional[Scale]:
    eps = getattr(norm, "eps", None)
    return getattr(norm, "variance_epsilon", None) if eps is None else eps


_NORM_INPUT_KWARGS = ("hidden_states", "input", "x")


def _extract_norm_input(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Optional[torch.Tensor]:
    """Extract the input tensor passed positionally or by keyword to an HF norm module."""
    if args and isinstance(args[0], torch.Tensor):
        return args[0]
    for key in _NORM_INPUT_KWARGS:
        candidate = kwargs.get(key)
        if isinstance(candidate, torch.Tensor):
            return candidate
    return None


_BYPASS_HINTS = {
    "ln:detach": " Forward hooks that edit hook_scale or hook_normalized are not supported.",
    "act:identity": (
        " Compatibility mode with processed weights calls the activation as a "
        "function; use enable_compatibility_mode(no_processing=True) or a raw bridge."
    ),
}
# Gradient-scale factors at rebuilt attention products (scores, z = o.hook_in) and at
# HF-run attention projection outputs (q, k, v). Factors multiply when rules combine.
_ATTENTION_SCALES: dict[LRPRule, dict[str, float]] = {
    "attn_qk:half": {"scores": 0.5, "q": 0.5, "k": 0.5},
    "attn_av:half": {"z": 0.5, "q": 0.5, "k": 0.5, "v": 0.5},
    "attn_av:detach": {"scores": 0.0, "q": 0.0, "k": 0.0},
}
_CACHE_KWARGS = ("past_key_values", "past_key_value", "layer_past")
# Standard HF Experts.forward(hidden_states, top_k_index, top_k_weights) argument names.
_EXPERT_INPUT_KWARGS: dict[int, str] = {0: "hidden_states", 1: "top_k_index", 2: "top_k_weights"}


# =============================================================================
# 5. Hook Installer & Runtime Bypass Guards
# =============================================================================
# _Installer attaches raw PyTorch forward/pre-hooks (prepend=True) to a mix of:
#   - TL HookPoints (hook_attn_scores, o.hook_in, mlp.out.hook_in, norm.hook_scale),
#   - TL GeneralizedComponents (HF-delegated q/k/v projections, unembed, mlm_head),
#   - Raw HF submodules where TL has no HookPoint (hf_norm, act_fn, hf_experts).
#
# Three-layer fail-closed safety net:
#   1. Static pre-check (_unsupported): rejects unsupported mixers/blocks on entry.
#   2. Per-component receipts (site/mark): each hooked site gets an integer key cleared
#      at owner.hook_in and verified at owner.hook_out so bypassed hooks raise on forward.
#   3. Stray-module tripwires (uncovered): raises if any unbridged HF norm or activation
#      runs with gradients active.
#
# Internal math assumptions not observable via PyTorch input/output hooks (each verified
# against an independent forward-time oracle in tests/unit/tools/test_lrp*.py):
# 1. HF classes ending in "Norm" compute standard LayerNorm or RMSNorm over the last axis,
#    storing epsilon under `.eps` or `.variance_epsilon` (else `cfg.eps`).
# 2. An MLPBridge with a `gate` projection computes `act(gate) * up`; standard HF MoE
#    `Experts` compute `act(gate) * up` per expert and weight outputs by `top_k_weights`.
# 3. Rebuilt attention applies softmax to `hook_attn_scores` and feeds `pattern @ V` into
#    `o`; HF-delegated attention routes `q` and `k` only to attention scores and `v` only
#    to `pattern @ V`.
# 4. Final-logit softcapping acts directly on `unembed`'s output, and MLM heads apply their
#    activation between `mlm_head` and `ln_final` with no intervening operations.
class _Installer:
    """Attach LRP forward hooks and per-component runtime execution guards.

    Each registered rule site receives an integer key. At ``owner.hook_in`` the owner's
    keys are cleared from ``self.fired``; as rule hooks execute during the forward pass
    they mark their keys in ``self.fired``; at ``owner.hook_out`` the guard verifies that
    every required key ran whenever gradients are active.
    """

    def __init__(
        self, rules: Collection[LRPRule], filters: Optional[dict[LRPRule, NamesFilter]] = None
    ):
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.sites: dict[LRPRule, list[str]] = {rule: [] for rule in rules}
        self.filters = filters or {}
        self.excluded: dict[LRPRule, list[str]] = {rule: [] for rule in rules}
        self.shared_experts: set[int] = set()
        self.fired: set[int] = set()
        self.required: dict[tuple[int, str], set[int]] = {}
        # (module id, slot) -> (role, site keys): deduplicates hooks on weight-shared modules
        # and rejects conflicting roles assigned to the same physical module.
        self.modules: dict[tuple[int, str], tuple[tuple[Any, ...], set[int]]] = {}
        self.filled_caches: set[int] = set()
        self.keys = itertools.count()

    def allowed(self, rule: LRPRule, name: str) -> bool:
        return _admits(self.filters.get(rule), name)

    def skip(self, rule: LRPRule, name: str) -> bool:
        """Return True and record ``name`` if excluded by ``rule``'s filter."""
        if self.allowed(rule, name):
            return False
        self.excluded[rule].append(name)
        return True

    def hook(self, module: nn.Module, fn: Callable[..., Any], *, with_kwargs: bool = False) -> None:
        # Attach raw PyTorch hooks rather than HookPoint.add_hook:
        # 1) NormalizationBridge changes its forward path when HookPoint.fwd_hooks is non-empty,
        # 2) model.reset_hooks() must not wipe active LRP rules inside a `with lrp_rules(...)` block.
        # Prepend so user hooks on the same HookPoint observe and cache the rule-adjusted tensor.
        self.handles.append(module.register_forward_hook(fn, prepend=True, with_kwargs=with_kwargs))

    def pre_hook(
        self, module: nn.Module, fn: Callable[..., Any], *, with_kwargs: bool = False
    ) -> None:
        # On a HookPoint (whose forward is identity), attaching _RedirectGrad as a forward
        # pre-hook places it ahead of both PyTorch's BackwardHookFunctionPre and all
        # _forward_hooks, so gradient-editing bwd_hooks and user add_hook(..., prepend=True)
        # calls cannot bypass or jump ahead of the LRP rule.
        self.handles.append(
            module.register_forward_pre_hook(fn, prepend=True, with_kwargs=with_kwargs)
        )

    def site(
        self,
        owner: GeneralizedComponent,
        rule: LRPRule,
        module: nn.Module,
        role: tuple[Any, ...],
        slot: str = "out",
    ) -> tuple[int, bool]:
        """Register a required site key on ``owner``; return ``(key, is_new_module_slot)``."""
        key = next(self.keys)
        if (id(owner), rule) not in self.required:
            required = self.required[(id(owner), rule)] = set()
            name = _name(owner)
            input_needs_grad = False

            def reset(_: nn.Module, __: Any, x: Any) -> None:
                nonlocal input_needs_grad
                input_needs_grad = _needs_grad(x)
                self.fired.difference_update(required)

            # Mark as a read-only observer so AttentionBridge._fork_source does not warn
            # about bypassed edits on attn.hook_in when use_split_qkv_input / EAP is active.
            setattr(reset, "_is_caching_hook", True)

            hint = _BYPASS_HINTS.get(rule) or (
                " This attention does not use hook_attn_scores (or o) inside its computation."
                if rule.startswith("attn")
                else f" Use rules without {rule!r}."
            )

            def check(_: nn.Module, __: Any, y: Any, hint: str = hint) -> None:
                # Guard both frozen-input/trainable-param graphs and unexpected grad cuts.
                cut = input_needs_grad and not _needs_grad(y)
                if cut or (_needs_grad(y) and not required <= self.fired):
                    raise LRPRuntimeError(
                        f"The {rule!r} LRP rule did not run in {name} on this forward path, "
                        "so its gradients would be wrong." + hint
                    )

            self.hook(owner.hook_in, reset)
            self.hook(owner.hook_out, check)
        self.required[(id(owner), rule)].add(key)
        known = self.modules.get((id(module), slot))
        if known is not None and known[0] != role:
            raise LRPUnsupportedError(
                f"{_name(owner)}: one module would need two rules ({known[0]} and {role}); "
                "use rules without one of them."
            )
        self.modules.setdefault((id(module), slot), (role, set()))[1].add(key)
        return key, known is None

    def mark(self, module: nn.Module, slot: str = "out") -> None:
        self.fired.update(self.modules[(id(module), slot)][1])

    def scale_grad_at(
        self, owner: GeneralizedComponent, rule: LRPRule, site: nn.Module, scale: Scale
    ) -> int:
        """Scale the backward gradient passing through ``site`` by ``scale``."""
        key, new = self.site(owner, rule, site, ("scale", scale))

        if isinstance(site, HookPoint):

            def scale_pre_hook(_: nn.Module, args: tuple[Any, ...]) -> Optional[tuple[Any, ...]]:
                self.mark(site)
                out = args[0]
                if not _needs_grad(out):
                    return None
                return (_RedirectGrad.apply(out.detach(), out, scale), *args[1:])

            if new:
                self.pre_hook(site, scale_pre_hook)
            return key

        def scale_hook(_: nn.Module, __: Any, out: torch.Tensor) -> Optional[torch.Tensor]:
            self.mark(site)
            return _RedirectGrad.apply(out.detach(), out, scale) if _needs_grad(out) else None

        if new:
            self.hook(site, scale_hook)
        return key

    def ln(self, norm: nn.Module) -> None:
        if not isinstance(norm, NormalizationBridge):
            return
        hf_norm = norm.original_component
        if hf_norm is None or isinstance(hf_norm, nn.Identity):
            return
        if self.skip("ln:detach", _name(norm)):
            # Record exclusion on hf_norm so uncovered() does not re-discover it in the HF tree.
            self.modules.setdefault((id(hf_norm), "out"), (("ln-excluded",), set()))
            return
        if not type(hf_norm).__name__.endswith("Norm"):
            raise LRPUnsupportedError(
                f"LN-rule on {_name(norm)}: {type(hf_norm).__name__} is not a known norm "
                "class. Use rules without 'ln:detach'."
            )
        self.sites["ln:detach"].append(_name(norm))
        key, _ = self.site(norm, "ln:detach", norm.hook_scale, ("ln",))

        def scale_pre_hook(_: nn.Module, args: tuple[Any, ...]) -> Optional[tuple[Any, ...]]:
            # NormalizationBridge has two execution paths:
            # 1) Native HF path (use_native_layernorm_autograd or layer_norm_folding, with no
            #    bwd_hooks on hook_scale/hook_normalized): returns None here so hook_scale is
            #    not treated as edited, letting hf_norm run and get covered by norm_hook below.
            #    If a user fwd_hook edits hook_scale/hook_normalized, hf_norm is skipped and
            #    the owner's check() raises LRPRuntimeError because `key` was never marked.
            # 2) Python norm path (default LayerNorm, or dynamic fallback when bwd_hooks are
            #    attached): detaches the computed scale tensor directly via _RedirectGrad.
            native = norm.use_native_layernorm_autograd or bool(
                getattr(norm.config, "layer_norm_folding", False)
            )
            if native and not (norm.hook_scale.bwd_hooks or norm.hook_normalized.bwd_hooks):
                return None
            self.fired.add(key)
            scale = args[0]
            if not _needs_grad(scale):
                return None
            return (_RedirectGrad.apply(scale.detach(), scale, 0.0), *args[1:])

        self.pre_hook(norm.hook_scale, scale_pre_hook)
        eps = _eps(hf_norm)
        eps = getattr(norm.config, "eps", 1e-5) if eps is None else eps
        bias = None if norm.uses_rms_norm else getattr(hf_norm, "bias", None)
        # Hooking hf_norm also covers direct raw-module calls (such as per-head ln1 in EAP).
        self.norm_hook(_name(norm), hf_norm, bias, not norm.uses_rms_norm, eps, key)

    def norm_hook(
        self, name: str, hf_norm: nn.Module, bias: Any, centered: bool, eps: Scale, key: int
    ) -> None:
        """Install the LN-rule once on ``hf_norm``, crediting every bridged owner sharing it."""
        known = self.modules.get((id(hf_norm), "out"))
        if known is not None and known[0] != ("ln-excluded",):
            known[1].add(key)
            return
        # If one alias of a shared norm was excluded and another admitted, the physical norm
        # module is active and covers all admitted owners.
        existing_keys = known[1] if known else set()
        self.modules[(id(hf_norm), "out")] = (("ln",), {key} | existing_keys)
        bias_tensor = bias.detach() if isinstance(bias, torch.Tensor) else None

        def module_hook(
            _: nn.Module, args: tuple[Any, ...], kwargs: Mapping[str, Any], y: torch.Tensor
        ) -> Optional[torch.Tensor]:
            x = _extract_norm_input(args, kwargs)
            if x is None:
                raise LRPRuntimeError(
                    f"{name}: could not read the input tensor passed to the HF norm module. "
                    "Use rules without 'ln:detach'."
                )
            self.mark(hf_norm)
            if not _needs_grad(x):
                return None
            return _FrozenScaleNorm.apply(y, x, bias_tensor, centered, eps)

        self.hook(hf_norm, module_hook, with_kwargs=True)

    def attention(self, attn: nn.Module, cells: list[LRPRule]) -> None:
        if not isinstance(attn, AttentionBridge):
            return
        name = _name(attn)
        if "attn_out:detach" in cells:
            attn_gate = attn._modules.get("gate")
            if attn_gate is not None and not self.skip("attn_out:detach", name):
                self.sites["attn_out:detach"].append(name)
                self.scale_grad_at(attn, "attn_out:detach", attn_gate, 0.0)
        products = [
            cell for cell in cells if cell in _ATTENTION_SCALES and not self.skip(cell, name)
        ]
        if not products:
            return
        rule = "+".join(products)
        scales: dict[str, float] = {}
        for cell in products:
            for key, factor in _ATTENTION_SCALES[cell].items():
                scales[key] = scales.get(key, 1.0) * factor
        for cell in products:
            self.sites[cell].append(name)
        pattern_seam = getattr(attn.original_component, "accepts_pattern_fn", False)
        if type(attn).forward is not AttentionBridge.forward and not pattern_seam:
            # Rebuilt attention computes softmax(hook_attn_scores) and feeds pattern @ V into o;
            # scaling at those two points makes every intermediate hook gradient exact.
            if "scores" in scales:
                self.scale_grad_at(attn, rule, attn.hook_attn_scores, scales["scores"])
            if "z" in scales:
                self.scale_grad_at(attn, rule, attn.o.hook_in, scales["z"])
            return
        if pattern_seam and products == ["attn_av:detach"]:
            self.scale_grad_at(attn, rule, attn.hook_pattern, 0.0)
            return
        # HF-delegated attention computes the pattern internally and fires hook_pattern post-hoc.
        # Because q and k feed only the logits and v feeds only pattern @ V, scaling right after
        # q, k, and v projections produces exact LRP gradients upstream and at hook_q/k/v.
        projections = [attn._modules.get(key) for key in ("q", "k", "v")]
        if any(p is None for p in projections) or len({id(p) for p in projections}) < 3:
            error = LRPUnsupportedError(
                f"{rule!r} on {name}: this attention runs inside HF and has no separate q, k "
                "and v projections to scale the gradient at (fused QKV, shared K/V, or K/V "
                f"reused from another layer). Use rules without {rule!r}."
            )
            error.cells = tuple(products)
            raise error
        keys = {
            role: self.scale_grad_at(attn, rule, proj, scales[role])
            for role, proj in zip("qkv", projections)
            if proj is not None and role in scales
        }
        kv = {keys[role] for role in "kv" if role in keys}
        # Cross-attention decoding steps may read K and V from a cache instead of running k/v
        # projections; allow this iff that cache object was populated under the rule earlier.
        cache: list[Any] = [None]

        def note_cache(_: nn.Module, __: Any, kwargs: Any) -> None:
            cross = kwargs.get("key_value_states") is not None
            if not cross:
                cache[0] = None
                return
            found = [kwargs.get(key) for key in _CACHE_KWARGS if kwargs.get(key) is not None]
            if not found and _HF_CACHE_CLS is not None:
                found = [v for v in kwargs.values() if isinstance(v, _HF_CACHE_CLS)]
            cache[0] = found[0] if found else None

        def reuse_cache(*_: Any) -> None:
            if cache[0] is not None and kv <= self.fired:
                self.filled_caches.add(id(cache[0]))
            elif cache[0] is not None and id(cache[0]) in self.filled_caches:
                self.fired.update(kv)

        self.handles.append(attn.register_forward_pre_hook(note_cache, with_kwargs=True))
        self.hook(attn.hook_out, reuse_cache)

    def products(self, module: nn.Module, rule: LRPRule) -> None:
        """Install ``:half`` or ``:detach`` rules on multiplicative MLP and MoE products."""
        kind, effect = rule.split(":")
        half = effect == "half"
        if not isinstance(module, GeneralizedComponent):
            return
        sites: list[tuple[nn.Module, float, Optional[int]]] = []
        if kind in ("mlp", "shared_expert_mlp"):
            gate, out = _gate_and_out(module)
            shared = id(module) in self.shared_experts
            if gate is None or out is None or shared != (kind == "shared_expert_mlp"):
                return
            if self.skip(rule, _name(module)):
                return
            sites = [
                (out.hook_in, 0.5, None) if half else (self.activation(module, rule), 0.0, None)
            ]
        else:
            if not isinstance(module, MoEBridge) or not _moe_candidate(module):
                return
            hf: Any = module.original_component
            shared_gate = hf._modules.get("shared_expert_gate")
            if kind == "shared_expert_out" and shared_gate is None:
                return
            if self.skip(rule, _name(module)):
                return
            experts = _experts(module, rule)
            if experts is None:
                return
            hf_experts = _unwrap(experts)
            if kind == "routing":
                # Routing sum_k w_k * E_k(x): halve at the experts output (affecting both w_k
                # and E_k(x)), or detach top_k_weights (input index 2).
                sites = (
                    [(getattr(experts, "hook_out", experts), 0.5, None)]
                    if half
                    else [(hf_experts, 0.0, 2)]
                )
            elif kind == "expert_mlp":
                # Expert SwiGLU act(gate(x)) * up(x): both factors are linear in x, so halving
                # x entering experts (input index 0) matches LXT's per-expert activation
                # gradients (expert gate_up_proj parameter gradients differ).
                sites = (
                    [(hf_experts, 0.5, 0)] if half else [(self.activation(module, rule), 0.0, None)]
                )
            else:
                # Shared-expert gating sigmoid(gate(x)) * shared_expert(x) (e.g. Qwen2-MoE).
                sites = (
                    [(hf._modules["shared_expert"], 0.5, None), (shared_gate, 0.5, None)]
                    if half
                    else [(shared_gate, 0.0, None)]
                )
        if not sites:
            return
        self.sites[rule].append(_name(module))
        for site, scale, argument in sites:
            if argument is None:
                self.scale_grad_at(module, rule, site, scale)
            else:
                self.experts_input(module, rule, site, argument, scale)

    def experts_input(
        self, moe: GeneralizedComponent, rule: LRPRule, experts: nn.Module, index: int, scale: float
    ) -> None:
        """Scale gradients into argument ``index`` of ``experts(hidden_states, top_k_index, top_k_weights)``."""
        key, _ = self.site(moe, rule, experts, ("scale", scale), slot=f"input {index}")
        kw_name = _EXPERT_INPUT_KWARGS.get(index)

        def scale_input(
            _: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> Optional[tuple[tuple[Any, ...], dict[str, Any]]]:
            if len(args) > index and isinstance(args[index], torch.Tensor):
                self.fired.add(key)
                x = args[index]
                rewired = _RedirectGrad.apply(x.detach(), x, scale) if _needs_grad(x) else x
                return (*args[:index], rewired, *args[index + 1 :]), kwargs
            if kw_name is not None and isinstance(kwargs.get(kw_name), torch.Tensor):
                self.fired.add(key)
                x = kwargs[kw_name]
                rewired = _RedirectGrad.apply(x.detach(), x, scale) if _needs_grad(x) else x
                return args, {**kwargs, kw_name: rewired}
            raise LRPRuntimeError(
                f"{_name(moe)}: could not locate argument {index} ({kw_name}) on experts call, "
                f"so {rule!r} cannot scale its input. Use rules without {rule!r}."
            )

        self.handles.append(
            experts.register_forward_pre_hook(scale_input, prepend=True, with_kwargs=True)
        )

    def activation(self, module: GeneralizedComponent, rule: str) -> nn.Module:
        owner = _activation_owner(module, rule)
        act = None if owner is None else _activation(owner)
        if act is None or getattr(act, "inplace", False):
            problem = "no activation module to hook" if act is None else "in-place activation"
            raise LRPUnsupportedError(
                f"{rule!r} on {_name(module)}: {problem}. Use rules without {rule!r}."
            )
        return act

    def identity(self, module: nn.Module) -> None:
        if not isinstance(module, GeneralizedComponent):
            return
        dense_like = isinstance(module, (MLPBridge, *_ACTIVATION_COMPONENTS)) or (
            isinstance(module, MoEBridge) and module.bound_dense
        )
        if not dense_like and not _moe_candidate(module):
            return
        name = _name(module)
        if self.skip("act:identity", name):
            return
        owner = _activation_owner(module, "act:identity")
        if owner is None:
            return
        experts = _experts(module, "act:identity")
        if experts is not None:
            detach = "expert_mlp:detach"
        elif id(module) in self.shared_experts:
            detach = "shared_expert_mlp:detach"
        else:
            detach = "mlp:detach"
        gated = _gate_and_out(module)[0] is not None or experts is not None
        if detach in self.sites and gated and self.allowed(detach, name):
            return  # The matching :detach rule already zeroes this gate's gradient.
        act = self.activation(module, "act:identity")
        if not (isinstance(act, _TORCH_ACTIVATIONS) or type(act).__name__ in _HF_ACTIVATIONS):
            raise LRPUnsupportedError(
                f"Identity-rule on {_name(module)}: {type(act).__name__} is not a known "
                "elementwise activation with f(0) = 0. Use rules without 'act:identity'."
            )
        self.sites["act:identity"].append(_name(module))
        _, new = self.site(module, "act:identity", act, ("identity",))

        def act_hook(
            _: nn.Module, args: tuple[Any, ...], kwargs: Mapping[str, Any], y: torch.Tensor
        ) -> Optional[torch.Tensor]:
            x = args[0] if args else kwargs.get("input")
            self.mark(act)
            if not isinstance(x, torch.Tensor) or not _needs_grad(x):
                return None
            return _RedirectGrad.apply(y.detach(), x, _ratio(y, x))

        if new:
            self.hook(act, act_hook, with_kwargs=True)

    def between(self, producer: nn.Module, consumer: nn.Module, what: str, output: bool) -> None:
        """Apply the Identity-rule to an unhooked elementwise function between two modules.

        Captures ``producer``'s output ``z`` and replaces ``y = f(z)`` at ``consumer``'s input
        (when ``output=False``, e.g. RoBERTa's functional MLM-head GELU) or ``consumer``'s
        ``.logits`` output (when ``output=True``, e.g. Gemma 2's final-logit softcap) so its
        backward multiplier to ``z`` is ``y / z``. Fails closed if ``z`` and ``y`` do not pair
        up or if HF computes an internal loss before returning logits.
        """
        if self.skip("act:identity", what):
            return
        raw: list[torch.Tensor] = []

        def clear_raw(*_: Any) -> None:
            raw.clear()

        def capture_raw(_: nn.Module, __: Any, z: torch.Tensor) -> None:
            raw.clear()
            raw.append(z)

        def rewire(y: Any, loss: Any = None) -> Any:
            z = raw.pop() if raw else None
            if not _needs_grad(y if isinstance(y, torch.Tensor) else z):
                return y
            if (
                z is None
                or not isinstance(y, torch.Tensor)
                or y.shape != z.shape
                or loss is not None
            ):
                raise LRPRuntimeError(
                    f"The 'act:identity' LRP rule cannot reach the {what} on this call: call "
                    "the bridge (not original_model with labels or return_dict=False) and "
                    "compute any loss from the logits, or use rules without 'act:identity'."
                )
            return _RedirectGrad.apply(y.detach(), z, _ratio(y, z))

        def on_output(_: nn.Module, __: Any, out: Any) -> None:
            y = getattr(out, "logits", None)
            rewired = rewire(y, getattr(out, "loss", None))
            if rewired is not y:
                out.logits = rewired

        self.handles.append(consumer.register_forward_pre_hook(clear_raw))
        self.hook(producer, capture_raw)
        if output:
            self.hook(consumer, on_output)
        else:
            self.handles.append(
                consumer.register_forward_pre_hook(
                    lambda _, args: (rewire(args[0]), *args[1:]), prepend=True
                )
            )
        self.sites["act:identity"].append(what)

    def uncovered(self, model: TransformerBridge) -> None:
        """Cover plain unbridged HF norms and install runtime tripwires on stray nonlinearities."""
        no_acts = ("ln", "attn_qk", "attn_av", "attn_out")
        acts = {rule for rule in self.sites if rule.split(":")[0] not in no_acts}
        owners = [_activation_owner(m, "") for m in model.modules()] if acts else []
        known = {id(_activation(owner)) for owner in owners if owner is not None}
        mlm_head, ln_final = model._modules.get("mlm_head"), model._modules.get("ln_final")
        if mlm_head is not None and ln_final is not None:
            if "act:identity" in self.sites:
                self.between(mlm_head, ln_final, "MLM head activation", output=False)
            for parent in model.original_model.modules():
                if any(child in (mlm_head, _unwrap(mlm_head)) for child in parent.children()):
                    known |= {id(m) for m in parent.modules() if _is_activation(m)}
        # Walk both the bridge tree and original_model so unbridged HF submodules are seen too.
        trees = [*model.original_model.named_modules(), *model.named_modules()]
        for module_name, module in {id(m): (n, m) for n, m in trees}.values():
            if (id(module), "out") in self.modules or isinstance(module, GeneralizedComponent):
                continue
            kind, eps, label = type(module).__name__, _eps(module), _name(module, module_name)
            plain_rms = kind.endswith("RMSNorm") and not isinstance(module, nn.RMSNorm)
            if "ln:detach" in self.sites and eps is not None and (plain_rms or kind == "LayerNorm"):
                if self.skip("ln:detach", label):
                    continue
                bias = getattr(module, "bias", None) if kind == "LayerNorm" else None
                self.norm_hook(label, module, bias, kind == "LayerNorm", eps, -1)
                self.sites["ln:detach"].append(label)
                continue
            if "Norm" in kind and "ln:detach" in self.sites:
                if self.skip("ln:detach", label):
                    continue
                remedy = "Use rules without 'ln:detach'."
            elif _is_activation(module) and acts and id(module) not in known:
                remedy = _DROP_ACTIVATION_RULES
            else:
                continue

            def tripwire(
                _: nn.Module,
                __: Any,
                out: Any,
                label: str = f"{label} ({kind})",
                remedy: str = remedy,
            ) -> None:
                if _needs_grad(out):
                    raise LRPRuntimeError(
                        f"{label} ran outside every component the LRP rules "
                        f"{sorted(self.sites)} cover, so its gradient (or its gated product's) "
                        f"would be ordinary. {remedy}"
                    )

            self.hook(module, tripwire)


def _shared_expert_ids(model: nn.Module) -> set[int]:
    return {
        id(child)
        for module in model.modules()
        if isinstance(module, MoEBridge)
        for child in (
            module._modules.get("shared_expert"),
            _unwrap(module)._modules.get("shared_expert"),
        )
        if child is not None
    }


def _install(
    model: TransformerBridge,
    inst: _Installer,
    requested: Collection[LRPRule],
    record: Optional[Callable[[LRPRule, nn.Module, LRPUnsupportedError], None]] = None,
) -> None:
    """Install ``requested`` rules on ``model``; if ``record`` is given, collect errors instead of raising."""
    inst.shared_experts = _shared_expert_ids(model)
    attention = [rule for rule in requested if rule.split(":")[0].startswith("attn")]
    for module in model.modules():
        for rule in requested:
            try:
                if rule == "ln:detach":
                    inst.ln(module)
                elif rule == "act:identity":
                    inst.identity(module)
                elif rule not in attention:
                    inst.products(module, rule)
            except LRPUnsupportedError as error:
                if record is None:
                    raise
                record(rule, module, error)
        if attention:
            try:
                inst.attention(module, attention)
            except LRPUnsupportedError as error:
                if record is None:
                    raise
                for rule in error.cells or attention:
                    record(rule, module, error)
    if "act:identity" in requested and softcap_enabled(
        getattr(model.cfg, "output_logits_soft_cap", None)
    ):
        inst.between(model.unembed, model.original_model, "final-logit softcap", output=True)
    try:
        inst.uncovered(model)
    except LRPUnsupportedError:
        if record is None:
            raise


# =============================================================================
# 6. Static Validation, Coverage Survey, & Context Manager Entry Points
# =============================================================================

_BLOCKS = (BlockBridge, T5BlockBridge)
_BLOCK_PARTS = (AttentionBridge, MLPBridge, MoEBridge, NormalizationBridge, LinearBridge)


def _unsupported(
    model: nn.Module,
    rules: Collection[LRPRule],
    filters: Optional[dict[LRPRule, NamesFilter]] = None,
) -> list[tuple[str, str, str]]:
    """Return ``(name, class_name, reason)`` for structurally unsupported components."""
    found: list[tuple[str, str, str]] = []
    filters = filters or {}
    requested = set(rules)

    def triggered(cells: Collection[LRPRule], name: str) -> bool:
        return any(_admits(filters.get(cell), name) for cell in requested & set(cells))

    beyond_ln_act = {rule for rule in requested if rule.split(":")[0] not in ("ln", "act")}
    mixer = "token mixer: use rules without the attention, MLP and MoE rules"
    for module_name, module in model.named_modules():
        name, kind = _name(module, module_name), type(module).__name__
        if isinstance(module, (OpaqueBlockBridge, AltUpBlockBridge)):
            found.append((name, kind, "not supported"))
        elif isinstance(module, GatedRMSNormBridge) and triggered({"ln:detach"}, name):
            found.append((name, kind, "gated norm: use rules without 'ln:detach'"))
        elif isinstance(module, AttentionBridge) and _gated_attention(module):
            q_gate = getattr(module.config, "gated_q_proj", False)
            if triggered({"attn_qk:half", "attn_av:half"}, name):
                found.append(
                    (name, kind, "gated output: use rules without 'attn_qk:half' or 'attn_av:half'")
                )
            elif q_gate and triggered({"attn_out:detach"}, name):
                found.append(
                    (name, kind, "gated q projection: use rules without 'attn_out:detach'")
                )
        elif isinstance(module, _BLOCKS) and beyond_ln_act:
            found += [
                (child_name, type(child).__name__, mixer)
                for key, child in module.named_children()
                if isinstance(child, GeneralizedComponent) and not isinstance(child, _BLOCK_PARTS)
                for child_name in [_name(child, f"{module_name}.{key}")]
                if triggered(beyond_ln_act, child_name)
            ]
    return found


def _parse_rules(
    rules: Optional[Collection[LRPRule]],
) -> tuple[list[LRPRule], dict[LRPRule, LRPRule]]:
    """Expand ``rules`` into canonical ``site:effect`` strings and record their input tokens."""
    if isinstance(rules, str):
        if rules in PRESETS:
            expanded_preset = list(PRESETS[rules])
            return expanded_preset, {cell: cell for cell in expanded_preset}
        raise LRPConfigError(
            f"rules must be a preset name from {tuple(PRESETS)} or a collection of rule "
            f"names, not the string {rules!r}; for a single rule pass [{rules!r}]."
        )
    requested: list[LRPRule] = list(dict.fromkeys(DEFAULT_RULES if rules is None else rules))
    if not requested:
        raise LRPConfigError(
            f"rules must be a nonempty collection of 'site:effect' rules from {ALL_RULES}; "
            f"pass None for the default {DEFAULT_RULES}."
        )
    source: dict[LRPRule, LRPRule] = {}
    for rule in requested:
        prefix, colon, effect = str(rule).partition(":")
        matched = [site for site in _CELLS if site == prefix or site.startswith(prefix + "_")]
        if not colon or not matched or effect not in _EFFECTS:
            raise LRPConfigError(
                f"unknown rule {rule!r}: a rule is 'site:effect' with a site (or a site "
                f"prefix) from {tuple(_CELLS)} and an effect from {_EFFECTS}."
            )
        expanded = [f"{site}:{effect}" for site in matched if effect in _CELLS[site]]
        if not expanded:
            reasons = [
                _UNDEFINED.get((site, effect), f"'{site}' defines only {_CELLS[site]}")
                for site in matched
            ]
            raise LRPConfigError(
                f"{rule!r} selects no rule: " + "; ".join(dict.fromkeys(reasons)) + "."
            )
        for cell in expanded:
            if cell in source:
                raise LRPConfigError(
                    f"{rule!r} and {source[cell]!r} both select {cell!r}; drop one."
                )
            source[cell] = rule
    return list(source), source


def _target_component_names(model: nn.Module, site: str) -> list[str]:
    """Return canonical names of components on ``model`` targeted by ``site``."""
    shared_ids = _shared_expert_ids(model) if site in ("mlp", "shared_expert_mlp") else set()
    names: list[str] = []
    for module_name, module in model.named_modules():
        if not isinstance(module, GeneralizedComponent):
            continue
        if site == "attn_av":
            if not isinstance(module, AttentionBridge):
                continue
        elif site in ("mlp", "shared_expert_mlp"):
            gate, out = _gate_and_out(module)
            if (
                gate is None
                or out is None
                or (id(module) in shared_ids) != (site == "shared_expert_mlp")
            ):
                continue
        elif site in ("routing", "expert_mlp"):
            if not (isinstance(module, MoEBridge) and _moe_candidate(module)):
                continue
        elif site == "shared_expert_out":
            hf_mod = getattr(module, "original_component", None)
            if not (
                isinstance(module, MoEBridge)
                and _moe_candidate(module)
                and getattr(hf_mod, "_modules", {}).get("shared_expert_gate") is not None
            ):
                continue
        else:
            continue
        names.append(_name(module, module_name))
    return names


def _check_conflicts(
    model: nn.Module,
    requested: list[LRPRule],
    source: dict[LRPRule, LRPRule],
    cell_filters: dict[LRPRule, NamesFilter],
) -> None:
    """Reject opposing site effects unless ``filters`` partition them onto disjoint components."""
    conflicts: list[tuple[LRPRule, LRPRule, str, str]] = []
    by_site: dict[str, LRPRule] = {}
    for cell in requested:
        site = cell.split(":")[0]
        other = by_site.get(site)
        if other is not None:
            reason = (
                f"{source[other]!r} and {source[cell]!r} give the {_TARGETS[cell]} two effects "
                f"({other!r} and {cell!r})"
            )
            conflicts.append((other, cell, site, reason))
        else:
            by_site[site] = cell
    if "attn_av:detach" in source and "attn_qk:half" in source:
        reason = (
            "'attn_av:detach' detaches the pattern, which leaves no gradient through QK^T, "
            "so 'attn_qk:half' would have no effect"
        )
        conflicts.append(("attn_qk:half", "attn_av:detach", "attn_av", reason))

    for cell_a, cell_b, target_site, reason in conflicts:
        filter_a, filter_b = cell_filters.get(cell_a), cell_filters.get(cell_b)
        if filter_a is None or filter_b is None:
            raise LRPConfigError(f"{reason}; keep one, or filter both onto disjoint components.")
        for comp_name in _target_component_names(model, target_site):
            if _admits(filter_a, comp_name) and _admits(filter_b, comp_name):
                raise LRPConfigError(f"{reason} on {comp_name!r}; make their filters disjoint.")


def _validated_filters(
    requested: Collection[LRPRule], filters: Optional[Mapping[str, NamesFilter]]
) -> dict[LRPRule, NamesFilter]:
    """Expand and validate ``filters`` into one ``NamesFilter`` per canonical rule."""
    if filters is None:
        return {}
    if not isinstance(filters, Mapping):
        raise LRPConfigError(
            f"filters must be a mapping from rules to names filters, not {type(filters).__name__}."
        )
    out: dict[LRPRule, NamesFilter] = {}
    key_of: dict[LRPRule, str] = {}
    for key, names_filter in filters.items():
        prefix, colon, effect = str(key).partition(":")
        matched = [site for site in _CELLS if site == prefix or site.startswith(prefix + "_")]
        expanded = [f"{site}:{effect}" for site in matched if effect in _CELLS.get(site, ())]
        if not colon or not expanded:
            raise LRPConfigError(
                f"filters key {key!r} is not a rule (or a site prefix of rules); "
                f"see the rules for the 'site:effect' grammar."
            )
        if (
            names_filter is not None
            and not isinstance(names_filter, str)
            and not callable(names_filter)
        ):
            try:
                names_filter = tuple(names_filter)
            except TypeError:
                raise LRPConfigError(
                    f"filters[{key!r}] must be None, a name, a sequence of names or a "
                    f"callable on names, not {type(names_filter).__name__}."
                ) from None
            if not all(isinstance(name, str) for name in names_filter):
                raise LRPConfigError(f"filters[{key!r}] must contain only component names.")
        for cell in expanded:
            if cell not in requested:
                raise LRPConfigError(
                    f"filters[{key!r}] covers {cell!r}, which is not in the requested rules; "
                    "add the rule or drop the filter."
                )
            if cell in out:
                raise LRPConfigError(
                    f"filters[{key!r}] and filters[{key_of[cell]!r}] both cover {cell!r}; "
                    "keep one."
                )
            out[cell] = names_filter
            key_of[cell] = str(key)
    return out


def _compress_keys(keys: Collection[str]) -> str:
    """Collapse consecutive ``blocks.<i>.<suffix>`` names into compact block ranges.

    Examples:
        >>> _compress_keys(["blocks.0.ln1", "blocks.1.ln1", "blocks.2.ln1", "ln_final"])
        'blocks.0-2.ln1, ln_final'
    """
    by_suffix: dict[str, list[int]] = {}
    other: list[str] = []
    for key in keys:
        head, _, tail = key.partition(".")
        index, _, suffix = tail.partition(".")
        if head == "blocks" and index.isdigit():
            by_suffix.setdefault(suffix, []).append(int(index))
        else:
            other.append(key)
    parts = []
    for suffix, indices in by_suffix.items():
        indices.sort()
        i = 0
        while i < len(indices):
            j = i
            while j + 1 < len(indices) and indices[j + 1] == indices[j] + 1:
                j += 1
            span = f"blocks.{indices[i]}" if i == j else f"blocks.{indices[i]}-{indices[j]}"
            parts.append(f"{span}.{suffix}" if suffix else span)
            i = j + 1
    return ", ".join(parts + other)


@dataclass(frozen=True)
class LRPCoverage:
    """Per-Rule Coverage Report Returned By :func:`lrp_coverage`.

    Attributes:
        applied:
            Mapping from each surveyed rule to the canonical component names where the rule
            would be installed.
        unsupported:
            Mapping from each surveyed rule to ``{component_name: reason}`` for components
            that the rule cannot cover.
        excluded:
            Mapping from each surveyed rule to the component names excluded by ``filters``.
    """

    applied: dict[LRPRule, list[str]]
    unsupported: dict[LRPRule, dict[str, str]]
    excluded: dict[LRPRule, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Return True when no surveyed rule encountered any unsupported components."""
        return not any(self.unsupported.values())

    def __str__(self) -> str:
        """Format a one-line-per-rule summary of applied, unsupported, and excluded counts."""
        lines = []
        width = max(map(len, self.applied), default=0)
        for rule in self.applied:
            good = self.applied[rule]
            bad = self.unsupported[rule]
            out = self.excluded.get(rule, [])
            counts: list[str] = []
            if good:
                counts.append(f"applied {len(good)}")
            if bad:
                counts.append(f"unsupported {len(bad)}")
            if out:
                counts.append(f"excluded {len(out)}")
            summary = ", ".join(counts) if counts else "nothing to act on"
            line = f"{rule:{width}s} {summary}"
            if bad:
                line += f"   {_compress_keys(list(bad))}: {next(iter(bad.values()))}"
            lines.append(line)
        lines.append("(.detail() lists every component)")
        return "\n".join(lines)

    __repr__ = __str__

    def detail(self) -> str:
        """Format every applied, unsupported, and excluded component per rule with reasons."""
        lines = []
        for rule in self.applied:
            lines.append(f"{rule}:")
            if self.applied[rule]:
                lines.append(f"  applied      {_compress_keys(self.applied[rule])}")
            for component, reason in self.unsupported[rule].items():
                lines.append(f"  unsupported  {component}: {reason}")
            if self.excluded.get(rule):
                lines.append(f"  excluded     {_compress_keys(self.excluded[rule])}")
            if (
                not self.applied[rule]
                and not self.unsupported[rule]
                and not self.excluded.get(rule)
            ):
                lines.append(f"  no {_TARGETS[rule]} in this model")
        return "\n".join(lines)


def lrp_coverage(
    model: TransformerBridge,
    rules: Optional[Collection[LRPRule]] = None,
    filters: Optional[Mapping[str, NamesFilter]] = None,
) -> LRPCoverage:
    """Survey Which Components :func:`lrp_rules` Would Cover On A Model.

    Temporarily installs and removes rule hooks without running a forward pass, leaving the
    model untouched and collecting all unsupported components instead of raising on the
    first one. Unlike :func:`lrp_rules`, :func:`lrp_coverage` does not require evaluation
    mode.

    Examples:
        >>> import transformers
        >>> from transformer_lens.model_bridge.sources._bridge_builder import build_bridge_from_module
        >>> from transformer_lens.tools.analysis import lrp_coverage
        >>> cfg = transformers.GPT2Config(n_layer=2, n_head=2, n_embd=16, vocab_size=32)
        >>> bridge = build_bridge_from_module(
        ...     transformers.GPT2LMHeadModel(cfg).eval(), "GPT2LMHeadModel", hf_config=cfg, device="cpu"
        ... )
        >>> cov = lrp_coverage(bridge, "cplrp")
        >>> cov.ok
        True
        >>> cov.applied["ln:detach"]
        ['blocks.0.ln1', 'blocks.0.ln2', 'blocks.1.ln1', 'blocks.1.ln2', 'ln_final']

    Args:
        model:
            The :class:`~transformer_lens.model_bridge.transformer_bridge.TransformerBridge`
            to survey.
        rules:
            A preset name (``"attnlrp"``, ``"cplrp"``, ``"relp"``, ``"relp_ah"``) or a
            collection of ``"site:effect"`` rules surveyed together as :func:`lrp_rules`
            would apply them. Passing ``None`` surveys every rule in :const:`ALL_RULES`
            individually so alternative effects on the same site can be compared.
        filters:
            Optional mapping from rule names (or site prefixes) to component name filters,
            matching :func:`lrp_rules`.

    Returns:
        An :class:`LRPCoverage` report whose ``.ok`` property indicates whether
        :func:`lrp_rules` would install cleanly with the same ``rules`` and ``filters``.

    Raises:
        LRPConfigError:
            If ``rules`` or ``filters`` is malformed or contains conflicting rules.
    """
    if rules is None:
        groups = [[rule] for rule in ALL_RULES]
        cell_filters = _validated_filters(ALL_RULES, filters)
    else:
        parsed_rules, source = _parse_rules(rules)
        cell_filters = _validated_filters(parsed_rules, filters)
        _check_conflicts(model, parsed_rules, source, cell_filters)
        groups = [parsed_rules]
    applied: dict[LRPRule, list[str]] = {}
    unsupported: dict[LRPRule, dict[str, str]] = {}
    excluded: dict[LRPRule, list[str]] = {}

    def record(rule: LRPRule, module: nn.Module, error: LRPUnsupportedError) -> None:
        unsupported[rule].setdefault(_name(module), str(error))

    for group in groups:
        for rule in group:
            unsupported[rule] = {
                name: f"{kind}: {reason}"
                for name, kind, reason in _unsupported(model, [rule], cell_filters)
            }
        inst = _Installer(group, cell_filters)
        try:
            _install(model, inst, group, record)
        finally:
            for handle in inst.handles:
                handle.remove()
        for rule in group:
            applied[rule] = [name for name in inst.sites[rule] if name not in unsupported[rule]]
            excluded[rule] = inst.excluded[rule]
    return LRPCoverage(
        applied=applied,
        unsupported=unsupported,
        excluded=excluded,
    )


_WRAPPER_MODULES = ("contextlib", "jaxtyping", "beartype", "typeguard")


def _internal(frame: Any) -> bool:
    module = frame.f_globals.get("__name__", "")
    return module == __name__ or module.split(".")[0] in _WRAPPER_MODULES


def _warn(
    model: TransformerBridge,
    requested: list[LRPRule],
    sites: dict[LRPRule, list[str]],
    excluded: dict[LRPRule, list[str]],
) -> None:
    """Emit warnings for empty custom rules, all-excluding filters, and float16 norms."""
    frame: Any = sys._getframe()
    stacklevel = 1
    while frame.f_back is not None and _internal(frame):
        frame, stacklevel = frame.f_back, stacklevel + 1
    preset = frozenset(requested) in _PRESET_RULE_SETS
    for rule in requested:
        if sites[rule]:
            continue
        if excluded[rule]:
            warnings.warn(
                f"The filter for the LRP rule {rule!r} excluded every one of its "
                f"{len(excluded[rule])} {_TARGETS[rule]}, so it has no effect. A name it "
                "admits may be misspelled.",
                LRPWarning,
                stacklevel=stacklevel,
            )
        elif not preset:
            warnings.warn(
                f"The LRP rule {rule!r} found no {_TARGETS[rule]} in this model, so it has "
                "no effect.",
                LRPWarning,
                stacklevel=stacklevel,
            )
    if "ln:detach" in requested and any(p.dtype == torch.float16 for p in model.parameters()):
        warnings.warn(
            "The LN-rule adds a gradient correction that can overflow in float16 where the "
            "plain gradient does not; use bfloat16, float32 or float64 for relevance.",
            LRPWarning,
            stacklevel=stacklevel,
        )


_ACTIVE_MODELS: weakref.WeakSet[nn.Module] = weakref.WeakSet()


@contextmanager
def lrp_rules(
    model: TransformerBridge,
    rules: Optional[Collection[LRPRule]] = None,
    filters: Optional[Mapping[str, NamesFilter]] = None,
) -> Iterator[dict[LRPRule, list[str]]]:
    """Apply LRP Gradient Rules To Backward Passes Inside A ``with`` Block.

    Replaces gradients through normalization layers, attention products, gated MLPs/MoEs,
    and elementwise activations so that ``activation * gradient`` gives LRP relevance while
    leaving all forward outputs bit-identical. Both the forward and backward pass must run
    inside the ``with`` block, and all hooks are removed on exit.

    Warning:
        The model and all submodules must be in evaluation mode (``model.eval()``). Only
        first-order gradients in eager PyTorch mode are supported; double backward raises
        ``RuntimeError``. Avoid ``float16`` with ``"ln:detach"`` (prefer ``bfloat16`` or
        ``float32``). Any filtered rule set is an ablation configuration where relevance
        conservation no longer holds.

    Examples:
        >>> import torch, transformers
        >>> from transformer_lens.model_bridge.sources._bridge_builder import build_bridge_from_module
        >>> from transformer_lens.tools.analysis import lrp_rules
        >>> cfg = transformers.GPT2Config(n_layer=2, n_head=2, n_embd=16, vocab_size=32)
        >>> bridge = build_bridge_from_module(
        ...     transformers.GPT2LMHeadModel(cfg).eval(), "GPT2LMHeadModel", hf_config=cfg, device="cpu"
        ... ).eval()
        >>> tokens = torch.tensor([[1, 2, 3, 4]])
        >>> with lrp_rules(bridge, "cplrp") as sites:
        ...     logits = bridge(tokens)
        ...     logits[0, -1, 5].backward()
        >>> sites["act:identity"]
        ['blocks.0.mlp', 'blocks.1.mlp']

    Args:
        model:
            The :class:`~transformer_lens.model_bridge.transformer_bridge.TransformerBridge`
            to explain.
        rules:
            Preset name — ``"attnlrp"`` (Achtibat et al., 2024; default when ``None``),
            ``"cplrp"`` (Ali et al., 2022), ``"relp"`` (Rezaei Jafari et al., 2025), or
            ``"relp_ah"`` (RelP + Ali et al.'s AH-rule) — or a collection of
            ``"site:effect"`` rules (including shorthand prefixes such as ``"attn:half"`` for
            ``["attn_qk:half", "attn_av:half"]`` and ``"shared_expert:half"`` for
            ``["shared_expert_out:half", "shared_expert_mlp:half"]``).
        filters:
            Optional mapping from rule names (or site prefixes in ``rules``) to component
            name filters following TransformerLens's ``names_filter`` convention (a single
            component name, a sequence of names, or a boolean predicate). Excluded
            components retain their ordinary PyTorch gradients. Opposing effects on the same
            site (such as ``"attn:half"`` and ``"attn_av:detach"``) may be combined when
            ``filters`` assign them to disjoint components (for example, language vs vision
            branches of a multimodal model).

    Yields:
        Dictionary mapping each expanded ``"site:effect"`` rule to the list of canonical
        component names on which it was installed.

    Raises:
        LRPConfigError:
            If ``rules`` or ``filters`` is empty, unknown, or conflicting, or if any module
            in ``model`` is in training mode (also a ``ValueError``).
        LRPUnsupportedError:
            If a requested rule encounters an unsupported component not excluded by
            ``filters`` (also a ``NotImplementedError``).
        LRPRuntimeError:
            If ``lrp_rules`` is already active on ``model``, or if a forward pass requiring
            gradients bypasses an installed rule (also a ``RuntimeError``).
    """
    requested, source = _parse_rules(rules)
    cell_filters = _validated_filters(requested, filters)
    _check_conflicts(model, requested, source, cell_filters)
    tracked_modules = (model, model.original_model)
    if any(m in _ACTIVE_MODELS for m in tracked_modules):
        raise LRPRuntimeError(
            "lrp_rules is already active on this model; nesting would stack rules. "
            "Leave the outer block first."
        )
    try:
        require_eval_mode(model, operation="lrp_rules")
    except ValueError as error:
        raise LRPConfigError(str(error)) from error
    unsupported = _unsupported(model, requested, cell_filters)
    if unsupported:
        raise LRPUnsupportedError(
            f"LRP rules {requested} cannot cover: "
            + "; ".join(f"{name} ({kind}): {reason}" for name, kind, reason in unsupported)
        )

    inst = _Installer(requested, cell_filters)
    for m in tracked_modules:
        _ACTIVE_MODELS.add(m)
    try:
        _install(model, inst, requested)
        _warn(model, requested, inst.sites, inst.excluded)
        yield inst.sites
    finally:
        for m in tracked_modules:
            _ACTIVE_MODELS.discard(m)
        for handle in inst.handles:
            handle.remove()
