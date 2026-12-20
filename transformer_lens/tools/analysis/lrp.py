"""LRP rules for ``TransformerBridge`` backward passes.

Inside :func:`lrp_rules`, gradients through norms, attention, gated products and activations
are replaced so that ``activation * gradient`` at a hook point is an LRP relevance, with a
bit-identical forward. A rule is ``site:effect``: the site names the treated operation
(``ln``, ``act``, ``mlp``, ``attn_qk``, ``attn_av``, ``attn_out``, ``routing``,
``expert_mlp``, ``shared_expert_out``, ``shared_expert_mlp``) and the effect the gradient
surgery (``half`` halves the gradient into each factor of a product, ``detach`` detaches the
modulating factor, ``identity`` rewires the backward as ``f(x) / x``). ``ln:detach`` is the
LN-rule, ``attn_av:detach`` the AH-rule of CP-LRP (Ali et al., 2022), ``attn:half`` AttnLRP's
uniform rule (Achtibat et al., 2024), the ``:detach`` products CP-LRP's constant gates as in
LXT. First-order and eager mode only. :func:`lrp_coverage` surveys what the rules would cover
on a model, without raising at the first unsupported component. See
``docs/source/content/lrp.md``.

References:
    - Ali et al. (2022), "XAI for Transformers: Better Explanations through Conservative
      Propagation," ICML -- the LN-rule, the AH-rule and constant gates (CP-LRP).
    - Arras, Osman, Müller and Samek (2019), "Evaluating Recurrent Neural Network
      Explanations," BlackboxNLP -- the Half-rule (LRP-half) for multiplicative gates.
    - Achtibat et al. (2024), "AttnLRP: Attention-Aware Layer-Wise Relevance Propagation
      for Transformers," ICML -- the uniform rule on attention and other products.
    - Rezaei Jafari et al. (2024), "MambaLRP: Explaining Selective State Space Sequence
      Models," NeurIPS -- the Identity-rule for elementwise activations.
    - Rezaei Jafari, Eberle, Khakzar and Nanda (2025), "RelP: Faithful and Efficient
      Circuit Discovery in Language Models via Relevance Patching," arXiv:2508.21258.

Assumptions the runtime checks cannot see (each has an oracle test):
    - HF norms (classes named ``*Norm``) compute ``w * (x - mean) / sqrt(var + eps) + b`` over
      the last axis, with ``eps`` or ``variance_epsilon`` (else ``cfg.eps``) and ``bias``.
    - An MLP bridge with a ``gate`` projection computes ``act(gate) * up``; HF's default
      experts gate computes it per expert and multiplies by ``top_k_weights``.
    - Rebuilt attention softmaxes ``hook_attn_scores`` and projects ``pattern @ V`` through
      ``o``; HF-run attention uses q and k only for the logits and v only for the values.
    - The final-logit softcap acts on ``unembed``'s output, and MLM heads apply their
      activation between ``mlm_head`` and ``ln_final``.
"""

from __future__ import annotations

import itertools
import sys
import warnings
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

if TYPE_CHECKING:
    from transformer_lens.model_bridge import TransformerBridge

LRPRule = str
"""A rule, spelled ``site:effect``; a site prefix selects every site under it (``attn:half``)."""

# Site -> the effects defined for it. A pair (site, effect) is a rule; anything else is a
# config error whose message says why the cell is empty.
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
    ("attn_qk", "detach"): "QK^T is symmetric, with no factor to detach; use 'attn_av:detach'",
    ("attn_out", "half"): "the Half-rule on gated attention outputs is not implemented; "
    "use 'attn_out:detach'",
}
ALL_RULES: tuple[LRPRule, ...] = tuple(
    f"{site}:{effect}" for site, effects in _CELLS.items() for effect in effects
)
_HALF_PRODUCTS: tuple[str, ...] = ("mlp", "routing", "expert_mlp", "shared_expert_out")
_HALF_PRODUCTS = tuple(f"{site}:half" for site in (*_HALF_PRODUCTS, "shared_expert_mlp"))
_DETACH_PRODUCTS: tuple[str, ...] = ("mlp", "routing", "expert_mlp", "shared_expert_out")
_DETACH_PRODUCTS = tuple(
    f"{site}:detach" for site in (*_DETACH_PRODUCTS, "shared_expert_mlp", "attn_out")
)
# The literature rule sets, by name; ``rules`` takes the name in place of the list.
PRESETS: dict[str, tuple[LRPRule, ...]] = {
    # Rezaei Jafari et al. (2025): plain attention gradients.
    "relp": ("ln:detach", *_HALF_PRODUCTS, "act:identity"),
    # Achtibat et al. (2024), as in LXT: the uniform rule on both attention products.
    "attnlrp": ("ln:detach", "attn_qk:half", "attn_av:half", *_HALF_PRODUCTS, "act:identity"),
    # Ali et al. (2022), as in LXT: constant pattern and gates.
    "cplrp": ("ln:detach", "attn_av:detach", *_DETACH_PRODUCTS, "act:identity"),
}
DEFAULT_RULES: tuple[LRPRule, ...] = PRESETS["attnlrp"]
# The presets fit any model, so a rule of theirs that finds nothing is not warned about.
_PRESETS: tuple[frozenset[LRPRule], ...] = tuple(frozenset(rules) for rules in PRESETS.values())
# What each rule acts on, for messages.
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
# TL's names_filter convention (hook_points.NamesFilter), matched against the canonical
# component names that ``sites`` and the coverage report list: None selects everything, a
# string one exact name, a sequence its members, a callable whatever it returns True for.
NamesFilter = Optional[Union[Callable[[str], bool], Sequence[str], str]]


def _admits(names_filter: NamesFilter, name: str) -> bool:
    if names_filter is None:
        return True
    if isinstance(names_filter, str):
        return name == names_filter
    if callable(names_filter):
        return bool(names_filter(name))
    return name in names_filter


class LRPError(Exception):
    """Base class of the errors :func:`lrp_rules` raises."""


class LRPConfigError(LRPError, ValueError):
    """The requested rules are empty, unknown or conflicting, or a module is in training mode."""


class LRPUnsupportedError(LRPError, NotImplementedError):
    """A requested rule meets a component it cannot cover; the message names the rules to drop."""

    cells: tuple[str, ...] = ()  # Which rules failed, when they installed as one unit.


class LRPRuntimeError(LRPError, RuntimeError):
    """A forward that needs gradients bypassed a rule, or ``lrp_rules`` is already active."""


class LRPWarning(UserWarning):
    """A requested rule has no effect on this model, or may overflow in its dtype."""


# Elementwise with f(0) = 0 (xIELU: up to its eps of 1e-6), so f(x) / x is a well-defined
# relevance multiplier. The Identity-rule drops the parameter gradients of PReLU and xIELU.
_TORCH_ACTIVATIONS: tuple[type[nn.Module], ...] = (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.PReLU)
_TORCH_ACTIVATIONS += (nn.GELU, nn.SiLU, nn.Mish, nn.Hardswish, nn.Tanh)
_HF_ACTIVATIONS = set(
    "GELUActivation GELUTanh NewGELUActivation FastGELUActivation QuickGELUActivation "
    "AccurateGELUActivation ClippedGELUActivation SiLUActivation MishActivation "
    "ReLUSquaredActivation LinearActivation XIELUActivation BloomGelu".split()
)
_ACTIVATION_PATHS: tuple[str, ...] = ("act_fn", "act", "activation_fn", "activation", "gelu_impl")
_ACTIVATION_PATHS += ("intermediate.intermediate_act_fn",)  # BERT, RoBERTa.
# Modules in torch's activation module that are not elementwise activations.
_NOT_ACTIVATIONS = (nn.Softmax, nn.Softmin, nn.LogSoftmax, nn.Softmax2d, nn.MultiheadAttention)
_CACHE_KWARGS = ("past_key_values", "past_key_value", "layer_past")
_BLOCKS = (BlockBridge, T5BlockBridge)
# Block parts whose nonlinearities the rules cover; anything else is an unsupported mixer.
_BLOCK_PARTS = (AttentionBridge, MLPBridge, MoEBridge, NormalizationBridge, LinearBridge)
# Components whose one elementwise activation sits outside any product.
_ACTIVATION_COMPONENTS = (BertPoolerBridge, VisionProjectionBridge)
# Per-rule gradient-scale factors at rebuilt attention's products (scores, z = o.hook_in)
# and at HF-run attention's projection outputs (q, k, v); selected rules multiply.
_ATTENTION_SCALES: dict[LRPRule, dict[str, float]] = {
    "attn_qk:half": {"scores": 0.5, "q": 0.5, "k": 0.5},
    "attn_av:half": {"z": 0.5, "q": 0.5, "k": 0.5, "v": 0.5},
    "attn_av:detach": {"scores": 0.0, "q": 0.0, "k": 0.0},
}
_DROP_ACTIVATION_RULES = (
    "Use rules without 'routing', 'expert_mlp', 'shared_expert', 'mlp' and 'act:identity'."
)
_BYPASS_HINTS = {
    "ln:detach": " Forward hooks that edit hook_scale or hook_normalized are not supported.",
    "act:identity": " Compatibility mode with processed weights calls the activation as a "
    "function; use enable_compatibility_mode(no_processing=True) or a raw bridge.",
}
_ACTIVE: set[int] = set()


class _Rewire(torch.autograd.Function):
    """Returns a copy of ``value``; the backward sends ``grad * multiplier`` to ``source``."""

    @staticmethod
    def forward(ctx: Any, value: torch.Tensor, source: torch.Tensor, multiplier: Scale) -> Any:
        if isinstance(multiplier, torch.Tensor):
            ctx.save_for_backward(multiplier)
        else:
            ctx.scale = multiplier
        # A copy, not a view, so user hooks can still edit it in place.
        return value.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[None, torch.Tensor, None]:
        multiplier = ctx.saved_tensors[0] if ctx.saved_tensors else ctx.scale
        # A zero tensor, not None, so backward hooks upstream still fire (edge attribution).
        return None, grad * multiplier, None


class _FrozenScaleNorm(torch.autograd.Function):
    """Returns the HF norm output ``y``; the backward removes the gradient through the scale.

    For ``y = w * xh + b`` with ``xh = (x - mean) / s`` (no mean for RMSNorm), the HF
    backward gives ``x`` the gradient ``C (w * g) / s - xh <xh, w * g> / (N s)``. Adding
    ``xh <y - b, g> / (N s)`` cancels the second term, which is the gradient through ``s``.
    Weights and ``1 + w`` offsets enter only through ``y``. ``y - b`` comes from the rounded
    output, so it loses precision when ``|b| >> |w * xh|``; in float16 the two terms can
    overflow where the plain gradient can.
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


def _needs_grad(tensor: Any) -> bool:
    return torch.is_grad_enabled() and getattr(tensor, "requires_grad", False)


def _name(component: nn.Module, module_name: str = "") -> str:
    hook_in = getattr(component, "hook_in", None)
    if hook_in is not None and hook_in.name:
        return hook_in.name.rsplit(".", 1)[0]
    return ".".join(part for part in module_name.split(".") if part != "_original_component")


def _ratio(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    # At x == 0 the multiplier is 0: the relevance x * grad there is 0 either way, and no
    # gradient passes upstream through that entry (the limit f'(0) would pass some).
    return torch.where(x == 0, 0.0, y.detach() / x.detach())


def _unwrap(module: Any) -> Any:
    return module.original_component if isinstance(module, GeneralizedComponent) else module


def _is_activation(module: nn.Module) -> bool:
    torch_or_hf = type(module).__module__ in ("transformers.activations", nn.ReLU.__module__)
    return torch_or_hf and not isinstance(module, _NOT_ACTIVATIONS)


def _activation(owner: nn.Module) -> Optional[nn.Module]:
    for path in _ACTIVATION_PATHS:
        candidate: Any = owner
        for attr in path.split("."):
            candidate = getattr(candidate, attr, None)
        if isinstance(candidate, nn.Module):
            return candidate
    return None


def _gated_attention(attn: AttentionBridge) -> bool:
    return attn._modules.get("gate") is not None or getattr(attn.config, "gated_q_proj", False)


def _gate_and_out(module: nn.Module) -> tuple[Any, Any]:
    """The gate and output projections of a gated MLP (also a dense layer in an MoE stack)."""
    if isinstance(module, MLPBridge):
        return getattr(module, "gate", None), getattr(module, "out", None)
    if isinstance(module, MoEBridge) and module.bound_dense:
        return module._modules.get("dense_gate"), module._modules.get("dense_out")
    return None, None


def _moe_candidate(module: nn.Module) -> bool:
    """Whether ``module`` is the sparse MoE block that owns its experts (checked without
    raising, so a filtered-out block can be skipped before :func:`_experts` refuses it)."""
    if not isinstance(module, MoEBridge) or module.bound_dense:
        return False
    hf = module.original_component
    # A bridge around the experts module itself (Qwen2-MoE): its MoE block covers it.
    return getattr(hf, "experts", None) is not None or not hasattr(hf, "act_fn")


def _experts(module: nn.Module, rule: str) -> Optional[nn.Module]:
    """The experts module of a sparse MoE block, if ``module`` is one; raises if unsupported."""
    if not _moe_candidate(module):
        return None
    hf = module.original_component
    experts = getattr(hf, "experts", None)
    # HF's experts interface is recognised by its private default gate; anything else, or a
    # rename, fails closed.
    apply_gate = getattr(type(_unwrap(experts)), "_apply_gate", None)
    if getattr(apply_gate, "__name__", "") != "_default_apply_gate" or not getattr(
        _unwrap(experts), "has_gate", False
    ):
        raise LRPUnsupportedError(
            f"{rule!r} on {_name(module)}: {type(hf).__name__} does not use the standard "
            f"gated HF experts module. {_DROP_ACTIVATION_RULES}"
        )
    return experts


def _activation_owner(module: nn.Module, rule: str) -> Optional[nn.Module]:
    """The HF module holding the activation of an MLP-like component, or None."""
    dense = isinstance(module, MoEBridge) and module.bound_dense
    if isinstance(module, (MLPBridge, *_ACTIVATION_COMPONENTS)) or dense:
        return _unwrap(module)
    experts = _experts(module, rule)
    return _unwrap(experts) if experts is not None else None


def _eps(norm: nn.Module) -> Optional[Scale]:
    eps = getattr(norm, "eps", None)
    return getattr(norm, "variance_epsilon", None) if eps is None else eps


class _Installer:
    """Registers rule hooks and the checks that they ran; methods skip modules they do not
    cover. Every site is a key; ``fired`` holds the keys that ran since their owners'
    ``hook_in``, and each (owner, rule) requires its keys at ``hook_out``."""

    def __init__(
        self, rules: Collection[LRPRule], filters: Optional[dict[LRPRule, NamesFilter]] = None
    ):
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.sites: dict[LRPRule, list[str]] = {rule: [] for rule in rules}
        self.filters = filters or {}
        self.excluded: dict[LRPRule, list[str]] = {rule: [] for rule in rules}
        self.shared_experts: set[int] = set()  # ids of MoE blocks' shared_expert components
        self.fired: set[int] = set()
        self.required: dict[tuple[int, str], set[int]] = {}
        # (module id, slot) -> (role, keys): one hook per module and slot ("out" or an input
        # argument), so shared modules apply it once and conflicting roles are caught.
        self.modules: dict[tuple[int, str], tuple[tuple, set[int]]] = {}
        self.filled_caches: set[int] = set()
        self.keys = itertools.count()

    def allowed(self, rule: LRPRule, name: str) -> bool:
        return _admits(self.filters.get(rule), name)

    def skip(self, rule: LRPRule, name: str) -> bool:
        """Whether the filter excludes ``name`` for ``rule``; records the exclusion."""
        if self.allowed(rule, name):
            return False
        self.excluded[rule].append(name)
        return True

    def hook(self, module: nn.Module, fn: Callable[..., Any]) -> None:
        # Raw torch hooks, not HookPoint.add_hook: components change their forward when a hook
        # point has hooks (NormalizationBridge leaves HF's native norm), and reset_hooks() would
        # drop them. Prepend, so user hooks on the same point see (and cache) the rule's output.
        self.handles.append(module.register_forward_hook(fn, prepend=True))

    def site(
        self,
        owner: GeneralizedComponent,
        rule: LRPRule,
        module: nn.Module,
        role: tuple,
        slot: str = "out",
    ) -> tuple[int, bool]:
        """A new site key that ``owner`` requires; returns (key, True if ``module`` is new)."""
        key = next(self.keys)
        if (id(owner), rule) not in self.required:
            required = self.required[(id(owner), rule)] = set()
            name = _name(owner)
            input_needs_grad = False

            def reset(_: nn.Module, __: Any, x: Any) -> None:
                nonlocal input_needs_grad
                input_needs_grad = _needs_grad(x)
                self.fired.difference_update(required)

            hint = _BYPASS_HINTS.get(rule) or (
                " This attention does not use hook_attn_scores (or o) inside its computation."
                if rule.startswith("attn")
                else f" Use rules without {rule!r}."
            )

            def check(_: nn.Module, __: Any, y: Any, hint: str = hint) -> None:
                # A frozen input with trainable parameters still needs the rules.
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
        """Scale the gradient through ``site``'s output; ``owner`` checks that it ran."""
        key, new = self.site(owner, rule, site, ("scale", scale))

        def scale_hook(_: nn.Module, __: Any, out: torch.Tensor) -> Optional[torch.Tensor]:
            self.mark(site)
            return _Rewire.apply(out.detach(), out, scale) if _needs_grad(out) else None

        if new:
            self.hook(site, scale_hook)
        return key

    def ln(self, norm: nn.Module) -> None:
        if not isinstance(norm, NormalizationBridge):
            return
        hf_norm = norm.original_component
        if hf_norm is None or isinstance(hf_norm, nn.Identity):
            return
        if self.skip("ln:detach", _name(norm)):  # Also suppresses the unknown-class refusal.
            # Mark the HF module handled, or uncovered() would rediscover it under its
            # HF-tree name (blocks.0.ln_1 for blocks.0.ln1) and undo the exclusion.
            self.modules.setdefault((id(hf_norm), "out"), (("ln-excluded",), set()))
            return
        if not type(hf_norm).__name__.endswith("Norm"):
            raise LRPUnsupportedError(
                f"LN-rule on {_name(norm)}: {type(hf_norm).__name__} is not a known norm "
                "class. Use rules without 'ln:detach'."
            )
        self.sites["ln:detach"].append(_name(norm))
        key, _ = self.site(norm, "ln:detach", norm.hook_scale, ("ln",))

        def scale_hook(_: nn.Module, __: Any, scale: torch.Tensor) -> Optional[torch.Tensor]:
            # Mirrors NormalizationBridge.forward: the native path returns HF's output (the
            # module hook applies the rule there) and takes any returned value as an edit.
            # Without user hooks it computes the scale without grad, so that case is safe
            # even if this copy goes stale.
            native = norm.use_native_layernorm_autograd or getattr(
                norm.config, "layer_norm_folding", False
            )
            if native and not (norm.hook_scale.bwd_hooks or norm.hook_normalized.bwd_hooks):
                return None
            self.fired.add(key)
            return _Rewire.apply(scale.detach(), scale, 0.0) if _needs_grad(scale) else None

        self.hook(norm.hook_scale, scale_hook)
        eps = _eps(hf_norm)
        eps = getattr(norm.config, "eps", 1e-5) if eps is None else eps
        bias = None if norm.uses_rms_norm else getattr(hf_norm, "bias", None)
        # Also covers HF code that calls the raw norm directly (per-head ln1 for edge attribution).
        self.norm_hook(_name(norm), hf_norm, bias, not norm.uses_rms_norm, eps, key)

    def norm_hook(
        self, name: str, hf_norm: nn.Module, bias: Any, centered: bool, eps: Scale, key: int
    ) -> None:
        """LN-rule on an HF norm module, hooked once and marking every owner's site."""
        known = self.modules.get((id(hf_norm), "out"))
        if known is not None and known[0] != ("ln-excluded",):
            known[1].add(key)
            return
        # A real registration upgrades an exclusion marker: a shared norm is one physical
        # computation, so one admitted owner covers it.
        self.modules[(id(hf_norm), "out")] = (("ln",), {key} | (known[1] if known else set()))
        bias = bias.detach() if isinstance(bias, torch.Tensor) else None

        def module_hook(_: nn.Module, args: Any, y: torch.Tensor) -> Optional[torch.Tensor]:
            if not args:
                raise LRPRuntimeError(
                    f"{name}: the HF norm was called with keyword arguments, so the LN-rule "
                    "cannot read its input. Use rules without 'ln:detach'."
                )
            self.mark(hf_norm)
            if not _needs_grad(args[0]):
                return None
            return _FrozenScaleNorm.apply(y, args[0], bias, centered, eps)

        self.hook(hf_norm, module_hook)

    def attention(self, attn: nn.Module, cells: list[LRPRule]) -> None:
        if not isinstance(attn, AttentionBridge):
            return
        name = _name(attn)
        if "attn_out:detach" in cells:
            attn_gate = attn._modules.get("gate")
            if attn_gate is not None and not self.skip("attn_out:detach", name):
                self.sites["attn_out:detach"].append(name)
                self.scale_grad_at(attn, "attn_out:detach", attn_gate, 0.0)
        products = [cell for cell in cells if cell in _ATTENTION_SCALES]
        products = [cell for cell in products if not self.skip(cell, name)]
        if not products:
            return
        # The product rules share the attention's scale points, so they install as one unit.
        rule = "+".join(products)
        scales: dict[str, float] = {}
        for cell in products:
            for key, factor in _ATTENTION_SCALES[cell].items():
                scales[key] = scales.get(key, 1.0) * factor
        for cell in products:
            self.sites[cell].append(name)
        pattern_seam = getattr(attn.original_component, "accepts_pattern_fn", False)
        if type(attn).forward is not AttentionBridge.forward and not pattern_seam:
            # Bridges that rebuild attention softmax the scores returned by hook_attn_scores
            # and feed pattern @ V into o; scaling at these product outputs keeps every
            # cached attention gradient an LRP gradient.
            if "scores" in scales:
                self.scale_grad_at(attn, rule, attn.hook_attn_scores, scales["scores"])
            if "z" in scales:
                self.scale_grad_at(attn, rule, attn.o.hook_in, scales["z"])
            return
        if pattern_seam and products == ["attn_av:detach"]:
            self.scale_grad_at(attn, rule, attn.hook_pattern, 0.0)
            return
        # Otherwise HF computes the pattern itself (the bridge fires hook_pattern afterwards).
        # Queries and keys feed only the logits and values only pattern @ V, so scaling their
        # gradients is exact for everything upstream. The scale sits after each projection's
        # hook_out, so cached hook_q/k/v gradients are the scaled ones.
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
        # Cross-attention may take K and V from a cache instead of projecting them; that is
        # covered only if K and V went through the rule when the cache was filled.
        cache: list[Any] = [None]

        def note_cache(_: nn.Module, __: Any, kwargs: Any) -> None:
            cross = kwargs.get("key_value_states") is not None
            found = (kwargs.get(key) for key in _CACHE_KWARGS)
            cache[0] = next((c for c in found if c is not None), None) if cross else None

        def reuse_cache(*_: Any) -> None:
            if cache[0] is not None and kv <= self.fired:
                self.filled_caches.add(id(cache[0]))
            elif cache[0] is not None and id(cache[0]) in self.filled_caches:
                self.fired.update(kv)

        self.handles.append(attn.register_forward_pre_hook(note_cache, with_kwargs=True))
        self.hook(attn.hook_out, reuse_cache)  # Prepended: runs before the check.

    def products(self, module: nn.Module, rule: LRPRule) -> None:
        """Products of two activations: ``:half`` halves the gradient into the product,
        ``:detach`` (CP-LRP's constant gates) zeroes the gradient into the modulating factor."""
        kind, effect = rule.split(":")
        half = effect == "half"
        if not isinstance(module, GeneralizedComponent):
            return
        # (site, scale, input argument or None for the output)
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
            # Before _experts, so excluding the block also suppresses its structural refusal.
            if self.skip(rule, _name(module)):
                return
            experts = _experts(module, rule)
            if experts is None:
                return
            hf_experts = _unwrap(experts)
            if kind == "routing":
                # Router product sum_k w_k E_k(x): halve at the experts output (both
                # factors), or detach the routing weights (top_k_weights).
                sites = (
                    [(getattr(experts, "hook_out", experts), 0.5, None)]
                    if half
                    else [(hf_experts, 0.0, 2)]
                )
            elif kind == "expert_mlp":
                # act(gate) * up in each expert: both factors reach x linearly, so halving at
                # the experts' own copy of x gives LXT's activation gradients (not its
                # gate_up_proj parameter gradients, which do not cross x).
                sites = (
                    [(hf_experts, 0.5, 0)] if half else [(self.activation(module, rule), 0.0, None)]
                )
            else:  # sigmoid(gate(x)) * shared_expert(x), Qwen2-MoE.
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
        """Scale the gradient into positional argument ``index`` of ``experts(hidden_states,
        top_k_index, top_k_weights)``."""
        key, _ = self.site(moe, rule, experts, ("scale", scale), slot=f"input {index}")

        def scale_input(_: nn.Module, args: Any) -> Any:
            if len(args) <= index:
                raise LRPRuntimeError(
                    f"{_name(moe)}: the experts were not called positionally, so {rule!r} "
                    f"cannot reach their input. Use rules without {rule!r}."
                )
            self.fired.add(key)
            x = args[index]
            return (*args[:index], _Rewire.apply(x.detach(), x, scale), *args[index + 1 :])

        self.handles.append(experts.register_forward_pre_hook(scale_input, prepend=True))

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
        # Before _experts, so excluding the component also suppresses its structural refusal.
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
            return  # That detach rule holds this activation's input constant.
        act = self.activation(module, "act:identity")
        if not (isinstance(act, _TORCH_ACTIVATIONS) or type(act).__name__ in _HF_ACTIVATIONS):
            raise LRPUnsupportedError(
                f"Identity-rule on {_name(module)}: {type(act).__name__} is not a known "
                "elementwise activation with f(0) = 0. Use rules without 'act:identity'."
            )
        self.sites["act:identity"].append(_name(module))
        _, new = self.site(module, "act:identity", act, ("identity",))

        # A second hook on a shared module gets the same x, y / x and gradient: idempotent.
        def act_hook(_: nn.Module, args: Any, y: torch.Tensor) -> Optional[torch.Tensor]:
            self.mark(act)
            if not _needs_grad(args[0]):
                return None
            return _Rewire.apply(y.detach(), args[0], _ratio(y, args[0]))

        if new:
            self.hook(act, act_hook)

    def between(self, producer: nn.Module, consumer: nn.Module, what: str, output: bool) -> None:
        """Identity-rule on an elementwise function HF applies between two points.

        Keeps the producer's output ``z`` and replaces ``y = f(z)``, the consumer's input
        (or its output's ``logits``), with a copy whose gradient goes to ``z`` as
        ``grad * y / z``. Fails closed when they do not pair up on a call that needs
        gradients, or when HF computes a loss from ``y`` itself.
        """
        if self.skip("act:identity", what):  # Filters match the ``what`` shown in sites.
            return
        raw: list[torch.Tensor] = []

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
            return _Rewire.apply(y.detach(), z, _ratio(y, z))

        def on_output(_: nn.Module, __: Any, out: Any) -> None:
            y = getattr(out, "logits", None)
            rewired = rewire(y, getattr(out, "loss", None))
            if rewired is not y:
                out.logits = rewired

        self.handles.append(consumer.register_forward_pre_hook(lambda *_: raw.clear()))
        self.hook(producer, lambda _, __, z: raw.__setitem__(slice(None), [z]))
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
        """Apply the LN-rule to plain HF norms; raise if another norm or activation runs."""
        # Norm and attention rules never claim stray activations; every other rule does.
        no_acts = ("ln", "attn_qk", "attn_av", "attn_out")
        acts = {rule for rule in self.sites if rule.split(":")[0] not in no_acts}
        # Activations of covered MLPs are known; any other one sits in an uncovered product.
        owners = [_activation_owner(m, "") for m in model.modules()] if acts else []
        known = {id(_activation(owner)) for owner in owners if owner is not None}
        mlm_head, ln_final = model._modules.get("mlm_head"), model._modules.get("ln_final")
        if mlm_head is not None and ln_final is not None:
            if "act:identity" in self.sites:
                self.between(mlm_head, ln_final, "MLM head activation", output=False)
            for parent in model.original_model.modules():
                if any(child in (mlm_head, _unwrap(mlm_head)) for child in parent.children()):
                    known |= {id(m) for m in parent.modules() if _is_activation(m)}
        # The bridge tree and the HF tree: HF modules outside every bridge run too.
        trees = [*model.original_model.named_modules(), *model.named_modules()]
        for module_name, module in {id(m): (n, m) for n, m in trees}.values():
            if (id(module), "out") in self.modules or isinstance(module, GeneralizedComponent):
                continue
            kind, eps, label = type(module).__name__, _eps(module), _name(module, module_name)
            plain_rms = kind.endswith("RMSNorm") and not isinstance(module, nn.RMSNorm)
            if "ln:detach" in self.sites and eps is not None and (plain_rms or kind == "LayerNorm"):
                if self.skip("ln:detach", label):
                    continue  # Deliberately excluded: ordinary gradients, no tripwire.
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


def _install(
    model: TransformerBridge,
    inst: _Installer,
    requested: Collection[LRPRule],
    record: Optional[Callable[[LRPRule, nn.Module, LRPUnsupportedError], None]] = None,
) -> None:
    """Install every requested rule on ``model``; ``record`` absorbs each component's
    ``LRPUnsupportedError`` instead of letting it propagate (the coverage survey)."""
    inst.shared_experts = {
        id(child)
        for module in model.modules()
        if isinstance(module, MoEBridge)
        for child in (
            module._modules.get("shared_expert"),
            _unwrap(module)._modules.get("shared_expert"),
        )
        if child is not None
    }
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
        # An extension: RelP and AttnLRP prescribe no rule for the softcap.
        inst.between(model.unembed, model.original_model, "final-logit softcap", output=True)
    try:
        inst.uncovered(model)
    except LRPUnsupportedError:
        # Only nonstandard MoE experts raise here, and only when an activation rule is
        # requested; the module loop above then already recorded the same component.
        if record is None:
            raise


def _unsupported(
    model: nn.Module,
    rules: Collection[LRPRule],
    filters: Optional[dict[LRPRule, NamesFilter]] = None,
) -> list[tuple[str, str, str]]:
    """``(name, class, reason)`` for components a requested rule cannot cover; each reason
    names the rules to drop. A refusal is suppressed when every rule that triggers it is
    filtered to exclude the component: that exclusion is a deliberate one."""
    found: list[tuple[str, str, str]] = []
    filters = filters or {}
    requested = set(rules)

    def triggered(cells: Collection[LRPRule], name: str) -> bool:
        return any(_admits(filters.get(cell), name) for cell in requested & set(cells))

    # The LN-rule and the Identity-rule act outside token mixers and gated attention outputs.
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
            # Token mixers other than attention: SSM, linear attention, gated convolution.
            found += [
                (child_name, type(child).__name__, mixer)
                for key, child in module.named_children()
                if isinstance(child, GeneralizedComponent) and not isinstance(child, _BLOCK_PARTS)
                for child_name in [_name(child, f"{module_name}.{key}")]
                if triggered(beyond_ln_act, child_name)
            ]
    return found


def _validated(rules: Optional[Collection[LRPRule]]) -> list[LRPRule]:
    """The expanded ``site:effect`` rules; raises ``LRPConfigError`` for an invalid set."""
    if isinstance(rules, str):
        if rules in PRESETS:
            return list(PRESETS[rules])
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
    source: dict[LRPRule, LRPRule] = {}  # expanded rule -> the request that selected it
    cell_of: dict[str, LRPRule] = {}  # site -> expanded rule, to catch two effects on a site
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
            site = cell.split(":")[0]
            other = cell_of.get(site)
            if other is not None:
                raise LRPConfigError(
                    f"{source[other]!r} and {rule!r} give the {_TARGETS[cell]} two effects "
                    f"({other!r} and {cell!r}); keep one."
                )
            source[cell] = rule
            cell_of[site] = cell
    if "attn_av:detach" in source and "attn_qk:half" in source:
        raise LRPConfigError(
            "'attn_av:detach' detaches the pattern, which leaves no gradient through QK^T, "
            "so 'attn_qk:half' would have no effect; drop one of the two."
        )
    return list(source)


def _validated_filters(
    requested: Collection[LRPRule], filters: Optional[Mapping[str, NamesFilter]]
) -> dict[LRPRule, NamesFilter]:
    """One filter per expanded rule; raises ``LRPConfigError`` for an invalid mapping."""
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
                names_filter = tuple(names_filter)  # A one-shot iterable must survive reuse.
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


_NORM_GROUPS = ("pre", "post", "attn", "final", "other")


def _norm_groups(model: TransformerBridge) -> dict[str, str]:
    """Structural group of every norm's canonical name, for :meth:`LRPCoverage.norms`.

    ``attn``: inside an attention component (q/k norms, bottleneck norms); ``post``: a
    block slot named ``*_post`` (the adapters' naming contract for post-norms); ``pre``:
    any other block slot; ``final``: the root readout norm; ``other``: the rest.
    """
    trees = [*model.original_model.named_modules(), *model.named_modules()]

    def stripped(path: str) -> list[str]:
        return [part for part in path.split(".") if part != "_original_component"]

    modules = list({id(m): (stripped(n), n, m) for n, m in trees}.values())
    attn_paths = [path for path, _, m in modules if isinstance(m, AttentionBridge)]
    block_paths = [path for path, _, m in modules if isinstance(m, _BLOCKS)]
    # The raw HF norms inside norm bridges would repeat each bridge under its HF alias.
    wrapped = {
        id(m.original_component)
        for _, _, m in modules
        if isinstance(m, NormalizationBridge) and m.original_component is not None
    }

    def under(path: list[str], prefixes: list[list[str]]) -> Optional[list[str]]:
        inside = (p for p in prefixes if len(path) > len(p) and path[: len(p)] == p)
        return next(inside, None)

    groups: dict[str, str] = {}
    for path, module_name, module in modules:
        plain_norm = not isinstance(module, GeneralizedComponent) and (
            "Norm" in type(module).__name__
        )
        if isinstance(module, NormalizationBridge):
            hf_norm = module.original_component
            if hf_norm is None or isinstance(hf_norm, nn.Identity):
                continue
        elif not plain_norm or id(module) in wrapped:
            continue
        label = _name(module, module_name)
        block = under(path, block_paths)
        if under(path, attn_paths) is not None:
            group = "attn"
        elif block is not None and len(path) == len(block) + 1:
            # The slot name is the bridge's contract (ln1_post); the walked path only has
            # HF's alias (post_attention_layernorm), so take it from the canonical label.
            group = "post" if label.rsplit(".", 1)[-1].endswith("_post") else "pre"
        elif block is None and len(path) == 1 and "ln_final" in path[0]:
            group = "final"
        else:
            group = "other"
        groups.setdefault(label, group)
    return groups


def compress_keys(keys: Collection[str]) -> str:
    """Component names with consecutive block indices collapsed into ranges.

    Example:
        >>> compress_keys(["blocks.0.ln1", "blocks.1.ln1", "blocks.2.ln1", "ln_final"])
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
    """What :func:`lrp_rules` would cover, per rule, from :func:`lrp_coverage`.

    ``applied`` maps each surveyed rule to the components it would be installed on,
    ``unsupported`` to the components it cannot cover, with the reason, and ``excluded``
    to the components its names filter deliberately deselected. A rule with none of the
    three has nothing to act on in this model (harmless). ``lrp_rules`` with the same
    rules and filters succeeds exactly when ``ok`` holds.
    """

    applied: dict[LRPRule, list[str]]
    unsupported: dict[LRPRule, dict[str, str]]
    excluded: dict[LRPRule, list[str]] = field(default_factory=dict)
    norm_groups: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Whether every surveyed rule can be applied everywhere it is needed."""
        return not any(self.unsupported.values())

    def norms(self, group: str) -> list[str]:
        """The canonical names of the model's norms in one structural group.

        Groups: ``pre`` and ``post`` (a block's pre- and post-norm slots), ``attn``
        (norms inside attention: q/k norms, bottleneck norms), ``final`` (the readout
        norm), ``other``. The names feed straight into a filter:
        ``filters={"ln:detach": coverage.norms("pre") + coverage.norms("final")}``.
        """
        if group not in _NORM_GROUPS:
            raise LRPConfigError(f"unknown norm group {group!r}: one of {_NORM_GROUPS}.")
        return [name for name, found in self.norm_groups.items() if found == group]

    def __str__(self) -> str:
        """One line per rule: site counts, plus the unsupported components and one reason."""
        lines = []
        width = max(map(len, self.applied), default=0)
        for rule in self.applied:
            good, bad = self.applied[rule], self.unsupported[rule]
            out = self.excluded.get(rule, [])
            counts = [f"applied {len(good)}"] * bool(good) + [f"unsupported {len(bad)}"] * bool(bad)
            counts += [f"excluded {len(out)}"] * bool(out)
            line = f"{rule:{width}s} {', '.join(counts) if counts else 'nothing to act on'}"
            if bad:
                line += f"   {compress_keys(list(bad))}: {next(iter(bad.values()))}"
            lines.append(line)
        lines.append("(.detail() lists every component)")
        return "\n".join(lines)

    # A bare `lrp_coverage(model)` in a notebook shows repr: keep it as readable as print.
    __repr__ = __str__

    def detail(self) -> str:
        """Every applied, unsupported and excluded component of every rule, with reasons."""
        lines = []
        for rule in self.applied:
            lines.append(f"{rule}:")
            if self.applied[rule]:
                lines.append(f"  applied      {compress_keys(self.applied[rule])}")
            for component, reason in self.unsupported[rule].items():
                lines.append(f"  unsupported  {component}: {reason}")
            if self.excluded.get(rule):
                lines.append(f"  excluded     {compress_keys(self.excluded[rule])}")
            if rule == "ln:detach" and self.applied.get(rule) and self.norm_groups:
                for group in _NORM_GROUPS:
                    members = [n for n in self.applied[rule] if self.norm_groups.get(n) == group]
                    if members:
                        lines.append(f"  {f'[{group}]':<13}{compress_keys(members)}")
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
    """Survey what :func:`lrp_rules` would cover on ``model``, without raising.

    The rules are installed temporarily and removed before returning: no forward runs,
    the model is left unchanged, and every unsupported component is reported instead of
    only the first. Unlike ``lrp_rules``, the survey does not require evaluation mode.

    Args:
        model: The ``TransformerBridge`` to survey.
        rules: A rule set or preset name, surveyed together exactly as ``lrp_rules`` would
            apply it (so ``"mlp:detach"`` absorbs the gated activations that
            ``"act:identity"`` would otherwise claim). ``None`` surveys every rule
            separately, so the effects of one site can be compared side by side.
        filters: As for ``lrp_rules``; excluded components are reported per rule.

    Returns:
        The per-rule coverage; ``print`` it for a summary, ``.detail()`` for every
        component, ``.ok`` for whether ``lrp_rules`` with the same arguments would install.

    Raises:
        LRPConfigError: ``rules`` is given and empty, unknown, conflicting, or a string
            instead of a collection, or ``filters`` is invalid.
    """
    groups = [[rule] for rule in ALL_RULES] if rules is None else [_validated(rules)]
    cell_filters = _validated_filters([rule for group in groups for rule in group], filters)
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
            # A component can be both installable and structurally refused (a gated
            # attention output installs attention rules that would still be wrong).
            applied[rule] = [name for name in inst.sites[rule] if name not in unsupported[rule]]
            excluded[rule] = inst.excluded[rule]
    return LRPCoverage(
        applied=applied,
        unsupported=unsupported,
        excluded=excluded,
        norm_groups=_norm_groups(model),
    )


# Frames between lrp_rules and its caller: contextlib and runtime type-check wrappers.
_WRAPPER_MODULES = ("contextlib", "jaxtyping", "beartype", "typeguard")


def _internal(frame: Any) -> bool:
    module = frame.f_globals.get("__name__", "")
    return module == __name__ or module.split(".")[0] in _WRAPPER_MODULES


def _warn(
    model: TransformerBridge,
    rules: Optional[Collection[LRPRule]],
    requested: list[LRPRule],
    sites: dict[LRPRule, list[str]],
    excluded: dict[LRPRule, list[str]],
) -> None:
    """Warn about rules of a custom set that found nothing, a filter that excluded every
    site of a rule, and float16 under 'ln:detach'."""
    # Point the warnings at the caller's with statement.
    frame, stacklevel = sys._getframe(), 1
    while frame.f_back is not None and _internal(frame):
        frame, stacklevel = frame.f_back, stacklevel + 1
    preset = frozenset(requested) in _PRESETS
    for rule in requested:
        if sites[rule]:
            continue
        if excluded[rule]:  # A filter is custom by definition: warn even for presets.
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


@contextmanager
def lrp_rules(
    model: TransformerBridge,
    rules: Optional[Collection[LRPRule]] = None,
    filters: Optional[Mapping[str, NamesFilter]] = None,
) -> Iterator[dict[LRPRule, list[str]]]:
    """Use LRP rules in every backward pass through ``model`` inside the ``with`` block.

    The forward pass is bit-identical; only gradients change. Run the forward and the
    backward inside the block.

    Args:
        model: The ``TransformerBridge`` to explain.
        rules: ``site:effect`` rules, or site prefixes that select every rule under them
            (``"attn:half"``, ``"shared_expert:half"``). Sites: ``ln``, ``act``, ``mlp``,
            ``attn_qk``, ``attn_av``, ``attn_out``, ``routing``, ``expert_mlp``,
            ``shared_expert_out``, ``shared_expert_mlp``; effects: ``half``, ``detach``,
            ``identity``. A preset name selects its documented list: ``"relp"``,
            ``"attnlrp"`` or ``"cplrp"``; ``None`` means ``"attnlrp"``. A rule whose
            operation the model lacks has an empty site list; every component that has it
            gets the rule or raises.
        filters: Per-rule names filters over the component names that ``sites`` lists
            (TL's ``names_filter`` convention: a name, a sequence of names, or a predicate;
            keys are rules or site prefixes of rules in the set). A rule applies only to
            the components its filter admits; an excluded component keeps its ordinary
            gradients, deliberately — even one the rule would otherwise refuse. Any
            filtered rule set is an ablation configuration: conservation claims no longer
            apply.

    Yields:
        A mapping from each rule to the components it was installed on.

    Raises:
        LRPConfigError: Empty, unknown or conflicting rules, a string instead of a
            collection, an invalid ``filters`` mapping (an unknown key, a key covering a
            rule not in the set, two keys covering one rule, a non-name value), or a
            module in training mode (a ``ValueError``).
        LRPUnsupportedError: A rule meets a component it does not support; the message names
            the rules to drop (a ``NotImplementedError``).
        LRPRuntimeError: Nested use, or a forward that needs gradients bypassed a rule (a
            ``RuntimeError``).

    Warns:
        LRPWarning: A rule of a custom rule set (not one of the documented presets) found
            nothing to act on, a filter excluded every component of its rule, or the
            LN-rule is requested on a float16 model.
    """
    requested = _validated(rules)
    cell_filters = _validated_filters(requested, filters)
    keys = {id(model), id(model.original_model)}
    if keys & _ACTIVE:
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
    _ACTIVE.update(keys)
    try:
        _install(model, inst, requested)
        _warn(model, rules, requested, inst.sites, inst.excluded)
        yield inst.sites
    finally:
        _ACTIVE.difference_update(keys)
        for handle in inst.handles:
            handle.remove()
