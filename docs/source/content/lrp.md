# Layer-wise Relevance Propagation (LRP)

Layer-wise relevance propagation (LRP) decomposes a model output — such as a target logit or a
logit difference — across input tokens and intermediate activations. In a transformer, LRP is
computed via a modified backward pass: the forward pass is unchanged, while gradients through
nonlinearities (normalization scales, attention products, gated MLPs/MoEs, and elementwise
activations) are replaced by local propagation rules so that `activation * gradient` at a hook
point equals its relevance.

{func}`~transformer_lens.tools.analysis.lrp.lrp_rules` is a context manager that installs these
gradient rules on a `TransformerBridge`:

- **Bit-identical forward pass:** Forward logits and cached activations are unchanged (`torch.equal`).
- **Standard autograd & hooks:** Inside `with lrp_rules(model):`, any gradient computed by
  PyTorch or TransformerLens (`torch.autograd.grad`, `.backward()`, `run_with_cache(..., incl_bwd=True)`,
  `cache_activation_and_gradient`, or `attribution_patch`) uses LRP gradients.
- **Clean exit:** All hooks are removed when leaving the `with` block, even if an exception occurs.

## Quickstart

```python
import torch

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.tools.analysis import lrp_rules

model = TransformerBridge.boot_transformers("gpt2", device="cpu").eval()
tokens = model.to_tokens("The Eiffel Tower is in the city of")
paris = model.to_single_token(" Paris")

store = {}
keep = [("blocks.0.hook_in", lambda t, hook: store.update(resid=t))]
with lrp_rules(model, "cplrp"), model.hooks(fwd_hooks=keep):
    logit = model(tokens)[0, -1, paris]
    (grad,) = torch.autograd.grad(logit, store["resid"])

token_relevance = (store["resid"] * grad).sum(-1)  # [batch, pos]
```

`blocks.0.hook_in` captures the initial residual stream (token plus positional embeddings on
GPT-2). Use `embed.hook_out` (or `hook_embed`) when you want token-embedding relevance alone.

---

## Presets

Pass a preset name to `lrp_rules(model, preset)` to select one of the standard rule sets from
the literature (`None` defaults to `"attnlrp"`). Below, `PRODUCTS_HALF` stands for
`["mlp:half", "routing:half", "expert_mlp:half", "shared_expert:half"]` and `PRODUCTS_DETACH`
for the same sites with `:detach`:

| Preset | Expanded rules | Attention | Gated products | Exact conservation (bias-free)? | Recommended starting point |
|---|---|---|---|---|---|
| `"attnlrp"` *(default)* | `["ln:detach", "attn:half", *PRODUCTS_HALF, "act:identity"]` | Uniform rule (`:half` on `QKᵀ` and `A·V`; plain softmax grad) | Uniform rule (`:half`) | No (AttnLRP's softmax rule has a bias term; MoE router absorbs relevance) | Modern rotary + SwiGLU decoders (Llama, Qwen, Gemma, Mistral), MoEs, BERT |
| `"cplrp"` | `["ln:detach", "attn_av:detach", "attn_out:detach", *PRODUCTS_DETACH, "act:identity"]` | Detached pattern (`AH-rule`) | Constant gates (`:detach`) | **Yes** (dense and MoE) | GPT-2 family, or whenever exact conservation on MoE is required |
| `"relp_ah"` | `["ln:detach", "attn_av:detach", "attn_out:detach", *PRODUCTS_HALF, "act:identity"]` | Detached pattern (`AH-rule`) | Uniform rule (`:half`) | **Yes** on dense models | Conservative attribution on gated-MLP decoders; Relevance Patching with frozen attention patterns |
| `"relp"` | `["ln:detach", *PRODUCTS_HALF, "act:identity"]` | Plain gradient | Uniform rule (`:half`) | No (plain softmax grad) | Circuit discovery via Relevance Patching ([Rezaei Jafari et al., 2025](https://arxiv.org/abs/2508.21258)) |

---

## Walkthrough: IOI Attribution on Qwen3-0.6B

This walkthrough adapts the Indirect Object Identification (IOI) task to compare plain
**Gradient × Input** against **LRP** on `Qwen/Qwen3-0.6B` in a single backward pass.

### 1. Load the model and define the IOI prompts

Each prompt introduces two names and repeats one as the subject; the model should predict the
*indirect object* (the non-repeated name) at the final token position.

```python
import matplotlib.pyplot as plt
import torch

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.tools.analysis import lrp_rules
from transformer_lens.tools.analysis.attribution_patching import (
    cache_activation_and_gradient,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = TransformerBridge.boot_transformers("Qwen/Qwen3-0.6B", device=device).eval()

prompts = [
    "When John and Mary went to the shops, Mary gave the bag to",
    "When John and Mary went to the shops, John gave the bag to",
    "When Tom and James went to the park, James gave the ball to",
    "When Tom and James went to the park, Tom gave the ball to",
    "When Dan and Sid went to the shops, Sid gave an apple to",
    "When Dan and Sid went to the shops, Dan gave an apple to",
    "After Martin and Amy went to the park, Amy gave a drink to",
    "After Martin and Amy went to the park, Martin gave a drink to",
]
answers = [
    (" John", " Mary"),
    (" Mary", " John"),
    (" Tom", " James"),
    (" James", " Tom"),
    (" Dan", " Sid"),
    (" Sid", " Dan"),
    (" Martin", " Amy"),
    (" Amy", " Martin"),
]

tokens = model.to_tokens(prompts)
answer_indices = torch.tensor(
    [[model.to_single_token(clean), model.to_single_token(corrupt)] for clean, corrupt in answers],
    device=model.cfg.device,
)

# Verify the model predicts the indirect object on each prompt
with torch.no_grad():
    baseline_logits = model(tokens)
print(model.to_string(baseline_logits[:, -1, :].argmax(dim=-1)))


def get_logit_diff(logits: torch.Tensor) -> torch.Tensor:
    final_logits = logits[:, -1, :]
    correct = final_logits.gather(1, answer_indices[:, :1])
    incorrect = final_logits.gather(1, answer_indices[:, 1:])
    return (correct - incorrect).mean()
```

### 2. Compute the plain Gradient × Input baseline

{func}`~transformer_lens.tools.analysis.attribution_patching.cache_activation_and_gradient`
runs one forward and backward pass for any differentiable scalar metric and caches both
activations and gradients at the selected hook points:

```python
def normalized_token_relevance(cache) -> torch.Tensor:
    rel = (
        cache.activations["embed.hook_out"].float()
        * cache.gradients["embed.hook_out"].float()
    ).sum(dim=-1)
    return rel / rel.abs().max(dim=-1, keepdim=True).values


plain_cache = cache_activation_and_gradient(
    model, tokens, get_logit_diff, names_filter=["embed.hook_out"]
)
gxi = normalized_token_relevance(plain_cache)
```

### 3. Compute LRP token relevance (with bit-identical forward outputs)

Wrapping the exact same call in `with lrp_rules(model, "relp_ah"):` (or `with lrp_rules(model):`
for `"attnlrp"`) replaces the backward pass while keeping forward predictions bit-identical:

```python
with lrp_rules(model, "relp_ah"):
    with torch.no_grad():
        assert torch.equal(model(tokens), baseline_logits)
    lrp_cache = cache_activation_and_gradient(
        model, tokens, get_logit_diff, names_filter=["embed.hook_out"]
    )

lrp_rel = normalized_token_relevance(lrp_cache)
assert not torch.allclose(lrp_rel, gxi)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, matrix, title in zip(axes, [gxi.cpu(), lrp_rel.cpu()], ["Gradient × Input", "LRP (relp_ah)"]):
    im = ax.matshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_title(title)
    ax.set_xlabel("Token position")
axes[0].set_ylabel("Prompt index")
fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
plt.show()
```

In plain Gradient × Input, normalization scales and SwiGLU/softmax derivatives scatter noise
across function words (`When`, `,`, `gave`, `to`). Under LRP, relevance concentrates cleanly on
the three causally decisive name positions (IO, S1, and S2).

### 4. Attribute relevance to attention heads and MLPs in the same pass

Include intermediate hook points alongside `"embed.hook_out"` (keeping an early hook ensures
the backward pass traverses all layers):

```python
hook_names = (
    ["embed.hook_out"]
    + [f"blocks.{i}.attn.hook_z" for i in range(model.cfg.n_layers)]
    + [f"blocks.{i}.mlp.hook_post" for i in range(model.cfg.n_layers)]
)

with lrp_rules(model, "attnlrp"):
    full_cache = cache_activation_and_gradient(
        model, tokens, get_logit_diff, names_filter=hook_names
    )

# Per-head relevance aggregated across batch, position, and head dimension: [n_layers, n_heads]
head_relevance = torch.stack(
    [
        (
            full_cache.activations[f"blocks.{i}.attn.hook_z"].float()
            * full_cache.gradients[f"blocks.{i}.attn.hook_z"].float()
        ).sum(dim=(0, 1, 3))
        for i in range(model.cfg.n_layers)
    ]
)
```

---

## Core Workflows

### Relevance at hook points and choosing a target metric

- **Contrastive & mean-centered seeds:** Differentiate a logit (`logits[0, -1, target]`), a
  logit difference (`logits[0, -1, a] - logits[0, -1, b]`), or a mean-centered logit
  (`logits[0, -1, target] - logits[0, -1].mean()`, recommended by LXT on models like GPT-2 whose
  raw logits have a negative offset). Do **not** differentiate `return_type="loss"`: the
  cross-entropy `log_softmax` has no LRP rule, so relevance will not conserve the loss value.
- **Batched sequences:** Sum (or average) each example's target logit. Examples in a batch do
  not interact, and masked padding tokens receive zero relevance.
- **Low precision:** Multiply `act.float() * grad.float()` before summing when running in
  `bfloat16`.
- **Hook execution order:** LRP hooks prepend themselves ahead of user hooks on the same
  `HookPoint`, so cached gradients are always the LRP gradients wrt the cached activations, and
  user forward hooks can still edit activations (including in place).
- **Special hook points:**
  - Under `"attn_av:detach"`, everything upstream of attention scores (`hook_q`, `hook_k`,
    `hook_rot_q`) receives zero gradient.
  - Under `"attn:half"`, `hook_attn_scores` and `hook_z` carry the full relevance of the two
    attention products, while `hook_q`, `hook_k`, `hook_pattern`, and `hook_v` carry each
    factor's half-share. Mask `-inf` causal entries before multiplying:
    `torch.where(scores.isfinite(), scores * grad, 0.0)`.
  - On models where HuggingFace runs attention internally without rebuilding `hook_pattern`
    (such as OPT, GPT-J, T5, BART), scaling happens at the `q`, `k`, and `v` projection outputs;
    input and `hook_q`/`hook_k`/`hook_v` relevances match rebuilt attention, while internal
    post-projection points inside HF report unscaled gradients.

### Relevance Patching (RelP)

Relevance patching ([Rezaei Jafari et al., 2025](https://arxiv.org/abs/2508.21258)) is
attribution patching computed with LRP gradients instead of ordinary gradients. Call
{func}`~transformer_lens.tools.analysis.attribution_patching.attribution_patch` inside
`with lrp_rules(model, ...):` at either node or edge granularity:

```python
from transformer_lens.tools.analysis import EdgeAttributionConfig, attribution_patch, lrp_rules

with lrp_rules(model, "relp"):
    nodes = attribution_patch(model, clean_tokens, corrupt_tokens, metric_fn)
    edges = attribution_patch(
        model, clean_tokens, corrupt_tokens, metric_fn, EdgeAttributionConfig(granularity="edge")
    )
```

Because the LN-rule hooks the underlying HF normalization module directly, per-head edge
normalization through `ln1` is automatically covered and each writer's outgoing edge scores sum
to its node score. Under `"relp_ah"` or `"cplrp"`, edges into queries and keys score zero.

### Explaining through Sparse Autoencoders (SAEs)

Splice an SAE into a hook point while keeping its reconstruction error as an explicit leaf
tensor (as in [Marks et al., 2024](https://arxiv.org/abs/2403.19647)):

```python
store = {}

def splice_sae(act, hook):
    latents = sae.encode(act)
    recon = sae.decode(latents)
    error = (act - recon).detach().requires_grad_()
    store.update(latents=latents, error=error)
    return recon + error

with lrp_rules(model), model.hooks(fwd_hooks=[("blocks.3.hook_out", splice_sae)]):
    logit = model(tokens)[0, -1, paris]
    latent_grad, error_grad = torch.autograd.grad(logit, [store["latents"], store["error"]])

latent_relevance = store["latents"] * latent_grad
error_relevance = store["error"] * error_grad
```

`latent_relevance` and `error_relevance` sum to the hook point's relevance minus the SAE
decoder bias contribution (`b_dec · grad`), and JumpReLU / TopK SAE activations require no
extra rule because their straight-through/piecewise-linear derivative already matches the
Identity-rule.

---

## Fine-Grained Rules, Filtering & Coverage Survey

### The `site:effect` grammar

Instead of a preset name, you can pass an explicit list of `"site:effect"` rules such as
`lrp_rules(model, ["ln:detach", "attn_av:detach", "act:identity"])`. Three effects exist:

- `:half` — halves the backward gradient into each factor of a binary product (Uniform / Half-rule).
- `:detach` — holds the modulating factor constant during backward so it receives zero relevance.
- `:identity` — replaces an elementwise activation's derivative with `f(x) / x` (`0` at `x == 0`).

| Site | Operation covered | `:half` | `:detach` (what is held constant) | `:identity` |
|---|---|---|---|---|
| `ln` | LayerNorm & RMSNorm (pre-, post-, final, Q/K, bottleneck norms; with/without weights or `1 + w` offsets) | – | ✓ Norm scale (std or RMS): **LN-rule** | – |
| `act` | Elementwise activations (`f(0) = 0`: GELU/SiLU/ReLU/Mish/Hardswish/Tanh/xIELU/ReLU²), BERT pooler & MLM head, VLM projector, final-logit softcap | – | – | ✓ **Identity-rule** |
| `mlp` | Gated MLP product `act(gate) * up` (including dense layers in interleaved MoE stacks) | ✓ | ✓ Gate branch (`act(gate)`) | – |
| `attn_qk` | Attention score product `Q @ Kᵀ` | ✓ | – *(symmetric product)* | – |
| `attn_av` | Attention value mixing `pattern @ V` | ✓ | ✓ Attention pattern: **AH-rule** | – |
| `attn_out` | Attention output gate `sigmoid(gate(x)) * z` (e.g. HRM-Text) | – | ✓ Output gate | – |
| `routing` | MoE expert weighting `Σₖ wₖ · Eₖ(x)` | ✓ | ✓ Routing weights `top_k_weights` | – |
| `expert_mlp` | Routed expert product `act(gate) * up` | ✓ | ✓ Expert gate branch | – |
| `shared_expert_out` | Shared-expert sigmoid gate `sigmoid(g(x)) * E_shared(x)` (e.g. Qwen2-MoE) | ✓ | ✓ Sigmoid gate | – |
| `shared_expert_mlp` | Shared expert's internal `act(gate) * up` | ✓ | ✓ Shared expert gate branch | – |

**Site prefixes:** `"attn:half"` expands to `["attn_qk:half", "attn_av:half"]` (giving queries
and keys `1/4` and values `1/2` of their plain gradient), and `"shared_expert:half"` expands to
`["shared_expert_out:half", "shared_expert_mlp:half"]` (similarly for `:detach`).

`lrp_rules` yields a dictionary mapping each expanded rule to the canonical component names it
installed on:

```python
with lrp_rules(model, "attnlrp") as sites:
    print(sites["ln:detach"])  # ['blocks.0.ln1', 'blocks.0.ln2', ..., 'ln_final']
```

Opposing effects on the same component (`mlp:half` with `mlp:detach`, or the inert pair
`attn_av:detach` + `attn_qk:half`) and duplicate selection via a prefix (`attn:half` with
`attn_qk:half`) raise `LRPConfigError` unless `filters` partition opposing effects onto
disjoint components. Forward-only calls (`torch.no_grad()`, `torch.inference_mode()`,
`model.generate()`) run unchanged inside the block; nesting `lrp_rules` on the same model or
running a double backward raises `RuntimeError`.

### Filtering rules to specific components

`filters` maps any rule (or site prefix) in the active rule set to a TransformerLens
`names_filter` — a single component name, a sequence of names, or a `Callable[[str], bool]`
matched against the canonical component names reported in `sites` and `lrp_coverage`:

```python
# Apply the LN-rule only to attention Q/K norms, leaving block and final norms ordinary:
with lrp_rules(
    model,
    ["ln:detach"],
    filters={"ln:detach": lambda name: name.endswith(("q_norm", "k_norm"))},
):
    ...
```

- Excluded components keep ordinary PyTorch gradients and suppress any structural refusal for
  that rule — making `filters` the explicit per-component opt-out for hybrid stacks (for
  example, `filters={"attn_av:detach": lambda name: ".attn" in name}` runs LFM2 by skipping its
  short-convolution layers).
- When `mlp:detach` (or `expert_mlp:detach`) is filtered off a component while `act:identity`
  is active, `act:identity` automatically covers that component's gate activation.
- Special non-component sites match their display names in `sites`: `"MLM head activation"` and
  `"final-logit softcap"`.
- Any filtered rule set is an ablation configuration where relevance conservation does not hold
  (unless every branch uses a conservative rule set).

### Mixing rules across vision and language branches

In multimodal models (`Gemma3ForConditionalGeneration`, `LlavaForConditionalGeneration`,
`Qwen2_5_VLForConditionalGeneration`, `Qwen3VLForConditionalGeneration`,
`Mistral3ForConditionalGeneration`, `Idefics3ForConditionalGeneration`), all vision-side
components — including unbridged norms discovered in the projector or vision tower — have
canonical names starting with `"vision_"` (`vision_encoder.*` and `vision_projector.*`), while
language-backbone components live under `blocks.*` and `ln_final` (inspectable via
`lrp_coverage(model).detail()`).

Because conflict checks run per component when `filters` are supplied, you can assign different
presets' rules to each modality in a single pass — for example, running **AttnLRP**
(`attn:half` + `mlp:half`) on a RoPE/gated-MLP language decoder while running **CP-LRP**
(`attn_av:detach`) on a ViT/SigLIP vision encoder:

```python
is_vision = lambda name: name.startswith("vision_")
is_lang = lambda name: not is_vision(name)

# Shared LN-rule and Identity-rule everywhere; AttnLRP on language, CP-LRP on vision:
rules = ["ln:detach", "act:identity", "attn:half", "mlp:half", "attn_av:detach"]
filters = {
    "attn:half": is_lang,
    "attn_av:detach": is_vision,
}

with lrp_rules(model, rules, filters=filters) as sites:
    logits = model(input_ids, pixel_values=pixel_values)
    ...
```

*(If the vision encoder also uses gated MLPs, add `"mlp:detach"` to `rules` and include
`"mlp:half": is_lang, "mlp:detach": is_vision` in `filters`.)*

You can also restrict LRP strictly to one modality — for instance, applying AttnLRP only to the
language backbone while leaving the vision tower with ordinary gradients:

```python
lang_only = ("ln:detach", "attn:half", "mlp:half", "act:identity")
with lrp_rules(model, "attnlrp", filters={rule: is_lang for rule in lang_only}):
    ...
```

### Surveying model coverage (`lrp_coverage`)

{func}`~transformer_lens.tools.analysis.lrp.lrp_coverage` inspects a model without running a
forward pass or requiring evaluation mode, reporting all applied, unsupported, and excluded
components per rule:

```python
from transformer_lens.tools.analysis import lrp_coverage

print(lrp_coverage(model))               # Summary across every rule in ALL_RULES
cov = lrp_coverage(model, "attnlrp")     # Survey a specific preset or rule list
if not cov.ok:
    print(cov.detail())                  # Full per-component breakdown with reasons
```

### Errors and warnings

All LRP exceptions inherit from both `LRPError` and the corresponding Python built-in:

| Exception / Warning | Built-in base | When it fires |
|---|---|---|
| `LRPConfigError` | `ValueError` | Empty, unknown, or conflicting rules; passing a non-preset string (`rules="ln:detach"` instead of `["ln:detach"]`); invalid `filters`; or a submodule in training mode (`model.eval()` not called). Fires on entry. |
| `LRPUnsupportedError` | `NotImplementedError` | A requested rule encounters a component it cannot cover and that is not excluded via `filters`. Names the component and rule(s) to drop. Fires on entry. |
| `LRPRuntimeError` | `RuntimeError` | Nested `lrp_rules` on the same model, or a gradient-requiring forward pass bypassed an installed rule hook. Fires during forward. |
| `LRPWarning` | `UserWarning` | A rule in a custom (non-preset) list matched zero components; a filter excluded 100% of a rule's components; or `"ln:detach"` was installed on a `float16` model. |

---

## Supported Model Architectures

Because `lrp_rules` hooks existing bridge hook points and standard HuggingFace submodules, it
works out of the box across standard dense, MoE, encoder, encoder-decoder, and multimodal
architectures in `TransformerBridge`:

| Category | Supported HF architectures (representative) | Prominent member models | Preset & behavior notes |
|---|---|---|---|
| **Dense decoders (Bridge-rebuilt attention)** | `LlamaForCausalLM`, `MistralForCausalLM`, `Ministral3ForCausalLM`, `Qwen2ForCausalLM`, `Qwen3ForCausalLM`, `GemmaForCausalLM`, `Gemma2ForCausalLM`, `Gemma3ForCausalLM`, `VaultGemmaForCausalLM`, `GPT2LMHeadModel`, `GPTNeoXForCausalLM`, `PhiForCausalLM`, `Phi3ForCausalLM`, `OlmoForCausalLM`, `Olmo2ForCausalLM`, `Olmo3ForCausalLM`, `BloomForCausalLM`, `FalconForCausalLM`, `MPTForCausalLM`, `CodeGenForCausalLM`, `CohereForCausalLM`, `Cohere2ForCausalLM`, `Starcoder2ForCausalLM`, `GPTBigCodeForCausalLM`, `GraniteForCausalLM`, `NemotronForCausalLM`, `SmolLM3ForCausalLM`, `StableLmForCausalLM`, `GlmForCausalLM`, `Glm4ForCausalLM`, `Ernie4_5ForCausalLM`, `ExaoneForCausalLM`, `Exaone4ForCausalLM`, `HunYuanDenseV1ForCausalLM`, `InternLM2ForCausalLM`, `BaichuanForCausalLM`, `ApertusForCausalLM`, `ArceeForCausalLM`, `SeedOssForCausalLM`, `Jais2ForCausalLM`, `OuroForCausalLM` | `meta-llama/Llama-3.2-1B`, `meta-llama/Llama-3.1-8B`, `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-8B`, `google/gemma-2-2b`, `google/gemma-3-1b-pt`, `mistralai/Mistral-7B-v0.1`, `openai-community/gpt2`, `EleutherAI/pythia-1.4b`, `microsoft/Phi-3-mini-4k-instruct`, `allenai/OLMo-2-1124-7B`, `bigcode/starcoder2-7b`, `CohereLabs/c4ai-command-r7b-12-2024`, `ibm-granite/granite-3.3-8b-instruct` | All 4 presets supported. Use `"attnlrp"` (or `"relp_ah"` for exact conservation) on rotary/gated decoders and `"cplrp"` on GPT-2. Gemma 2's final-logit softcap receives `act:identity`. |
| **Dense decoders (HF-delegated attention, separate Q/K/V)** | `OPTForCausalLM`, `GPTJForCausalLM`, `GPTNeoForCausalLM`, `XGLMForCausalLM`, `OpenELMForCausalLM`, `BitNetForCausalLM`, `MiniCPMForCausalLM`, `MiniCPM3ForCausalLM`, `YoutuForCausalLM`, `ModernBertDecoderForCausalLM`, `NanoChatForCausalLM` | `facebook/opt-1.3b`, `EleutherAI/gpt-j-6b`, `EleutherAI/gpt-neo-125m`, `roneneldan/TinyStories-1M`, `microsoft/bitnet-b1.58-2B-4T`, `apple/OpenELM-3B`, `openbmb/MiniCPM3-4B`, `jhu-clsp/ettin-decoder-1b` | All 4 presets supported. Attention rules scale gradients at `q`, `k`, and `v` projection outputs; input and `hook_q`/`k`/`v` relevances are exact, while HF-internal post-projection norms report unscaled gradients. |
| **Decoders with standalone attention output gate** | `HrmTextForCausalLM` | `sapientinc/HRM-Text-1B` | Supported under `"cplrp"`, `"relp_ah"`, and `"relp"` (`attn_out:detach` holds the output gate constant). `"attnlrp"` (`attn:half`) is not defined on gated attention outputs. |
| **Sparse Mixture-of-Experts (standard HF gated experts)** | `MixtralForCausalLM`, `Qwen2MoeForCausalLM`, `Qwen3MoeForCausalLM`, `OlmoeForCausalLM`, `DeepseekV2ForCausalLM`, `DeepseekV3ForCausalLM`, `GraniteMoeForCausalLM`, `PhiMoEForCausalLM`, `Ernie4_5_MoeForCausalLM`, `FlexOlmoForCausalLM`, `MiniMaxM2ForCausalLM` | `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen1.5-MoE-A2.7B`, `mistralai/Mixtral-8x7B-v0.1`, `allenai/OLMoE-1B-7B-0924`, `deepseek-ai/DeepSeek-V2-Lite`, `deepseek-ai/DeepSeek-V3`, `ibm-granite/granite-3.1-3b-a800m-instruct`, `microsoft/Phi-3.5-MoE-instruct` | All 4 presets supported across eager and grouped-matmul expert backends (including shared experts and interleaved dense layers). Input and hook-point gradients match LXT; `"cplrp"` (`routing:detach`) conserves relevance exactly on MoE. |
| **Masked & bidirectional encoders** | `BertForMaskedLM`, `BertLMHeadModel`, `RobertaForMaskedLM`, `LLaDAModelLM`, `DreamModel`, `GiddForDiffusionLM` | `google-bert/bert-base-uncased`, `FacebookAI/roberta-base`, `distilbert/distilroberta-base`, `GSAI-ML/LLaDA-8B-Base`, `Dream-org/Dream-v0-Base-7B` | All 4 presets supported. BERT and RoBERTa MLM-head activations (module or functional GELU) receive `act:identity` between `mlm_head` and `ln_final`. |
| **Encoder-decoders (Seq2Seq & ASR)** | `T5ForConditionalGeneration`, `MT5ForConditionalGeneration`, `LongT5ForConditionalGeneration`, `T5GemmaForConditionalGeneration`, `BartForConditionalGeneration`, `MBartForConditionalGeneration`, `M2M100ForConditionalGeneration`, `MarianMTModel`, `BlenderbotForConditionalGeneration`, `PegasusForConditionalGeneration`, `LEDForConditionalGeneration`, `WhisperForConditionalGeneration` | `google-t5/t5-small`, `google/flan-t5-base`, `google/mt5-base`, `facebook/bart-large`, `facebook/nllb-200-distilled-600M`, `Helsinki-NLP/opus-mt-en-de`, `openai/whisper-small` | All 4 presets supported across encoder, decoder, and cross-attention stacks (including cached KV decoding when the cache was populated inside the `lrp_rules` block). |
| **Vision, audio & multimodal models** | `ViTForImageClassification`, `ViTModel`, `DeiTForImageClassification`, `Dinov2Model`, `ASTForAudioClassification`, `HubertModel`, `Wav2Vec2Model`, `LlavaForConditionalGeneration`, `LlavaNextForConditionalGeneration`, `LlavaOnevisionForConditionalGeneration`, `Gemma3ForConditionalGeneration`, `Qwen2_5_VLForConditionalGeneration`, `Qwen3VLForConditionalGeneration`, `Qwen3VLMoeForConditionalGeneration`, `Mistral3ForConditionalGeneration`, `Idefics3ForConditionalGeneration`, `Qwen2AudioForConditionalGeneration`, `AudioFlamingo3ForConditionalGeneration`, `GlmAsrForConditionalGeneration` | `google/vit-base-patch16-224`, `facebook/dinov2-base`, `MIT/ast-finetuned-audioset-10-10-0.4593`, `llava-hf/llava-1.5-7b-hf`, `google/gemma-3-4b-it`, `Qwen/Qwen2.5-VL-7B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`, `Qwen/Qwen2-Audio-7B-Instruct` | All 4 presets apply across both the sensory encoder tower, the multimodal projector (`VisionProjectionBridge`), and the language model backbone. |

---

## Unsupported Modules and Why They Raise

Every rule fails closed when a model contains a nonlinearity it cannot cover, rather than
silently returning ordinary gradients on part of the graph:

| Unsupported module / situation | Example architectures / models | Error raised | Reason & workaround |
|---|---|---|---|
| **Pure SSM, RWKV & long-convolution blocks** (`SSMBlockBridge`, `_RwkvBlockBridge`, `_HyenaBlockBridge`) | `MambaForCausalLM` (`state-spaces/mamba-790m-hf`), `Mamba2ForCausalLM`, `FalconMambaForCausalLM`, `NemotronHForCausalLM`, `Zamba2ForCausalLM`, `RecurrentGemmaForCausalLM`, `RwkvForCausalLM`, `RWKV7ForCausalLM`, `HyenaDNAForCausalLM` | `LRPUnsupportedError` on entry | No LRP rules are implemented for selective state-space recurrences, WKV linear attention, or Hyena convolutions. |
| **Non-attention token mixers in hybrid stacks** (`SSMMixerBridge`, `SSM2MixerBridge`, `GatedDeltaNetBridge`, `Lfm2ShortConvBridge`) | `JambaForCausalLM`, `BambaForCausalLM`, `FalconH1ForCausalLM`, `GraniteMoeHybridForCausalLM`, `OlmoHybridForCausalLM`, `Lfm2ForCausalLM` (`LiquidAI/LFM2-350M`), `Lfm2MoeForCausalLM`, `Qwen3NextForCausalLM`, `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | `LRPUnsupportedError` on entry (for attention/MLP/MoE rules) | Hybrid blocks interleave or parallel-sum attention with SSM, GatedDeltaNet, or short-conv mixers that lack LRP rules. *Workaround:* `["ln:detach", "act:identity"]` works alone, or exclude non-attention components explicitly via `filters`. |
| **Gated RMSNorm** (`GatedRMSNormBridge`) | `Mamba2ForCausalLM`, `BambaForCausalLM`, `FalconH1ForCausalLM`, `GraniteMoeHybridForCausalLM`, `NemotronHForCausalLM`, `Zamba2ForCausalLM` | `LRPUnsupportedError` on entry (for `ln:detach`) | Computes `norm(x) * silu(z)`, adding a multiplicative SiLU gate that `_FrozenScaleNorm`'s affine-only backward correction does not cover. *Workaround:* drop `"ln:detach"` or exclude gated norms via `filters`. |
| **Fused gated Q projections (`gated_q_proj`) & `:half` on gated attention outputs** | `Qwen3NextForCausalLM`, `Qwen3_5ForCausalLM`, `AfmoeForCausalLM`, `MuseGlimmerForConditionalGeneration`, `LagunaForCausalLM`; `HrmTextForCausalLM` (for `:half` only) | `LRPUnsupportedError` on entry | Multiplicative output gating adds a third factor to attention that `attn_qk:half` / `attn_av:half` do not decompose; `gated_q_proj` packs the gate inside `q_proj` without a separate module to detach. (`HrmTextForCausalLM` works with `attn_out:detach` in `"cplrp"` / `"relp_ah"`.) |
| **Non-standard MoE expert implementations** | `GptOssForCausalLM` (`openai/gpt-oss-20b`, clamped SwiGLU), `Llama4ForCausalLM` / `Llama4ForConditionalGeneration`, `JetMoeForCausalLM`, `SwitchTransformersForConditionalGeneration` (ungated ReLU), `DeepseekV4ForCausalLM`, `LLaDA2MoeModelLM` | `LRPUnsupportedError` on entry (for MoE rules & `act:identity`) | Do not use HuggingFace's standard `act_fn(gate) * up` `Experts` module (`_default_apply_gate`). *Workaround:* `["ln:detach", "attn:half"]` or `["ln:detach", "attn_av:detach"]` still works. |
| **Unbridged gated sub-MLPs inside MoE blocks** | `Glm4MoeForCausalLM`, `Glm4MoeLiteForCausalLM`, `GlmMoeDsaForCausalLM` (`shared_experts`) | `LRPRuntimeError` on forward | The architecture adapter does not bridge `shared_experts`, so its internal activation fires the uncovered-module runtime tripwire rather than silently keeping plain gradients. |
| **HF-delegated attention without separate Q, K, and V projections** | `T5Gemma2ForConditionalGeneration` (merged self+cross attention), `BD3LM`, `Gemma4ForConditionalGeneration` (shared K/V) | `LRPUnsupportedError` on entry (for attention rules) | When HF computes attention internally without `hook_attn_scores`, LRP scales gradients at separate `q`, `k`, and `v` projection modules; fused QKV or shared K=V projections cannot separate Q/K from V scaling. |
| **Opaque & multi-stream blocks** (`OpaqueBlockBridge`, `AltUpBlockBridge`) | `RavenForCausalLM` (`tomg-group-umd/huginn-0125`), `RWKV7ForCausalLM`, `Gemma3nForConditionalGeneration` | `LRPUnsupportedError` on entry | Depth-recurrent opaque wrappers and AltUp multi-stream blocks hide internal nonlinearities from the component tree. |
| **Functional, in-place, or non-`f(0)=0` activations** | Gated MLPs under `enable_compatibility_mode()` (with weight processing); `TransformerBridge.boot_native` MLPs; `nn.Sigmoid`, `nn.Softplus`, `nn.GLU`, or `inplace=True` activations | `LRPRuntimeError` on forward (compat processed) or `LRPUnsupportedError` on entry | Processed compatibility mode and `boot_native` call `F.silu` / `F.gelu` as raw functions rather than hookable `nn.Module`s (*workaround:* use `enable_compatibility_mode(no_processing=True)` or raw weights). Activations with `f(0) != 0` make `f(x) / x` singular at `0`. |
| **Editing `hook_scale` / `hook_normalized` on a native-path norm, or `original_model(..., labels=...)` on softcap models** | Forward hook mutating `ln1.hook_normalized` on Llama; calling `model.original_model(tokens, labels=tokens)` on Gemma 2 | `LRPRuntimeError` on forward | Editing native-path norm internals bypasses the hooked HF norm module; internal HF loss computation bypasses `unembed` → `logits` softcap rewiring (compute losses from bridge logits instead). |

---

## Conservation, Precision, and Cost

### When relevance sums to the explained logit

In a repository clone, `scripts/lrp_conservation_plot.py` plots summed input relevance against
the explained logit across templated and random prompts for any model. Exact conservation
(`sum(input_relevance) == explained_logit`) holds when no other term absorbs relevance:

1. **Biases absorb relevance:** Linear, LayerNorm, and unembedding biases receive their own
   relevance share (`bias * grad_bias`); input relevance plus all bias relevances equals the
   logit under `"cplrp"` and `"relp_ah"`. Zero biases to test pure input conservation.
2. **Softmax and MoE router terms:** `"attnlrp"` and `"relp"` keep the plain attention softmax
   gradient (AttnLRP's softmax rule in gradient × input form has a bias term), and
   `routing:half` sends half the routing product's relevance into the MoE router. Thus exact
   input conservation holds for **`"cplrp"`** (dense and MoE) and **`"relp_ah"`** (dense).
3. **Precision:**
   - Use **`float32`** or **`bfloat16`** (in `bfloat16`, LRP gradients match `float64` within
     ~1%, comparable to ordinary `bfloat16` gradients).
   - Avoid **`float16`** with `"ln:detach"`: the norm scale-cancellation correction can
     overflow in `float16` (`lrp_rules` emits an `LRPWarning`).
   - HuggingFace RMSNorm casts internally to `float32` even on a `float64` model, so `float64`
     conservation on RMSNorm architectures holds to `~1e-7` relative error.
4. **Scope:** Only forward computations executed inside `with lrp_rules(model):` receive LRP
   rules. A KV cache pre-filled outside the block retains ordinary gradients for cached tokens,
   and concurrent threads sharing the same model instance will observe active rules.

> [!NOTE]
> LRP relevance is a backward decomposition, not a causal intervention effect. Validate
> candidate heads, neurons, or circuits identified by LRP with causal interventions such as
> activation patching or `faithfulness()`.

### Runtime and memory overhead

Outside `with lrp_rules(model):`, zero hooks or checks exist on any path. Entering and exiting
the context manager walks the module tree once (~1 ms on small models). Inside the block, each
layer executes ~17 lightweight PyTorch hooks and elementwise autograd nodes (~4–20% forward +
backward overhead on CPU depending on hidden dimension), and stores one extra activation-sized
tensor per normalization layer (`y` saved by `_FrozenScaleNorm`, while `act:identity`'s ratio
`f(x) / x` replaces the activation's own saved tensor).

API: {func}`~transformer_lens.tools.analysis.lrp.lrp_rules`,
{func}`~transformer_lens.tools.analysis.lrp.lrp_coverage`.

---

## References

- Ali et al. (2022).
  [XAI for Transformers: Better Explanations through Conservative Propagation](https://arxiv.org/abs/2202.07304).
  ICML. (LN-rule, AH-rule, and CP-LRP constant gates.)
- Arras, Osman, Müller and Samek (2019).
  [Evaluating Recurrent Neural Network Explanations](https://aclanthology.org/W19-4813/).
  BlackboxNLP. (Half-rule for multiplicative gates.)
- Achtibat et al. (2024).
  [AttnLRP: Attention-Aware Layer-Wise Relevance Propagation for Transformers](https://arxiv.org/abs/2402.05602).
  ICML. [LXT library](https://github.com/rachtibat/LRP-eXplains-Transformers).
- Rezaei Jafari et al. (2024).
  [MambaLRP: Explaining Selective State Space Sequence Models](https://arxiv.org/abs/2406.07592).
  NeurIPS. (Identity-rule for elementwise activations.)
- Arras et al. (2025).
  [A Close Look at Decomposition-based XAI-Methods for Transformer Language Models](https://arxiv.org/abs/2502.15886).
  (Empirical comparison of AttnLRP and CP-LRP across model families.)
- Rezaei Jafari, Eberle, Khakzar and Nanda (2025).
  [RelP: Faithful and Efficient Circuit Discovery in Language Models via Relevance Patching](https://arxiv.org/abs/2508.21258).
  NeurIPS 2025 Mechanistic Interpretability Workshop.
  [Reference code](https://github.com/FarnoushRJ/RelP).
