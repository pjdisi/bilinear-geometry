"""Read a frozen backbone at the entity mentions in the final question.

Block numbers count completed blocks starting at 1. Every backbone uses its
final normalization at the last block. Input directories are local checkpoints.
"""
import hashlib
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from ..data import prompt_for


_MODELS = {
    "llama": ("llama", 32, 4096),
    "llama8b_random": ("llama", 32, 4096),
    "llama70b": ("llama", 80, 8192),
    "mamba2_8b": ("mamba2", 56, 4096),
    **{f"olmo2_{tokens}b": ("olmo2", 32, 4096) for tokens in (5, 42, 210, 839, 1678, 3896)},
}


def _load(path, backbone, device):
    from transformers import AutoConfig, AutoModel

    kind, depth, width = _MODELS[backbone]
    if kind == "mamba2":
        from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel
        from mamba_ssm.modules import mamba2

        config = json.loads((path / "config.json").read_text())
        if (config.get("ssm_cfg", {}).get("layer") != "Mamba2" or config.get("attn_layer_idx")
                or config.get("n_layer") != depth or config.get("d_model") != width
                or not (path / "pytorch_model.bin").is_file()):
            raise ValueError("Expected the native checkpoint produced by dualprobe.backbones.convert_mamba")
        if device.type != "cuda":
            raise ValueError("Native Mamba-2 extraction requires CUDA")
        model = MambaLMHeadModel.from_pretrained(str(path), device=device, dtype=torch.bfloat16)
        if mamba2.causal_conv1d_fn is None:
            for layer in model.backbone.layers:
                layer.mixer.use_mem_eff_path = False
        return model.backbone, device, 2048

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if (config.model_type, config.num_hidden_layers, config.hidden_size) != _MODELS[backbone]:
        raise ValueError(f"Expected {kind} with {depth} blocks and width {width}")
    if backbone == "llama8b_random":
        # Preserve the seed-0 BF16 initial values when switching to FP32 arithmetic.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = AutoModel.from_config(config, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        model.to(device).float()
    else:
        placement = {"device_map": device}
        if backbone == "llama70b":
            if device.type != "cuda" or torch.cuda.device_count() < 2:
                raise ValueError("The paper's 70B placement needs two visible GPUs")
            limits = {i: 70 * 2**30 for i in range(torch.cuda.device_count())}
            placement = {"device_map": "balanced", "max_memory": {**limits, "cpu": 0}}
        model = AutoModel.from_pretrained(path, config=config, torch_dtype=torch.bfloat16,
                                         local_files_only=True, **placement)
        if backbone == "llama70b" and any(p.device.type != "cuda" for p in model.parameters()):
            raise MemoryError("The full 70B model must fit on the visible GPUs")
    return model, model.get_input_embeddings().weight.device, config.max_position_embeddings


def _entity_positions(dataset, example, prompt, offsets):
    text, ids, spans = prompt
    if tuple(ids) != tuple(example["entity_ids"]) or len(ids) != len(spans):
        raise ValueError("Question and graph entity order differ")

    def locate(entity, start, end, single):
        matches = [i for i, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
        if (text[start:end] != dataset.vocabulary[entity] or not matches
                or offsets[matches[-1]][1] < end
                or (single and (len(matches) != 1 or offsets[matches[0]][0] > start))):
            raise ValueError(f"Tokenizer mismatch for {text[start:end]!r} at character {start}")
        return matches[-1]

    # The four additional domains record every fact and question mention.
    # Archived Social examples use the last token of each question span.
    for entity, start, end in example.get("mention_spans", ()):
        locate(entity, start, end, single=True)
    positions = [locate(entity, *span, single=False) for entity, span in zip(ids, spans)]
    if len(set(positions)) != len(positions):
        raise ValueError("Two entities map to the same token")
    return positions


def _check_olmo_tokenizer(tokenizer):
    # Identical files produced different pre-tokenization in Transformers 5.
    # All six checkpoints shared these loaded rules in the paper environment.
    rules = json.loads(tokenizer.backend_tokenizer.to_str())
    for key in ("padding", "truncation"):
        rules.pop(key, None)
    digest = hashlib.sha256(json.dumps(rules, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if (type(tokenizer).__name__ != "GPT2TokenizerFast"
            or digest != "30ddf87d4cc948a8bd56980b84605ee465064d0b5871c7bf2fa6d00f04c99b9a"):
        raise ValueError("OLMo tokenizer differs from the paper's Transformers 4.53.0.dev0 "
                         "and tokenizers 0.21.1 preprocessing")


def _mamba_states(model, tokens, block):
    # Native Mamba defers the residual addition until the next block.
    if block == len(model.layers):
        return model(tokens)
    states = []

    def capture(module, inputs, output):
        hidden, residual = output
        states.append(hidden if residual is None else hidden + residual)

    handle = model.layers[block - 1].register_forward_hook(capture)
    try:
        model(tokens)
    finally:
        handle.remove()
    state, = states
    return state


@contextmanager
def _random_arithmetic():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


def extract(datasets, model_path, block, *, backbone, tokenizer_path=None, batch_size=4, device="cuda"):
    """Return CPU float32 tensors shaped [descriptions, entities, width] by split.

    For 70B, use one example per forward and balanced GPU placement.
    The OLMo identifier records the token budget. Supply the matching revision.
    """
    from transformers import AutoTokenizer

    if backbone not in _MODELS:
        raise ValueError(f"Unknown backbone {backbone!r}")
    _, depth, width = _MODELS[backbone]
    if type(block) is not int or not 1 <= block <= depth or type(batch_size) is not int or batch_size < 1:
        raise ValueError(f"Choose a block from 1 to {depth} and a positive batch size")
    if backbone == "llama70b":
        batch_size = 1
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path, local_files_only=True,
                                              use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Entity readout requires a fast tokenizer with character offsets")
    if backbone.startswith("olmo2_"):
        _check_olmo_tokenizer(tokenizer)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs a padding or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    model, device, limit = _load(Path(model_path), backbone, torch.device(device))
    model.eval().requires_grad_(False)
    if len(model.layers) != depth:
        raise ValueError("Checkpoint block count differs from its configuration")

    @torch.inference_mode()
    def forward(dataset, examples):
        prompts = [prompt_for(dataset, row) for row in examples]
        batch = tokenizer([p[0] for p in prompts], return_offsets_mapping=True, padding=True,
                          truncation=False, return_tensors="pt")
        offsets = batch.pop("offset_mapping").tolist()
        positions = torch.tensor([_entity_positions(dataset, row, prompt, off)
                                  for row, prompt, off in zip(examples, prompts, offsets)])
        if batch.input_ids.shape[1] > min(limit, tokenizer.model_max_length):
            raise ValueError("Prompt exceeds model context")
        if not batch.attention_mask.gather(1, positions).all():
            raise ValueError("An entity position falls in padding")
        tokens = batch.input_ids.to(device)
        if backbone == "mamba2_8b":
            state = _mamba_states(model, tokens, block)
        else:
            output = model(input_ids=tokens, attention_mask=batch.attention_mask.to(device),
                           output_hidden_states=True, return_dict=True, use_cache=False)
            if len(output.hidden_states) != depth + 1:
                raise ValueError("Unexpected transformer hidden state layout")
            state = output.hidden_states[block]
        indices = torch.arange(len(examples), device=state.device)[:, None]
        selected = state[indices, positions.to(state.device)].float().cpu()
        if not torch.isfinite(selected).all():
            raise ValueError("Nonfinite entity representation")
        return selected

    features = {}
    arithmetic = _random_arithmetic() if backbone == "llama8b_random" else nullcontext()
    with arithmetic:
        for split, dataset in datasets.items():
            examples = dataset.examples
            if not examples:
                raise ValueError(f"Empty split {split}")
            n = len(examples[0]["entity_ids"])
            features[split] = torch.empty(len(examples), n, width, dtype=torch.float32, device="cpu")
            for start in range(0, len(examples), batch_size):
                rows = examples[start:start + batch_size]
                states = forward(dataset, rows)
                if start == 0 and len(rows) > 1:
                    single = forward(dataset, rows[:1]).flatten()
                    batched = states[0].flatten()
                    cosine = torch.nn.functional.cosine_similarity(single, batched, dim=0)
                    relative = (batched - single).norm() / single.norm().clamp_min(1e-8)
                    if cosine < .999 or relative > .05:
                        raise ValueError(f"Batch and unpadded entity states differ in {split}")
                features[split][start:start + len(rows)] = states
    return features
