"""The xLSTM-7B readout, using the paper's separate Transformers 4.57.3 runtime."""
import os

import torch

from ..data import prompt_for


def encode_prompts(tokenizer, prompts):
    """Return ragged lists with one explicit BOS and unshifted text offsets.

    Raw prompts containing the BOS/UNK/EOS ID are rejected rather than silently
    deleting tokens. The official checkpoint uses the same ID for those roles.
    """
    prompts = list(prompts)
    if not prompts or any(not isinstance(text, str) or not text for text in prompts):
        raise ValueError("Need nonempty, unchanged prompt strings")
    bos = tokenizer.bos_token_id
    if not isinstance(bos, int) or isinstance(bos, bool) or bos < 0:
        raise ValueError("A valid explicit BOS is required")
    batch = tokenizer(prompts, add_special_tokens=False, return_offsets_mapping=True,
        truncation=False, padding=False)
    result = dict(input_ids=[], attention_mask=[], offset_mapping=[])
    if len(batch["input_ids"]) != len(prompts) or len(batch["offset_mapping"]) != len(prompts):
        raise ValueError("Tokenizer changed batch size")
    for text, ids, offsets in zip(prompts, batch["input_ids"], batch["offset_mapping"]):
        ids, offsets = list(ids), [tuple(pair) for pair in offsets]
        if not ids or len(ids) != len(offsets) or bos in ids:
            raise ValueError("Empty/misaligned prompt or pre-existing BOS/UNK/EOS token")
        if any(len(pair) != 2 or not 0 <= pair[0] <= pair[1] <= len(text) for pair in offsets):
            raise ValueError("Tokenizer returned offsets outside the unchanged prompt")
        if tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
            raise ValueError("Tokenizer does not round-trip the complete unchanged prompt")
        result["input_ids"].append([bos, *ids])
        result["offset_mapping"].append([(0, 0), *offsets])
        result["attention_mask"].append([1] * (len(ids) + 1))
    return result


def _pack(dataset, rows, tokenizer, device):
    prompts = [prompt_for(dataset, row) for row in rows]
    encoded = encode_prompts(tokenizer, [p[0] for p in prompts])
    width = max(map(len, encoded["input_ids"]))
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tokens = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    positions = []
    for i, (_, _, spans) in enumerate(prompts):
        ids = encoded["input_ids"][i]
        offsets = encoded["offset_mapping"][i]
        tokens[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        selected = []
        for start, end in spans:
            matches = [j for j, (a, b) in enumerate(offsets) if a < end and b > start and b > a]
            if not matches or offsets[matches[-1]][1] < end:
                raise ValueError("Incomplete entity span")
            # In Social a query name can span subtokens. In the other four
            # domains, only mentions in the facts can split under this tokenizer.
            if "mention_spans" in rows[i] and len(matches) != 1:
                raise ValueError("Expected one query token for each of the five entities")
            selected.append(matches[-1])
        if len(set(selected)) != len(spans):
            raise ValueError("Entity readouts overlap")
        positions.append(selected)
    return tokens, torch.tensor(positions, device=device)


@torch.inference_mode()
def extract_xlstm(datasets, model_path, block, tokenizer_path, device, kernel_settings):
    """Capture a raw completed block or the final normalized representation."""
    if os.environ.get("DISABLE_LLVM_OPT") != "1":
        raise RuntimeError("Set DISABLE_LLVM_OPT=1 before launching xLSTM extraction")
    if torch.device(device).type != "cuda" or not 1 <= block <= 32:
        raise ValueError("The xLSTM experiment uses CUDA and blocks 1 through 32")
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    for key, value in kernel_settings.items():
        setattr(config, key, value)
    config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path or model_path,
                                              local_files_only=True, use_fast=True)
    model, loading = AutoModel.from_pretrained(
        model_path, config=config, local_files_only=True, torch_dtype=torch.bfloat16,
        device_map=str(device), output_loading_info=True)
    if (loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs")
            or set(loading.get("unexpected_keys", [])) - {"lm_head.weight"}):
        raise ValueError("Checkpoint does not match the xLSTM backbone")
    model.eval().requires_grad_(False)
    if len(model.blocks) != 32 or not tokenizer.is_fast:
        raise ValueError("Expected xLSTM-7B and its fast tokenizer")
    # Transformers can fall back to a different implementation. The paper
    # used the external xLSTM blocks with the configured mLSTM kernels.
    for layer in model.blocks:
        if not type(layer).__module__.startswith("xlstm."):
            raise RuntimeError("Expected external xLSTM blocks. See EXPERIMENTS.md for the runtime.")
        backend = layer.mlstm_layer.mlstm_backend
        if (type(backend).__module__ != "mlstm_kernels.torch.backend_module"
                or any(getattr(backend.config, k, None) != v for k, v in kernel_settings.items())):
            raise RuntimeError("Loaded xLSTM kernels differ from configs/experiments.json")
    boundary = model.out_norm if block == 32 else model.blocks[block - 1]
    result = {}
    for split, dataset in datasets.items():
        batches = []
        for start in range(0, len(dataset), 4):
            rows = dataset.examples[start:start + 4]
            tokens, positions = _pack(dataset, rows, tokenizer, device)
            if tokens.shape[1] > config.max_inference_chunksize:
                raise ValueError("The complete question must fit in one forward pass")
            indices = torch.arange(len(rows), device=device)[:, None]
            captured = []

            def capture(module, inputs, output):
                states = output if block == 32 else output[0]
                captured.append(states[indices, positions].clone())

            handle = boundary.register_forward_hook(capture)
            try:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    model(input_ids=tokens, use_cache=False, cache_params=None,
                          output_hidden_states=False, return_dict=True)
            finally:
                handle.remove()
            states, = captured
            if not torch.isfinite(states).all():
                raise FloatingPointError("Nonfinite xLSTM entity representation")
            batches.append(states.float().cpu())
        result[split] = torch.cat(batches)
    return result
