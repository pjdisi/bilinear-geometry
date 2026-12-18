"""Convert the pinned NVIDIA Megatron checkpoint for native mamba_ssm.

Run with python -m dualprobe.backbones.convert_mamba. Only tensor names change.
The original tokenizer uses SentencePiece without BOS or EOS. The fast
tokenizer must reproduce its IDs, including the leading whitespace behavior.

Original architecture and conversion references
https://huggingface.co/nvidia/mamba2-8b-3t-4k
https://github.com/NVIDIA/Megatron-LM/tree/df61e60bf5670b1196fcae2264311401d3bb82db/megatron/core/ssm
https://github.com/enyac-group/Quamba/blob/main/convert_mamba2_8b_to_hf.py
"""
from __future__ import annotations

import argparse
from enum import Enum
import hashlib
import json
from pathlib import Path
import pickle
from types import ModuleType

import torch


REPO_ID = "nvidia/mamba2-8b-3t-4k"
REVISION = "b915550c63ba9359f88f44d1f6a600d85af27302"
CHECKPOINT_SHA256 = "47c2766f6aad89d73beafbeaecb334aab902d7370906d081764a90bb7a8bbbcb"
CHECKPOINT_BYTES = 16474189490
TOKENIZER_SHA256 = "5862e2f71caf762bc9845662be5fec2867deb58d874568235a02a36c5111cd09"
TOKENIZER_BYTES = 4573028
NATIVE_CONFIG = {
    "d_model": 4096, "d_intermediate": 0, "n_layer": 56, "vocab_size": 256000,
    "ssm_cfg": {"layer": "Mamba2", "d_state": 128, "d_conv": 4, "expand": 2,
                "headdim": 64, "ngroups": 8, "chunk_size": 128,
                "D_has_hdim": False, "rmsnorm": True, "norm_before_gate": False,
                "bias": False, "conv_bias": True},
    "attn_layer_idx": [], "attn_cfg": {}, "rms_norm": True,
    # The original checkpoint records fp32_residual_connection=False.
    # Unfused addition preserves its immediate BF16 residual rounding.
    "residual_in_fp32": False, "fused_add_norm": False,
    "pad_vocab_size_multiple": 128, "tie_embeddings": False,
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _ModelType(Enum):
    encoder_or_decoder = 1
    encoder_and_decoder = 2
    retro_encoder = 3


class _CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("megatron.core.enums", "ModelType"):
            return _ModelType
        return super().find_class(module, name)


def load_original_checkpoint(path):
    """Read hash-verified NVIDIA pickle, replacing only its metadata enum.

    Verification is mandatory before unpickling. This is intentionally not a
    generic loader for third-party checkpoints or arbitrary Python objects.
    """
    path = Path(path)
    if path.stat().st_size != CHECKPOINT_BYTES or sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("Source checkpoint does not match the pinned NVIDIA release")
    module = ModuleType("_nvidia_checkpoint_pickle")
    module.Unpickler = _CheckpointUnpickler
    module.load = pickle.load
    return torch.load(path, map_location="cpu", mmap=True, weights_only=False, pickle_module=module)


def expected_shapes():
    schema = {
        "embedding.word_embeddings.weight": (256000, 4096),
        "decoder.final_norm.weight": (4096,), "output_layer.weight": (256000, 4096),
    }
    block = {"norm.weight": (4096,), "mixer.dt_bias": (128,),
             "mixer.A_log": (128,), "mixer.D": (128,),
             "mixer.in_proj.weight": (18560, 4096), "mixer.conv1d.weight": (10240, 1, 4),
             "mixer.conv1d.bias": (10240,), "mixer.norm.weight": (8192,),
             "mixer.out_proj.weight": (4096, 8192)}
    for index in range(56):
        schema.update({f"decoder.layers.{index}.{name}": shape for name, shape in block.items()})
    return schema


def converted_state_dict(checkpoint):
    args = vars(checkpoint["args"])
    required = {"num_layers": 56, "hidden_size": 4096, "padded_vocab_size": 256000,
                "normalization": "RMSNorm", "norm_epsilon": 1e-5,
                "fp32_residual_connection": False, "apply_layernorm_1p": False,
                "tokenizer_type": "GPTSentencePieceTokenizer", "hybrid_attention_ratio": 0.,
                "hybrid_mlp_ratio": 0., "untie_embeddings_and_output_weights": True}
    for name, expected in required.items():
        if args.get(name) != expected:
            raise ValueError(f"Unexpected NVIDIA configuration: {name}={args.get(name)!r}")
    source = checkpoint["model"]
    schema = expected_shapes()
    if source.keys() != schema.keys():
        raise ValueError(f"Checkpoint schema differs: missing={schema.keys()-source.keys()}, "
                         f"extra={source.keys()-schema.keys()}")
    names = {"embedding.word_embeddings.weight": "backbone.embedding.weight",
             "decoder.final_norm.weight": "backbone.norm_f.weight", "output_layer.weight": "lm_head.weight"}
    target = {}
    for name, shape in schema.items():
        tensor = source[name]
        if tuple(tensor.shape) != shape or tensor.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected tensor shape/dtype: {name}")
        renamed = names.get(name, name.replace("decoder.layers.", "backbone.layers.", 1))
        target[renamed] = tensor
    return target


def export_tokenizer(source, output):
    import sentencepiece as spm
    from transformers import AutoTokenizer, LlamaTokenizerFast
    source, output = Path(source), Path(output)
    if source.stat().st_size != TOKENIZER_BYTES or sha256(source) != TOKENIZER_SHA256:
        raise ValueError("Tokenizer does not match the pinned NVIDIA release")
    native = spm.SentencePieceProcessor(model_file=str(source))
    tokenizer = LlamaTokenizerFast(vocab_file=str(source), legacy=True, from_slow=True, add_prefix_space=True,
                                   add_bos_token=False, add_eos_token=False,
                                   pad_token="<pad>", model_max_length=4096, padding_side="right")
    def check_vocabulary(candidate):
        if len(native) != 256000 or len(candidate) != len(native):
            raise ValueError("Tokenizer conversion changed the original vocabulary size")
        if max(candidate.get_vocab().values()) >= len(native):
            raise ValueError("Tokenizer conversion created an out-of-range embedding ID")
        for kind in ("pad", "unk", "bos", "eos"):
            expected = getattr(native, kind + "_id")()
            actual = getattr(candidate, kind + "_token_id")
            if actual != expected or not 0 <= actual < len(native):
                raise ValueError(f"Tokenizer conversion changed the original {kind} token ID")
    check_vocabulary(tokenizer)
    # GPTSentencePieceTokenizer uses bare encode_as_ids: no BOS or EOS.
    texts = ["", "John", " John", "  John   likes\tMary\n", "café naïve 🐱 中文 日本語",
             "Alice trusts Bob. What are the relationships between Alice and Bob?"]
    for text in texts:
        if tokenizer(text)["input_ids"] != native.encode_as_ids(text):
            raise ValueError(f"Fast tokenizer changed official token IDs: {text[:100]!r}")
    tokenizer.save_pretrained(output)
    restored = AutoTokenizer.from_pretrained(output, local_files_only=True, use_fast=True)
    check_vocabulary(restored)
    for text in texts:
        if restored(text)["input_ids"] != native.encode_as_ids(text):
            raise ValueError("Saved tokenizer changed official token IDs")
    return dict(tested_texts=len(texts), vocab_size=len(native), fast_vocab_size=len(restored),
                added_bos=False, added_eos=False, padding_side="right",
                special_token_ids={kind: getattr(restored, kind + "_token_id")
                                   for kind in ("pad", "unk", "bos", "eos")},
                official_sha256=TOKENIZER_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    temporary = args.output.with_name(args.output.name + ".converting")
    temporary.mkdir(parents=True, exist_ok=False)
    (temporary / "config.json").write_text(json.dumps(NATIVE_CONFIG, indent=2) + "\n")
    tokenizer = export_tokenizer(args.tokenizer, temporary)
    state = converted_state_dict(load_original_checkpoint(args.checkpoint))
    weights = temporary / "pytorch_model.bin"
    torch.save(state, weights)
    record = dict(repo_id=REPO_ID, revision=REVISION, source_sha256=CHECKPOINT_SHA256,
                  weights_sha256=sha256(weights), tokenizer=tokenizer)
    (temporary / "conversion.json").write_text(json.dumps(record, indent=2) + "\n")
    temporary.rename(args.output)


if __name__ == "__main__":
    main()
