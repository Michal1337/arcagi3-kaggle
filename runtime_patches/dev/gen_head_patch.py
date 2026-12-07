"""gen_head_patch.py APPLY_PY: the lm-head-subset runtime patch - the target LM head restricted to the tokens the model
emits (VLLM_ARC3_LM_HEAD_SUBSET=K ids), built at load time; the full BF16 head is freed. Anchors in the stock model.py
(mutually exclusive with lm-head-fp8, which edits the same load_weights)."""
import os
import re
import sys

HOME = os.path.expanduser("~")
SITE = f"{HOME}/arc3/lord_runtime_fi071/usr/local/lib/python3.12/dist-packages/"
APPLY = sys.argv[1]
F = "vllm/models/qwen4_exp/nvidia/model.py"

HEAD = '''

# arcagi3 runtime_patches lm-head-subset: the target LM head over the K tokens the model emits
_ARC3_LM_HEAD_SUBSET = int(_arc3_subset_os.environ.get("VLLM_ARC3_LM_HEAD_SUBSET", "0") or 0)
_ARC3_ADDED_TOKENS_FROM = 248044  # the end-of-text id: added / special tokens fill the top of the vocabulary


def _arc3_subset_token_ids(vocab: int, size: int) -> torch.Tensor:
    """Sorted ids: the draft vocabulary (23853 ids generated in 125 Flash-Next transcripts + fill), the added /
    special ids, then the lowest remaining ids up to ``size``. On 422k output tokens of recorded harness runs
    (an independent sample) 96k ids miss 0.0017% of the tokens, 64k 0.035%."""
    from .mtp import load_draft_vocab_token_ids

    path = _arc3_subset_os.environ.get("VLLM_ARC3_LM_HEAD_SUBSET_VOCAB") or _arc3_subset_os.environ.get(
        "VLLM_QWEN4_EXP_DRAFT_VOCAB", ""
    )
    if not path:
        raise ValueError(
            "VLLM_ARC3_LM_HEAD_SUBSET needs the draft vocabulary file (VLLM_QWEN4_EXP_DRAFT_VOCAB or "
            "VLLM_ARC3_LM_HEAD_SUBSET_VOCAB)"
        )
    keep = torch.zeros(vocab, dtype=torch.bool)
    keep[load_draft_vocab_token_ids(path, vocab)] = True
    keep[min(_ARC3_ADDED_TOKENS_FROM, vocab) :] = True
    missing = size - int(keep.sum())
    if missing > 0:
        keep[(~keep).nonzero().flatten()[:missing]] = True
    return keep.nonzero().flatten()


class _Arc3SubsetLmHead:
    """Stands in for the ParallelLMHead in LogitsProcessor (TP 1): one BF16 GEMM over the kept rows, -inf for
    the other ids (sampling never picks them, their prompt logprobs are -inf). The full head (1.27 GB) is
    freed - the MTP draft-vocab head holds its own rows, built from the MTP model's copy of the head."""

    tp_size = 1

    def __init__(self, lm_head, size: int) -> None:
        weight = lm_head.weight.data
        self.vocab = weight.shape[0]
        self.ids = _arc3_subset_token_ids(self.vocab, size).to(weight.device)
        self.weight = weight.index_select(0, self.ids)
        self.quant_method = self
        lm_head.weight.data = torch.empty((0, weight.shape[1]), dtype=weight.dtype, device=weight.device)
        del weight
        torch.cuda.empty_cache()

    def apply(self, layer, x: torch.Tensor, bias=None) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        sub = torch.mm(x, self.weight.t())
        out = torch.full((x.shape[0], self.vocab), float("-inf"), dtype=sub.dtype, device=sub.device)
        out.index_copy_(1, self.ids, sub)
        if bias is not None:
            out = out + bias
        return out.reshape(*shape[:-1], self.vocab)
'''

LW_OLD = '''    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None},
            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)
'''
LW_NEW = LW_OLD.replace(
    "        return loader.load_weights(weights, mapper=mapper)\n",
    "        loaded = loader.load_weights(weights, mapper=mapper)\n"
    "        # arcagi3 runtime_patches lm-head-subset: at load time, so the freed head goes to the KV cache\n"
    '        language_model = getattr(self, "language_model", None)\n'
    "        if (\n"
    "            _ARC3_LM_HEAD_SUBSET\n"
    "            and language_model is not None\n"
    '            and getattr(language_model, "_arc3_subset_head", None) is None\n'
    '            and hasattr(language_model, "lm_head")\n'
    "        ):\n"
    "            language_model._arc3_subset_head = _Arc3SubsetLmHead(\n"
    "                language_model.lm_head, _ARC3_LM_HEAD_SUBSET\n"
    "            )\n"
    "        return loaded\n",
)
edits = [
    (
        "from vllm.model_executor.layers.logits_processor import LogitsProcessor\n",
        "from vllm.model_executor.layers.logits_processor import LogitsProcessor\n"
        "import os as _arc3_subset_os\n",
    ),
    (
        "\n\nclass Qwen4ExpPinnedHostEmbeddingMethod(QuantizeMethodBase):\n",
        HEAD.rstrip("\n") + "\n\n\nclass Qwen4ExpPinnedHostEmbeddingMethod(QuantizeMethodBase):\n",
    ),
    (
        "        return self.logits_processor(self.lm_head, hidden_states)\n",
        '        head = getattr(self, "_arc3_subset_head", None)  # arcagi3 runtime_patches lm-head-subset\n'
        "        if head is not None:\n"
        "            return self.logits_processor(head, hidden_states)\n"
        "        return self.logits_processor(self.lm_head, hidden_states)\n",
    ),
    (LW_OLD, LW_NEW),
]
text = open(SITE + F).read()
for old, new in edits:
    c = text.count(old)
    if c != 1:
        sys.exit(f"{F}: old text occurs {c} times: {old[:80]!r}")
print("all anchors unique in the stock model.py")
entry = {
    "id": "lm-head-subset",
    "default": False,
    "why": (
        "The target LM head (248320 x 2560 BF16, 1.27 GB, read every decode cycle: ~0.85 ms at 56 rows) "
        "restricted to K token ids (VLLM_ARC3_LM_HEAD_SUBSET=K, e.g. 96000): the draft vocabulary's ids "
        "(generated in Flash-Next transcripts), the added / special ids, then the lowest remaining ids. The model "
        "emitted only 6,465 distinct ids in 422k output tokens of recorded harness runs; 96k ids miss 0.0017% "
        "of them (64k: 0.035%). Logits of the kept ids are the same BF16 GEMM, the others -inf, so the output "
        "distribution changes only by the (renormalized) mass of the dropped ids. Built at load time; the full "
        "head is freed (+~0.78 GB for the KV cache at 96k). Mutually exclusive with lm-head-fp8."
    ),
    "files": [{"file": F, "edits": edits}],
}
s = open(APPLY).read()
s = re.sub(r"(?m)^    \{'id': 'lm-head-subset'.*\},\n", "", s)
marker = "\n]\n\n\ndef patch_files("
assert s.count(marker) == 1, "apply.py marker"
s = s.replace(marker, "\n    " + repr(entry) + ",\n]\n\n\ndef patch_files(", 1)
open(APPLY, "w").write(s)
print(f"lm-head-subset written to {APPLY}")
