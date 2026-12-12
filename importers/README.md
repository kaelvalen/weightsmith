# importers · Hugging Face → Weightsmith

```bash
uv run weightsmith import Qwen/Qwen2.5-1.5B-Instruct          # repo id or a local directory
```

or **Projects → Import a pretrained model** in the canvas. The model becomes a project: its
graph is built from `config.json` with the same templates the library offers, and its
safetensors weights are converted to Weightsmith's parameter names under
`~/.weightsmith/weights/<name>/weights.safetensors`. The project's job starts from those
weights (`init.weights`), so adding LoRA and pressing Run fine-tunes the real model.

| Family (`model_type`) | Notes |
| --- | --- |
| llama, mistral, qwen2, qwen3 | GQA, RoPE with llama3/linear scaling, custom `head_dim`, QK-norm (qwen3), q/k/v bias (qwen2), tied or untied head |
| mixtral | per-expert w1/w2/w3 and the transformers v5 fused layout |
| gpt2 | Conv1D weights transposed, fused qkv split |
| bert | token types, pooler, padding mask; MiniLM and other BERT checkpoints |
| mpnet | shared relative position bias, position ids from 2, masked mean pooling |
| mamba | selective-scan mixer, tied head |

`tests/test_importers.py` builds a tiny random model of each family with transformers,
imports it and checks that the generated `model.py` reproduces transformers' outputs
(2e-5). Checked by hand on the real Qwen2.5-1.5B-Instruct: same top-1 token, logit
correlation 0.99989 in bf16, greedy answer "Paris." to "What is the capital of France?".

## Back to Hugging Face

```bash
uv run weightsmith export-hf <run id> -o ./tuned      # or Runs → Export to HF
```

writes `model.safetensors` + the source's `config.json` and tokenizer files, LoRA folded into
the base weights, so `AutoModelForCausalLM.from_pretrained("./tuned")` loads the fine-tuned model.
The key names come from running the import mapper backwards (it is fed key names instead of
tensors), so llama, mistral, qwen2, qwen3, bert, mpnet and mamba map back exactly; gpt2 (fused qkv) and
mixtral (stacked experts) transform their weights on import and are refused. A graph that no
longer matches the imported one (a node added or removed) is refused too, naming a tensor that
has no place in the checkpoint. `tests/test_importers.py` round-trips each family through
transformers.

Not supported, by design: RoPE variants other than llama3/linear, Gemma-style 4-norm sandwich
blocks, sliding-window attention (Mistral's window is ignored;
exact for sequences shorter than the window), vision towers. Adding a family is a builder
and a key map in `weightsmith_importers/hf.py`, plus a case in the equivalence test.
