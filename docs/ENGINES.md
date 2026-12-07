# Engines and model files

An engine is the server in a container that answers `/v1/chat/completions`. A model file names its engine by `backend`. Built in: `llamacpp`, `vllm`, `qengine`, `openai` (any OpenAI-compatible server).

## Model file

`config/local/models/<name>.toml`:

```toml
backend = "openai"
container_name = "gpu-broker-mymodel"
image = "registry/engine:tag"
container_port = 8000
host_port = 18080
max_context_tokens = 65536
max_concurrency = 4
served_model_id = "mymodel"
display_name = "My model (local)"
command = ["--model", "/models/mymodel", "--max-model-len", "{max_context_tokens}"]
```

- Engine-wide settings (image, port, ulimits, env, start timeout) can live in `config/engines/<backend>.toml`; the model file overrides them. See `config/engines/llamacpp.toml`.
- `command` substitutions: `{kv_pool_tokens}`, `{max_concurrency}`, `{served_model_id}`, any key of the model. Unresolved = validation error.
- Weights: `[[mounts]]` with `source = "{models_root}"`, `target = "/models"`.
- Cards: `gpu_indices = [..]` (default: all broker cards).
- `max_context_tokens` and `max_concurrency` must match the launch command (only llama.cpp and vLLM report their own limits).
- Set `local = "<name>"` in `config/local/aliases.toml` before the first start. Once the broker is running, switch it with `gpu model use <name>`.

Requirements, all optional; an unmet one refuses the load with 409 `model_requirements_unmet`:

```toml
[requires]
gpus = 2
min_vram_mb_per_gpu = 22000
min_vram_mb_total = 44000
min_ram_gb = 32
min_cpu_threads = 8
disk = "ssd"            # network < hdd < usb < ssd < nvme, checked on the weights mount
min_free_disk_gb = 50
```

Apply: `gpu config check`, `gpu config reload`, `gpu model ls`. The model starts on its first request (cold start can take minutes). For llama.cpp models, `gpu model check <model>` reserves the model's configured cards through the queue and runs a smoke and speed check. Use `--gpus N` to test with a different card count.

## What the engine must do

- `GET /health` returns 200 when ready.
- `GET /v1/models` lists `served_model_id`.
- `POST /v1/chat/completions` with messages, streaming and tools.
- Run as a Docker container (`image`, `command`, `host_port` → `container_port`, GPU access). Native binaries are not supported.
- `backend = "openai"` counts tokens through the engine's `/tokenize`; without it requests are refused with `tokenizer_unavailable`. Reasoning level is not injected.

## A new engine class

Needed when the engine counts tokens, reports context memory or takes reasoning settings its own way. Add a class to `src/engines.py`, register it in `ENGINES`, add a test next to `tests/test_engines.py`. Models then use `backend = "<name>"`.

```python
class MyEngine(Engine):
    name = "myengine"
    fixed_limits = True
    single_completion = True
    slots_path = None
    token_margin = 64

    def tokenize_request(self, route, lease, body, api):
        return route["base_url"] + "/my-tokenize", {"messages": require_messages(body)}

    async def token_count(self, broker, route, result):
        return len(result["ids"])

    def apply_reasoning(self, body, level, api, output_limited=False):
        body["my_effort"] = level
        return body
```

| Override | Purpose |
|---|---|
| `fixed_limits` | limits come from the model file (`True`) or launch parameters (`False`) |
| `limits`, `public_context`, `kv_capacity` | real context capacity; the broker hands out 95 % |
| `tokenize_request`, `token_count`, `count_prompt_tokens` | exact prompt token count |
| `apply_reasoning` | map `reasoning_level` to request fields |
| `responses_api`, `single_completion`, `count_images`, `token_margin` | protocol specifics, safety margin |
| `slots_path` | where the engine reports busy seats and speed (`gpu top`) |

Examples in `src/engines.py`: `LlamaCppEngine`, `VllmEngine`, `QEngineEngine`.

## Checklist

1. Write the model file; a class only if needed.
2. `gpu config check`, `gpu config reload`; `gpu machine` shows whether `[requires]` fits.
3. Verify a reply with tools, with an image if multimodal, and that an oversized prompt gets `context_length_exceeded` rather than a dropped connection.
