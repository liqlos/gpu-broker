# Engines and model files

An engine is the server in a container that answers `/v1/chat/completions`. A model file names its engine by `backend`. Built in: `llamacpp`, `vllm`, `qengine`, and `openai` (any OpenAI-compatible server). If `backend` is omitted, `vllm` is assumed.

## Model file

A model file lives in `config/local/models/<name>.toml` (or `config/models/<name>.toml` for a shipped profile). This example uses typical values; replace image, model path and limits with values measured for your hardware:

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

- Engine-wide settings (image, port, ulimits, env, start timeout) can live in `config/engines/<backend>.toml`; the model file overrides them, and `config/local/engines/<backend>.toml` replaces the shipped engine file for that backend (copy the keys you need). See `config/engines/llamacpp.toml`.
- Required model keys: `container_name`, `image`, `host_port`, `container_port`, `max_context_tokens`, `max_concurrency`. `served_model_id` defaults to the model file name where the engine calls for it.
- `command` substitutions: `{kv_pool_tokens}`, `{max_concurrency}`, `{served_model_id}`, `{models_root}`, `{state_dir}`, `{broker_root}`, `{ai_root}`, and any other key of the merged model spec. An unresolved placeholder fails validation.
- Weights: mount `{models_root}` (default `../models`, resolved from the broker folder) at `/models` with `[[mounts]]`. Plain Docker bind-mount syntax is used; `read_only = true` mounts read-only.
- Cards: `gpu_indices = [..]` in the model or engine spec sets the cards (default: all broker-managed cards).
- Limits: `max_context_tokens` and `max_concurrency` must match the launch command. `llamacpp`, `vllm` and `qengine` report or derive additional limits from the engine; `openai` and other fixed-limit engines trust the model file.
- Put engine-specific tuning in the model's `[environment]` or `command`: KV pool sizes, slot counts, speculative decoding flags, VRAM margins, weight paths and image tags belong to the deployment's model/engine file, not to the broker's shared code. The shipped `config/engines/qengine.toml` has no image tag on purpose; pin one in your model or local engine file.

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

Apply changes with `gpu config check`, `gpu config reload`, `gpu model ls`. A model starts on its first request (cold start can be minutes); `gpu model unload` drops it so the next request recreates it with a changed image or command.

## Built-in backends

- **llamacpp**: fixed limits come from the model file; token counting uses `/apply-template` followed by `/tokenize`; images are counted from PNG metadata (`image_tokens`, default 1024 for unknown images); `kv_pool_tokens` describes the shared pool. `gpu model check [model]` runs the smoke/speed check through the queue (it only supports llama.cpp models and unloads the model while it runs).
- **vllm**: limits are read from `backend_parameters` (`--max-model-len=...`, `--max-num-seqs=...`); KV capacity is measured from the engine log line `GPU KV cache size: N tokens` and the configured reserve fraction is withheld; the measured capacity feeds the default agent window; the Responses API is enabled when the engine supports it.
- **qengine**: limits come from the model file and the engine's `/v1/models` response (`max_model_len`, `max_num_seqs`, optional `kv_pool_tokens`/`kv_pool_tokens_now`); token counting uses `/v1/messages/count_tokens`. QEngine-specific environment variables and image tags are deployment profile data.
- **openai**: any OpenAI-compatible server. Prompt tokens are counted through the engine's `/tokenize` endpoint; without it requests are refused with 503 `tokenizer_unavailable`. Reasoning levels are not injected.

Set `kv_pool_reserve_fraction` in a model file (or `config/local/broker.toml`) to change how much of the measured pool is withheld; 0.05 is the default and `0.0` hands out the whole pool.

## What the engine must do

- `GET /health` returns 200 when ready.
- `GET /v1/models` lists `served_model_id`.
- `POST /v1/chat/completions` with messages, streaming and tools.
- Run as a Docker container (`image`, `command`, `container_port`, `host_port`, GPU access). Native binaries are not supported by the bundled runtime; the broker launches containers with the configured Docker executable.
- For `openai`: `/tokenize` is required to account prompt tokens; without it requests are refused with `tokenizer_unavailable`.

## A new engine class

Needed when the engine counts tokens, reports context memory, takes reasoning settings or publishes a live token counter its own way. Add a class to `src/engines.py`, register it in `ENGINES`, and add a test next to `tests/test_engines.py`. Models then use `backend = "<name>"`.

```python
class MyEngine(Engine):
    name = "myengine"
    fixed_limits = True
    single_completion = True
    slots_path = None
    token_margin = 64
    token_counter = "myengine_generated_tokens_total"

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
| `limits`, `public_context`, `kv_capacity` | real context capacity; the broker applies the reserve fraction |
| `tokenize_request`, `token_count`, `count_prompt_tokens` | exact prompt token count |
| `apply_reasoning` | map `reasoning_level` to request fields |
| `responses_api`, `single_completion`, `count_images`, `token_margin` | protocol specifics, safety margin |
| `slots_path` | where the engine reports busy seats and speed (`gpu top`) |
| `token_counter`, `metrics_url` | name and address of the cumulative generated-token counter in Prometheus text |
| `read_counters` | replace it when the engine reports the counter in another format: return `metrics.Counters(source, total, agents)` with a cumulative `total` and a `source` that changes when the engine restarts, or `None` |
| `agent_totals`, `tag_agent` | per-agent counters, for engines that publish them |

## Generation speed

`gpu top`, `/v1/status` and widgets built on it show the speed of any engine without engine code. With `token_counter` the total is read live from the engine. Without it, or when the counter cannot be read, the broker measures the text it relays: streams from agents and direct clients count from their first text, as an estimate of 4 bytes per token that is corrected by the `usage` of finished replies. Replies without streaming are measured from their `usage` when they end, and the last known speed is shown while the next one is generating. The main number in a widget is `display.generation_tps`, the total for agents and direct requests. `display.agent_tps` is only the share of the broker's agents and is 0 when direct requests hold all the seats. Everything engine-specific about speed stays in the engine class; `metrics.SpeedMeter` knows no engine names.

Examples in `src/engines.py`: `LlamaCppEngine`, `VllmEngine`, `OpenAIEngine`, `QEngineEngine`.

## Checklist

1. Write the model file; a class only if needed.
2. `gpu config check`, `gpu model ls`, `gpu machine`.
3. Verify a reply with tools, with an image if multimodal, and that an oversized prompt gets `context_length_exceeded` rather than a dropped connection.
4. For a deployment profile, also run `gpu doctor` and record which checks need real weights or an editor.
