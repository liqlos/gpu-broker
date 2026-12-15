# GPU broker

Keeps a machine's GPUs busy with useful work. Without coordination, cards sit idle between runs, a model stays loaded while nobody uses it, jobs wait for a person to start them, and two programs collide on the same card. The broker owns the cards and hands them out:

- **a local LLM** for coding agents and other clients, behind an OpenAI-compatible endpoint with the stable alias `local`, so clients never change when the model or engine does; loaded on demand, unloaded when idle or when the cards are needed elsewhere;
- **local coding agents** that your own agent hands tasks to, so routine work runs on the local model instead of paid cloud tokens;
- **a job queue** for all other GPU work (training, evaluation, video, images, 3D) with priority classes, preemption with checkpoints and card sharing, so the cards run the next job as soon as they are free;
- **reservations** for tools that drive the cards themselves.

Service `gpu-broker`, port 8096, MCP at `/mcp`, CLI `gpu` and `gpuq`.

## Get started

Paste this into your coding agent on the Linux machine with the GPUs:

```
Set up a local LLM for my coding agents on this machine: follow https://github.com/liqlos/gpu-broker/blob/main/prompts/setup.md
```

It checks the hardware, picks the engine and model that fit, installs and starts the broker, measures it and connects your agents. Then, in each project where you want the local model to take work:

```
Evaluate the local model on this project: follow the prompt printed by `gpu eval prompt`.
```

That one measures which of the project's work the local model handles and writes the rules into the project's `AGENTS.md`, so your agents delegate the right tasks from then on.

## Commands

```bash
gpu status | top | stats --hours N | events [-f]  # state, live metrics, summary, event feed
gpu machine | resources [--as CLASS]              # hardware and whether models fit; who would yield
gpu model ls | use M | pin M | unload | check [M] # switch, pin image digest, smoke-test an engine
gpu agent start | ls | show | wait | cancel       # local coding agents
gpu agents | leases | raw | job | batch           # lists and the full /v1/status
gpu reserve --owner X [--gpus 0,1] [--class C] | release <id>
gpu config check | show | reload                  # validate, print merged, apply on the fly
gpu restart --when-idle [--wait 900] | --force
gpu docs [levels | forms | acceptance]            # text for a project's AGENTS.md
gpu eval [prompt | candidates | validate | task | write]   # per-project calibration into its AGENTS.md
gpuq submit | wait | ls | status | show | log | cancel | set | policy | done   # GPU job queue
```

Every command has `--help`. Liveness: `curl 127.0.0.1:8096/healthz`.

## Documents

| Document | Read when |
|---|---|
| [docs/CONFIG.md](docs/CONFIG.md) | changing settings or paths; how context, restarts, access, agents and limits work |
| [docs/QUEUE.md](docs/QUEUE.md) | submitting GPU jobs, classes, card sharing, reservation classes |
| [docs/ENGINES.md](docs/ENGINES.md) | model files, connecting an engine |
| [prompts/](prompts/) | setup and per-project evaluation prompts |
