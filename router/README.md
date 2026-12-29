# Multi-model router

The router exposes the Qwen4 and Muse Glimmer engines through one
OpenAI-compatible endpoint. It owns the model registry, request queue,
readiness checks and optional backend lifecycle changes; inference stays in the
separate engine servers.

## Models

`router/router_models.json` registers:

| API model | Backend | Upstream model | Notes |
| --- | --- | --- | --- |
| `qwen4` | `neo-server` on `:8080` | `qwen4-35b-a3b` | Qwen4-35B-A3B |
| `museglimmer` | `muse-server` on `:8090` | `Muse-Glimmer-1.5-30B` | Muse Glimmer with DFlash2 |

Aliases are accepted on requests (for example `Muse-Glimmer-1.5-30B` and
`local/Qwen4-...`). `/v1/models` lists the canonical IDs with readiness and
declared capabilities.

## Endpoints

- `GET /health` — router and backend readiness.
- `GET /v1/models` — registered models and their status.
- `GET /stats` — active backend, in-flight requests and the pending switch queue.
- `POST /v1/chat/completions` — streaming or JSON; the model is selected by `model`.
- `POST /v1/completions` — forwarded when the selected backend supports it.

The router maps the requested model to the backend's upstream model name.
Non-streaming responses keep the requested model name. Streaming responses are
forwarded as they arrive.

## Manual mode (default)

`auto_swap` is `false` in the checked-in config, so the router is a pure proxy:
it never starts or stops servers. Start the backends yourself; a request for an
unloaded backend returns `503 model_not_loaded`.

```bash
python3 router/neo_router.py --config router/router_models.json --port 8088
```

## Auto-swap mode

```bash
python3 router/neo_router.py --config router/router_models.json --auto-swap
```

Auto-swap is request-driven:

- A request for a model that is not loaded waits for in-flight requests on the
  active model, then stops the old service and starts the requested one.
- Requests that arrive during a switch queue behind it; requests to the active
  model continue to run.
- If the target fails to become healthy, waiting requests get `503` and the
  previous model is restored when possible.
- There is no idle timer: a model is unloaded only when another model is requested.
- On 32 GB of GPU memory only one model can be resident at a time. A switch pays
  the model load time; steady-state throughput of the active model is unchanged.

The router invokes `systemctl`, so auto-swap requires root. The standalone CLI
defaults to manual mode; [`deploy/neo-router.service`](../deploy/neo-router.service)
enables auto-swap.

## Tests

The tests use fake HTTP backends and a fake service controller; they do not
touch GPUs or production services:

```bash
python3 router/tests/test_router.py
```

They cover config and alias loading, proxy and streaming behavior, model
mapping, backend errors, manual mode, auto-swap draining and queuing, and
rollback after a failed start.
