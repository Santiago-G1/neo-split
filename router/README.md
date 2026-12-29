# Project Neo multi-model router (Qwen4 + Muse Glimmer)

This directory makes the Project-Neo repository able to expose **two model
architectures** through one OpenAI-compatible endpoint, while keeping their
engines separate and untouched.

It follows the same split as Basalt's router: model-specific code/kernels stay
inside each backend, while the router owns only the API, the model registry
(aliases, context, capabilities), request queuing and optional service swaps.
The Qwen4 engine (`server/solo_server.py` + `engine/`) and the Project-Muse
engine imported under [`models/museglimmer/`](../models/museglimmer/README.md)
are not modified by this directory.

## Models

`router/router_models.json` registers:

| API model | Backend | Upstream model | Notes |
|---|---|---|---|
| `qwen4` | `neo-server` on `:8080` | `qwen4-35b-a3b` | Qwen4-35B-A3B, current production server unchanged |
| `museglimmer` | `muse-server` on `:8090` | `Muse-Glimmer-1.5-30B` | in-repo Project-Muse server under `models/museglimmer/` (DFlash2 decode) |

Aliases are accepted on requests (`Muse-Glimmer-1.5-30B`, `local/Qwen4-...`).
`/v1/models` lists the canonical ids plus ready/unloaded status and declared
capabilities.

## Endpoints

- `GET /health` — router and backend readiness (always answers while the router process is alive).
- `GET /v1/models` — registered models with status (`ready` / `unloaded`).
- `GET /stats` — active backend, in-flight requests, pending switch queue.
- `POST /v1/chat/completions` — streams or plain JSON, model chosen by the request's `model`.
- `POST /v1/completions` — forwarded when the selected backend supports it.

The router rewrites `model` to the backend's `upstream_model`. Non-streaming
responses keep the client's requested model name. Streaming SSE bytes are
forwarded as they arrive (Qwen4 streams token-by-token; Project-Muse's current
server emits its SSE when the request finishes).

## Manual mode (default, no service mutations)

`auto_swap` is **false** in the checked-in config. The router is a pure proxy:

- A request is served only if the selected backend answers `/health`; otherwise
  the router returns `503 model_not_loaded`.
- Start/stop services are still the operator's job (`muse-on.sh` / `muse-off.sh`,
  or `systemctl stop/start neo-server muse-server`).
- `deploy/muse-on.sh` stops Qwen4 before starting Muse
  (the two do not fit in the 32 GB of VRAM at once); `deploy/muse-off.sh` restores Qwen4.

Run it manually:

```bash
python3 router/neo_router.py --config router/router_models.json --port 8088
```

## Auto-swap mode (Basalt-like, opt-in)

```bash
python3 router/neo_router.py --config router/router_models.json --auto-swap
```

- A request for a model that is not loaded waits until in-flight requests of the
  current model finish, then the router stops the old service and starts the
  requested one (`systemctl`, so it must run as root).
- Requests that arrive while a switch is pending queue behind it; concurrent
  requests to the already-active model continue to run.
- If the target fails to become healthy, its waiting requests get `503` and the
  previous model is restored when possible.
- There is **no idle timer**: nothing is unloaded unless another model is
  requested. This is request-driven, not inactivity-driven.
- Throttle/capacity: with Qwen4 (~28.5 GB) and Muse (~20 GB) on 32 GB of GPU
  memory, only one model can be loaded at a time. A model switch pays its load
  time (Muse roughly a minute); token throughput of the active model is
  unchanged because the router never sits in either engine's compute path.

Auto-swap only makes sense when clients that need both models talk to this
router. If Bifrost/Hermes still calls `neo-server:8080` directly, those clients
will see Qwen4 go away while Muse is loaded. Point the client at the router
(for example a Bifrost provider with `base_url: http://192.168.10.26:8088`) and
verify both routes before enabling it.

## Service

`deploy/neo-router.service` is disabled by default, like the in-repo
`deploy/muse-server.service`. Enable/start it explicitly; add `--auto-swap` to
`ExecStart` only when you have accepted the swap behavior. The installed
`muse-server` unit now points at the in-repo binary (switched 2026-12-28); the
legacy `/root/neo/Project-Muse` unit and checkout remain as fallback.

## Tests

The unit/integration tests use fake HTTP backends and a fake service controller;
they do not touch GPUs or production services:

```bash
python3 router/tests/test_router.py
```

They cover config/alias loading, direct/streaming proxy forwarding, upstream
model mapping, unknown-model and backend-down errors, manual mode (no service
calls), auto-swap drain/queue behavior, fairness between models, and rollback
when a target service fails to start.

## Safety / no regressions

- No file in `server/` or `engine/` is modified; Qwen4's production argv, flags,
  context, KV and weights stay as they are.
- The router adds at most one local HTTP hop and no compute for an active model.
- Startup health checks are cheap; `/health` and `/v1/models` probe backends but
  `/v1/chat/completions` does not add a health round-trip.
- `auto_swap` is off by default; manual mode cannot stop or start Qwen4 or Muse.
