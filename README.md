# GPUWarden

[![CI](https://github.com/greenclaw/gpuwarden/actions/workflows/ci.yml/badge.svg)](https://github.com/greenclaw/gpuwarden/actions/workflows/ci.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Rented GPUs bill by the hour, and the expensive failure is never a crash — it's a pod nobody
remembered to stop. GPUWarden brings a [RunPod](https://runpod.io) pod up on a schedule, tears it
down **every** evening, and refuses to claim success unless it has *verified* the pod is gone.

The command is `gwctl`; the package is `gpuwarden`.

```bash
gwctl set --up 11:00 --down 18:30 --days mon-fri --model my-model --models-dir ~/models
gwctl install     # schedule it
gwctl view        # config, cron state, live pods, balance
gwctl up          # one-shot, any time — the daily down still reaps it
```

It talks to RunPod's HTTP API and **never touches a local Docker daemon**, so it runs anywhere,
including inside a container without a socket mount.

## Why it exists

Three failure modes, each of which has actually cost money:

- **The pod nobody stopped.** So `down` runs *every* day while `up` runs only on workdays — a manual
  or weekend pod cannot survive the night. No `at`, no one-shot timers, nothing to forget.
- **The teardown that lied.** A status call that fails looks exactly like "no pods running" if you
  squint. `gwctl` never squints: pod state is tri-state (`pods` / `none` / `unknown`), and every
  consumer fails closed. `down` prints VERIFIED only on an affirmative "no pods"; anything else
  retries and then fails loudly. `up` refuses to create anything while state is unknown, because a
  skipped launch costs nothing and a duplicate pod costs money.
- **The endpoint with no password.** Creating a pod without a bearer token would publish an LLM on a
  public URL. `gwctl` refuses to create one, rather than serving it and hoping nobody notices.

## How it compares

The neighborhood splits into two camps, and GPUWarden sits in the gap between them (survey
2026-08; stars/activity change, the shapes don't):

| | schedule semantics | teardown | serving | shape |
|---|---|---|---|---|
| [runpod-auto-stop](https://github.com/stlaurentjr/runpod-auto-stop), [runpod-budget](https://github.com/gitlost-murali/runpod-budget) | idle/runtime **stop only** | fire and forget | — | single script |
| [Runpod-Idle-Pod-Monitor](https://github.com/runpod/Runpod-Idle-Pod-Monitor) (official) | reactive idle monitor | fire and forget | — | monitor pod + web UI |
| [SkyPilot](https://github.com/skypilot-org/skypilot) / [dstack](https://github.com/dstackai/dstack) | idle-based autostop/autodown | not verified | recipes / services, replicas, autoscaling | multi-cloud platform with a controller |
| **GPUWarden** | **workday clock**: `up` weekday mornings, `down` *every* evening | **verified, fail-closed** (tri-state, retries, loud failure) | `serve.env` invariant → compose/k8s renderers + engine-flag & tool-calling `verify` | one cron block + a CLI |

What the others don't do: nobody models a *workday* (every tool in the small camp waits for
idleness; a pod idling at 2am has already cost you the night), and nobody verifies that a
teardown actually happened — they call the stop API and believe it. Those two are the reasons
this tool exists.

What the platforms do better: SkyPilot shops across clouds for the cheapest GPU, does replicas,
autoscaling and spot; dstack adds a full control plane. If you need fleet orchestration, use
them — GPUWarden is deliberately the small tool for the "one team, one model, rented by the
hour" shape, where the platform's controller VM would cost more than the problem.

## Install

```bash
uv tool install .                    # or: uv tool install "git+https://github.com/<you>/gpuwarden"
uv tool uninstall gpuwarden          # clean removal
```

> Installing from a local path you just edited? Use `--force --reinstall`; `--force` alone can
> silently reuse a cached wheel.

Needs `runpodctl` v3.0.0 or newer (REST v2; tested with v3.1.1), `python3`, `bash`, `curl` on the host, plus a cron daemon if you want a schedule.

## Configure

```bash
mkdir -p ~/.config/gpuwarden && chmod 700 ~/.config/gpuwarden
cat > ~/.config/gpuwarden/keys.env <<'EOF'   # you write this; the tool never generates or logs it
RUNPOD_API_KEY=...      # RunPod account API key
VLLM_POD_KEY=...        # bearer the pod endpoint will demand
EOF
chmod 600 ~/.config/gpuwarden/keys.env

mkdir -p ~/models/my-model
cp examples/serve.env.example ~/models/my-model/serve.env   # then edit it
gwctl set --models-dir ~/models --model my-model
```

`gwctl serve` (bare metal) also accepts `VLLM_EXTRA_API_KEYS=k1,k2` (comma- or whitespace-separated)
in `keys.env`: each extra consumer gets its own key, revocable without touching `VLLM_API_KEY`
(still required; `verify` uses it). Keys go to vLLM as `--api-key K1 K2 ...` (never written to
`compose.yaml`) and must match `[A-Za-z0-9._~+/=-]`, not starting with `-`.

- Any key change needs `gwctl serve` again, which recreates the container (a vLLM cold start).
- Keys are in the vLLM process argv: local users can see them via `ps` unless `/proc` is mounted with `hidepid=2`.
- vLLM's key check covers only `/v1`, `/v2` and `/inference`; `/invocations` stays open, so the network rule is the real boundary.
- If `RUNPOD_API_KEY` is set in the real environment, `keys.env` is not read at all, so extras written there are ignored (set them in the env too).

Config lives in `~/.config/gpuwarden/scheduler.conf` (override with `GPUWARDEN_CONF_DIR`), outside any
checkout, so the tool and your model configs update independently.

| key | meaning |
|---|---|
| `MODELS_DIR` | directory holding `<label>/serve.env` |
| `MODEL_LABEL` | which one to bring up |
| `UP_AT` / `DOWN_AT` / `SWEEP_AT` | schedule; `down` and `sweep` run daily, `up` only on `DAYS` |
| `DAYS` | `mon-fri` or `every` |
| `MIN_BALANCE` | refuse to launch below this, so you never raise a pod that dies at noon |
| `WARMUP_CMD` | optional hook after health; absorbs the cold-start spike |
| `TZ` | timezone the schedule is written in |

Two environment switches make `up` fail closed instead of leaving a pod billing: `GW_ON_HEALTH_TIMEOUT=terminate`
tears the pod down when it never becomes healthy, and `GW_WARMUP_STRICT=1` tears it down when `WARMUP_CMD` fails
three times (the hook retries either way). Unset, both keep the pod and warn.

## Holding the pod past the scheduled down

`gwctl down --respect-hold` keeps the pod until a given time ("reserve until 16:00"). Only this flag reads a
hold: plain `gwctl down`, including the late sweep and the cron block from `gwctl install`, ignores it.

- `GPUWARDEN_HOLD_FILE` names the hold file.
- The file holds one ISO 8601 datetime **with a UTC offset**, e.g. `2026-12-01T16:00:00+00:00` (surrounding
  whitespace is fine).
- Before that time: `down: HELD until …`, exit 0, RunPod is not called. From that time on: the normal verified
  teardown.
- In doubt it tears down, and the log says why. Unset variable, missing or empty file mean no hold. Ignored:
  anything but a regular file, more than 256 bytes, unreadable or unparseable content, a datetime without an
  offset, a time more than 12 hours ahead.

A hold only skips a run, so something has to run `down` again after it expires. On Kubernetes, schedule
`gwctl down --respect-hold` every 30 minutes across the hold window, mount an optional ConfigMap
`gpuwarden-hold` (key `until`) as the hold file, and keep the late sweep without the flag. To set a hold:

```bash
kubectl create configmap gpuwarden-hold --from-literal=until=2026-12-01T16:00:00+00:00 \
  -o yaml --dry-run=client | kubectl apply -f -
```

## Run it in a container

Cron lives **inside the image**, so the host gains no system daemon and no packages — useful when the
only always-on machine you have is already busy running something else:

```bash
mkdir -p config models          # put keys.env + scheduler.conf in config/, model dirs in models/
echo "TZ=Europe/Moscow" > .env  # REQUIRED: cron fires in container-local time; Debian cron ignores
                                # CRON_TZ, and without this a recreate silently reverts to UTC
docker compose up -d
docker compose logs -f          # the rendered schedule is printed at startup
docker compose down             # gone, nothing left behind
```

The alternative shape — host cron calling `docker run --rm gpuwarden gwctl up` — also works and keeps
the schedule on the host. Pick whichever you'd rather debug at 2am.

## Serve on your own GPU (metal)

The same `serve.env` that drives a rented pod can drive a card you own. The config is the
invariant; the deployment target is just a renderer — so your model definitions survive an
infra move (compose today, Kubernetes tomorrow) unchanged:

```bash
gwctl provision              # diagnose driver/docker/toolkit; --apply executes the fixes
gwctl serve my-model         # render compose + up + wait healthy + verify
gwctl render my-model --target k8s   # reviewed starting-point Deployment+Service
gwctl verify my-model        # or --url http://host:8000 — works against ANY OpenAI endpoint
```

`verify` is the part that keeps you honest: beyond `/health` it checks that the *engine* enabled
what the config asked for (vLLM silently skips prefix caching on hybrid-Mamba models unless told),
and runs a real tool-calling request end to end. `provision` knows the Blackwell trap: the
proprietary kernel module binds to a GB2xx card but cannot initialize it — `nvidia-smi` reports
"No devices were found" while everything else looks healthy; the fix is the `-open` driver.

`provision` also catches the failure that bites a box left alone for weeks: unattended upgrades replace
the driver's userspace under a running serve, nothing breaks until the next container restart, and then
it breaks three ways at once (NVML version mismatch, a CDI spec pointing at deleted libraries, a stopped
`nvidia-persistenced`). It reports module/userspace drift and stale CDI paths, and checks that the driver
packages are held (`--apply` holds them).

### Changing a live serve

```bash
gwctl serve my-model --replace     # take the GPU from whatever serves on it now
gwctl serve my-model --recreate    # same config, fresh engine (empty prefix cache)
```

`--replace` is built for production changes (an image bump, a flag, taking over a hand-made
container):

- a container that already holds the target name is **moved aside** (`<name>-replaced-<stamp>`), not
  deleted; other serves on the card are stopped;
- the new serve must come up **and** pass `verify`; an engine that dies at startup fails in seconds,
  not after the health timeout;
- on failure the new container is removed, the moved-aside one gets its name back, and whatever was
  serving is started again; on success the moved-aside container is removed.

Set `CONTAINER_NAME` in `serve.env` to keep an existing container's name (log shippers and dashboards
often key on it); otherwise gwctl names it `gw-<label>`. An upgrade is then a one-line diff to `IMAGE`
plus `gwctl serve <label> --replace`, and the rollback is the same command after reverting the line.

### Per-client keys without restarts (`gwctl proxy`)

vLLM reads `--api-key` once, at startup: adding or revoking a key is a cold start, minutes of a dead
endpoint. Its key also guards only `/v1`, `/v2` and `/inference` — `/invocations` and `/tokenize`
answer without one. `gwctl proxy` puts nginx in front of a metal serve:

```bash
# serve.env
HOST=127.0.0.1        # the engine stops listening on the network — and runs with NO key
PORT=8001
PROXY_PORT=8000       # clients keep the URL they had
VLLM_MAX_N_SEQUENCES=1   # optional, passed to the engine: we serve n=1 (vLLM default 16384)

# ~/.config/gpuwarden/clients.keys  (chmod 600) — name key [max_concurrent]
prod    <key>
qa-bot  <key>  4      # over 4 parallel requests -> 429
gwctl   <key>         # optional: the key `check` uses for the full acceptance through the proxy
```

- nginx is the only authentication: it maps each bearer to a client name and strips the header;
  the engine has no `--api-key` at all. gwctl serves keyless only when `HOST` is loopback and the
  proxy is on — any other bind without a key is refused. No/unknown key → 401 on `/v1/*`,
  `/tokenize`, `/detokenize`; any other path → 403. `/health` stays open; `/metrics` is for local
  scrapers at `HOST:PORT`.
- Behind the proxy, give each consumer a line in the clients file — not an extra engine key.
- Change keys: edit the clients file, then `gwctl proxy <label> reload` — validated, `nginx -t`, reload.
  New requests see the new keys at once; requests in flight finish untouched. A failed test puts the
  previous files back and leaves the running config alone.
- Rotate a client with no gap: add the new key under a second name, reload, move the client, remove
  the old line, reload.
- `gwctl serve` starts the proxy only after the engine passed `verify`, and on a failed proxy frees
  the port before it restores what it replaced — so a first cutover from a directly exposed serve
  (`--replace`) rolls back cleanly. The proxy runs with `network_mode: host`, so ufw rules on
  `PROXY_PORT` keep applying.
- Stage it first — temporary, loopback only, for the cutover: with `PROXY_BIND=127.0.0.1 PROXY_PORT=8010` and the engine untouched,
  `gwctl proxy <label> up` tries the proxy against the live serve without changing anything clients see.
  The engine still checks its own key there, so nginx passes the header through and the acceptance
  runs with the client that holds the engine's current key.
- A serve on `HOST=0.0.0.0` next to a public proxy is refused: clients could walk around it.
- Client keys: 32–256 chars of `[A-Za-z0-9._~+/=-]`, unique ignoring case (nginx `map` matching
  ignores case); names `default`, `include`, `hostnames`, `volatile` are refused.
- A request line that normalises to something else (`..`, `%2e`, `%2f`, `%5c`, `%00`, `//`) gets 400
  before routing: nginx routes on the normalised path but forwards the raw one.
- Every change is tested with `nginx -t` first (in a throwaway container of the configured image),
  and one change per label runs at a time (`flock`). A changed `PROXY_IMAGE` recreates the proxy,
  which cuts requests in flight — do it in a quiet moment; key changes never recreate it.
- `serve` refuses while a proxy runs with another `listen` than serve.env asks for (a staging proxy
  left up): `gwctl proxy <label> down` first.
- `tests/stand/stand.sh` runs the boundary against a real nginx and a mock vLLM (needs docker with
  host networking): 401/403/400 matrix, SSE, caps, reload with streams in flight, guards. It is not
  part of CI yet.

**Boundary.** Metal compose only — Kubernetes and RunPod sit behind an ingress or the platform's own
proxy. The scope is per-client keys, a path allowlist, per-client concurrency and reloads. No TLS,
no external auth (OIDC, mTLS), no rate limiting, no caching: needing any of those is the point to
move to a real ingress.

**Engine hardening that comes with it** (vLLM `docs/usage/security.md`, v0.34):

- Firewall: deny all incoming except the proxy port and SSH — this is the boundary for the engine's
  other listeners. Even on one GPU the engine core opens more TCP listeners than its API port, on the
  host's primary address: in our tests (vLLM 0.34.0, one card) seven random ports. They come from
  `torch.distributed`, not from vLLM's own sockets: vLLM creates a gloo CPU group per parallel group
  (`parallel_state.py`, `new_group(..., backend="gloo")`) and loads NCCL, and gloo/NCCL choose their
  interface themselves (`GLOO_SOCKET_IFNAME`, `NCCL_SOCKET_IFNAME`).
  `VLLM_HOST_IP=127.0.0.1` does **not** move them (tried: still on the public
  address); it only sets the address vLLM's processes use to find each other.
  `GLOO_SOCKET_IFNAME=lo` and `NCCL_SOCKET_IFNAME=lo` in serve.env (passed to the engine) are the knobs
  for that — **not yet tried on a real serve**: set them in a restart window and check `ss -ltnp`.
- `VLLM_MAX_N_SEQUENCES` low (`n=1` is all a chat gateway needs).
- Never `VLLM_SERVER_DEV_MODE=1`, the profiler or `--enable-tokenizer-info-endpoint` in production.
- `VLLM_CACHE_ROOT` owner-only: the compile cache can load executable formats.

## Remote control

The scheduler should live on a machine that is always on; a laptop that sleeps will miss its own
teardown. Keep the keys and schedule there, and drive it over SSH — no daemon, no API to secure:

```bash
export GPUWARDEN_HOST=my-server
./remote.sh view
./remote.sh up
```

## Commands

| command | what it does |
|---|---|
| `gwctl view` | config, cron state, rendered schedule, live pods, balance |
| `gwctl set …` | change config; re-renders cron if installed |
| `gwctl install` / `uninstall` | manage a marker-delimited crontab block (foreign lines preserved) |
| `gwctl up` | create a pod — idempotent, balance-guarded, fails closed on unknown state |
| `gwctl down [--respect-hold]` | terminate everything, then verify; retries; loud failure; the flag [honors a hold](#holding-the-pod-past-the-scheduled-down) |
| `gwctl provision [--apply]` | metal: driver/module drift, stale CDI, driver hold, docker + toolkit |
| `gwctl serve <label> [--replace] [--recreate]` | metal: render compose, start, wait healthy, verify; rolls back on failure |
| `gwctl verify <label> [--url …] [--container …]` | health, engine facts from the startup log, tool-calling acceptance |
| `gwctl render <label> [--target k8s] [--stdout]` | write the compose (or a starting-point Deployment) without running it |
| `gwctl proxy <label> up\|reload\|check\|clients\|down` | metal: nginx with per-client keys in front of the serve; key changes by reload |

## Known limitation

`runpodctl`'s `--env` accepts only a JSON string, so the endpoint key is briefly visible in that
process's argv during pod creation (readable via `ps` on a shared host). Keep the host single-tenant.
The proper fix is to create pods through RunPod's GraphQL API, which this tool already uses for status
and balance.

## Releasing

Releases are cut by [release-please](https://github.com/googleapis/release-please). On every push to
`main` it opens or refreshes a release PR that bumps `version` in `pyproject.toml` (the only place the
number lives — `gpuwarden.__version__` reads it from the installed package) and writes `CHANGELOG.md`.
**Merging that PR is the release**: it creates the `vX.Y.Z` tag and the GitHub release. Nothing is
released until then.

The bump follows the [conventional commit](https://www.conventionalcommits.org/) types since the last tag:

| commit | bump while < 1.0 |
|---|---|
| `fix:` | patch |
| `feat:` | minor |
| commit with the breaking-change marker | minor (major once past 1.0) |
| `docs:`, `chore:`, `ci:`, `test:`, `refactor:` … | none — no release PR on their own |

To force a specific version, put a `Release-As:` footer in the body of a commit that lands on `main`:

```sh
git commit --allow-empty -m "chore: release 1.0.0" -m "Release-As: 1.0.0"
```

The release PR is opened with the workflow token, so CI does not start on it by itself — close and
reopen the PR to run the checks before merging.

## License

MIT — see [LICENSE](LICENSE).
