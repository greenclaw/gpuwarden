#!/usr/bin/env bash
# shellcheck disable=SC1090  # sources the user's serve.env, path known only at runtime
# cloud.sh — RunPod backend for gpuwarden: serve a model from its serve.env on a rented GPU pod.
#
#   cloud.sh up <label> [--gpu "NVIDIA RTX PRO 5000 Blackwell"] [--cloud COMMUNITY]
#     GW_GPU_FALLBACKS="<gpu id>|<cloud>;..." — other cards to try when the first has no capacity
#   cloud.sh status                 # pods + uptime + $/h + spent + account balance
#   cloud.sh down <podId|--all>     # terminate + report final cost
#
# Normally invoked by `gwctl`, which supplies the environment. Standalone use needs:
#   MODELS_DIR      dir containing <label>/serve.env          (required)
#   RUNPOD_API_KEY  RunPod account API key                    (required)
#   VLLM_POD_KEY    bearer the pod endpoint will demand       (required, must be non-empty)
#   WARMUP_CMD      optional post-health hook; receives BASE_URL / SERVED_MODEL / LABEL in its env
#
# Talks to RunPod's HTTP API only — it never touches a local Docker daemon, so it is safe to run
# inside a container without a socket mount.
set -euo pipefail

: "${RUNPOD_API_KEY:?set RUNPOD_API_KEY (gwctl loads it from its keys file)}"
export RUNPOD_NO_UPDATE_CHECK=1   # runpodctl v3: no "new release" notice in output we parse

gql() {  # gql '<query>' — key via stdin header, never argv
  printf "Authorization: Bearer %s\nContent-Type: application/json\n" "$RUNPOD_API_KEY" |
    curl -s -m 20 -H @- -X POST https://api.runpod.io/graphql -d "{\"query\":\"$1\"}"
}

balance() {
  gql '{ myself { clientBalance currentSpendPerHr } }' | python3 -c '
import sys, json
d = json.load(sys.stdin)["data"]["myself"]
print("balance $%.2f | spend $%s/h" % (d["clientBalance"], d["currentSpendPerHr"]))'
}

case "${1:-}" in
  up)
    LABEL="${2:?usage: cloud.sh up <label>}"; shift 2
    GPU="NVIDIA RTX PRO 5000 Blackwell"; CLOUD="COMMUNITY"
    while [ $# -gt 0 ]; do case "$1" in
      --gpu) GPU="$2"; shift 2;; --cloud) CLOUD="$2"; shift 2;;
      *) echo "unknown flag $1" >&2; exit 1;; esac; done
    : "${MODELS_DIR:?set MODELS_DIR to the directory holding <label>/serve.env}"
    ENVF="$MODELS_DIR/$LABEL/serve.env"
    [ -f "$ENVF" ] || { echo "no $ENVF — see examples/serve.env.example" >&2; exit 1; }
    set -a; . "$ENVF"; set +a

    REASON_ARG=""; [ -n "${REASONING_PARSER:-}" ] && [ "$REASONING_PARSER" != "none" ] && REASON_ARG="--reasoning-parser $REASONING_PARSER"
    # Pin the weights to a commit when serve.env carries REVISION, else HF 'main' floats.
    REV_ARG=""; [ -n "${REVISION:-}" ] && REV_ARG="--revision $REVISION"
    ARGS="--model ${MODEL:?serve.env must set MODEL} $REV_ARG \
--served-model-name ${SERVED_NAME:?serve.env must set SERVED_NAME} --trust-remote-code \
--enable-auto-tool-choice --tool-call-parser ${TOOL_PARSER:?serve.env must set TOOL_PARSER} $REASON_ARG \
--enable-prefix-caching --max-model-len ${MAXLEN:?serve.env must set MAXLEN} ${EXTRA_ARGS:-}"

    # Fail closed: `set -u` catches UNSET but not EMPTY. An empty key would serve the model on a
    # public proxy URL with NO bearer — a world-reachable LLM endpoint on your account.
    [ -n "${VLLM_POD_KEY:-}" ] || {
      echo "[cloud] FATAL: VLLM_POD_KEY is empty — refusing to create an unauthenticated public endpoint" >&2
      exit 1; }
    # Redact via a literal-match pattern FILE: keeps the key out of grep's argv (visible in ps on a
    # shared host) and out of BRE interpretation (a key containing [ or * would mis-match or error).
    PATFILE=$(mktemp); chmod 600 "$PATFILE"; ERRF=$(mktemp); trap 'rm -f "$PATFILE" "$ERRF"' EXIT
    printf '%s\n' "$VLLM_POD_KEY" > "$PATFILE"

    # No provider-side auto-terminate any more: RunPod REST v2 has no such field and runpodctl dropped
    # --terminate-after (REST v1 retired 2026-11-15). Teardown rests on `gwctl down` + the late sweep.
    # GW_GPU_FALLBACKS: extra "<gpu id>|<cloud>" choices, ';'-separated, tried in order after --gpu/--cloud
    # when that card has no capacity (cloud may be omitted = same cloud). Every round of the retry loop walks
    # the whole list; the sleep is between rounds. Unset = only --gpu/--cloud, exactly as before.
    OPTIONS=("$GPU|$CLOUD")
    if [ -n "${GW_GPU_FALLBACKS:-}" ]; then
      IFS=';' read -r -a _fb <<< "$GW_GPU_FALLBACKS"
      for o in "${_fb[@]}"; do
        o="${o#"${o%%[![:space:]]*}"}"; o="${o%"${o##*[![:space:]]}"}"   # trim spaces around an entry
        [ -n "$o" ] || continue
        case "$o" in *"|"*) OPTIONS+=("$o");; *) OPTIONS+=("$o|$CLOUD");; esac
      done
    fi
    echo "[cloud] creating pod: $LABEL on '$GPU' ($CLOUD)$([ ${#OPTIONS[@]} -gt 1 ] && echo ", ${#OPTIONS[@]} GPU choices")"
    # KNOWN LIMITATION: runpodctl's --env takes only a JSON string, so the endpoint key is unavoidably
    # in runpodctl's argv for the duration of the create call (readable via ps on a shared host).
    # Keep hosts single-tenant; the proper fix is to create pods through the GraphQL API (see gql()).

    # A capacity miss ("no longer any instances available") is common on COMMUNITY and transient, so the
    # create is retried; the window is GW_CREATE_ATTEMPTS x GW_CREATE_RETRY_SLEEP (gwctl widens its
    # timeout to match, see up_timeout in cli.py). `rc` is captured explicitly: under `set -e` a failed runpodctl used to kill the
    # script before its output was printed, leaving the caller a bare "rc=1".
    ATTEMPTS="${GW_CREATE_ATTEMPTS:-3}"; PID=""
    for attempt in $(seq 1 "$ATTEMPTS"); do
     for opt in "${OPTIONS[@]}"; do
      GPU="${opt%%|*}"; CLOUD="${opt#*|}"
      RAW=$(runpodctl pod create --name "gw-$LABEL" --gpu-id "$GPU" --cloud-type "$CLOUD" \
        --image "${IMAGE:?serve.env must set IMAGE (pin it by digest)}" ${MIN_CUDA:+--min-cuda-version "$MIN_CUDA"} \
        --container-disk-in-gb "${DISK_GB:-80}" \
        --ports "8000/http" \
        --env "{\"VLLM_API_KEY\":\"$VLLM_POD_KEY\"}" --docker-args "$ARGS" 2>"$ERRF") && rc=0 || rc=$?
      # RAW is never printed: the id is parsed from it, and only the redacted copy (OUT) is shown. Redacting
      # first dropped the VLLM_API_KEY line of v3's multi-line JSON and left invalid JSON — no id.
      OUT=$(printf '%s\n' "$RAW" | grep -vF -f "$PATFILE" || true)
      # stderr is kept apart: runpodctl v3 prints notices/warnings there, and mixed into the success JSON
      # they broke the id parse below (a created, billing pod reported as unparseable).
      ALL="$(grep -vF -f "$PATFILE" "$ERRF" || true)"$'\n'"$OUT"

      PID=$(printf '%s' "$RAW" | python3 -c 'import sys,json
try: print(json.load(sys.stdin).get("id",""))
except Exception: print("")' || true)
      [ -n "$PID" ] && { echo "[cloud] created on '$GPU' ($CLOUD)"; break 2; }
      # Distinguish "create failed" from "created but I cannot parse the id" — the latter means a pod
      # may be BILLING with no id recorded anywhere, which must never look like a plain failure and
      # must never be retried (a second create would bill twice).
      if printf '%s' "$ALL" | grep -qiE '"id"|created|create_uncertain|pod .* started'; then
        echo "[cloud] URGENT: pod may have been CREATED but its id could not be parsed." >&2
        echo "[cloud] Check the RunPod console NOW and terminate it manually. Raw output:" >&2
        printf '%s\n' "$ALL" | head -10 >&2
        exit 1
      fi
      echo "[cloud] pod create failed on '$GPU' ($CLOUD) (attempt $attempt/$ATTEMPTS, runpodctl rc=$rc):" >&2
      printf '%s\n' "$ALL" | head -10 >&2
     done
      [ "$attempt" -lt "$ATTEMPTS" ] && sleep "${GW_CREATE_RETRY_SLEEP:-60}"
    done
    [ -n "$PID" ] || exit 1

    BASE="https://${PID}-8000.proxy.runpod.net"
    echo "[cloud] pod $PID | $BASE/v1"
    echo "[cloud] waiting for health (image pull + weights + compile: 10-25 min on community)..."
    for _ in $(seq 1 120); do
      code=$(curl -s -m 8 -o /dev/null -w "%{http_code}" "$BASE/health" || true)
      [ "$code" = "200" ] && {
        if [ -n "${WARMUP_CMD:-}" ]; then
          echo "[cloud] HEALTHY — running warmup hook..."
          # The hook is what points consumers at the new pod (e.g. writes base_url to a DB).
          # A transient failure here must not strand a healthy pod nobody knows about, so retry;
          # with GW_WARMUP_STRICT=1 a hook that still fails tears the pod down — a healthy
          # endpoint that nothing points at only burns money.
          warm_ok=0
          for _try in 1 2 3; do
            if BASE_URL="$BASE/v1" SERVED_MODEL="$SERVED_NAME" LABEL="$LABEL" \
                 VLLM_API_KEY="$VLLM_POD_KEY" bash -c "$WARMUP_CMD"; then
              warm_ok=1; break
            fi
            echo "[cloud] warmup hook failed (attempt $_try/3)" >&2
            [ "$_try" -lt 3 ] && sleep 20
          done
          if [ "$warm_ok" -ne 1 ]; then
            if [ "${GW_WARMUP_STRICT:-0}" = "1" ]; then
              echo "[cloud] FATAL: warmup hook failed 3/3 and GW_WARMUP_STRICT=1 — tearing the pod down." >&2
              if runpodctl pod delete "$PID"; then echo "[cloud] terminated $PID" >&2
              else echo "[cloud] URGENT: FAILED to terminate $PID — it is STILL BILLING, run: cloud.sh down $PID" >&2; fi
              exit 3
            fi
            echo "[cloud] WARNING: warmup hook failed — first request will carry the cold-start spike"
          fi
        else
          echo "[cloud] HEALTHY (no WARMUP_CMD set — the first request will be slow)"
        fi
        echo "[cloud] READY: $BASE/v1"
        exit 0
      }
      sleep 20
    done
    echo "[cloud] health timeout after ~40min — pod $PID never became healthy." >&2
    if [ "${GW_ON_HEALTH_TIMEOUT:-keep}" = "terminate" ]; then
      echo "[cloud] GW_ON_HEALTH_TIMEOUT=terminate — tearing the pod down instead of leaving it billing." >&2
      if runpodctl pod delete "$PID"; then echo "[cloud] terminated $PID" >&2
      else echo "[cloud] URGENT: FAILED to terminate $PID — it is STILL BILLING, run: cloud.sh down $PID" >&2; fi
    else
      echo "[cloud] THE POD IS STILL RUNNING AND BILLING." >&2
      echo "[cloud] terminate it with: cloud.sh down $PID" >&2
    fi
    exit 2
    ;;
  status)
    runpodctl pod list -o json 2>/dev/null | python3 -c '
import sys, json
pods = json.load(sys.stdin)
pods = pods if isinstance(pods, list) else pods.get("pods", [])
for p in pods:
    up = p.get("uptimeSeconds") or 0     # runpodctl v3 (REST v2) list shape
    cost = p.get("costPerHr") or 0
    print(p.get("id"), "|", p.get("name"), "|", p.get("desiredStatus"),
          "| $%s/h" % cost, "| up %dh%02dm" % (up // 3600, up % 3600 // 60),
          "| spent ~$%.2f" % (up / 3600 * cost))
if not pods:
    print("no pods")'
    balance
    ;;
  down)
    TARGET="${2:?usage: cloud.sh down <podId|--all>}"
    rc=0
    if [ "$TARGET" = "--all" ]; then
      ids=$(runpodctl pod list -o json | python3 -c '
import sys, json
pods = json.load(sys.stdin)
pods = pods if isinstance(pods, list) else pods.get("pods", [])
[print(p["id"]) for p in pods]')
      # Attempt EVERY pod: one stuck delete must not leave the rest billing (`set -e` would abort).
      for id in $ids; do
        if runpodctl pod delete "$id"; then echo "[cloud] terminated $id"
        else echo "[cloud] FAILED to terminate $id" >&2; rc=1; fi
      done
    else
      runpodctl pod delete "$TARGET" && echo "[cloud] terminated $TARGET" || { echo "[cloud] FAILED to terminate $TARGET" >&2; rc=1; }
    fi
    balance
    exit $rc
    ;;
  *) sed -n '2,13p' "$0"; exit 1;;
esac
