#!/usr/bin/env bash
# Stand for `gwctl proxy`: a real nginx rendered by gwctl in front of tests/stand/mockvllm.py.
# Needs docker with host networking (Linux, or OrbStack on macOS). Not run by CI.
#   bash tests/stand/stand.sh
# Touches only the docker volume `gwstand` and containers stand-mock / gw-proxy-m / gwstand-runner.
set -uo pipefail
ST=$(cd "$(dirname "$0")" && pwd)
if [ -z "${INNER:-}" ]; then
  # gwctl itself runs in a Linux container and keeps its files on docker's own filesystem (a named
  # volume mounted at its host path), like on the GPU box. Files shared from macOS go stale for a
  # fresh container right after a rename (pread() short read) — a stand artifact, not a Linux one.
  REPO=$(cd "$ST/../.." && pwd)
  docker volume create gwstand >/dev/null
  VOL=$(docker volume inspect -f '{{.Mountpoint}}' gwstand)
  docker run --rm -v gwstand:/v alpine sh -c 'rm -rf /v/*' >/dev/null
  printf 'FROM python:3.12-alpine\nRUN apk add --no-cache bash curl openssl docker-cli docker-cli-compose coreutils\n' \
    | docker build -q -t gwstand-runner - >/dev/null || exit 1
  exec docker run --rm --network host -v /var/run/docker.sock:/var/run/docker.sock \
    -v "$REPO:/src:ro" -v "$ST:/stand:ro" -v "gwstand:$VOL" \
    -e INNER=1 -e R="$VOL/run" -e HOSTST="$ST" gwstand-runner \
    bash -c 'cp -r /src /tmp/gw && pip install -q --root-user-action=ignore /tmp/gw 2>&1 | tail -1; exec bash /stand/stand.sh'
fi
export GPUWARDEN_CONF_DIR=$R/conf
GW() { gwctl "$@"; }
PASS=0; FAIL=0
ok()  { echo "  PASS  $*"; PASS=$((PASS+1)); }
bad() { echo "  FAIL  $*"; FAIL=$((FAIL+1)); }
expect() { local want=$1 got=$2; shift 2; [ "$got" = "$want" ] && ok "$* -> $got" || bad "$* -> $got (want $want)"; }
code() { curl -s -o /dev/null -w '%{http_code}' "$@"; }

cleanup() { docker rm -f stand-mock gw-proxy-m >/dev/null 2>&1; }
cleanup
rm -rf "$R"; mkdir -p "$R/conf" "$R/models/m"
ENGINEKEY=$(openssl rand -hex 24); AGENT=$(openssl rand -hex 24); PROBE=$(openssl rand -hex 24); NEWPROD=$(openssl rand -hex 24)
umask 077
printf 'VLLM_API_KEY=%s\n' "$ENGINEKEY" > "$R/conf/keys.env"
cat > "$R/conf/scheduler.conf" <<EOF
MODELS_DIR=$R/models
MODEL_LABEL=m
KEYS_FILE=$R/conf/keys.env
PROXY_CLIENTS_FILE=$R/conf/clients.keys
LOG_FILE=$R/gw.log
EOF
# prod keeps today's key (the engine's key until the cutover): no client changes anything
printf 'prod %s\ngwctl %s\nagent %s 2\n' "$ENGINEKEY" "$PROBE" "$AGENT" > "$R/conf/clients.keys"
umask 022
serve_env() {  # $1 = extra lines
  cat > "$R/models/m/serve.env" <<EOF
IMAGE=vllm/vllm-openai:mock@sha256:0000
MODEL=org/m
SERVED_NAME=m
TOOL_PARSER=hermes
MAXLEN=4096
$1
EOF
}
mock() {  # $1 host $2 port $3 engine key ("" = keyless, as behind the proxy)
  docker rm -f stand-mock >/dev/null 2>&1
  docker run -d --name stand-mock --network host -e VLLM_API_KEY="$3" \
    -v "$HOSTST/mockvllm.py:/m.py:ro" python:3.12-alpine python -u /m.py "$1" "$2" >/dev/null
  for _ in $(seq 20); do curl -s -o /dev/null "http://127.0.0.1:$2/health" && return; sleep 0.5; done
  echo "mock did not start"; exit 1
}

echo "== 1. staging: engine stays on 0.0.0.0:8000 with its key, proxy tried on 127.0.0.1:8010"
mock 0.0.0.0 8000 "$ENGINEKEY"
serve_env "PROXY_PORT=8010
PROXY_BIND=127.0.0.1"
GW proxy m up > "$R/up1.log" 2>&1; expect 0 $? "gwctl proxy m up (staging)"
grep -q "acceptance PASSED" "$R/up1.log" && ok "tool-calling acceptance through the proxy" || bad "acceptance (see $R/up1.log)"
expect 200 "$(code -H "Authorization: Bearer $ENGINEKEY" http://127.0.0.1:8010/v1/models)" "prod key via proxy"
expect 200 "$(code -H "Authorization: Bearer $ENGINEKEY" http://127.0.0.1:8000/v1/models)" "engine still answers directly (prod untouched)"
GW proxy m down >/dev/null 2>&1; expect "" "$(docker ps -q -f name=gw-proxy-m)" "proxy down removes the container"

echo "== 2. cutover shape: engine 127.0.0.1:8001 WITHOUT a key, proxy 0.0.0.0:8000"
mock 127.0.0.1 8001 ""
serve_env "HOST=127.0.0.1
PORT=8001
PROXY_PORT=8000"
GW proxy m up > "$R/up2.log" 2>&1; expect 0 $? "gwctl proxy m up (cutover)"
P=http://127.0.0.1:8000
expect 200 "$(code $P/health)" "/health, no key"
expect 401 "$(code $P/v1/models)" "/v1/models, no key"
expect 401 "$(code -H 'Authorization: Bearer nope-nope-nope-nope' $P/v1/models)" "/v1/models, wrong key"
expect 200 "$(code -H "Authorization: Bearer $ENGINEKEY" $P/v1/models)" "/v1/models, prod"
expect 200 "$(code -X POST -H "Authorization: Bearer $AGENT" -d '{}' $P/tokenize)" "/tokenize, agent"
expect 401 "$(code -X POST -d '{}' $P/tokenize)" "/tokenize, no key (open in vLLM itself)"
expect 403 "$(code -X POST -d '{}' $P/invocations)" "/invocations, no key (open in vLLM itself)"
expect 403 "$(code -X POST -H "Authorization: Bearer $ENGINEKEY" -d '{}' $P/invocations)" "/invocations, prod"
expect 403 "$(code $P/metrics)" "/metrics via proxy"
expect 200 "$(code http://127.0.0.1:8001/metrics)" "/metrics on loopback for a local scraper"
docker logs stand-mock 2>&1 | grep "GET /v1/models" | grep -vq "auth=none" \
  && bad "a client key reached the engine" || ok "engine never receives a client key (header stripped)"

echo "== 2b. raw path tricks: nginx routes on the normalised uri, forwards the raw one"
M0=$(docker logs stand-mock 2>&1 | grep -c "GET /metrics")
for u in "/metrics/../health" "/metrics/../v1/models" "/v1/../metrics" "/v1/%2e%2e/metrics" "/v1/%2E%2E/metrics" \
         "/v1%2fmodels" "//v1/models" "/v1/models%00" "/tokenize/..%2fmetrics"; do
  expect 400 "$(code --path-as-is -H "Authorization: Bearer $ENGINEKEY" "$P$u")" "--path-as-is $u (prod key)"
done
expect "$M0" "$(docker logs stand-mock 2>&1 | grep -c "GET /metrics")" "engine /metrics hits during the tricks (unchanged = none got through)"
code -H "Authorization: Bearer $ENGINEKEY" $P/health >/dev/null
docker logs stand-mock 2>&1 | grep "GET /health" | tail -1 | grep -q "auth=none" \
  && ok "/health reaches the engine without any key" || bad "/health carried a key"

echo "== 3. SSE streams unbuffered"
T0=$(python3 -c 'import time;print(time.time())')
FIRST=$(curl -sN -X POST -H "Authorization: Bearer $AGENT" -d '{"stream":true,"chunks":6,"gap":0.5}' $P/v1/chat/completions \
  | python3 -c "import sys,time;l=sys.stdin.readline();print(round(time.time()-$T0,2) if l.startswith('data:') else 99)")
python3 -c "import sys;sys.exit(0 if $FIRST < 1.0 else 1)" && ok "first chunk after ${FIRST}s of a 3s stream" || bad "first chunk after ${FIRST}s (buffered or no data)"

echo "== 4. agent cap = 2: 4 parallel streams"
for i in 1 2 3 4; do curl -s -o /dev/null -w '%{http_code}\n' -X POST -H "Authorization: Bearer $AGENT" \
  -d '{"stream":true,"chunks":4,"gap":0.5}' $P/v1/chat/completions > "$R/cap$i" & done
sleep 0.4; expect 200 "$(code -X POST -H "Authorization: Bearer $ENGINEKEY" -d '{}' $P/v1/chat/completions)" "prod while agent is capped"
wait; expect "2x200 2x429" "$(cat $R/cap? | sort | uniq -c | awk '{printf "%sx%s ",$1,$2}' | sed 's/ $//')" "agent x4"

echo "== 5. revoke agent + rotate prod with a stream in flight"
curl -sN -X POST -H "Authorization: Bearer $AGENT" -d '{"stream":true,"chunks":8,"gap":0.5}' $P/v1/chat/completions > "$R/inflight" &
SP=$!; sleep 1
umask 077; printf 'prod %s\nprod-new %s\ngwctl %s\n' "$ENGINEKEY" "$NEWPROD" "$PROBE" > "$R/conf/clients.keys"; umask 022
GW proxy m reload > "$R/reload.log" 2>&1; expect 0 $? "gwctl proxy m reload"
expect 401 "$(code -H "Authorization: Bearer $AGENT" $P/v1/models)" "agent right after reload"
expect 200 "$(code -H "Authorization: Bearer $NEWPROD" $P/v1/models)" "new prod key right after reload"
expect 200 "$(code -H "Authorization: Bearer $ENGINEKEY" $P/v1/models)" "old prod key still on (overlap window)"
wait $SP; expect 8 "$(grep -c '^data:' $R/inflight)" "chunks of the stream started before reload"
docker logs stand-mock 2>&1 | grep -c "^mock" >/dev/null
umask 077; printf 'prod-new %s\ngwctl %s\n' "$NEWPROD" "$PROBE" > "$R/conf/clients.keys"; umask 022
GW proxy m reload > /dev/null 2>&1
expect 401 "$(code -H "Authorization: Bearer $ENGINEKEY" $P/v1/models)" "old prod key after the overlap is closed"
expect 200 "$(code -H "Authorization: Bearer $NEWPROD" $P/v1/models)" "new prod key"

echo "== 6. guards"
cp "$R/conf/clients.keys" "$R/clients.case"
printf 'twin %s\n' "$(echo "$NEWPROD" | tr a-f A-F)" >> "$R/conf/clients.keys"
GW proxy m reload > "$R/case.log" 2>&1; expect 1 $? "reload with a key differing only in case"
cp "$R/clients.case" "$R/conf/clients.keys"
chmod 644 "$R/conf/clients.keys"
GW proxy m reload > "$R/perm.log" 2>&1; expect 1 $? "reload with a world-readable clients file"
grep -q "chmod 600" "$R/perm.log" && ok "...names the fix" || bad "perm message"
chmod 600 "$R/conf/clients.keys"
cp "$R/conf/clients.keys" "$R/clients.bak"
printf 'prod-new "%s\n' "$NEWPROD" >> "$R/conf/clients.keys"
GW proxy m reload > "$R/bad.log" 2>&1; expect 1 $? "reload with a malformed line"
expect 200 "$(code -H "Authorization: Bearer $NEWPROD" $P/v1/models)" "...proxy keeps serving the last good keys"
cp "$R/clients.bak" "$R/conf/clients.keys"
serve_env "HOST=nohost.invalid
PORT=8001
PROXY_PORT=8000
PROXY_BIND=127.0.0.1"
GW proxy m reload > "$R/ngt.log" 2>&1; expect 1 $? "reload whose nginx -t fails (unresolvable upstream)"
grep -q "previous files restored" "$R/ngt.log" && ok "...previous files restored" || bad "restore message (see $R/ngt.log)"
grep -q "server 127.0.0.1:8001;" "$R/models/m/proxy/nginx.conf" && ok "...nginx.conf on disk is the last good one" || bad "nginx.conf not restored"
expect 200 "$(code -H "Authorization: Bearer $NEWPROD" $P/v1/models)" "...and the proxy still serves"
serve_env "HOST=0.0.0.0
PORT=8001
PROXY_PORT=8000"
GW proxy m check > "$R/pub.log" 2>&1; expect 1 $? "public engine next to public proxy is refused"

echo "== 7. no key in logs or rendered non-secret files"
LEAK=0
for k in "$ENGINEKEY" "$AGENT" "$PROBE" "$NEWPROD"; do
  docker logs gw-proxy-m 2>&1 | grep -qF "$k" && LEAK=1
  grep -qF "$k" "$R/models/m/proxy/nginx.conf" "$R/models/m/proxy/compose.yaml" "$R"/*.log "$R/gw.log" && LEAK=1
done
expect 0 $LEAK "keys found in nginx logs / nginx.conf / compose.yaml / gwctl logs"
expect "600 700" "$(stat -c '%a' "$R/conf/proxy/m/clients.map" "$R/conf/proxy/m" | xargs)" "secret file modes"
[ -e "$R/conf/proxy/m/upstream-auth.conf" ] && bad "an internal key file exists" || ok "no internal key anywhere (engine is keyless)"
docker logs gw-proxy-m 2>&1 | grep -m2 "client=" | sed 's/^/        /'

GW proxy m clients 2>&1 | sed 's/^/        /'
docker rm -f stand-mock gw-proxy-m >/dev/null 2>&1
echo "== RESULT: $PASS passed, $FAIL failed"
[ $FAIL -eq 0 ]
