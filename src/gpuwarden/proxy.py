"""gwctl proxy — nginx in front of a metal vLLM serve: one key per client, revocable by a reload.

Why it exists: vLLM hashes its --api-key list once, at startup, so every key added or revoked is a
cold start (minutes of a dead endpoint). And its key covers only /v1, /v2 and /inference —
/invocations runs the same inference without one, /tokenize too. With PROXY_PORT in serve.env:

  * vLLM binds HOST=127.0.0.1:PORT with NO key: nginx is the only authentication;
  * nginx listens on PROXY_BIND:PROXY_PORT and maps each client's bearer to a name from
    PROXY_CLIENTS_FILE, then strips the header. No/unknown key -> 401 on every API path, any other
    path -> 403, a request line that normalises differently -> 400. A client may carry a
    concurrency cap (over it -> 429);
  * a key change is `gwctl proxy <label> reload`: re-render, `nginx -t`, `nginx -s reload`. Requests
    in flight finish on the old workers; the engine never restarts.

    gwctl proxy <label> up        # render + start (idempotent) + check through the proxy
    gwctl proxy <label> reload    # clients file changed -> new key map, tested, then reloaded
    gwctl proxy <label> check     # 200/401/403 matrix (+ acceptance if a `gwctl` client exists)
    gwctl proxy <label> clients   # names, caps, key fingerprints — never the keys
    gwctl proxy <label> down

Clients file (0600, never in a repo): one client per line, `name key [max_concurrent]`.
A client named `gwctl` is the key `check` uses for the full acceptance through the proxy.

Staging (PROXY_BIND loopback, engine still on HOST=0.0.0.0 with its own key): nginx checks the
client key and passes the header through unchanged, so only a client holding the engine's current
key gets past vLLM — `check` runs the acceptance with that key.

Boundary: metal compose only (k8s and RunPod sit behind an ingress / the platform). Scope is
per-client keys, a path allowlist, per-client concurrency and reloads — no TLS, external auth, rate
limiting or caching; needing those is the point to move to a real ingress.
"""
import contextlib
import fcntl
import hashlib
import ipaddress
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Google's Docker Hub mirror: same digest as docker.io/library/nginx:1.28-alpine, faster and
# more reliable from some networks than Docker Hub itself. Override with PROXY_IMAGE.
DEFAULT_IMAGE = ("mirror.gcr.io/library/nginx:1.28-alpine@sha256:"
                 "a8b39bd9cf0f83869a2162827a0caf6137ddf759d50a171451b335cecc87d236")
NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
# Words nginx reads as directives inside a map block: a client named so breaks the cap maps.
RESERVED_NAMES = {"default", "include", "hostnames", "volatile"}
# Same allowlist as vLLM keys elsewhere in gwctl. It also keeps a key from breaking out of the
# quoted nginx map entry (no quotes, spaces, semicolons, braces, $ or backslashes).
KEY_CHARS = r"[A-Za-z0-9._~+/=][A-Za-z0-9._~+/=-]"
CLIENT_KEY_RE = re.compile(KEY_CHARS + r"{31,255}")     # map matching ignores case: keep it long
API_PATHS = r"^/(v1/|tokenize$|detokenize$)"   # /tokenize: gateways count tokens with it
# nginx routes on the normalised $uri, but proxy_pass without a URI forwards the RAW request
# line: `/metrics/../v1/models` matches the API location and reaches vLLM's /metrics. Anything
# that normalises differently from what it says is refused before routing.
RAW_PATH_TRICKS = r"(\.\.|%2e|%2f|%5c|%00|\\\\|//)"


# ---------- serve.env -> proxy settings (pure) ----------

def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def connect_host(host: str) -> str:
    """Where a local client reaches a server bound to `host` (a wildcard means loopback)."""
    return {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)


def hostport(host: str, port) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def listen_spec(e: dict) -> str:
    """nginx `listen` for PROXY_BIND:PROXY_PORT. `::` alone would be IPv6-only in nginx."""
    bind, pport = e.get("PROXY_BIND", "0.0.0.0"), e["PROXY_PORT"]
    if bind == "0.0.0.0":
        return pport
    if bind == "::":
        return f"[::]:{pport} ipv6only=off"
    return hostport(bind, pport)


def mask(text: str) -> str:
    """nginx errors quote map entries (`conflicting parameter "bearer <key>"`): never log a key."""
    return re.sub(r"(?i)(bearer\s+)[^\s\"';]+", r"\1***", text or "")


def enabled(e: dict) -> bool:
    return bool(e.get("PROXY_PORT"))


def keyless(e: dict) -> bool:
    """The engine runs with no key: only on loopback, only behind the proxy."""
    return enabled(e) and is_loopback(e.get("HOST", "0.0.0.0"))


def check_env(e: dict) -> list:
    """Configs that would defeat the proxy or fail to start — refused before anything runs."""
    if not enabled(e):
        return []
    errs = []
    host = e.get("HOST", "0.0.0.0")
    port, pport = e.get("PORT", "8000"), e["PROXY_PORT"]
    bind = e.get("PROXY_BIND", "0.0.0.0")
    for k, v in (("PORT", port), ("PROXY_PORT", pport)):
        if not v.isdigit() or not 0 < int(v) < 65536:
            errs.append(f"{k}={v} is not a TCP port")
    if port == pport:     # 0.0.0.0 covers loopback too: same port = one of them fails to bind
        errs.append(f"PORT and PROXY_PORT are both {port}: vLLM and nginx cannot share it")
    # vLLM on a public address next to a public proxy: every client could walk around the proxy
    # (and /invocations needs no key at all). A loopback-only proxy is the staging shape — allowed.
    if not is_loopback(host) and not is_loopback(bind):
        errs.append(f"HOST={host} exposes vLLM next to the proxy — set HOST=127.0.0.1 "
                    "(or PROXY_BIND=127.0.0.1 to stage the proxy before the cutover)")
    if not (e.get("PROXY_TIMEOUT", "3600")).isdigit():
        errs.append("PROXY_TIMEOUT must be seconds")
    return errs


def container(e: dict) -> str:
    return e.get("PROXY_CONTAINER_NAME") or f"gw-proxy-{e['_label']}"


def project(e: dict) -> str:
    return "gw-proxy-" + re.sub(r"[^a-z0-9_-]", "", e["_label"].lower())


def base_url(e: dict) -> str:
    return "http://" + hostport(connect_host(e.get("PROXY_BIND", "0.0.0.0")), e["PROXY_PORT"])


# ---------- clients file (pure parse, then the file checks) ----------

def parse_clients(text: str) -> list:
    """-> [{"name", "key", "limit"}]. Raises ValueError naming the line — a typo must not
    silently drop a client (that is a revocation nobody asked for)."""
    out, names, keys = [], set(), set()
    for n, raw in enumerate(text.splitlines(), 1):
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) not in (2, 3):
            raise ValueError(f"line {n}: want `name key [max_concurrent]`")
        name, key = parts[0], parts[1]
        if not NAME_RE.fullmatch(name):
            # never echo it: with the columns swapped, the "name" is the key
            raise ValueError(f"line {n}: bad client name — want a-z 0-9 _ -, up to 32 chars, "
                             "first column (`name key [max_concurrent]`)")
        if name in RESERVED_NAMES:
            raise ValueError(f"line {n}: client name {name!r} is an nginx map keyword")
        if not CLIENT_KEY_RE.fullmatch(key):
            raise ValueError(f"line {n} ({name}): key must be 32-256 chars of [A-Za-z0-9._~+/=-], "
                             "not starting with '-'")
        limit = None
        if len(parts) == 3:
            if not parts[2].isdigit() or int(parts[2]) < 1:
                raise ValueError(f"line {n} ({name}): max_concurrent must be a positive integer")
            limit = int(parts[2])
        if name in names:
            raise ValueError(f"line {n}: client {name!r} listed twice")
        if key.lower() in keys:   # nginx map matching ignores case
            raise ValueError(f"line {n} ({name}): key already used by another client "
                             "(keys are compared case-insensitively)")
        names.add(name)
        keys.add(key.lower())
        out.append({"name": name, "key": key, "limit": limit})
    if not out:
        raise ValueError("no clients — the proxy would refuse everyone")
    return out


def fingerprint(key: str) -> str:
    return "sha256:" + hashlib.sha256(key.encode()).hexdigest()[:12]


def clients_path(c: dict) -> Path:
    return Path(os.path.expanduser(c.get("PROXY_CLIENTS_FILE", "~/.config/gpuwarden/clients.keys")))


def load_clients(c: dict) -> list:
    p = clients_path(c)
    if not p.is_file():
        sys.exit(f"proxy: no clients file {p} — one line per client: `name key [max_concurrent]`")
    mode = stat.S_IMODE(p.stat().st_mode)
    if mode & 0o077:
        sys.exit(f"proxy: {p} is mode {mode:o} — keys must not be readable by others (chmod 600)")
    try:
        return parse_clients(p.read_text())
    except ValueError as ex:
        sys.exit(f"proxy: {p}: {ex}")


# ---------- renderers (pure) ----------

def render_map(clients: list) -> str:
    lines = ["# rendered by gwctl from PROXY_CLIENTS_FILE — regenerate, don't hand-edit"]
    lines += [f'"Bearer {cl["key"]}" {cl["name"]};' for cl in clients]
    return "\n".join(lines) + "\n"


def _headers(indent: str) -> str:
    # Any proxy_set_header in a block drops the inherited ones, so every location sets all of them.
    # Connection "" keeps upstream keepalive working.
    return "".join(f"{indent}{h}\n" for h in (
        'proxy_set_header Connection "";',
        "proxy_set_header Host $host;",
        "proxy_set_header X-Forwarded-For $remote_addr;",
        # vLLM takes the request id from the client otherwise: two clients could collide
        "proxy_set_header X-Request-Id $request_id;"))


def render_nginx(e: dict, clients: list) -> str:
    port = e.get("PORT", "8000")
    listen = listen_spec(e)
    upstream = hostport(connect_host(e.get("HOST", "0.0.0.0")), port)
    timeout = e.get("PROXY_TIMEOUT", "3600")
    # The engine has no key behind the proxy: the client's header stops here. Staging only (engine
    # still public with its own key): passed through, so vLLM's own check still applies.
    auth = ('            proxy_set_header Authorization "";   # nginx is the only auth\n'
            if keyless(e) else
            "            # staging: Authorization passes through — the engine still checks its key\n")
    limits = sorted({cl["limit"] for cl in clients if cl["limit"]})
    zones, conns = "", ""
    for lim in limits:
        members = "".join(f"        {cl['name']} {cl['name']};\n"
                          for cl in clients if cl["limit"] == lim)
        zones += (f"    map $gw_client $gw_cap_{lim} {{\n        default \"\";\n{members}    }}\n"
                  f"    limit_conn_zone $gw_cap_{lim} zone=gw_cap_{lim}:1m;\n")
        conns += f"            limit_conn gw_cap_{lim} {lim};\n"
    return f"""# rendered by `gwctl proxy {e['_label']}` from serve.env + PROXY_CLIENTS_FILE — regenerate, don't hand-edit
worker_processes auto;
error_log stderr warn;
pid /tmp/nginx.pid;

events {{
    worker_connections 4096;
}}

http {{
    server_tokens off;
    default_type application/json;
    # Map keys are "Bearer <key>" — up to 263 chars. The default bucket (64 on most CPUs) cannot
    # hold a single 32-byte hex key, and nginx then refuses to START, not just to reload.
    map_hash_bucket_size 512;
    map_hash_max_size 4096;
    # Who is calling: "Bearer <key>" -> client name; unknown or missing -> "".
    map $http_authorization $gw_client {{
        default "";
        include /etc/nginx/gw-secrets/clients.map;
    }}
{zones}
    # The access log names the client, never the key; request bodies are not logged.
    log_format gw '$time_iso8601 $remote_addr client=$gw_client "$request_method $uri" '
                  '$status $body_bytes_sent rt=$request_time urt=$upstream_response_time';
    access_log /dev/stdout gw;

    upstream gw_vllm {{
        server {upstream};
        keepalive 64;
    }}

    server {{
        listen {listen};

        client_max_body_size 64m;          # a 262k-token prompt is megabytes of JSON
        client_body_buffer_size 1m;
        proxy_http_version 1.1;
        proxy_buffering off;               # SSE reaches the client token by token
        proxy_request_buffering off;
        proxy_cache off;
        gzip off;
        proxy_connect_timeout 5s;
        proxy_send_timeout {timeout}s;     # generations run for minutes
        proxy_read_timeout {timeout}s;
        send_timeout {timeout}s;

        if ($request_uri ~* "{RAW_PATH_TRICKS}") {{
            return 400;
        }}

        location = /health {{
{_headers('            ')}            proxy_set_header Authorization "";
            proxy_pass http://gw_vllm/health;   # a fixed URI: never the raw request line
        }}

        location ~ {API_PATHS} {{
            if ($gw_client = "") {{
                return 401 '{{"error":{{"message":"invalid or missing API key","type":"invalid_request_error","code":401}}}}';
            }}
{conns}            limit_conn_status 429;
{_headers('            ')}{auth}            proxy_pass http://gw_vllm;
        }}

        # /invocations, /v2, /inference, /metrics, /docs, ... — not through the proxy
        location / {{
            return 403;
        }}
    }}
}}
"""


def render_compose(e: dict, proxy_dir: Path, secrets_dir: Path) -> str:
    # Directories, not files, are mounted: a re-render replaces files by rename, and a single-file
    # bind mount would keep showing the container the old inode.
    return f"""# rendered by `gwctl proxy {e['_label']}` — regenerate, don't hand-edit
services:
  proxy:
    image: {e.get('PROXY_IMAGE', DEFAULT_IMAGE)}
    container_name: {container(e)}
    restart: unless-stopped
    network_mode: host                 # like vLLM: ufw keeps filtering (published ports bypass it)
    entrypoint: ["nginx"]
    command: ["-c", "/etc/nginx/gw/nginx.conf", "-g", "daemon off;"]
    volumes:
      - {proxy_dir}:/etc/nginx/gw:ro
      - {secrets_dir}:/etc/nginx/gw-secrets:ro
    cap_drop: [ALL]
    cap_add: [CHOWN, SETUID, SETGID, DAC_OVERRIDE]   # master reads the 0600 key files, drops to nginx
    security_opt: ["no-new-privileges:true"]
"""


# ---------- files on disk ----------

def paths(c: dict, e: dict) -> tuple:
    from .cli import CONF_DIR
    proxy_dir = e["_path"].with_name("proxy")
    secrets_dir = CONF_DIR / "proxy" / e["_label"]
    return proxy_dir, secrets_dir


def _write(path: Path, text: str, mode: int) -> None:
    """Atomic: a reader (nginx -t, a reload) sees the old file or the new one, never half."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def lock(c: dict, e: dict, wait: int = 120):
    """One proxy change at a time per label: two reloads (or serve + reload) would otherwise
    restore each other's files."""
    _, secrets_dir = paths(c, e)
    secrets_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(secrets_dir, 0o700)
    fd = os.open(secrets_dir / ".lock", os.O_WRONLY | os.O_CREAT, 0o600)
    try:
        for _ in range(wait):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(1)
        else:
            sys.exit(f"proxy: another gwctl proxy change for '{e['_label']}' holds the lock")
        yield
    finally:
        os.close(fd)


def write_all(c: dict, e: dict, clients: list) -> dict:
    """Render every file; return {path: previous text or None} so a failed test can put it back."""
    proxy_dir, secrets_dir = paths(c, e)
    proxy_dir.mkdir(parents=True, exist_ok=True)
    secrets_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(secrets_dir, 0o700)
    files = {
        proxy_dir / "nginx.conf": (render_nginx(e, clients), 0o644),
        proxy_dir / "compose.yaml": (render_compose(e, proxy_dir, secrets_dir), 0o644),
        secrets_dir / "clients.map": (render_map(clients), 0o600),
    }
    prev = {}
    for p, (text, mode) in files.items():
        prev[p] = p.read_text() if p.exists() else None
        _write(p, text, mode)
    stale = secrets_dir / "upstream-auth.conf"   # an internal key from an earlier gwctl: gone
    if stale.exists():
        prev[stale] = stale.read_text()
        stale.unlink()
    return prev


def restore(prev: dict) -> None:
    for p, text in prev.items():
        if text is None:
            p.unlink(missing_ok=True)
        else:
            _write(p, text, 0o600 if p.parent.name != "proxy" else 0o644)


# ---------- docker + http ----------

def _docker(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True)


def running(e: dict) -> bool:
    r = _docker("inspect", "-f", "{{.State.Running}}", container(e))
    return r.returncode == 0 and r.stdout.strip() == "true"


def current_listen(e: dict):
    """The `listen` of the config the proxy was last rendered with (None if never rendered)."""
    conf = e["_path"].with_name("proxy") / "nginx.conf"
    if not conf.exists():
        return None
    m = re.search(r"^\s*listen (.+);$", conf.read_text(), re.M)
    return m.group(1) if m else None


def test_config(c: dict, e: dict) -> subprocess.CompletedProcess:
    """`nginx -t` of the rendered files in a throwaway container of the configured image —
    before anything running is recreated or reloaded."""
    proxy_dir, secrets_dir = paths(c, e)
    return _docker("run", "--rm", "--network", "none", "--entrypoint", "nginx",
                   "-v", f"{proxy_dir}:/etc/nginx/gw:ro", "-v", f"{secrets_dir}:/etc/nginx/gw-secrets:ro",
                   e.get("PROXY_IMAGE", DEFAULT_IMAGE), "-t", "-c", "/etc/nginx/gw/nginx.conf")


def _http(method: str, url: str, key: str = "") -> int:
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, method=method, data=b"{}" if method == "POST" else None,
                                 headers={"Content-Type": "application/json"})
    if key:
        req.add_header("Authorization", f"Bearer {key}")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as ex:
        return ex.code
    except OSError:
        return 0


# The boundary the proxy promises, as (method, path, auth, want).
MATRIX = [
    ("GET", "/health", None, 200),
    ("GET", "/v1/models", None, 401),
    ("GET", "/v1/models", "bad", 401),
    ("POST", "/tokenize", None, 401),
    ("POST", "/invocations", None, 403),
    ("GET", "/metrics", None, 403),
    ("GET", "/v1/%2e%2e/metrics", None, 400),
]


def probe_key(e: dict, clients: list, engine_key=None):
    """The key `check` runs the full acceptance with. Behind the proxy: the `gwctl` client. In
    staging the engine still checks its own key, so only a client holding it can get through."""
    if keyless(e):
        return next((cl["key"] for cl in clients if cl["name"] == "gwctl"), None)
    return engine_key if engine_key and any(cl["key"] == engine_key for cl in clients) else None


def check(c: dict, e: dict, clients=None, engine_key=None) -> int:
    from .cli import log
    from .metal import _verify
    base = base_url(e)
    bad = "x" * 32
    problems = []
    for method, path, auth, want in MATRIX:
        got = _http(method, base + path, bad if auth == "bad" else "")
        if got != want:
            problems.append(f"{method} {path} {'(wrong key) ' if auth else ''}-> {got or 'unreachable'}, want {want}")
    for p in problems:
        log(c, f"proxy: PROBLEM — {p}")
    clients = clients if clients is not None else load_clients(c)
    probe = probe_key(e, clients, engine_key)
    if problems:
        log(c, f"proxy: check FAILED at {base}")
        return 1
    log(c, f"proxy: boundary OK at {base} (health 200, no/wrong key 401, other paths 403, "
           "path tricks 400)")
    if not probe:
        log(c, "proxy: NOTE — no acceptance through the proxy: " + (
            "add a `gwctl` client to PROXY_CLIENTS_FILE" if keyless(e) else
            "staging needs a client holding the engine's current VLLM_API_KEY"))
        return 0
    return _verify(c, e, base, probe)


def wait_healthy(c: dict, e: dict, seconds: int = 30) -> bool:
    from .metal import container_crashed
    for _ in range(seconds):
        if _http("GET", base_url(e) + "/health") == 200:
            return True
        st = _docker("inspect", "-f", "{{.State.Status}} {{.RestartCount}}", container(e)).stdout.strip()
        if container_crashed(st):
            return False
        time.sleep(1)
    return False


def up(c: dict, e: dict, engine_key=None) -> int:
    with lock(c, e):
        return _up(c, e, engine_key)


def _up(c: dict, e: dict, engine_key=None) -> int:
    """Render, test, then start or reload, then check. Nothing running is recreated or reloaded
    with a config that failed `nginx -t`; a failed first start stops the proxy again, so it never
    sits on the port in a crash loop."""
    from .cli import log
    clients = load_clients(c)
    was_running = running(e)
    proxy_dir, _ = paths(c, e)
    cf = proxy_dir / "compose.yaml"
    old_compose = cf.read_text() if cf.exists() else None
    prev = write_all(c, e, clients)
    t = test_config(c, e)
    if t.returncode != 0:
        restore(prev)
        log(c, "proxy: nginx -t FAILED on the rendered config — previous files restored, nothing "
               f"started or reloaded\n{mask(t.stderr).strip()[-800:]}")
        return 1
    recreate = was_running and old_compose != cf.read_text()
    if recreate:
        log(c, "proxy: compose.yaml changed (image or mounts) — the proxy is RECREATED: "
               "requests in flight are cut")
    r = _docker("compose", "-f", str(cf), "-p", project(e), "up", "-d")
    if r.returncode != 0:
        log(c, f"proxy: docker compose FAILED rc={r.returncode}\n{mask(r.stderr).strip()[-600:]}")
        if was_running:
            restore(prev)
            back = _docker("compose", "-f", str(cf), "-p", project(e), "up", "-d")
            log(c, f"proxy: previous files restored, previous proxy started again rc={back.returncode}")
        else:
            _down(c, e)
        return 1
    if was_running and not recreate and _reload(c, e, prev) != 0:
        return 1
    if not wait_healthy(c, e):
        tail = _docker("logs", "--tail", "20", container(e))
        log(c, f"proxy: NOT healthy at {base_url(e)} — upstream down, port taken or bad config:\n"
               f"{mask((tail.stdout or '') + (tail.stderr or '')).strip()[-1500:]}")
        if not was_running:
            _down(c, e)
        return 1
    log(c, f"proxy: up at {base_url(e)} -> vLLM {e.get('HOST', '0.0.0.0')}:{e.get('PORT', '8000')}, "
           f"{len(clients)} client(s): {', '.join(cl['name'] for cl in clients)}")
    return check(c, e, clients, engine_key)


def _reload(c: dict, e: dict, prev: dict) -> int:
    """Test inside the running proxy, then reload. Either failure puts the previous files back,
    so what is on disk always matches what nginx runs."""
    from .cli import log
    t = _docker("exec", container(e), "nginx", "-t", "-c", "/etc/nginx/gw/nginx.conf")
    if t.returncode != 0:
        restore(prev)
        log(c, f"proxy: nginx -t FAILED — previous files restored, running config untouched\n"
               f"{mask(t.stderr).strip()[-800:]}")
        return 1
    r = _docker("exec", container(e), "nginx", "-s", "reload", "-c", "/etc/nginx/gw/nginx.conf")
    if r.returncode != 0:
        restore(prev)
        log(c, f"proxy: reload FAILED rc={r.returncode} — previous files restored "
               f"{mask(r.stderr).strip()[-400:]}")
        return 1
    log(c, "proxy: reloaded — new requests use the new keys, requests in flight finish as they were")
    return 0


def reload(c: dict, e: dict, engine_key=None) -> int:
    from .cli import log
    with lock(c, e):
        if not running(e):
            log(c, f"proxy: {container(e)} is not running — `gwctl proxy {e['_label']} up`")
            return 1
        clients = load_clients(c)
        prev = write_all(c, e, clients)
        if _reload(c, e, prev) != 0:
            return 1
    time.sleep(1)                     # old workers stop accepting; give the new ones a beat
    return check(c, e, clients, engine_key)


def down(c: dict, e: dict) -> int:
    with lock(c, e):
        return _down(c, e)


def _down(c: dict, e: dict) -> int:
    from .cli import log
    proxy_dir, _ = paths(c, e)
    cf = proxy_dir / "compose.yaml"
    if cf.exists():
        r = _docker("compose", "-f", str(cf), "-p", project(e), "down")
    else:
        r = _docker("rm", "-f", container(e))
    log(c, f"proxy: down ({container(e)}) rc={r.returncode}")
    return r.returncode


def cmd_proxy(c, a) -> int:
    from .metal import engine_key, read_serve_env
    e = read_serve_env(c, a.label)
    if not enabled(e):
        sys.exit(f"proxy: serve.env of '{a.label}' has no PROXY_PORT — the proxy is off for it")
    if a.action == "clients":
        for cl in load_clients(c):
            print(f"  {cl['name']:<20} {fingerprint(cl['key'])}  "
                  f"{'max ' + str(cl['limit']) if cl['limit'] else 'no cap'}")
        return 0
    if a.action == "down":
        return down(c, e)
    key = engine_key(c, e)         # None behind the proxy: the engine has no key
    if a.action == "check":
        return check(c, e, engine_key=key)
    return up(c, e, key) if a.action == "up" else reload(c, e, key)
