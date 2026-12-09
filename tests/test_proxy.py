"""`gwctl proxy`: the renderers, the config guards, and the order serve brings the proxy up in.

The boundary itself (401/403/429, SSE, reload without dropping streams) is proven against a real
nginx in the docker stand; here are the pure parts and the cutover ordering."""
import types
from pathlib import Path

import pytest

from gpuwarden import metal, proxy

KEY_A = "a" * 32
KEY_B = "B1._~+/=-" + "b" * 23


def env(**kw):
    e = {"_label": "m", "_path": Path("/models/m/serve.env"), "IMAGE": "vllm/vllm-openai:x",
         "MODEL": "org/m", "SERVED_NAME": "m", "TOOL_PARSER": "hermes", "MAXLEN": "4096"}
    e.update(kw)
    return e


# ---------- HOST ----------

def test_metal_bind_defaults_to_all_interfaces_and_follows_host():
    assert metal.vllm_args(env())[-4:] == ["--host", "0.0.0.0", "--port", "8000"]
    assert metal.vllm_args(env(HOST="127.0.0.1", PORT="8001"))[-4:] == \
        ["--host", "127.0.0.1", "--port", "8001"]


def test_k8s_pod_binds_all_interfaces_whatever_host_says():
    # a pod behind a Service listening on loopback would answer nobody
    assert '"--host"\n            - "0.0.0.0"' in metal.render_k8s(env(HOST="127.0.0.1"))


def test_local_base_reaches_a_loopback_or_wildcard_bind():
    assert metal.local_base(env()) == "http://127.0.0.1:8000"
    assert metal.local_base(env(HOST="127.0.0.1", PORT="8001")) == "http://127.0.0.1:8001"


# ---------- config guards ----------

def test_proxy_off_needs_nothing():
    assert proxy.check_env(env()) == []


def test_public_engine_next_to_public_proxy_is_refused():
    # clients could walk around the proxy, and /invocations needs no key at all
    errs = proxy.check_env(env(PROXY_PORT="8000", PORT="8001"))
    assert errs and "HOST=0.0.0.0" in errs[0]


def test_cutover_shape_and_staging_shape_are_allowed():
    assert proxy.check_env(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000")) == []
    # staging: the engine still serves directly on 8000, the proxy is tried on loopback only
    assert proxy.check_env(env(PROXY_PORT="8010", PROXY_BIND="127.0.0.1")) == []


def test_engine_and_proxy_cannot_share_a_port():
    errs = proxy.check_env(env(HOST="127.0.0.1", PORT="8000", PROXY_PORT="8000"))
    assert any("both 8000" in x for x in errs)


def test_bad_ports_and_timeout_are_named():
    errs = proxy.check_env(env(HOST="127.0.0.1", PORT="80x", PROXY_PORT="70000", PROXY_TIMEOUT="1h"))
    assert len([x for x in errs if "not a TCP port" in x]) == 2
    assert any("PROXY_TIMEOUT" in x for x in errs)


# ---------- clients file ----------

def test_clients_parse_with_optional_cap_and_comments():
    cl = proxy.parse_clients(f"# who\nprod {KEY_A}\n\nagent {KEY_B} 4\n")
    assert cl == [{"name": "prod", "key": KEY_A, "limit": None},
                  {"name": "agent", "key": KEY_B, "limit": 4}]


@pytest.mark.parametrize("text, why", [
    (f"Prod {KEY_A}", "bad client name"),
    ('prod "' + "a" * 30 + '"', "key must be"),            # a quote would break out of the map entry
    ("prod " + "a" * 20 + ";evil", "key must be"),
    ("prod " + "a" * 20 + "$x", "key must be"),
    ("prod short", "key must be"),
    ("prod " + "a" * 31, "key must be"),                    # map matching ignores case: >= 32
    (f"prod {KEY_A}\nagent {KEY_A.upper()}", "already used"),   # same key to nginx
    (f"default {KEY_A}", "nginx map keyword"),
    (f"include {KEY_A}", "nginx map keyword"),
    (f"prod -{KEY_A}", "key must be"),
    (f"prod {KEY_A} 0", "positive integer"),
    (f"prod {KEY_A} 4 extra", "want `name key"),
    (f"prod {KEY_A}\nprod {KEY_B}", "listed twice"),
    (f"prod {KEY_A}\nagent {KEY_A}", "already used"),
    ("# nobody\n", "no clients"),
])
def test_clients_file_errors_are_loud(text, why):
    # a typo must not silently drop a client — that is a revocation nobody asked for
    with pytest.raises(ValueError, match=why):
        proxy.parse_clients(text)


def test_swapped_columns_never_echo_the_key():
    with pytest.raises(ValueError) as ex:
        proxy.parse_clients(f"{KEY_B} prod\n")
    assert KEY_B not in str(ex.value) and "first column" in str(ex.value)


def test_clients_file_readable_by_others_is_refused(tmp_path):
    p = tmp_path / "clients.keys"
    p.write_text(f"prod {KEY_A}\n")
    p.chmod(0o644)
    with pytest.raises(SystemExit, match="chmod 600"):
        proxy.load_clients({"PROXY_CLIENTS_FILE": str(p)})
    p.chmod(0o600)
    assert proxy.load_clients({"PROXY_CLIENTS_FILE": str(p)})[0]["name"] == "prod"


def test_fingerprint_never_shows_the_key():
    fp = proxy.fingerprint(KEY_A)
    assert fp.startswith("sha256:") and KEY_A not in fp and len(fp) == 19


# ---------- renderers ----------

CLIENTS = [{"name": "prod", "key": KEY_A, "limit": None},
           {"name": "agent", "key": KEY_B, "limit": 4},
           {"name": "qa", "key": "q" * 32, "limit": 4},
           {"name": "batch", "key": "z" * 32, "limit": 1}]


def test_map_names_each_bearer():
    m = proxy.render_map(CLIENTS[:2])
    assert f'"Bearer {KEY_A}" prod;' in m and f'"Bearer {KEY_B}" agent;' in m


def test_nginx_conf_carries_no_key_and_points_at_the_engine():
    conf = proxy.render_nginx(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"), CLIENTS)
    assert KEY_A not in conf and KEY_B not in conf
    assert "server 127.0.0.1:8001;" in conf and "listen 8000;" in conf
    assert "include /etc/nginx/gw-secrets/clients.map;" in conf
    assert "upstream-auth" not in conf and "Authorization \"Bearer" not in conf


def test_nginx_conf_api_paths_include_tokenize_and_close_the_rest():
    conf = proxy.render_nginx(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"), CLIENTS)
    assert "location ~ ^/(v1/|tokenize$|detokenize$) {" in conf   # gateways count tokens there
    assert "location / {\n            return 403;" in conf
    assert "proxy_buffering off;" in conf and "proxy_read_timeout 3600s;" in conf


def test_nginx_conf_one_zone_per_cap_value():
    conf = proxy.render_nginx(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"), CLIENTS)
    assert "limit_conn gw_cap_4 4;" in conf and "limit_conn gw_cap_1 1;" in conf
    assert conf.count("limit_conn_zone") == 2
    four = conf.split("map $gw_client $gw_cap_4 {")[1].split("}")[0]
    assert "agent agent;" in four and "qa qa;" in four and "prod" not in four


def test_nginx_conf_staging_listens_on_loopback_and_proxies_the_live_engine():
    conf = proxy.render_nginx(env(PROXY_PORT="8010", PROXY_BIND="127.0.0.1"), CLIENTS[:1])
    assert "listen 127.0.0.1:8010;" in conf and "server 127.0.0.1:8000;" in conf
    assert "limit_conn " not in conf


def test_map_buckets_hold_the_longest_allowed_key():
    # with the default 64-byte bucket a 64-hex key made nginx refuse to start (caught on the stand)
    conf = proxy.render_nginx(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"), CLIENTS)
    bucket = int(conf.split("map_hash_bucket_size ")[1].split(";")[0])
    assert bucket >= len('"Bearer "') + 256


def test_every_location_sets_its_headers():
    # a proxy_set_header in a block drops the inherited ones: without Connection "" no keepalive
    conf = proxy.render_nginx(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"), CLIENTS)
    assert conf.count('proxy_set_header Connection "";') == 2


def test_behind_the_proxy_nginx_strips_the_client_key():
    api = conf_cutover().split("location ~ ")[1].split("location / {")[0]
    assert 'proxy_set_header Authorization "";' in api


def test_staging_passes_the_header_through_to_the_still_keyed_engine():
    conf = proxy.render_nginx(env(PROXY_PORT="8010", PROXY_BIND="127.0.0.1"), CLIENTS[:1])
    api = conf.split("location ~ ")[1].split("location / {")[0]
    assert "proxy_set_header Authorization" not in api


def test_compose_mounts_directories_and_uses_host_network():
    y = proxy.render_compose(env(), Path("/m/proxy"), Path("/c/proxy/m"))
    assert "- /m/proxy:/etc/nginx/gw:ro" in y and "- /c/proxy/m:/etc/nginx/gw-secrets:ro" in y
    assert "network_mode: host" in y and "@sha256:" in y and "cap_drop: [ALL]" in y
    assert "image: mirror.gcr.io/library/nginx:" in y      # not Docker Hub (slower, less trusted)


def test_rollback_also_watches_the_port_the_pre_proxy_serve_used():
    e = env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000")
    assert metal.rollback_bases(e) == ["http://127.0.0.1:8001", "http://127.0.0.1:8000"]
    assert metal.rollback_bases(env()) == ["http://127.0.0.1:8000"]


# ---------- serve: when the proxy comes up, and what a failure undoes ----------

class Box:
    """A fake docker + HTTP world recording the order of everything serve does."""

    def __init__(self, monkeypatch, e, proxy_ok=True, proxy_before=False, listening="8000"):
        self.calls = []
        old = "vllm-prod"
        monkeypatch.setattr(metal, "read_serve_env", lambda c, label: e)
        monkeypatch.setattr(metal, "_vllm_key", lambda c: KEY_A)
        monkeypatch.setattr("gpuwarden.cli.load_keys", lambda c: dict(self.keys))
        self.keys = {}
        monkeypatch.setattr(metal, "running_containers", lambda: [
            {"name": f"{old}-replaced-t", "image": "vllm/vllm-openai:old", "gpu": True}])
        monkeypatch.setattr(metal.time, "strftime", lambda f: "t")
        monkeypatch.setattr(metal.time, "sleep", lambda s: None)
        monkeypatch.setattr(metal, "_get", lambda url, key="", timeout=8: (200, ""))
        monkeypatch.setattr(metal, "_verify", lambda *a, **k: self.calls.append("verify") or 0)
        monkeypatch.setattr(proxy, "running", lambda e: proxy_before)
        monkeypatch.setattr(proxy, "current_listen", lambda e: listening)
        monkeypatch.setattr(proxy, "up", lambda c, e, k: self.calls.append("proxy up") or (0 if proxy_ok else 1))
        monkeypatch.setattr(proxy, "down", lambda c, e: self.calls.append("proxy down") or 0)
        monkeypatch.setattr(proxy, "load_clients", lambda c: self.calls.append("clients ok") or [])
        monkeypatch.setattr("gpuwarden.cli.log", lambda c, m: None)

        def run(cmd, **kw):
            if cmd[:2] == ["docker", "inspect"] and "com.docker.compose.project" in cmd[3]:
                return types.SimpleNamespace(returncode=0, stdout="vllm\n", stderr="")
            if cmd[:2] == ["docker", "inspect"]:
                return types.SimpleNamespace(returncode=0, stdout="running 0", stderr="")
            self.calls.append(" ".join(cmd[1:3]) if cmd[1] == "compose" else " ".join(cmd[1:]))
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        monkeypatch.setattr(metal.subprocess, "run", run)
        e["_path"] = Path("/nonexistent/m/serve.env")
        monkeypatch.setattr(Path, "write_text", lambda self, t: None)


def cutover_env():
    return env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000", CONTAINER_NAME="vllm-prod")


def serve(replace=True):
    return metal.cmd_serve({}, types.SimpleNamespace(label="m", replace=replace, recreate=False))


def test_cutover_proxy_starts_only_after_the_new_engine_passed_verify(monkeypatch):
    box = Box(monkeypatch, cutover_env())
    assert serve() == 0
    assert box.calls.index("verify") < box.calls.index("proxy up")
    # the old, directly exposed serve is stopped before the proxy wants its port
    assert box.calls.index("stop vllm-prod-replaced-t") < box.calls.index("proxy up")
    assert box.calls[-1] == "rm -f vllm-prod-replaced-t"     # superseded only once all passed


def test_failed_proxy_on_cutover_frees_the_port_then_restores_the_old_serve(monkeypatch):
    box = Box(monkeypatch, cutover_env(), proxy_ok=False)
    assert serve() == 1
    i_down = box.calls.index("proxy down")
    assert i_down < box.calls.index("start vllm-prod")          # old serve gets 8000 back
    assert "rename vllm-prod-replaced-t vllm-prod" in box.calls
    assert "rm -f vllm-prod-replaced-t" not in box.calls


def test_failed_proxy_reload_keeps_an_existing_proxy_for_the_restored_serve(monkeypatch):
    # an engine upgrade behind a proxy that was already there: the old engine comes back behind it
    box = Box(monkeypatch, cutover_env(), proxy_ok=False, proxy_before=True)
    assert serve() == 1
    assert "proxy down" not in box.calls and "start vllm-prod" in box.calls


def test_serve_refuses_while_an_orphan_proxy_may_hold_the_port(monkeypatch):
    box = Box(monkeypatch, env(CONTAINER_NAME="vllm-prod"), proxy_before=True)
    assert serve() == 1
    assert box.calls == []


def test_cutover_checks_clients_and_pulls_the_image_before_touching_the_old_serve(monkeypatch):
    box = Box(monkeypatch, cutover_env())
    assert serve() == 0
    first_change = box.calls.index("rename vllm-prod vllm-prod-replaced-t")
    assert box.calls.index("clients ok") < first_change
    assert any(x.startswith("pull -q mirror.gcr.io/library/nginx:") for x in box.calls[:first_change])


def test_missing_clients_file_stops_serve_before_anything_changes(monkeypatch):
    box = Box(monkeypatch, cutover_env())
    monkeypatch.setattr(proxy, "load_clients", lambda c: (_ for _ in ()).throw(SystemExit("no clients")))
    with pytest.raises(SystemExit):
        serve()
    assert not any(x.startswith(("rename", "stop", "compose")) for x in box.calls)


def test_first_cutover_without_replace_is_refused():
    # in place, the old container is recreated: a failing proxy would leave nothing to go back to
    assert metal.cutover_refusal("inplace", proxy_before=False)
    assert metal.cutover_refusal("aside", proxy_before=False) is None
    assert metal.cutover_refusal("fresh", proxy_before=False) is None
    assert metal.cutover_refusal("inplace", proxy_before=True) is None   # engine bump behind a proxy


# ---------- review fixes ----------

def conf_cutover(**kw):
    return proxy.render_nginx(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000", **kw), CLIENTS)


def test_raw_path_tricks_are_refused_before_routing():
    # nginx routes on the normalised uri but forwards the raw one: /metrics/../v1/models
    conf = conf_cutover()
    assert 'if ($request_uri ~* "(\\.\\.|%2e|%2f|%5c|%00|\\\\\\\\|//)") {' in conf
    assert conf.index("$request_uri") < conf.index("location = /health")


def test_health_forwards_a_fixed_uri_and_no_key():
    health = conf_cutover().split("location = /health {")[1].split("}")[0]
    assert "proxy_pass http://gw_vllm/health;" in health
    assert 'proxy_set_header Authorization "";' in health


def test_request_id_is_set_by_the_proxy_in_every_location():
    assert conf_cutover().count("proxy_set_header X-Request-Id $request_id;") == 2


def test_ipv6_hosts_are_bracketed_and_wildcard_listens_dual_stack():
    conf = proxy.render_nginx(env(HOST="::1", PORT="8001", PROXY_PORT="8000", PROXY_BIND="::"), CLIENTS)
    assert "server [::1]:8001;" in conf and "listen [::]:8000 ipv6only=off;" in conf
    assert metal.local_base(env(HOST="::1", PORT="8001")) == "http://[::1]:8001"
    assert proxy.base_url(env(PROXY_PORT="8000", PROXY_BIND="::")) == "http://[::1]:8000"
    assert proxy.listen_spec(env(PROXY_PORT="8010", PROXY_BIND="127.0.0.1")) == "127.0.0.1:8010"


def test_mask_hides_keys_nginx_quotes_in_errors():
    err = f'nginx: [emerg] conflicting parameter "bearer {KEY_A}" in clients.map:3; Bearer {KEY_B}'
    out = proxy.mask(err)
    assert KEY_A not in out and KEY_B not in out and out.count("***") == 2


def test_serve_refuses_while_a_proxy_on_another_listen_is_up(monkeypatch):
    # staging proxy left on 127.0.0.1:8010, cutover wants :8000 — a failed check would leave it
    # up, and it is not the proxy this serve checks
    box = Box(monkeypatch, cutover_env(), proxy_before=True, listening="127.0.0.1:8010")
    assert serve() == 1
    assert box.calls == []


def test_proxy_refusal_lets_the_expected_proxy_through():
    e = cutover_env()
    assert metal.proxy_refusal(e, proxy_before=True, listening="8000") is None
    assert metal.proxy_refusal(e, proxy_before=False, listening=None) is None
    assert "PROXY_PORT" in metal.proxy_refusal(env(), proxy_before=True, listening="8000")


# ---------- up / reload restore paths (fake docker, real files) ----------

class Disk:
    """proxy.up / proxy.reload against a fake docker; files are rendered for real into tmp."""

    def __init__(self, monkeypatch, tmp_path, running=True, fail=()):
        self.calls, self.fail = [], set(fail)
        self.e = env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000")
        self.e["_path"] = tmp_path / "models" / "m" / "serve.env"
        self.e["_path"].parent.mkdir(parents=True)
        self.secrets = tmp_path / "conf" / "proxy" / "m"
        monkeypatch.setattr(proxy, "paths", lambda c, e: (e["_path"].with_name("proxy"), self.secrets))
        self.clients = [{"name": "prod", "key": KEY_A, "limit": None}]
        monkeypatch.setattr(proxy, "load_clients", lambda c: self.clients)
        monkeypatch.setattr(proxy, "running", lambda e: running)
        monkeypatch.setattr(proxy, "wait_healthy", lambda c, e: True)
        monkeypatch.setattr(proxy, "check", lambda *a, **k: 0)
        monkeypatch.setattr(proxy.time, "sleep", lambda s: None)
        monkeypatch.setattr("gpuwarden.cli.log", lambda c, m: self.calls.append("log " + m))

        def docker(*args):
            what = ("run -t" if args[0] == "run" else "exec -t" if "-t" in args and args[0] == "exec"
                    else "exec reload" if "reload" in args else " ".join(args[:1] + args[-2:]))
            self.calls.append(what)
            bad = what in self.fail
            return types.SimpleNamespace(returncode=1 if bad else 0, stdout="",
                                         stderr=f'[emerg] "bearer {KEY_A}"' if bad else "")
        monkeypatch.setattr(proxy, "_docker", docker)

    def files(self):
        pd = self.e["_path"].with_name("proxy")
        return {p.name: p.read_text() for p in (pd / "nginx.conf", pd / "compose.yaml",
                                                 self.secrets / "clients.map")}

    def logs(self):
        return "\n".join(x for x in self.calls if x.startswith("log "))


def test_reload_failing_nginx_t_restores_files_and_never_reloads(monkeypatch, tmp_path):
    d = Disk(monkeypatch, tmp_path)
    proxy.write_all({}, d.e, d.clients)
    before = d.files()
    d.clients = [{"name": "prod", "key": KEY_B, "limit": None}]
    d.fail = {"exec -t"}
    assert proxy.reload({}, d.e) == 1
    assert d.files() == before and "exec reload" not in d.calls
    assert KEY_A not in d.logs()                      # nginx quoted the key: masked


def test_reload_failing_signal_restores_files_too(monkeypatch, tmp_path):
    d = Disk(monkeypatch, tmp_path, fail={"exec reload"})
    proxy.write_all({}, d.e, d.clients)
    before = d.files()
    d.clients = [{"name": "prod", "key": KEY_B, "limit": None}]
    assert proxy.reload({}, d.e) == 1
    assert d.files() == before                        # disk matches what nginx still runs


def test_up_tests_the_new_config_before_recreating_a_running_proxy(monkeypatch, tmp_path):
    d = Disk(monkeypatch, tmp_path)
    proxy.write_all({}, d.e, d.clients)
    before = d.files()
    d.e["PROXY_IMAGE"] = "nginx:9.9@sha256:new"       # image bump -> compose.yaml changes
    d.fail = {"run -t"}
    assert proxy.up({}, d.e) == 1
    assert not any(x.startswith("compose") for x in d.calls)   # nothing recreated
    assert d.files() == before


def test_up_with_an_image_bump_recreates_after_the_test_and_says_so(monkeypatch, tmp_path):
    d = Disk(monkeypatch, tmp_path)
    proxy.write_all({}, d.e, d.clients)
    d.e["PROXY_IMAGE"] = "nginx:9.9@sha256:new"
    assert proxy.up({}, d.e) == 0
    assert d.calls.index("run -t") < d.calls.index("compose up -d")
    assert "exec reload" not in d.calls and "RECREATED" in d.logs()


def test_up_on_a_running_proxy_with_same_compose_tests_then_reloads(monkeypatch, tmp_path):
    d = Disk(monkeypatch, tmp_path)
    proxy.write_all({}, d.e, d.clients)
    assert proxy.up({}, d.e) == 0
    assert d.calls.index("run -t") < d.calls.index("exec reload")
    assert "RECREATED" not in d.logs()


def test_concurrent_changes_wait_for_the_lock(monkeypatch, tmp_path):
    d = Disk(monkeypatch, tmp_path)
    import fcntl
    import os
    d.secrets.mkdir(parents=True)
    fd = os.open(d.secrets / ".lock", os.O_WRONLY | os.O_CREAT, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        with pytest.raises(SystemExit, match="holds the lock"):
            with proxy.lock({}, d.e, wait=1):
                pass
    finally:
        os.close(fd)


# ---------- the rendered config through a real nginx -t ----------

def _docker_ok():
    import shutil
    import subprocess
    return shutil.which("docker") and subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def test_rendered_config_passes_real_nginx_t(tmp_path):
    """Skips without docker; with GW_REQUIRE_DOCKER=1 a missing docker fails
    instead of silently skipping."""
    import os
    import subprocess
    if not _docker_ok():
        if os.environ.get("GW_REQUIRE_DOCKER") == "1":
            pytest.fail("GW_REQUIRE_DOCKER=1 but docker is not available")
        pytest.skip("needs docker")
    pd, sd = tmp_path / "proxy", tmp_path / "secrets"
    pd.mkdir()
    sd.mkdir()
    e = env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000")
    (pd / "nginx.conf").write_text(proxy.render_nginx(e, CLIENTS))
    (sd / "clients.map").write_text(proxy.render_map(CLIENTS + [
        {"name": "long", "key": "L" * 256, "limit": None}]))    # longest allowed key
    r = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "nginx",
                        "-v", f"{pd}:/etc/nginx/gw:ro", "-v", f"{sd}:/etc/nginx/gw-secrets:ro",
                        proxy.DEFAULT_IMAGE, "-t", "-c", "/etc/nginx/gw/nginx.conf"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------- keyless engine behind the proxy ----------

def test_keyless_only_on_loopback_behind_the_proxy():
    assert proxy.keyless(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"))
    assert not proxy.keyless(env(HOST="127.0.0.1", PORT="8001"))               # no proxy: key
    assert not proxy.keyless(env(PROXY_PORT="8010", PROXY_BIND="127.0.0.1"))   # staging: key


def test_keyless_compose_carries_no_key_and_keyed_one_fails_closed():
    keyless = metal.render_compose(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"))
    assert "VLLM_API_KEY" not in keyless.split("services:")[1]
    assert "environment:" not in keyless
    assert "--api-key" not in keyless
    keyed = metal.render_compose(env())
    assert "--api-key ${VLLM_API_KEY:?refusing to serve an unauthenticated endpoint}" in keyed


def test_engine_key_is_not_needed_behind_the_proxy(monkeypatch):
    monkeypatch.setattr(metal, "_vllm_key", lambda c: (_ for _ in ()).throw(SystemExit("no key")))
    assert metal.engine_key({}, env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000")) is None
    with pytest.raises(SystemExit):
        metal.engine_key({}, env())                     # any other bind without a key: refuse


def test_engine_env_passes_only_the_security_knobs():
    y = metal.render_compose(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000",
                                 VLLM_MAX_N_SEQUENCES="1", VLLM_HOST_IP="127.0.0.1"))
    assert 'VLLM_MAX_N_SEQUENCES: "1"' in y and 'VLLM_HOST_IP: "127.0.0.1"' in y
    y = metal.render_compose(env(GLOO_SOCKET_IFNAME="lo", NCCL_SOCKET_IFNAME="lo"))
    assert 'GLOO_SOCKET_IFNAME: "lo"' in y and 'NCCL_SOCKET_IFNAME: "lo"' in y
    with pytest.raises(SystemExit, match="bad GLOO_SOCKET_IFNAME"):
        metal.render_compose(env(GLOO_SOCKET_IFNAME="lo; rm -rf /"))
    with pytest.raises(SystemExit, match="bad VLLM_MAX_N_SEQUENCES"):
        metal.render_compose(env(VLLM_MAX_N_SEQUENCES="1; rm -rf /"))


def test_probe_key_behind_proxy_and_in_staging():
    cl = [{"name": "prod", "key": KEY_A, "limit": None}, {"name": "gwctl", "key": KEY_B, "limit": None}]
    assert proxy.probe_key(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000"), cl) == KEY_B
    staging = env(PROXY_PORT="8010", PROXY_BIND="127.0.0.1")
    assert proxy.probe_key(staging, cl, engine_key=KEY_A) == KEY_A   # only that key passes vLLM
    assert proxy.probe_key(staging, cl, engine_key="z" * 40) is None


def test_stale_internal_key_file_is_removed_and_restorable(monkeypatch, tmp_path):
    d = Disk(monkeypatch, tmp_path)
    d.secrets.mkdir(parents=True)
    (d.secrets / "upstream-auth.conf").write_text("old")
    prev = proxy.write_all({}, d.e, d.clients)
    assert not (d.secrets / "upstream-auth.conf").exists()
    proxy.restore(prev)
    assert (d.secrets / "upstream-auth.conf").read_text() == "old"


def test_extra_engine_keys_are_refused_behind_the_proxy(monkeypatch):
    # VLLM_EXTRA_API_KEYS and the proxy's clients file: behind the proxy only the clients file
    box = Box(monkeypatch, cutover_env())
    box.keys = {"VLLM_EXTRA_API_KEYS": "x" * 32}
    assert serve() == 1
    assert not any(x.startswith(("rename", "stop", "compose", "pull")) for x in box.calls)


def test_keyless_compose_carries_engine_env_but_no_keys_at_all():
    y = metal.render_compose(env(HOST="127.0.0.1", PORT="8001", PROXY_PORT="8000", VLLM_MAX_N_SEQUENCES="1"))
    assert "VLLM_EXTRA_API_KEYS" not in y and "VLLM_API_KEY" not in y.split("services:")[1]
