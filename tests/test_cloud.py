"""cloud.sh pod creation: what reaches `runpodctl pod create`, with a fake runpodctl on PATH."""
import os
import pathlib
import subprocess

CLOUD = pathlib.Path(__file__).resolve().parents[1] / "src/gpuwarden/cloud.sh"
SERVE_ENV = """IMAGE=vllm/vllm-openai:v0@sha256:00
MODEL=org/m
SERVED_NAME=m
TOOL_PARSER=hermes
MAXLEN=4096
"""


def create_argv(tmp_path, extra_env=""):
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/runpodctl"
    fake.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" "$@" > {tmp_path}/argv\n')
    fake.chmod(0o755)
    (tmp_path / "models/lbl").mkdir(parents=True)
    (tmp_path / "models/lbl/serve.env").write_text(SERVE_ENV + extra_env)
    env = dict(os.environ, PATH=f"{tmp_path}/bin:{os.environ['PATH']}", MODELS_DIR=f"{tmp_path}/models",
               RUNPOD_API_KEY="k", VLLM_POD_KEY="p", GW_CREATE_ATTEMPTS="1")
    subprocess.run(["bash", str(CLOUD), "up", "lbl"], env=env, capture_output=True, timeout=30)
    return (tmp_path / "argv").read_text().split("\n")


def test_min_cuda_reaches_pod_create(tmp_path):
    argv = create_argv(tmp_path, "MIN_CUDA=13.0\n")
    assert argv[argv.index("--min-cuda-version") + 1] == "13.0"


def test_no_min_cuda_no_flag(tmp_path):
    assert "--min-cuda-version" not in create_argv(tmp_path)


def run_up(tmp_path, fake_body, extra_env=None, healthy=False):
    """cloud.sh up with a scripted fake runpodctl; returns (CompletedProcess, number of create calls)."""
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/runpodctl"
    fake.write_text("#!/usr/bin/env bash\n"
                    f'n=$(( $(cat {tmp_path}/calls 2>/dev/null || echo 0) + 1 )); echo $n > {tmp_path}/calls\n'
                    + fake_body)
    fake.chmod(0o755)
    if healthy:  # the pod's /health answers 200 on the first poll — no network in tests
        curl = tmp_path / "bin/curl"
        curl.write_text("#!/usr/bin/env bash\nprintf 200\n")
        curl.chmod(0o755)
    (tmp_path / "models/lbl").mkdir(parents=True)
    (tmp_path / "models/lbl/serve.env").write_text(SERVE_ENV)
    env = dict(os.environ, PATH=f"{tmp_path}/bin:{os.environ['PATH']}", MODELS_DIR=f"{tmp_path}/models",
               RUNPOD_API_KEY="k", VLLM_POD_KEY="test-endpoint-key-7f3a",  # cloud.sh redacts lines containing it
               GW_CREATE_RETRY_SLEEP="0", **(extra_env or {}))
    r = subprocess.run(["bash", str(CLOUD), "up", "lbl"], env=env,
                       capture_output=True, text=True, timeout=60)
    return r, int((tmp_path / "calls").read_text())


NO_CAPACITY = 'echo "Error: There are no longer any instances available with the requested specifications."; exit 1\n'


def test_create_failure_reason_is_reported(tmp_path):
    # runpodctl failed, set -e killed cloud.sh before it printed why — log showed a bare rc=1.
    r, calls = run_up(tmp_path, NO_CAPACITY)
    assert r.returncode == 1
    assert "no longer any instances available" in r.stderr
    assert calls == 3


def test_transient_create_failure_is_retried(tmp_path):
    body = (f'[ "$(cat {tmp_path}/calls)" -lt 2 ] && {{ {NO_CAPACITY.strip()}; }}\n'
            "echo '{\"id\": \"abc123\"}'\n")
    r, calls = run_up(tmp_path, body, healthy=True)
    assert calls == 2
    assert r.returncode == 0
    assert "[cloud] READY: https://abc123-8000.proxy.runpod.net/v1" in r.stdout


def test_created_pod_is_never_recreated(tmp_path):
    # Output that looks like a created pod (no parseable id) must not trigger another create.
    r, calls = run_up(tmp_path, 'echo "pod xyz started"; exit 1\n')
    assert calls == 1
    assert "URGENT" in r.stderr


# RunPod COMMUNITY can have no capacity for one card for a whole window;
# GW_GPU_FALLBACKS lets each round also try other cards.
LOG_GPU = 'printf "%s|%s\\n" "$(sed -n "/--gpu-id/{n;p;}" <<<"$(printf "%s\\n" "$@")")" ' \
          '"$(sed -n "/--cloud-type/{n;p;}" <<<"$(printf "%s\\n" "$@")")" >> "$TMP/gpus"\n'


def test_fallbacks_are_tried_in_order_each_round(tmp_path):
    body = LOG_GPU.replace("$TMP", str(tmp_path)) + NO_CAPACITY
    r, calls = run_up(tmp_path, body, extra_env={
        "GW_CREATE_ATTEMPTS": "2", "GW_GPU_FALLBACKS": " B200|SECURE ; RTX X ;"})
    assert r.returncode == 1
    assert calls == 6
    gpus = (tmp_path / "gpus").read_text().splitlines()
    # an entry without |cloud keeps the primary cloud; blanks and surrounding spaces are ignored
    one_round = ["NVIDIA RTX PRO 5000 Blackwell|COMMUNITY", "B200|SECURE", "RTX X|COMMUNITY"]
    assert gpus == one_round * 2


def test_fallback_that_has_capacity_wins(tmp_path):
    body = (LOG_GPU.replace("$TMP", str(tmp_path))
            + f'[ "$(cat {tmp_path}/calls)" -lt 2 ] && {{ {NO_CAPACITY.strip()}; }}\n'
            + "echo '{\"id\": \"abc123\"}'\n")
    r, calls = run_up(tmp_path, body, extra_env={"GW_GPU_FALLBACKS": "B200|SECURE;RTX X"}, healthy=True)
    assert r.returncode == 0
    assert calls == 2                      # stops at the first card that is created, never creates twice
    assert "[cloud] created on 'B200' (SECURE)" in r.stdout


def test_no_fallbacks_is_the_old_behaviour(tmp_path):
    body = LOG_GPU.replace("$TMP", str(tmp_path)) + NO_CAPACITY
    r, calls = run_up(tmp_path, body)
    assert calls == 3
    assert set((tmp_path / "gpus").read_text().splitlines()) == {"NVIDIA RTX PRO 5000 Blackwell|COMMUNITY"}


def test_create_passes_no_flag_removed_from_runpodctl_v3(tmp_path):
    # REST v1 (rest.runpod.io) was retired; runpodctl >= 2.15 has no --terminate-after and v2 has no
    # server-side auto-terminate, so passing it fails every create with "unknown flag".
    assert "--terminate-after" not in create_argv(tmp_path)


def test_status_reads_uptime_from_runpodctl_v3_list(tmp_path):
    (tmp_path / "bin").mkdir()
    fake = tmp_path / "bin/runpodctl"   # v3 `pod list` shape: uptimeSeconds at the top level
    fake.write_text("#!/usr/bin/env bash\n"
                    """echo '[{"id":"p1","name":"gw-x","desiredStatus":"RUNNING","costPerHr":2,"uptimeSeconds":5400}]'\n""")
    fake.chmod(0o755)
    curl = tmp_path / "bin/curl"
    curl.write_text("#!/usr/bin/env bash\n"
                    """echo '{"data":{"myself":{"clientBalance":10,"currentSpendPerHr":2}}}'\n""")
    curl.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}/bin:{os.environ['PATH']}", RUNPOD_API_KEY="k")
    r = subprocess.run(["bash", str(CLOUD), "status"], env=env, capture_output=True, text=True, timeout=30)
    assert "up 1h30m | spent ~$3.00" in r.stdout
    assert "balance $10.00" in r.stdout


def test_stderr_noise_does_not_hide_a_created_pod(tmp_path):
    # runpodctl v3 may print an update notice / config warning on stderr before the success JSON; merged
    # into stdout it broke the id parse and a billing pod was reported as "URGENT ... could not be parsed".
    r, calls = run_up(tmp_path, 'echo "runpodctl v9 is available" >&2\necho \'{"id":"p1"}\'\n', healthy=True)
    assert r.returncode == 0, r.stderr
    assert calls == 1
    assert "URGENT" not in r.stderr


def test_uncertain_create_is_urgent_and_never_retried(tmp_path):
    # runpodctl v3: the create was accepted but its reply was unreadable — a pod may be billing with no id
    body = ('echo \'{"error":"the create was accepted but its reply could not be read; pod id unknown",'
            '"code":"create_uncertain"}\' >&2\nexit 1\n')
    r, calls = run_up(tmp_path, body)
    assert r.returncode == 1
    assert "URGENT" in r.stderr
    assert calls == 1                      # a second create could bill twice


# runpodctl v3.1.1 prints the created pod as indented JSON, and v3 injects an ssh PUBLIC_KEY, so the
# env array has two entries. Redacting the key line left `"PUBLIC_KEY=...",` + `]` — invalid JSON, empty id,
# and a running, billing pod reported as "URGENT ... could not be parsed".
KEY = "test-endpoint-key-7f3a"
V3_POD = """{
  "containerDiskInGb": 80,
  "costPerHr": 2.69,
  "desiredStatus": "RUNNING",
  "env": [
    "PUBLIC_KEY=ssh-ed25519 AAAAC3Nza user@host",
    "VLLM_API_KEY=%s"
  ],
  "gpuCount": 1,%s
  "imageName": "vllm/vllm-openai:v0",
  "name": "gw-lbl",
  "ports": "8000/http"
}"""


def v3_body(with_id, tail=""):
    pod = V3_POD % (KEY, '\n  "id": "p1",' if with_id else "")
    return f"cat <<'JSON'\n{pod}\nJSON\n{tail}"


def test_multiline_v3_create_json_with_the_key_in_env_is_parsed(tmp_path):
    r, calls = run_up(tmp_path, v3_body(True), healthy=True)
    assert r.returncode == 0, r.stderr
    assert calls == 1
    assert "[cloud] created on" in r.stdout
    assert "READY: https://p1-8000.proxy.runpod.net/v1" in r.stdout
    assert "URGENT" not in r.stderr
    assert KEY not in r.stdout + r.stderr


def test_key_is_never_printed_when_the_v3_create_fails(tmp_path):
    # same shape without an id and rc=1: nothing in it matches the "maybe created" guard, so it is a plain,
    # retried failure whose (redacted) output is printed
    r, calls = run_up(tmp_path, v3_body(False, "exit 1\n"))
    assert r.returncode == 1
    assert calls == 3
    assert "pod create failed" in r.stderr and "URGENT" not in r.stderr
    assert "PUBLIC_KEY=" in r.stderr      # the output is still shown...
    assert KEY not in r.stdout + r.stderr  # ...minus the line with the key
