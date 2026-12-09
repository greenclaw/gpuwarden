"""gwctl up: the create-retry window must fit inside gwctl's own timeout. gwctl down: the hold."""
import os
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

from gpuwarden import cli
from gpuwarden.cli import up_timeout

SERVE_ENV = """IMAGE=vllm/vllm-openai:v0@sha256:00
MODEL=org/m
SERVED_NAME=m
TOOL_PARSER=hermes
MAXLEN=4096
"""


def test_default_timeout_is_unchanged():
    assert up_timeout({}) == 3900


def test_timeout_covers_create_window():
    # 31 creates 120s apart = a one-hour window; the health wait budget stays whole on top of it.
    env = {"GW_CREATE_ATTEMPTS": "31", "GW_CREATE_RETRY_SLEEP": "120"}
    assert up_timeout(env) - 30 * 120 - 31 * 60 == up_timeout({}) - 2 * 60 - 3 * 60


def test_timeout_counts_every_fallback_card():
    # each round makes one create call per card, so the create budget grows with the list
    base = {"GW_CREATE_ATTEMPTS": "20", "GW_CREATE_RETRY_SLEEP": "120"}
    assert up_timeout(dict(base, GW_GPU_FALLBACKS="")) == up_timeout(base)
    assert up_timeout(dict(base, GW_GPU_FALLBACKS="A|SECURE; B ;")) - up_timeout(base) == 20 * 2 * 60


def conf(tmp_path):
    return dict(cli.DEFAULTS, MODELS_DIR=str(tmp_path / "models"), MODEL_LABEL="lbl",
                LOG_FILE=str(tmp_path / "gw.log"), KEYS_FILE=str(tmp_path / "none.env"))


def test_up_passes_window_timeout_and_logs_last_attempt(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setenv("GW_CREATE_ATTEMPTS", "31")
    monkeypatch.setenv("GW_CREATE_RETRY_SLEEP", "120")
    seen = []

    def fake_run(argv, **kw):
        seen.append((argv[2], kw["timeout"]))
        if argv[2] == "status":
            return subprocess.CompletedProcess(argv, 0, "no pods\nbalance $7.31 | spend $0/h\n", "")
        err = "".join(f"[cloud] pod create failed (attempt {i}/31, runpodctl rc=1):\n" for i in range(1, 32))
        return subprocess.CompletedProcess(argv, 1, "", err)

    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    assert cli.cmd_up(conf(tmp_path), None) == 1
    assert seen == [("status", 180), ("up", 3600 + 30 * 120 + 31 * 60)]
    assert "attempt 31/31" in (tmp_path / "gw.log").read_text()


def test_up_through_real_cloud_sh_retries_until_capacity(tmp_path, monkeypatch):
    # gwctl -> cloud.sh end to end: the env knobs reach cloud.sh, capacity appears on the 4th create.
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "runpodctl").write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1 $2" = "pod list" ]; then echo "[]"; exit 0; fi\n'
        f'n=$(( $(cat {tmp_path}/calls 2>/dev/null || echo 0) + 1 )); echo $n > {tmp_path}/calls\n'
        '[ "$n" -lt 4 ] && { echo "Error: There are no longer any instances available"; exit 1; }\n'
        "echo '{\"id\": \"abc123\"}'\n")
    (bin_ / "curl").write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in *graphql*) echo \'{"data":{"myself":{"clientBalance":7.31,"currentSpendPerHr":0}}}\';;\n'
        "*) printf 200;; esac\n")
    for f in bin_.iterdir():
        f.chmod(0o755)
    (tmp_path / "models/lbl").mkdir(parents=True)
    (tmp_path / "models/lbl/serve.env").write_text(SERVE_ENV)
    monkeypatch.setenv("PATH", f"{bin_}:{os.environ['PATH']}")
    monkeypatch.setenv("RUNPOD_API_KEY", "k")
    monkeypatch.setenv("VLLM_POD_KEY", "test-endpoint-key-7f3a")
    monkeypatch.setenv("GW_CREATE_ATTEMPTS", "5")
    monkeypatch.setenv("GW_CREATE_RETRY_SLEEP", "0")

    assert cli.cmd_up(conf(tmp_path), None) == 0
    assert (tmp_path / "calls").read_text().strip() == "4"
    assert "READY: https://abc123-8000.proxy.runpod.net/v1" in (tmp_path / "gw.log").read_text()


def iso(hours):
    """A datetime with a UTC offset, `hours` from now."""
    return (datetime.now(timezone(timedelta(hours=3))) + timedelta(hours=hours)).isoformat(timespec="seconds")


def down(tmp_path, monkeypatch, *flags, calls=None):
    """Run `gwctl down` as cron does -> (rc, cloud calls, log text)."""
    calls = [] if calls is None else calls

    def fake_cloud(c, *args, **kw):
        calls.append(args[0])
        return subprocess.CompletedProcess(args, 0, "terminated", "")

    monkeypatch.setattr(cli, "load_conf", lambda: conf(tmp_path))
    monkeypatch.setattr(cli, "cloud", fake_cloud)
    monkeypatch.setattr(cli, "status", lambda c: calls.append("status") or ("none", 5.0, "no pods"))
    monkeypatch.setattr(sys, "argv", ["gwctl", "down", *flags])
    rc = cli.main()
    return rc, calls, (tmp_path / "gw.log").read_text() if (tmp_path / "gw.log").exists() else ""


def hold_file(tmp_path, monkeypatch, content):
    f = tmp_path / "until"
    f.write_bytes(content if isinstance(content, bytes) else content.encode())
    monkeypatch.setenv("GPUWARDEN_HOLD_FILE", str(f))


@pytest.mark.parametrize("hours", [0.1, 11.9])
def test_down_held_keeps_the_pod(tmp_path, monkeypatch, hours):
    until = iso(hours)
    hold_file(tmp_path, monkeypatch, f"  {until}\n")
    rc, calls, out = down(tmp_path, monkeypatch, "--respect-hold")
    assert (rc, calls) == (0, [])
    assert f"down: HELD until {until} — pod kept; the next scheduled down retries" in out


def test_down_expired_hold_tears_down(tmp_path, monkeypatch):
    until = iso(-0.01)
    hold_file(tmp_path, monkeypatch, until)
    rc, calls, out = down(tmp_path, monkeypatch, "--respect-hold")
    assert (rc, calls) == (0, ["down", "status"])
    assert f"down: hold expired at {until}" in out and "VERIFIED" in out


def test_plain_down_never_reads_the_hold(tmp_path, monkeypatch):
    hold_file(tmp_path, monkeypatch, iso(1))
    rc, calls, out = down(tmp_path, monkeypatch)
    assert (rc, calls) == (0, ["down", "status"])
    assert "hold" not in out.lower()


@pytest.mark.parametrize("content, why", [
    ("", "no hold (file is empty)"),
    (" \n", "no hold (file is empty)"),
    ("until 16:00", "hold ignored (ValueError"),
    ("2026-12-01T16:00:00+00:00 2026-12-01T17:00:00+00:00", "hold ignored (ValueError"),
    ("until 16:00", "hold ignored (ValueError"),
    (b"\xff\xfe", "hold ignored (UnicodeDecodeError"),
    ("2999-01-01T16:00:00", "hold ignored (no UTC offset)"),
    ("2999-01-01", "hold ignored (no UTC offset)"),
    (iso(12.1), "hold ignored (more than 12h ahead)"),
    ("9999-12-31T23:59:59-23:00", "hold ignored (more than 12h ahead)"),
    # a good time, but the file goes on: a cut-off read must not honour it
    (iso(1).ljust(256) + "junk", "hold ignored (longer than 256 bytes)"),
])
def test_down_odd_hold_tears_down_and_says_why(tmp_path, monkeypatch, content, why):
    hold_file(tmp_path, monkeypatch, content)
    rc, calls, out = down(tmp_path, monkeypatch, "--respect-hold")
    assert (rc, calls) == (0, ["down", "status"])
    assert f"down: {why}" in out


@pytest.mark.parametrize("path, why", [
    (None, "no hold (GPUWARDEN_HOLD_FILE is unset)"),
    ("", "no hold (GPUWARDEN_HOLD_FILE is unset)"),
    ("missing", "no hold (file is missing)"),
    (".", "hold ignored (not a regular file)"),
    ("/dev/null", "hold ignored (not a regular file)"),   # a device, harmless if read by mistake
])
def test_down_without_a_readable_hold_tears_down(tmp_path, monkeypatch, path, why):
    if path is None:
        monkeypatch.delenv("GPUWARDEN_HOLD_FILE", raising=False)
    else:
        monkeypatch.setenv("GPUWARDEN_HOLD_FILE", str(tmp_path / path) if path else "")
    rc, calls, out = down(tmp_path, monkeypatch, "--respect-hold")
    assert (rc, calls) == (0, ["down", "status"])
    assert f"down: {why}" in out


def test_down_hold_of_exactly_the_size_limit_is_read(tmp_path, monkeypatch):
    hold_file(tmp_path, monkeypatch, iso(1).ljust(256))
    rc, calls, _ = down(tmp_path, monkeypatch, "--respect-hold")
    assert (rc, calls) == (0, [])


def test_down_fifo_hold_is_not_opened(tmp_path, monkeypatch):
    # Opening a FIFO with no writer blocks forever; the alarm turns such a regression into a failure.
    def blocked(*_):
        raise TimeoutError("blocked on the FIFO")

    os.mkfifo(tmp_path / "fifo")
    monkeypatch.setenv("GPUWARDEN_HOLD_FILE", str(tmp_path / "fifo"))
    old = signal.signal(signal.SIGALRM, blocked)
    signal.alarm(5)
    try:
        rc, calls, out = down(tmp_path, monkeypatch, "--respect-hold")
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    assert (rc, calls) == (0, ["down", "status"])
    assert "down: hold ignored (not a regular file)" in out


def test_down_tears_down_when_logging_the_hold_raises(tmp_path, monkeypatch):
    hold_file(tmp_path, monkeypatch, iso(1))
    real_log = cli.log

    def log(c, msg):
        if "HELD" in msg:
            raise RuntimeError("stdout is gone")
        real_log(c, msg)

    monkeypatch.setattr(cli, "log", log)
    rc, calls, out = down(tmp_path, monkeypatch, "--respect-hold")
    assert (rc, calls) == (0, ["down", "status"])
    assert "down: hold ignored (RuntimeError('stdout is gone'))" in out


def test_down_still_kills_when_every_log_line_raises(tmp_path, monkeypatch):
    hold_file(tmp_path, monkeypatch, iso(1))

    def log(c, msg):
        raise BrokenPipeError

    monkeypatch.setattr(cli, "log", log)
    calls = []
    with pytest.raises(BrokenPipeError):     # the teardown's own log line, after the kill
        down(tmp_path, monkeypatch, "--respect-hold", calls=calls)
    assert calls == ["down"]
