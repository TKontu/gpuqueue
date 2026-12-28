import importlib.machinery, importlib.util, os, sys

from test_core import ROOT
_l = importlib.machinery.SourceFileLoader("gqp", os.path.join(ROOT, "bin", "gq"))
gq = importlib.util.module_from_spec(importlib.util.spec_from_loader("gqp", _l)); _l.exec_module(gq)


def test_a_command_that_cannot_start_fails_before_any_lease(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "job.py").write_text("print(1)\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("raise SystemExit('package code must not run')\n")
    py = sys.executable
    for ok in ([py, "job.py"], [py, "-u", "job.py"], [py, "-m", "pkg.sub"], [py, "-m", "json"],
               ["env", "A=1", py, "job.py"], ["true"], ["bash", "-c", "exit 0"]):
        assert gq.preflight(ok) is None, ok
    for bad, code in (([py, "jobb.py"], 2), ([py, "-m", "nosuchpkg_xyz"], 2), (["no-such-cmd-xyz"], 127),
                      (["./missing.sh"], 127), (["bash", "missing.sh"], 2), (["A=1", "no-such-cmd-xyz"], 127)):
        why = gq.preflight(bad)
        assert why and why[0] == code, (bad, why)


def test_run_exits_with_the_preflight_code_and_never_asks_the_broker(monkeypatch, capsys):
    monkeypatch.setattr(gq, "create", lambda *a, **k: (_ for _ in ()).throw(AssertionError("leased")))
    args = gq.argparse.Namespace(cmd=["--", "no-such-cmd-xyz"], no_preflight=False)
    try:
        gq.cmd_run(args)
    except SystemExit as e:
        assert e.code == 127
    assert "no lease taken" in capsys.readouterr().err


def test_no_false_positives(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    py = sys.executable
    (tmp_path / "src" / "mypkg").mkdir(parents=True)
    (tmp_path / "src" / "mypkg" / "__init__.py").write_text("")
    (tmp_path / "pkgdir").mkdir()
    (tmp_path / "pkgdir" / "__main__.py").write_text("")
    (tmp_path / "job.py").write_text("")
    (tmp_path / "bin").mkdir()
    tool = tmp_path / "bin" / "mytool"
    tool.write_text("#!/bin/sh\n"); tool.chmod(0o755)
    (tmp_path / "bin" / "hello.sh").write_text("echo hi\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    for ok in (["env", "PYTHONPATH=src", py, "-m", "mypkg"], ["env", f"PATH={tmp_path / 'bin'}", "mytool"],
               ["env", "-u", "FOO", "true"], ["env", "-C", "/tmp", "nothing-xyz"],
               [py, "-um", "json"], [py, "-mjson"], [py, "-uc", "pass"], [py, "-", "arg1"], [py, "pkgdir"],
               [py, "/dev/stdin"], [py, "--some-long-opt", "value", "job.py"], [py, "-X", "dev", "job.py"],
               [py, "--", "job.py"], ["bash", "hello.sh"], ["bash", "/dev/stdin"], ["sh", "/dev/fd/0"]):
        assert gq.preflight(ok) is None, ok
    for bad in (["env", "PYTHONPATH=nowhere", py, "-m", "mypkg"], [py, "-um", "nosuchpkg_xyz"],
                [py, "-X", "dev", "jobb.py"], ["bash", "nosuch-xyz.sh"]):
        assert gq.preflight(bad) and gq.preflight(bad)[0] == 2, bad


def test_probe_timeout_is_not_a_failure(monkeypatch):
    def slow(*a, **k):
        raise gq.subprocess.TimeoutExpired(a[0], 10)
    monkeypatch.setattr(gq.subprocess, "run", slow)
    assert gq.preflight([sys.executable, "-m", "json"]) is None


def test_no_preflight_queues_anyway(monkeypatch):
    class Leased(Exception):
        pass
    monkeypatch.setattr(gq, "create", lambda *a, **k: (_ for _ in ()).throw(Leased()))
    try:
        gq.cmd_run(gq.argparse.Namespace(cmd=["--", "no-such-cmd-xyz"], no_preflight=True))
    except Leased:
        return
    raise AssertionError("did not ask the broker")
