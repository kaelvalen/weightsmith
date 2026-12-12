import json

from weightsmith_runtime import cli, doctor


def test_collect_report_and_format(tmp_path):
    report = doctor.collect_report(tmp_path)
    assert report["ok"] is True
    assert report["torch"]["installed"] is True
    assert report["workspace"]["writable"] is True
    assert report["workspace"]["path"] == str(tmp_path)
    assert report["sandbox"]["unsafe_override"] is False

    text = doctor.format_report(report)
    assert "torch" in text
    assert "workspace" in text
    assert "status      ok" in text


def test_cli_doctor_json_and_text(tmp_path, capsys):
    rc = cli.main(["--workspace", str(tmp_path), "doctor", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["workspace"]["path"] == str(tmp_path)

    rc = cli.main(["--workspace", str(tmp_path), "doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "status      ok" in out


def test_doctor_warns_on_unsafe_pynode_env(tmp_path, monkeypatch):
    monkeypatch.setenv("WEIGHTSMITH_UNSAFE_PYTHON_NODE", "1")
    report = doctor.collect_report(tmp_path)
    assert report["sandbox"]["unsafe_override"] is True
    assert any("WEIGHTSMITH_UNSAFE_PYTHON_NODE=1" in w for w in report["warnings"])
