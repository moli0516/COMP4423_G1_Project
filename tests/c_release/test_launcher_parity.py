"""Static parity checks for both launchers, without executing either one."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_both_launchers_share_mode_and_port_contract():
    shell = (ROOT / "Start Jerry-C.sh").read_text(encoding="utf-8")
    windows = (ROOT / "Start Jerry-C.cmd").read_text(encoding="utf-8")
    for text in (shell, windows):
        assert "--real" in text
        assert "DESKCHECK_PORT" in text
        assert "DESKCHECK_REAL_CONFIG" in text
        assert "--real-config" in text
        assert "best.pt" in text
        assert "docs/C_SOURCE_RELEASE.md" in text
        assert "127.0.0.1" in text
    assert 'config="$root/configs/app.json"' in shell
    assert 'set "DESKCHECK_REAL_CONFIG=%ROOT%configs\\app.json"' in windows
    assert '--real-config "configs/app.json"' in windows
    assert "--server.port=%PORT%" in windows
