import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent


def test_report_builds():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/12_build_report.py")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (ROOT / "reports/site/index.html").stat().st_size > 10000
    figs = sorted((ROOT / "reports/figures").glob("0*.png"))
    assert len(figs) == 6
    html = (ROOT / "reports/site/index.html").read_text()
    assert "Honesty banner" in html and "NO-TRADE" in html and "assets/06_mrvl_lite_case_study.png" in html
    assert (ROOT / "docs/RESEARCH_REPORT.md").exists()
