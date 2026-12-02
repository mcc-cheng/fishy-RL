"""The strategy-comparison script, run on two tiny games."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from fish.value_net import ValueNet, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_insights_runs_and_writes_its_files(tmp_path):
    torch.manual_seed(0)
    checkpoint = tmp_path / "net.pt"
    save(ValueNet(hidden=16, layers=1), str(checkpoint), particles=16, max_asks=3)
    out = tmp_path / "insights.csv"
    run = subprocess.run(
        [sys.executable, "scripts/insights.py", "--games", "2", "--checkpoint", str(checkpoint),
         "--out", str(out), "--heuristic-particles", "20", "--probe-particles", "16",
         "--max-actions", "40"],
        cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stderr
    assert "1. Decisions compared" in run.stdout and "5. Where each side's sets came from" in run.stdout
    lines = out.read_text().strip().splitlines()
    assert lines[0].startswith("game,move,seat,same,solver_kind,heuristic_kind")
    assert len(lines) > 1  # at least one compared decision in 40 moves
    assert (tmp_path / "insights.txt").read_text().startswith("2 games")
