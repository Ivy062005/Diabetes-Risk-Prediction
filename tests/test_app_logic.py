"""Checks for the application logic. Run from the project root with:  python -m pytest -q"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("shap")

from src.report_pdf import build_pdf  # noqa: E402
from src.risk_engine import STEPS, UNSURE, Engine  # noqa: E402

ANS = dict(
    HighBP=1, HighChol=0, CholCheck=1, BMI=27, Smoker=0, Stroke=0, HeartDiseaseorAttack=0,
    PhysActivity=0, Fruits=1, Veggies=0, HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=1,
    GenHlth=3, MentHlth=0, PhysHlth=2, DiffWalk=0, Sex=1, Age=8, Education=5, Income=6,
)


@pytest.fixture(scope="module")
def eng():
    return Engine()


def test_steps_cover_every_feature_once(eng):
    listed = [f for _, _, feats in STEPS for f in feats]
    assert sorted(listed) == sorted(eng.cols)


def test_point_estimate_is_a_probability(eng):
    r = eng.assess(ANS)
    assert 0.0 <= r["point"] <= 1.0
    assert r["low"] == r["high"] == r["point"]


def test_not_sure_gives_a_range_that_contains_the_point(eng):
    r = eng.assess({**ANS, "HighBP": UNSURE, "HighChol": UNSURE})
    assert r["low"] <= r["point"] <= r["high"]
    assert r["unsure"] == ["HighBP", "HighChol"]


def test_unanswered_question_is_rejected(eng):
    with pytest.raises(ValueError):
        eng.assess({**ANS, "GenHlth": None})


def test_worse_general_health_raises_the_estimate(eng):
    assert eng.assess({**ANS, "GenHlth": 5})["point"] > eng.assess({**ANS, "GenHlth": 1})["point"]


def test_pdf_is_created(eng):
    assert build_pdf(eng.assess(ANS))[:5] == b"%PDF-"


def test_accounts_are_isolated(tmp_path, monkeypatch, eng):
    from src import auth

    monkeypatch.setattr(auth, "DB_PATH", tmp_path / "test.db")
    assert auth.register("alice", "password123", True)[0]
    assert not auth.register("alice", "password123", True)[0]
    assert not auth.register("bob", "password123", False)[0]
    assert auth.login("alice", "password123")[0]
    assert not auth.login("alice", "wrong-password")[0]
    aid = auth.save_assessment("alice", eng.assess(ANS))
    assert auth.get_assessment("bob", aid) is None
    auth.delete_assessment("bob", aid)
    assert len(auth.list_assessments("alice")) == 1
    auth.delete_account("alice")
    assert auth.list_assessments("alice") == []


def test_backend_view_writes_terminal_text_and_image(tmp_path, monkeypatch, eng, capsys):
    from src import backend_trace as bt

    monkeypatch.setattr(bt, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(bt, "OPEN_WINDOW", False)
    monkeypatch.setattr(bt, "OPEN_IN_VSCODE", False)
    png = bt.trace_result(eng.assess(ANS))
    assert png is not None and png.exists()
    assert (tmp_path / "latest_waterfall.png").exists()
    assert "SHAP contributions" in capsys.readouterr().out
