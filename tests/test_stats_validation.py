import numpy as np
import pytest

from anaram.stats_validation import (
    best_threshold, bootstrap_ci, classification_report, cohen_kappa,
    expected_calibration_error, krippendorff_alpha_nominal, wilson_interval,
)


def test_kappa_perfect_and_chance():
    assert cohen_kappa(list("aabb"), list("aabb")) == pytest.approx(1.0)
    assert cohen_kappa(list("aabb"), list("abab")) == pytest.approx(0.0)


def test_krippendorff_matches_kappa_for_two_raters_and_handles_gaps():
    rng = np.random.default_rng(3)
    truth = rng.integers(0, 3, 400)
    r1 = np.where(rng.random(400) < 0.85, truth, rng.integers(0, 3, 400))
    r2 = np.where(rng.random(400) < 0.85, truth, rng.integers(0, 3, 400))
    alpha = krippendorff_alpha_nominal([[int(x), int(y)] for x, y in zip(r1, r2)])
    assert alpha == pytest.approx(cohen_kappa(r1, r2), abs=0.02)
    assert krippendorff_alpha_nominal([["a", "a"], ["b", "b"], ["a", None], ["b", "b"]]) == pytest.approx(1.0)


def test_wilson_handles_perfect_small_sample():
    ci = wilson_interval(11, 11)
    assert ci["estimate"] == 1.0 and 0.70 < ci["lo"] < 0.75 and ci["hi"] == pytest.approx(1.0)


def test_bootstrap_ci_contains_mean():
    r = bootstrap_ci(np.random.default_rng(1).normal(5, 1, 200))
    assert r["lo"] < 5 < r["hi"]


def test_classification_report_accuracy():
    rep = classification_report(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert rep["accuracy"] == 0.75 and rep["per_class"]["b"]["recall"] == 1.0


def test_ece_zero_for_calibrated():
    p = [0.9] * 10 + [0.1] * 10
    c = [1] * 9 + [0] + [1] + [0] * 9
    assert expected_calibration_error(p, c)["ece"] == pytest.approx(0.0, abs=1e-9)


def test_best_threshold_respects_false_refusal_cap():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(1, 1, 400), rng.normal(-2, 1, 400)
    out = best_threshold(pos, neg, max_false_refusal=0.05)
    assert out["false_refusal"] <= 0.06 and out["unanswerable_refused"] > 0.9
