import numpy as np

from medrouter import risk


def test_pvalue_rejects_clear_safety_and_not_clear_danger():
    good = np.r_[np.zeros(380), np.ones(20)]          # 5% wrong
    bad = np.r_[np.zeros(340), np.ones(60)]           # 15% wrong
    assert risk.wsr_avg_pvalue(good, 0.10, M=20) < 0.05
    assert risk.wsr_avg_pvalue(bad, 0.10, M=20) > 0.5
    assert risk.wsr_avg_pvalue([], 0.10) == 1.0


def test_certificate_holds_on_fresh_data_at_least_1_minus_delta_of_the_time():
    """Draw cal and test from the same law many times; the test risk at tau* should exceed alpha
    (beyond sampling noise of the large test set) in at most ~delta of draws."""
    alpha, delta, viol, kept_any = 0.10, 0.05, 0, 0
    rng0 = np.random.default_rng(99)
    s_tr = rng0.random(3000)
    w_tr = (rng0.random(3000) < 0.02 + 0.3 * s_tr ** 2).astype(float)
    grid = risk.threshold_grid(s_tr, 200, risk.start_from_train(s_tr, w_tr, alpha))
    true_risk = lambda t: 0.02 + 0.1 * min(t, 1) ** 2          # P(wrong | score <= t) for score ~ U(0,1)
    for rep in range(120):
        rng = np.random.default_rng(rep)
        s = rng.random(1500)
        w = (rng.random(1500) < 0.02 + 0.3 * s ** 2).astype(float)
        c = risk.certify(s, w, grid, alpha, delta, M=5)
        if np.isfinite(c.tau):
            kept_any += 1
            viol += true_risk(c.tau) > alpha
    assert kept_any > 100 and viol / 120 <= 0.08


def test_fixed_sequence_stops_at_the_first_failure_and_keep_none_when_evidence_is_thin():
    s = np.linspace(0, 1, 50)
    w = np.ones(50)
    c = risk.certify(s, w, risk.threshold_grid(s, 20), 0.10, 0.05, M=5)
    assert c.tau == -np.inf and c.cal_coverage == 0.0


def test_group_certificates_use_bonferroni():
    rng = np.random.default_rng(0)
    s = rng.random(3000)
    w = (rng.random(3000) < 0.03).astype(float)
    g = np.where(np.arange(3000) % 2, "a", "b")
    grid = risk.threshold_grid(rng.random(1000), 50)
    sim = risk.certify_by_group(s, w, g, grid, 0.10, 0.05, M=5)
    assert set(sim) == {"a", "b"} and all(c.delta == 0.025 for c in sim.values())


def test_evaluate_and_curve():
    s = np.array([0.1, 0.2, 0.3, 0.9])
    w = np.array([0, 1, 0, 1])
    e = risk.evaluate(s, w, 0.3)
    assert e["kept"] == 3 and abs(e["risk"] - 1 / 3) < 1e-12 and e["risk_lo"] < e["risk"] < e["risk_hi"]
    cov, r = risk.risk_coverage(s, w)
    assert list(cov) == [0.25, 0.5, 0.75, 1.0] and list(r) == [0.0, 0.5, 1 / 3, 0.5]


def test_multistart_certificate_holds_and_rarely_keeps_nothing():
    """Same simulation as above with the multi-start certificate used in the analysis."""
    alpha, delta, viol, kept_any = 0.10, 0.05, 0, 0
    rng0 = np.random.default_rng(99)
    s_tr = rng0.random(3000)
    w_tr = (rng0.random(3000) < 0.02 + 0.3 * s_tr ** 2).astype(float)
    true_risk = lambda t: 0.02 + 0.1 * min(t, 1) ** 2
    for rep in range(120):
        rng = np.random.default_rng(rep)
        s = rng.random(1500)
        w = (rng.random(1500) < 0.02 + 0.3 * s ** 2).astype(float)
        c = risk.certify_from_train(s_tr, w_tr, s, w, alpha, delta, M=5, n=200)
        assert c.delta == delta / risk.STARTS
        if np.isfinite(c.tau):
            kept_any += 1
            viol += true_risk(c.tau) > alpha
    assert kept_any >= 118 and viol / 120 <= 0.08
