"""Physics functions on synthetic flows with known answers.

Each test names the failure it guards against: a sign flip, a wrong axis, a missing
factor of 2, or a spectrum normalisation that would make the -5/3 comparison meaningless.
"""
import numpy as np
import pytest

from pvd import physics as P
from pvd import synthetic as S
from pvd import stats as ST


def interior(a, m=3):
    return a[m:-m, m:-m]


def test_solid_body_vorticity_is_two_omega_and_divergence_free():
    # Guards: sign convention (CCW on screen = positive) and the factor 2.
    f = S.solid_body(64, 64, omega=0.05)
    assert np.allclose(interior(P.vorticity(f)), 0.10, atol=1e-6)
    assert np.allclose(interior(P.divergence(f)), 0.0, atol=1e-6)


def test_source_divergence_is_two_s_and_irrotational():
    f = S.source(64, 64, s=0.05)
    assert np.allclose(interior(P.divergence(f)), 0.10, atol=1e-6)
    assert np.allclose(interior(P.vorticity(f)), 0.0, atol=1e-6)


def test_shear_has_vorticity_without_swirl():
    # u = a*y (y up) -> omega = -a. Catches a swapped row/column derivative.
    f = S.shear(64, 64, a=0.05)
    assert np.allclose(interior(P.vorticity(f)), -0.05, atol=1e-6)


def test_uniform_drift_has_no_structure():
    f = S.uniform(64, 64, 1.0, 0.5)
    assert np.allclose(P.vorticity(f), 0) and np.allclose(P.divergence(f), 0)


@pytest.mark.parametrize("slope", [-5 / 3, -3.0, -1.0])
def test_spectrum_slope_recovered(slope):
    # A field built with E(k) ~ k^slope must come back with that slope (+-0.15) over the
    # fitting range. Guards the 2*pi*k shell factor and the radial binning.
    f = S.powerlaw_field(256, slope=slope, seed=1)
    k, E = P.energy_spectrum(f, window=False)
    s, _ = P.fit_slope(k, E, k_lo=4, k_hi=64)
    assert abs(s - slope) < 0.15, s


def test_spectrum_parseval():
    # sum_k E(k) must equal the mean kinetic energy (up to the corner modes beyond kmax).
    f = S.powerlaw_field(128, slope=-5 / 3, seed=2)
    k, E = P.energy_spectrum(f, window=False)
    ke = 0.5 * (f ** 2).sum(-1).mean()
    assert 0.9 * ke < E.sum() <= ke * 1.0001


def test_solenoidal_field_has_small_divergence():
    f = S.powerlaw_field(128, seed=3)
    assert P.divergence(f).std() < 0.2 * P.vorticity(f).std()


def test_advection_residual_zero_for_pure_translation_and_large_for_noise():
    # A texture shifted by exactly (2, 1) px with the right flow must warp back almost perfectly;
    # with an unrelated next frame the residual ratio must be ~1 or more.
    rng = np.random.default_rng(0)
    import cv2
    base = cv2.GaussianBlur(rng.random((96, 96)).astype(np.float32), (0, 0), 2)
    base = (255 * (base - base.min()) / np.ptp(base)).astype(np.uint8)
    nxt = np.roll(np.roll(base, 1, axis=0), 2, axis=1)
    frames = np.stack([base, nxt])[..., None].repeat(3, -1)
    flow = np.zeros((1, 96, 96, 2), np.float32)
    flow[..., 0], flow[..., 1] = 2, 1
    m = np.zeros((1, 96, 96), bool)
    m[:, 8:-8, 8:-8] = True
    good = P.advection_residual(frames, flow, m)
    bad = P.advection_residual(np.stack([base, rng.integers(0, 255, (96, 96), dtype=np.uint8)])[..., None].repeat(3, -1),
                               flow, m)
    assert good["adv_ratio"] < 0.05
    assert bad["adv_ratio"] > 0.5


def test_flicker_peak_found_at_injected_frequency():
    T, fps = 80, 16.0
    t = np.arange(T)
    flow = np.ones((T, 8, 8, 2), np.float32)
    flow *= (1 + 0.5 * np.sin(2 * np.pi * 3.0 * t / fps))[:, None, None, None]
    r = P.temporal_stats(flow, fps=fps)
    assert abs(r["flicker_freq"] - 3.0) < 0.25
    assert r["flicker_peak"] > 20


def test_buoyancy_sign():
    up = S.uniform(32, 32, 0.0, 1.0)[None]       # moving up
    down = S.uniform(32, 32, 0.0, -1.0)[None]
    assert P.buoyancy(up)["up_cos"] == pytest.approx(1.0)
    assert P.buoyancy(down)["up_cos"] == pytest.approx(-1.0)


def test_toy_smoke_flow_moves_the_content():
    # The simulator's true flow must transport its own frames (low advection residual),
    # and the 'swim' fake must not. This is the property the residual feature relies on.
    # Measured on the plume (brightness > 40), where the content is.
    fr, fl = S.toy_smoke(32, 96, "real", seed=0)
    fs, fls = S.toy_smoke(32, 96, "swim", seed=0)
    r = P.advection_residual(fr, fl, fr[:-1].mean(-1) > 40)["adv_l1"]
    s = P.advection_residual(fs, fls, fs[:-1].mean(-1) > 40)["adv_l1"]
    assert s > 3 * r, (r, s)


def test_cluster_bootstrap_ci_contains_point_and_is_wider_than_clip_level():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 6)
    g_eff = rng.normal(0, 1, 20)[groups]          # strong group effect
    y = np.r_[np.zeros(60), np.ones(60)].astype(int)
    x = g_eff + rng.normal(0, 0.2, 120) + 0.5 * y
    p, lo, hi = ST.bootstrap_ci(ST.auc, y, x, groups, n_boot=500)
    p2, lo2, hi2 = ST.bootstrap_ci(ST.auc, y, x, None, n_boot=500)
    assert lo <= p <= hi
    assert (hi - lo) > (hi2 - lo2)


def test_cohens_d_sign_and_scale():
    a = np.random.default_rng(0).normal(0, 1, 5000)
    b = np.random.default_rng(1).normal(0.5, 1, 5000)
    assert ST.cohens_d(a, b) == pytest.approx(0.5, abs=0.05)


def test_trajectory_recovers_gravity_and_flags_teleport():
    # On the toy ball's TRUE flow: vertical acceleration = g (0.35) for real, g/4 for floaty;
    # a 25 px teleport must give a larger velocity jump than a real bounce.
    def stats(v):
        fr, fl = S.toy_ball(64, 160, v)
        m = np.abs(fl).sum(-1) > 0
        return P.trajectory_stats(fl, m)
    assert stats("real")["vacc_med"] == pytest.approx(0.35, abs=0.02)
    assert stats("floaty")["vacc_med"] == pytest.approx(0.0875, abs=0.02)
    # The real bounce is itself a legitimate jump (~2.6); the teleport is ~2.5x larger, the
    # passthrough (no collision at all) has almost none.
    assert stats("teleport")["jump_rel"] > 2 * stats("real")["jump_rel"]
    assert stats("passthrough")["jump_rel"] < 0.2 * stats("real")["jump_rel"]


def test_pipeline_recovers_gravity_and_flags_teleport_and_vanishing():
    # The REAL pipeline (RAFT flow + heuristic motion mask), not the true flow.
    # Guards the bug found on 2026-11-21: the mask was 84 % background, which diluted the ball's
    # velocity until real gravity (0.35) measured 0.046 and floaty (0.087) measured 0.007.
    from pvd import flow as FL, masks as MK

    def stats(v):
        fr, _ = S.toy_ball(64, 160, v)
        fl = FL.raft(fr)
        return P.trajectory_stats(fl, MK.motion_mask(fl, fr))
    real, floaty, tele, gone = (stats(v) for v in ["real", "floaty", "teleport", "passthrough"])
    assert real["vacc_med"] > 0.15                      # measured 0.218; was 0.046
    assert real["vacc_med"] > 1.5 * floaty["vacc_med"]   # measured 1.8x; was 6.6x of almost nothing
    assert tele["jump_rel"] > 2 * real["jump_rel"]       # measured 6.4 vs 2.5
    # The ball sinks through the floor and vanishes: the pipeline sees the object disappear,
    # which must look like a huge velocity change (measured 320 vs 2.5), not like a smooth fall.
    assert gone["jump_rel"] > 10 * real["jump_rel"]


def test_silence_meter_recovers_known_padding():
    # The voice tutorial's whole argument rests on this number. Guards a hop/frame off-by-one or a
    # threshold measured against the wrong reference (absolute instead of the file's loudest frame).
    from pvd import audio as A
    rng = np.random.default_rng(0)
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000) * (1 + 0.3 * rng.standard_normal(16000))
    for lead, trail in [(0.5, 0.25), (0.0, 0.0), (1.2, 0.6)]:
        x = np.r_[np.zeros(int(lead * 16000)), tone, np.zeros(int(trail * 16000))].astype(np.float32)
        s = A.silence(x)
        assert abs(s["lead_s"] - lead) <= 0.02 and abs(s["trail_s"] - trail) <= 0.02, s
        assert abs(len(A.trim(x)) / 16000 - 1.0) <= 0.03


def test_blockiness_rises_with_jpeg_compression():
    # Guards the 8x8 border offset in images.blockiness (7::8). With the offset wrong, the borders
    # measured are random columns and the score stays at ~1 for every quality.
    import io
    from PIL import Image
    from pvd import images as I
    rng = np.random.default_rng(0)
    import cv2
    g = (255 * cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 2.5)).astype(np.uint8)
    g = cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX)

    def jpeg(q):
        b = io.BytesIO(); Image.fromarray(g).save(b, "JPEG", quality=q); return np.asarray(Image.open(b))
    raw, q90, q60 = I.blockiness(g), I.blockiness(jpeg(90)), I.blockiness(jpeg(60))
    assert abs(raw - 1) < 0.05 and q60 > q90 > raw + 0.05, (raw, q90, q60)
