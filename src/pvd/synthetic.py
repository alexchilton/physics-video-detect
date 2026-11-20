"""Synthetic fields and a toy smoke simulator with KNOWN answers.

These are the "simple examples" used in the notebooks and tests:
  * analytic flows (solid-body rotation, source, uniform drift, shear) with known vorticity/divergence;
  * a random velocity field with a prescribed power-law energy spectrum (e.g. Kolmogorov -5/3);
  * a tiny 2D smoke simulator (semi-Lagrangian advection of density by a buoyant, turbulent,
    divergence-free velocity), plus "fake" variants that each break ONE physical property:
        swim    - texture re-synthesises in place instead of being carried by the flow
        flicker - periodic brightness pulsing and a texture jump every 16 frames (chunk seams)
        smooth  - small eddies removed (spectrum too steep, too laminar)
        sink    - buoyancy reversed: the smoke falls
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- analytic flows


def grid(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centred coordinates with origin at the image centre, x right, y UP."""
    x = np.arange(w) - (w - 1) / 2
    y = (h - 1) / 2 - np.arange(h)
    return np.meshgrid(x, y)


def to_image_flow(u: np.ndarray, v_up: np.ndarray) -> np.ndarray:
    """(u, v_up) in a y-up frame -> (H,W,2) flow in image convention (v down)."""
    return np.stack([u, -v_up], -1).astype(np.float32)


def solid_body(h: int = 64, w: int = 64, omega: float = 0.05) -> np.ndarray:
    """Counter-clockwise rigid rotation: u = -omega*y, v = omega*x. Vorticity = 2*omega, div = 0."""
    X, Y = grid(h, w)
    return to_image_flow(-omega * Y, omega * X)


def source(h: int = 64, w: int = 64, s: float = 0.05) -> np.ndarray:
    """Radial outflow u = s*x, v = s*y. Divergence = 2*s, vorticity = 0."""
    X, Y = grid(h, w)
    return to_image_flow(s * X, s * Y)


def uniform(h: int = 64, w: int = 64, u: float = 1.0, v_up: float = 0.5) -> np.ndarray:
    """Constant drift. Vorticity = divergence = 0."""
    return to_image_flow(np.full((h, w), u), np.full((h, w), v_up))


def shear(h: int = 64, w: int = 64, a: float = 0.05) -> np.ndarray:
    """u = a*y (y up), v = 0. Vorticity = -a, div = 0: rotation without any visible swirl."""
    X, Y = grid(h, w)
    return to_image_flow(a * Y, np.zeros_like(X))


def powerlaw_field(n: int = 256, slope: float = -5 / 3, seed: int = 0, solenoidal: bool = True) -> np.ndarray:
    """Random periodic (n,n,2) velocity field whose radially summed spectrum E(k) ~ k^slope.

    In 2D, E(k) = (annulus circumference ~ 2*pi*k) * |u_hat(k)|^2, so |u_hat| ~ k^((slope-1)/2).
    With solenoidal=True the field is the curl of a streamfunction psi, so div = 0 exactly
    (in the spectral sense), with |psi_hat| = |u_hat| / k.
    """
    rng = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(n) * n
    KX, KY = np.meshgrid(k1, k1)
    K = np.hypot(KX, KY)
    K[0, 0] = 1.0
    amp = K ** ((slope - 1) / 2)
    amp[0, 0] = 0.0
    if solenoidal:
        psi_hat = amp / K * np.exp(2j * np.pi * rng.random((n, n)))
        psi = np.real(np.fft.ifft2(psi_hat))
        # u = d psi / dy, v = -d psi / dx in a y-up frame; spectral derivatives keep it exact
        dpsi_dx = np.real(np.fft.ifft2(1j * KX * np.fft.fft2(psi)))
        dpsi_drow = np.real(np.fft.ifft2(1j * KY * np.fft.fft2(psi)))
        u, v_up = -dpsi_drow, -dpsi_dx     # d/dy = -d/drow
    else:
        u = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
        v_up = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((n, n)))))
    f = to_image_flow(u, v_up)
    return f / (np.sqrt((f ** 2).sum(-1).mean()) + 1e-12)   # unit RMS speed


# ---------------------------------------------------------------- toy smoke


def _advect(q: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Semi-Lagrangian: q_new(x) = q(x - vel). u right, v down (image), unit time step."""
    import cv2
    h, w = q.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(q.astype(np.float32), gx - u.astype(np.float32), gy - v.astype(np.float32),
                     interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def toy_smoke(n_frames: int = 80, size: int = 160, variant: str = "real", seed: int = 0,
              turb: float = 1.6, rise: float = 2.5, substeps: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Render a rising smoke plume. Returns (frames uint8 (T,H,W,3), true flow (T-1,H,W,2)).

    The velocity is a buoyant updraft plus a turbulent, divergence-free field whose Fourier
    phases rotate at the eddy-turnover rate ~ k^(2/3), so small eddies decorrelate faster.
    The density is advected by that velocity. For the real variant, the image content
    really is transported by the flow, which is what the advection residual tests.
    """
    rng = np.random.default_rng(seed)
    h = w = size
    k1 = np.fft.fftfreq(size) * size
    KX, KY = np.meshgrid(k1, k1)
    K = np.hypot(KX, KY)
    K[0, 0] = 1
    kcut = 6 if variant == "smooth" else size / 3
    amp = K ** ((-5 / 3 - 1) / 2) / K * (K < kcut) * (K > 1.5)
    phase = np.exp(2j * np.pi * rng.random((size, size)))
    omega_k = 0.08 * K ** (2 / 3)
    X = np.arange(w) - w / 2
    rows = np.arange(h)
    plume = np.exp(-(X / (0.18 * w)) ** 2)[None, :] * (0.4 + 0.6 * (1 - rows / h))[:, None]
    sign = -1.0 if variant != "sink" else 1.0          # image v: negative = up
    src = np.exp(-(X / (0.06 * w)) ** 2)[None, :] * np.exp(-((rows - (0.9 if sign < 0 else 0.1) * h) / 4.0) ** 2)[:, None]
    rho = np.zeros((h, w), np.float32)
    frames, flows = [], []
    texture = None
    for t in range(n_frames + 20):                     # 20 warm-up frames fill the plume
        ph = phase * np.exp(1j * omega_k * t)
        psi = np.real(np.fft.ifft2(amp * ph))
        u = np.real(np.fft.ifft2(1j * KY * np.fft.fft2(psi)))
        v = -np.real(np.fft.ifft2(1j * KX * np.fft.fft2(psi)))
        s = turb / (np.sqrt((u ** 2 + v ** 2).mean()) + 1e-12)
        u, v = u * s * plume, v * s * plume + sign * rise * plume
        for _ in range(substeps):
            rho = _advect(rho, u / substeps, v / substeps)
        rho = 0.985 * rho + 0.5 * src
        if t < 20:
            continue
        img = rho.copy()
        tt = t - 20
        if variant == "swim":
            # texture changes in place: modulate by fresh smooth noise every frame
            noise = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * (K < 12)))
            img = img * (1 + 0.6 * noise / (noise.std() + 1e-8))
        if variant == "flicker":
            img = img * (1 + 0.25 * np.sin(2 * np.pi * tt / 5.33))     # 3 Hz at 16 fps
            if tt % 16 == 0 or texture is None:
                tex = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((h, w))) * (K < 16)))
                texture = 1 + 0.35 * tex / (tex.std() + 1e-8)
            img = img * texture
        img = np.clip(img / 2.5, 0, 1)
        rgb = (25 + 215 * img)[..., None] * np.array([1.0, 1.0, 1.02])
        rgb = rgb + rng.normal(0, 0.8, rgb.shape)               # sensor noise
        frames.append(np.clip(rgb, 0, 255).astype(np.uint8))
        flows.append(np.stack([u, v], -1).astype(np.float32))
    # flows[t] is the velocity that produced frame t from t-1, so the t -> t+1 flow is flows[t+1]
    return np.stack(frames), np.stack(flows[1:])


TOY_VARIANTS = ["real", "swim", "flicker", "smooth", "sink"]


# ---------------------------------------------------------------- toy rigid body (falling ball)
BALL_VARIANTS = ["real", "floaty", "morph", "teleport", "passthrough"]


def toy_ball(n_frames: int = 64, size: int = 160, variant: str = "real", seed: int = 0,
             g: float = 0.35, restitution: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """A shaded ball thrown sideways, falling under gravity onto a floor, over a textured wall.

    Returns (frames uint8 (T,H,W,3), true flow (T-1,H,W,2)): the ball's displacement inside the
    ball, zero elsewhere. Each fake breaks one property that generated crash / fall scenes break:
        floaty      - gravity 4x too weak (slow, dreamy motion)
        morph       - radius and colour drift: the object does not keep its identity
        teleport    - the ball jumps 25 px sideways at frame n/2
        passthrough - no collision: the ball sinks through the floor
    """
    import cv2
    rng = np.random.default_rng(seed)
    h = w = size
    floor = int(0.82 * h)
    tex = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 3)
    tex = (tex - tex.min()) / np.ptp(tex)
    bg = np.stack([90 + 50 * tex, 80 + 45 * tex, 70 + 40 * tex], -1)
    bg[floor:] = np.array([60, 55, 50]) + 30 * tex[floor:, :, None]
    gg = g / 4 if variant == "floaty" else g
    r0, x, y, vx, vy = 9.0, 20.0, 25.0, 1.6, 0.0
    pos = []
    for t in range(n_frames):
        r = r0 * (1 + 0.35 * np.sin(t / 5)) if variant == "morph" else r0
        pos.append((x, y, r))
        vy += gg
        x, y = x + vx, y + vy
        if variant == "teleport" and t == n_frames // 2:
            x += 25
        if y + r >= floor and variant != "passthrough" and vy > 0:
            y, vy = floor - r, -restitution * vy
        if x + r >= w - 2 or x - r <= 2:
            vx = -vx
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames, flows = [], []
    for t, (x, y, r) in enumerate(pos):
        img = bg.copy()
        cv2.ellipse(img, (int(x), int(floor + 3)), (int(r * 1.1), 3), 0, 0, 360, (35, 32, 30), -1)  # shadow
        d = np.hypot(xx - x, yy - y)
        inside = d <= r
        shade = np.clip(1.15 - ((xx - x + 0.4 * r) ** 2 + (yy - y + 0.4 * r) ** 2) / (2.2 * r * r), 0.35, 1.15)
        col = np.array([200, 60, 50]) if variant != "morph" else np.array([200, 60 + 60 * np.sin(t / 7) ** 2, 50 + 80 * (t / n_frames)])
        img[inside] = (col * shade[inside, None])
        if variant == "passthrough":
            img[floor:] = bg[floor:]          # the floor is drawn over the sinking ball
        frames.append(np.clip(img + rng.normal(0, 1.0, img.shape), 0, 255).astype(np.uint8))
        if t + 1 < len(pos):
            x2, y2, _ = pos[t + 1]
            f = np.zeros((h, w, 2), np.float32)
            f[inside] = (x2 - x, y2 - y)
            flows.append(f)
    return np.stack(frames), np.stack(flows)
