"""
Generate diverse, deterministic 3D wheel density seeds for multi-start topology optimisation.

Seed families:
  - pert_*      : Uniform 0.5 + smooth multi-harmonic & seeded random angular symmetry breaking (no prior CAD bias)
  - vbrace      : Twin V-brace 3D spaceframe struts from hub faces to outer rim edges (high bending + axial stiffness)
  - tangent     : Crossed dual-tangent bicycle-style spokes (+/- 22 deg slant on alternating faces, high torsional/in-plane f)
  - dish        : Corrugated parabolic single-cone shell with N-fold axial waves
  - r20_warp    : Open 5-spoke tree (r20_pass1) axially rescaled & sector-warped to N
  - r22_warp    : Resonance-stiffened 5-spoke tree (r22_N5_final) warped to N
  - r28_warp    : Arch-truss + outer ring struts (r28_N8_final) warped to N (naturally >3 kHz spoke mode)
  - r29_warp    : Evolved 6-spoke lattice (r29_N6_final) warped to N
"""
import os
import json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS_DIR = os.path.join(HERE, "seeds")


def make_axis(breaks, h):
    br = np.unique(np.round(np.asarray(breaks, float), 9))
    out = [br[0]]
    for a, b in zip(br[:-1], br[1:]):
        n = max(1, int(np.ceil((b - a) / h - 1e-9)))
        out.extend(np.linspace(a, b, n + 1)[1:])
    return np.array(out)


def build_grid(W, N, seats, R=14.1, r_bore=3.0, r_hub=4.0, t_rim=0.3, rim_zone=2.5, h=0.5, h_rim=0.15, edge=3.0):
    r0 = R - t_rim - rim_zone
    r = make_axis([r_bore, r_hub, r0], h)
    rz = make_axis([r0, R - t_rim], h_rim)
    rim = np.linspace(R - t_rim, R, 2 if t_rim < 0.45 else 3)
    r = np.unique(np.round(np.concatenate([r, rz, rim]), 9))
    z = make_axis([0.0, W, edge, W - edge] + [v for sz in seats for v in sz], h)
    m = max(1, int(round(2 * np.pi * (R - t_rim) / N / (1.0 * h))))
    nt = N * m
    return r, z, nt, m


def _warp_from_npz(src_npz, W, N, seats, h=0.5, h_rim=0.15):
    d = np.load(src_npz, allow_pickle=True)
    r_src, z_src, nt_src = d["r"], d["z"], int(d["nt"])
    s_src = json.loads(str(d["setup"]))
    N_src = int(s_src["N"])
    W_src = float(s_src["W"])
    rho_src = d["rho"].reshape(len(r_src) - 1, nt_src, len(z_src) - 1)

    rc_s = 0.5 * (r_src[1:] + r_src[:-1])
    zc_s = 0.5 * (z_src[1:] + z_src[:-1])
    dth_s = 2 * np.pi / nt_src
    tc_s = (np.arange(nt_src) + 0.5) * dth_s
    A = np.concatenate([rho_src[:, -1:], rho_src, rho_src[:, :1]], axis=1)
    tcp_s = np.concatenate([[tc_s[0] - dth_s], tc_s, [tc_s[-1] + dth_s]])
    interp = RegularGridInterpolator((rc_s, tcp_s, zc_s), A, bounds_error=False, fill_value=None)

    r_dst, z_dst, nt_dst, _ = build_grid(W, N, seats, h=h, h_rim=h_rim)
    rc_d = 0.5 * (r_dst[1:] + r_dst[:-1])
    zc_d = 0.5 * (z_dst[1:] + z_dst[:-1])
    tc_d = (np.arange(nt_dst) + 0.5) * (2 * np.pi / nt_dst)

    sec_d = 2 * np.pi / N
    sec_s = 2 * np.pi / N_src
    tc_map = (tc_d % sec_d) * (sec_s / sec_d)
    zc_map = zc_d * (W_src / W)

    RR, TT, ZZ = np.meshgrid(rc_d, tc_map, zc_map, indexing="ij")
    pts = np.column_stack([RR.ravel(), TT.ravel(), ZZ.ravel()])
    rho_dst = np.clip(interp(pts), 0.0, 1.0).reshape(len(rc_d), nt_dst, len(zc_d))
    return r_dst, z_dst, nt_dst, rho_dst


def _tube_field(RR, TH, ZZ, p0_cyl, p1_cyl, radius_mm):
    """Minimum distance from 3D (x,y,z) points in one sector to line segment between (r0,th0,z0) and (r1,th1,z1)."""
    x0, y0, z0 = p0_cyl[0] * np.cos(p0_cyl[1]), p0_cyl[0] * np.sin(p0_cyl[1]), p0_cyl[2]
    x1, y1, z1 = p1_cyl[0] * np.cos(p1_cyl[1]), p1_cyl[0] * np.sin(p1_cyl[1]), p1_cyl[2]
    XX = RR * np.cos(TH)
    YY = RR * np.sin(TH)
    vx, vy, vz = x1 - x0, y1 - y0, z1 - z0
    v2 = vx * vx + vy * vy + vz * vz + 1e-12
    t = np.clip(((XX - x0) * vx + (YY - y0) * vy + (ZZ - z0) * vz) / v2, 0.0, 1.0)
    dx = XX - (x0 + t * vx)
    dy = YY - (y0 + t * vy)
    dz = ZZ - (z0 + t * vz)
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    # Soft SDF -> [0, 1] density around 0.5 at dist == radius_mm
    return 1.0 / (1.0 + np.exp((dist - radius_mm) / 0.35))


def _analytic_seed(kind, W, N, seats, seed_int=42, h=0.5, h_rim=0.15):
    r, z, nt, m = build_grid(W, N, seats, h=h, h_rim=h_rim)
    rc = 0.5 * (r[1:] + r[:-1])
    zc = 0.5 * (z[1:] + z[:-1])
    tc_sec = (np.arange(m) + 0.5) * (2 * np.pi / nt)
    RR, TH, ZZ = np.meshgrid(rc, tc_sec, zc, indexing="ij")
    sec = 2 * np.pi / N
    z_a, z_b = seats[0][0] + 0.6, seats[0][1] - 0.6
    z_mid = 0.5 * W
    rho_sec = np.zeros_like(RR)

    if kind == "vbrace":
        # Twin V-brace struts per sector bridging hub edges to split rim nodes + edge gussets
        th_c = 0.5 * sec
        pts = [
            ((4.0, th_c, z_a), (10.5, th_c - 0.16 * sec, z_mid - 0.18 * W), 0.72),
            ((4.0, th_c, z_b), (10.5, th_c + 0.16 * sec, z_mid + 0.18 * W), 0.72),
            ((10.5, th_c - 0.16 * sec, z_mid - 0.18 * W), (13.7, th_c - 0.28 * sec, 1.8), 0.65),
            ((10.5, th_c - 0.16 * sec, z_mid - 0.18 * W), (13.7, th_c + 0.05 * sec, z_mid - 0.12 * W), 0.62),
            ((10.5, th_c + 0.16 * sec, z_mid + 0.18 * W), (13.7, th_c + 0.28 * sec, W - 1.8), 0.65),
            ((10.5, th_c + 0.16 * sec, z_mid + 0.18 * W), (13.7, th_c - 0.05 * sec, z_mid + 0.12 * W), 0.62),
        ]
        for p0, p1, rad in pts:
            rho_sec = np.maximum(rho_sec, _tube_field(RR, TH, ZZ, p0, p1, rad))
        rho_sec = np.clip(0.02 + 0.96 * rho_sec, 0.02, 0.99)

    elif kind == "tangent":
        # Dual crossed tangential struts (+/- slant) for high in-plane shear stiffness
        th_c = 0.5 * sec
        dth = 0.42 * sec
        pts = [
            ((4.0, th_c - 0.15 * sec, z_a), (13.7, th_c + dth, 2.2), 0.72),
            ((4.0, th_c + 0.15 * sec, z_b), (13.7, th_c - dth, W - 2.2), 0.72),
            ((4.0, th_c, z_mid), (8.8, th_c, z_mid), 0.60),
            ((8.8, th_c, z_mid), (13.7, th_c - 0.20 * sec, z_mid - 0.15 * W), 0.58),
            ((8.8, th_c, z_mid), (13.7, th_c + 0.20 * sec, z_mid + 0.15 * W), 0.58),
        ]
        for p0, p1, rad in pts:
            rho_sec = np.maximum(rho_sec, _tube_field(RR, TH, ZZ, p0, p1, rad))
        rho_sec = np.clip(0.02 + 0.96 * rho_sec, 0.02, 0.99)

    elif kind == "dish_truss":
        # Corrugated single-cone curved shell + rim edge arches
        s_r = np.clip((RR - 4.0) / 9.8, 0.0, 1.0)
        z_wave = z_mid + 0.30 * W * s_r * np.cos(N * TH)
        sheet = np.exp(-((ZZ - z_wave) ** 2) / (2 * 0.65 ** 2))
        # Taper void pockets out of thin regions cleanly
        pocket = 0.5 + 0.5 * np.cos(N * (TH - 0.5 * sec))
        rho_sec = np.clip(0.05 + 0.85 * sheet * (0.35 + 0.65 * pocket), 0.02, 0.98)

    elif kind.startswith("pert"):
        rng = np.random.default_rng(seed_int)
        amp = 0.08 if kind == "pert_low" else 0.16
        # Smooth multi-harmonic + random 3D perturbation on sector (periodic at 0 & sec)
        noise = rng.normal(0.0, 1.0, size=RR.shape)
        noise = ndimage.gaussian_filter(noise, sigma=(1.6, 1.8, 1.6), mode=("nearest", "wrap", "nearest"))
        noise /= max(1e-6, float(np.std(noise)))
        harm = np.cos(N * TH) + 0.5 * np.sin(2 * N * TH + 0.4) * np.cos(np.pi * (ZZ - z_mid) / W)
        rho_sec = np.clip(0.50 + amp * (0.65 * harm / 1.4 + 0.35 * noise), 0.15, 0.85)
    else:
        raise ValueError(f"Unknown seed kind: {kind}")

    # Enforce fixed hub & rim skin cleanly
    hub = (RR < 4.0) & (ZZ > seats[0][0]) & (ZZ < seats[0][1])
    rim = RR > (14.1 - 0.3)
    rho_sec = np.where(hub | rim, 1.0, rho_sec)
    rho = np.tile(rho_sec, (1, N, 1)).astype(np.float32)
    return r, z, nt, rho


def generate_all(out_dir=SEEDS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    configs = [
        ("front", 13.2, [[4.1, 9.1]]),
        ("rear", 17.2, [[6.1, 11.1]]),
    ]
    warps = [
        ("r20", os.path.join(SEEDS_DIR, "r20_pass1.npz")),
        ("r22", os.path.join(SEEDS_DIR, "r22_N5_final.npz")),
        ("r28", os.path.join(SEEDS_DIR, "r28_N8_final.npz")),
        ("r29", os.path.join(SEEDS_DIR, "r29_N6_final.npz")),
        ("f23", os.path.join(SEEDS_DIR, "f23_N6_final.npz")),
    ]
    created = []
    for tag, W, seats in configs:
        for N in (4, 5, 6, 7, 8):
            for wname, wpath in warps:
                if not os.path.exists(wpath):
                    continue
                r, z, nt, rho = _warp_from_npz(wpath, W, N, seats)
                fn = f"v2_{tag}_N{N}_{wname}.npz"
                np.savez_compressed(os.path.join(out_dir, fn), r=r, z=z, nt=np.int64(nt), rho=rho.astype(np.float32))
                created.append((fn, float(rho.mean()), float(rho.std(axis=1).mean())))
            for kind, s_int in [("vbrace", 1), ("tangent", 2), ("dish_truss", 3), ("pert_low", 11 + N), ("pert_hi", 101 + N), ("pert_hi_b", 201 + N)]:
                akind = "pert_hi" if kind == "pert_hi_b" else kind
                r, z, nt, rho = _analytic_seed(akind, W, N, seats, seed_int=s_int)
                fn = f"v2_{tag}_N{N}_{kind}.npz"
                np.savez_compressed(os.path.join(out_dir, fn), r=r, z=z, nt=np.int64(nt), rho=rho.astype(np.float32))
                created.append((fn, float(rho.mean()), float(rho.std(axis=1).mean())))
    print(f"Generated {len(created)} seeds in {out_dir}")
    for fn, mr, ts in created[:14]:
        print(f"  {fn:34s} mean_rho={mr:.3f} theta_std={ts:.3f}")


if __name__ == "__main__":
    generate_all()
