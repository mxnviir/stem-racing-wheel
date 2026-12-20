"""
rolling_dynamics: the wheel ROLLING, not a set of static snapshots.

The wheel spins at Omega on its (clamped) bearing seats; the 20 N contact patch stays fixed in the ground frame,
so in the wheel's own (rotating) frame it travels round the rim once per revolution and every point of the rim
is loaded only while the patch passes. The response is solved in the rotating frame, including inertia:

    M u'' + (C + Omega G) u' + (K + (Omega/Omega0)^2 K_sigma - Omega^2 M_xy) u = F(theta_L(t)),  theta_L = -Omega t
      G        Coriolis (gyroscopic) matrix, 2 rho * skew(e_z): couples in-plane motion, splits forward/backward waves
      M_xy     spin softening (centrifugal force grows with the radial displacement)
      K_sigma  stress stiffening from the centrifugal prestress (geometric stiffness at Omega0)
      C        modal damping, zeta per mode (resin loss factor; 0.02 assumed)
plus the static centrifugal stress, which is added to every instant (the static check treats spin separately).

Method (exact at Omega -> 0, where it reproduces the static check):
  * modes of (K, M) with the seats clamped; the rotating terms are projected on them (reduced gyroscopic model,
    rebuilt at every speed without new eigen solves);
  * the moving patch is sampled every 1 deg round the full wheel; its modal forces are Fourier-transformed in time
    and the periodic steady state is solved harmonic by harmonic (frequency h*Omega) - so a resonance between a
    load harmonic and a (speed-dependent) natural frequency is captured exactly;
  * stresses by MODE ACCELERATION: sigma(t) = sigma_static(t) + sum_k sigma_k (q_k(t) - f_k(t)/w_k^2). The local
    stress under the patch comes from the exact static solution, the modes add only the dynamic part, so the modal
    truncation does not cut the contact-patch stress;
  * the wheel is 5-fold symmetric and so is the steady state: stresses are evaluated while the patch crosses one
    sector (every 1 deg), as in the static check;
  * speed sweep 0..rpm_max (steady state at each speed: conservative, the car passes through each speed briefly).
"""
import sys, json, time, math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from fem3d import Model3D, Material, _vm_s1
import verify_organic as vo


def press_forces(m, s, angles):
    """20 N radial press patches (same profile as verify_organic.loads) at the given angles (rad, absolute)."""
    R, W = s["R"], s["W"]
    th_ = lambda x: np.arctan2(x[1], x[0]); r_ = lambda x: np.hypot(x[0], x[1])
    d_ = lambda x, c: np.angle(np.exp(1j * (th_(x) - c)))
    cos2 = lambda d, a: np.where(np.abs(d) < a, np.cos(0.5 * np.pi * d / a)**2, 0.0)
    ch = float(s.get("chamfer", 0.0))
    outer = ((lambda x: r_(x) > R - 0.06) if ch <= 0 else
             (lambda x: (r_(x) > R - 0.06) & (x[2] > ch + 0.02) & (x[2] < W - ch - 0.02)))
    bf = m.mesh.boundary_facets()
    mid = m.mesh.p[:, m.mesh.facets[:, bf]].mean(axis=1)
    for c in angles:
        sel = outer(mid) & (np.abs(d_(mid, c)) < np.deg2rad(14))
        wf = lambda x, c=c: cos2(d_(x, c), np.deg2rad(12))
        dirn = lambda x, c=c: np.array([-np.cos(c) + 0 * x[0], -np.sin(c) + 0 * x[0], 0 * x[0]])
        yield m.traction_weighted(bf[sel], wf, dirn, s["F"])[0]


def modes(K, M, I, k):
    """Lowest k modes (rad/s, mass-normalised full vectors) with dofs outside I clamped. Symmetric shift-invert."""
    import pypardiso
    Kc, Mc = K[I][:, I].tocsr(), M[I][:, I].tocsr()
    solver = pypardiso.PyPardisoSolver(); solver.factorize(Kc)
    op = spla.LinearOperator(Kc.shape, matvec=lambda x: solver.solve(Kc, np.ascontiguousarray(x)), dtype=float)
    w2, V = spla.eigsh(Kc, k=k, M=Mc, sigma=0.0, which="LM", OPinv=op)
    solver.free_memory(everything=True)
    o = np.argsort(w2); w2, V = w2[o], V[:, o]
    V /= np.sqrt(np.einsum("ik,ik->k", V, Mc @ V))
    Phi = np.zeros((K.shape[0], k)); Phi[I] = V
    return np.sqrt(np.maximum(w2, 0)), Phi


def run(geom, s, h=0.6, h_min=0.25, edge=0.2, n_modes=80, zeta=0.02, rpm_max=20000.0, rpm_step=250.0,
        n_sector=72, q_cand=0.25, log=print):
    t0 = time.time()
    P, T = (vo.mesh_step(geom, h, h_min, edge=edge) if str(geom).lower().endswith((".step", ".stp"))
            else vo.mesh_stl(geom, h, h_min))
    mat = Material(s.get("material", "m"), s["E"], s["nu"], s["rho"], s.get("strength", 42.0))
    allow = mat.strength / 2
    m = Model3D(P, T, mat)
    nd = m.ndofs
    log(f"mesh {P.shape[1]} nodes, {T.shape[1]} tets, {nd} dof [{time.time() - t0:.0f}s]")
    K, M = m.stiffness(), m.mass_matrix()
    _, _, D = vo.loads(m, dict(s, lcs=[]), 1)                      # clamped bearing seats (same as the check)
    D = np.unique(np.concatenate(D)).astype(np.int64)
    I = np.setdiff1d(np.arange(nd), D)
    # --- rotating-frame matrices (M = Ms (x) I3 because dof = 3*node + component)
    Ms = M[0::3, 0::3].tocoo()
    def kron_c(Mscal, comp_pairs):
        rows, cols, vals = [], [], []
        for (a, b, f) in comp_pairs:
            rows.append(3 * Mscal.row + a); cols.append(3 * Mscal.col + b); vals.append(f * Mscal.data)
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nd, nd))
    G1 = kron_c(Ms, [(0, 1, -2.0), (1, 0, 2.0)])                  # Coriolis per unit Omega: 2 Ms (x) [[0,-1],[1,0]]
    Mxy = kron_c(Ms, [(0, 0, 1.0), (1, 1, 1.0)])                   # spin softening per unit Omega^2
    W0 = rpm_max * 2 * np.pi / 60
    u_c = m.solve(K, m.centrifugal(W0), [D])                       # centrifugal response at Omega0
    Ks0 = m.geometric_stiffness(u_c)                               # its stress stiffening
    vm_c, s1_c, _ = _vm_s1(m.nodal_stress(u_c))
    log(f"centrifugal at {rpm_max:.0f} rpm: peak {max(vm_c.max(), s1_c.max()):.2f} MPa [{time.time() - t0:.0f}s]")
    # --- modes
    w, Phi = modes(K, M, I, n_modes)
    log(f"{n_modes} modes: {w[0] / 2 / np.pi:.0f} .. {w[-1] / 2 / np.pi:.0f} Hz [{time.time() - t0:.0f}s]")
    Gr = Phi.T @ (G1 @ Phi); Mxyr = Phi.T @ (Mxy @ Phi); Ksr0 = Phi.T @ (Ks0 @ Phi)
    del G1, Mxy, Ks0
    # --- moving patch round the whole wheel, every 1 deg (time order: the patch moves backwards, theta = -Omega t)
    nfull = 360
    ang_t = np.pi / 2 - 2 * np.pi * np.arange(nfull) / nfull       # patch angle at time step j
    fr = np.zeros((n_modes, nfull))
    for j, f in enumerate(press_forces(m, s, ang_t)):
        fr[:, j] = Phi.T @ f
    log(f"modal forces of the moving patch [{time.time() - t0:.0f}s]")
    # --- static stresses while the patch crosses one sector (as the static check: 90..162 deg, every 1 deg)
    sector = 2 * np.pi / s["N"]
    ang_s = np.pi / 2 + sector * np.arange(n_sector) / n_sector
    Fs = list(press_forces(m, s, ang_s))
    Us = m.solve(K, Fs, [D]); del Fs
    r = np.hypot(m.X[0], m.X[1]); z = m.X[2]
    excl = (r < s["r_bore"] + 0.5) & np.any([(z > a - 0.5) & (z < b + 0.5) for a, b in s["seats"]], axis=0)
    S_st = np.zeros((n_sector, m.nn, 6), np.float32); qst = np.zeros(m.nn)
    for k, u in enumerate(Us):
        S = m.nodal_stress(u); S_st[k] = S
        vm, s1, _ = _vm_s1(S); q = np.maximum(vm, s1) / allow; q[excl] = 0; qst = np.maximum(qst, q)
    del Us
    q_static = float(qst.max())
    log(f"static sweep (no spin): q_max {q_static:.3f} [{time.time() - t0:.0f}s]")
    # --- candidate nodes: anything statically above q_cand, plus where any mode is most stressed
    Sk = []
    cand = qst > q_cand
    for k in range(n_modes):
        S = m.nodal_stress(Phi[:, k]); vmk, _, _ = _vm_s1(S); vmk[excl] = 0
        cand[np.argsort(vmk)[-300:]] = True
        Sk.append(S.astype(np.float32))
    cand &= ~excl
    ci = np.nonzero(cand)[0]
    Sk = np.stack([x[ci] for x in Sk])                              # (n_modes, nc, 6)
    S_st = S_st[:, ci]; S_c0 = m.nodal_stress(u_c)[ci].astype(np.float32)
    log(f"{len(ci)} candidate nodes (static q > {q_cand} or most stressed by a mode) [{time.time() - t0:.0f}s]")
    # --- which time steps have the patch in the evaluated sector (time j: angle pi/2 - j deg == ang_s[k] mod 2 pi)
    j_of_k = [int(round(((np.pi / 2 - a) % (2 * np.pi)) / (2 * np.pi) * nfull)) % nfull for a in ang_s]
    Fh = np.fft.fft(fr, axis=1)                                     # modal forces per time harmonic
    hs = np.fft.fftfreq(nfull, 1.0 / nfull)                        # harmonic numbers
    w2 = w**2
    stat = fr / w2[:, None]                                         # quasi-static modal part (removed: exact static)
    def at_speed(rpm):
        W = rpm * 2 * np.pi / 60
        A0 = np.diag(w2) + (W / W0)**2 * Ksr0 - W**2 * Mxyr          # effective stiffness in the rotating frame
        Q = np.zeros((n_modes, nfull), complex)
        for ih, hh in enumerate(hs):
            Om = hh * W
            A = A0 - Om**2 * np.eye(n_modes) + 1j * Om * (np.diag(2 * zeta * w) + W * Gr)
            Q[:, ih] = np.linalg.solve(A, Fh[:, ih])
        q = np.real(np.fft.ifft(Q, axis=1))
        c = q - stat                                                # dynamic correction to the exact static field
        corr = np.einsum("kj,knc->jnc", c[:, j_of_k], Sk)           # (n_sector, nc, 6)
        Stot = S_st + corr + (W / W0)**2 * S_c0[None]
        vm, s1, _ = _vm_s1(Stot.reshape(-1, 6))
        qq = (np.maximum(vm, s1) / allow).reshape(n_sector, -1)
        kk, nn = np.unravel_index(np.argmax(qq), qq.shape)
        # which harmonic / mode drives the dynamic part most (modal energy of the correction)
        e = np.abs(Q - np.fft.fft(stat, axis=1))**2
        kd, hd = np.unravel_index(np.argmax(e), e.shape)
        return dict(rpm=float(rpm), q_max=float(qq.max()), at_patch_deg=float(np.degrees(ang_s[kk] - np.pi / 2)),
                    at=m.X[:, ci[nn]].round(2).tolist(),
                    modal_dyn_ratio=float(np.abs(c).max() / max(np.abs(stat).max(), 1e-30)),
                    driver=dict(mode=int(kd), mode_Hz=float(w[kd] / 2 / np.pi), harmonic=int(abs(hs[hd]))))
    out = [at_speed(rpm) for rpm in np.arange(0.0, rpm_max + 1e-9, rpm_step)]
    qs = np.array([o["q_max"] for o in out])
    peaks = [i for i in range(len(qs)) if (i == 0 or qs[i] >= qs[i - 1]) and (i == len(qs) - 1 or qs[i] >= qs[i + 1])]
    peaks = sorted(peaks, key=lambda i: -qs[i])[:3]
    for i in peaks:                                                 # refine round each peak (resonances are narrow)
        lo, hi = max(0.0, out[i]["rpm"] - rpm_step), min(rpm_max, out[i]["rpm"] + rpm_step)
        out += [at_speed(rpm) for rpm in np.arange(lo, hi + 1e-9, rpm_step / 10)]
    out = sorted({o["rpm"]: o for o in out}.values(), key=lambda o: o["rpm"])
    log(f"speed sweep: {len(out)} speeds (refined round {len(peaks)} peaks) [{time.time() - t0:.0f}s]")
    worst = max(out, key=lambda o: o["q_max"])
    log(f"rolling: worst q_max {worst['q_max']:.3f} at {worst['rpm']:.0f} rpm (static {q_static:.3f}); at "
        f"{rpm_max:.0f} rpm {out[-1]['q_max']:.3f} [{time.time() - t0:.0f}s]")
    # Campbell data: eigenvalues of the reduced rotating system (forward / backward whirl split)
    camp = []
    for rpm in np.arange(0.0, rpm_max + 1e-9, rpm_step)[::4]:
        W = rpm * 2 * np.pi / 60
        A0 = np.diag(w2) + (W / W0)**2 * Ksr0 - W**2 * Mxyr
        nm = n_modes
        Aq = np.block([[np.zeros((nm, nm)), np.eye(nm)], [-A0, -W * Gr]])
        ev = np.linalg.eigvals(Aq)
        fz = np.sort(np.abs(ev.imag[ev.imag > 0])) / (2 * np.pi)
        camp.append(dict(rpm=float(rpm), f_Hz=fz[:12].tolist()))
    return dict(static_q=q_static, sweep=out, worst=worst, modes_Hz=(w / 2 / np.pi).tolist(), campbell=camp,
                zeta=zeta, n_modes=n_modes, ndofs=nd, candidates=int(len(ci)))


if __name__ == "__main__":
    geom, npz, out = sys.argv[1], sys.argv[2], sys.argv[3]
    kw = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
    d = np.load(npz, allow_pickle=True)
    s = json.loads(str(d["setup"]))
    res = run(geom, s, **kw)
    json.dump(res, open(out, "w"), indent=1, default=float)
