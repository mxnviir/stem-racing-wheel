"""
beso.py - "start full, remove material step by step": bi-directional evolutionary structural optimisation (BESO)
for the minimum-inertia wheel under the stress limit. Prototype for the feasibility study (README "BESO").

Every element of the design region is either SOLID or VOID (no grey). The wheel starts completely solid. Each step:
  1. one FE solve with all load cases (same model, loads and cyclic symmetry as topo.py);
  2. sensitivity number of every element = how much the peak stress (adaptive P-norm of the surface von Mises
     stress) would rise if it were removed, per unit of inertia it costs:  alpha = -dG/dx / (dI/dx).
     Computed with the same adjoint as topo.py, filtered over rf (min member size, mesh independence) and averaged
     with the previous step (history averaging, damps oscillation);
  3. target inertia for the next step: (1 - ER) x current while the peak stress is under the target, nudged back
     up when it is over;
  4. keep the elements with the highest alpha until the target inertia is reached; at most AR_max of the design
     variables may come back from void per step (the "bi-directional" part: material can return where the load
     path needs it).
Stops when the inertia is flat (conv_tol over conv_window steps) with the stress at the target.

    python beso.py '{"h": 0.8, ...}' out.npz [sigma_target]   # Setup fields as JSON, like topo.py
"""
import sys, json, time
from dataclasses import asdict
import numpy as np
import topo


def optimise_beso(s: topo.Setup, out="beso.npz", log=print, sigma_target=None, ER=0.02, ER_max=0.06, AR_max=0.01,
                  xmin=1e-3, P=10.0, max_steps=300, conv_window=10, conv_tol=0.005, snap_every=5):
    t0 = time.time()
    w = topo.Wheel(s)
    allow = s.strength / 2.0
    sigma_target = sigma_target or 0.9 * allow
    wI = w.inertia_w()
    d = w.design
    Ivar = np.bincount(w.var_of, weights=wI * d, minlength=w.nvar)   # inertia of each design variable (N copies)
    nvar_d = np.bincount(w.var_of, weights=d.astype(float), minlength=w.nvar) > 0
    I_fixed = (wI * w.fixed).sum()
    excl = (w.rc < s.r_bore + 0.5) & np.any([(w.zc > a - 0.5) & (w.zc < b + 0.5) for a, b in s.seats], axis=0)
    log(f"BESO grid: {w.ne} elements, {w.ndofs} dof, {int(nvar_d.sum())} design variables, {len(w.lc_names)} load "
        f"cases; setup {time.time() - t0:.0f}s; stress target {sigma_target:.1f} MPa; ER {ER}, AR_max {AR_max}")
    x = np.where(nvar_d, 1.0, 0.0)                                     # fully solid start
    target = Ivar[x > 0.5].sum()
    a_prev, hist, snaps = None, [], []
    for k in range(max_steps):
        t1 = time.time()
        pe = np.where(w.fixed, 1.0, x[w.var_of])
        Ee = np.where(pe > 0.5, 1.0, xmin**s.simp)
        U, again = w.solve(Ee, keep=True)
        vm, _ = w.corner_vm(U)
        solid = (pe > 0.5) & ~excl
        rel = vm * solid[:, None, None]
        true_max = float(rel.max())
        pn = float(((rel / allow)**P).sum()**(1 / P)) * allow
        cn = true_max / pn
        coef = np.where(rel > 0, (rel / pn)**(P - 1), 0.0) * cn
        lam = again(w.vm_adjoint_rhs(U, coef))
        dG_dE = -w.element_cross(lam, U).sum(1)                       # d(stress measure)/d(element stiffness)
        dG_dx = dG_dE * s.simp * np.where(pe > 0.5, 1.0, xmin**(s.simp - 1))
        a_el = np.maximum(-dG_dx, 0.0) / np.maximum(wI, 1e-30)       # stress relief per unit inertia
        a_el = np.where(d, a_el, 0.0)
        a_el = (w.H @ a_el) / w.Hs                                     # sensitivity filter (min member, rf)
        a = np.bincount(w.var_of, weights=a_el * d, minlength=w.nvar) / np.maximum(
            np.bincount(w.var_of, weights=d.astype(float), minlength=w.nvar), 1)
        if a_prev is not None:
            a = 0.5 * (a + a_prev)                                     # history averaging
        a_prev = a
        I_now = Ivar[x > 0.5].sum()
        m_now = ((pe > 0.5) * w.vol).sum() * s.rho * 1e-6
        hist.append(dict(step=k, meq=(I_now + I_fixed) / s.R**2, mass=m_now, smax=true_max, target=sigma_target,
                         frac=float(Ivar[x > 0.5].sum() / Ivar.sum())))
        log(f"step {k:3d} m_eq {(I_now + I_fixed) / s.R**2:.3f} g mass {m_now:.3f} g | max vM {true_max:5.1f} MPa "
            f"(target {sigma_target:.1f}) | design inertia kept {100 * hist[-1]['frac']:.1f} % [{time.time() - t1:.0f}s]")
        if k % snap_every == 0:
            snaps.append(dict(step=k, x=x.astype(np.int8)))
        if len(hist) >= conv_window and k > 20:
            mw = [h["meq"] for h in hist[-conv_window:]]
            if (max(mw) - min(mw)) / mw[-1] < conv_tol and abs(true_max / sigma_target - 1) < 0.05:
                log(f"converged (m_eq within {100 * conv_tol:.1f} % over {conv_window} steps)"); break
        # next target inertia
        if true_max <= sigma_target:                                   # adaptive removal rate: big steps far
            er = ER_max if true_max < 0.5 * sigma_target else (ER if true_max < 0.9 * sigma_target else ER / 2)
            target = max(I_now * (1 - er), 0.02 * Ivar.sum())          # from the limit, fine ones near it
        else:                                                          # over the limit: give some back
            target = I_now * (1 + min(ER, 0.5 * ER * (true_max / sigma_target - 1) + 0.25 * ER))
        # threshold: keep the highest-alpha variables until the target inertia is reached
        idx = np.where(nvar_d)[0]
        order = idx[np.argsort(-a[idx])]
        cum = np.cumsum(Ivar[order])
        keep = order[:np.searchsorted(cum, target) + 1]
        xn = np.zeros_like(x); xn[keep] = 1.0
        added = np.where((xn > 0.5) & (x < 0.5))[0]
        if len(added) > AR_max * len(idx):                             # limit how much comes back per step
            added = added[np.argsort(-a[added])][:int(AR_max * len(idx))]
            xn = np.where(x > 0.5, 1.0, 0.0); xn[added] = 1.0
            solids = np.where(xn > 0.5)[0]
            solids = solids[np.argsort(-a[solids])]                     # then remove the lowest to hit target
            cum = np.cumsum(Ivar[solids])
            xn = np.zeros_like(x); xn[solids[:np.searchsorted(cum, target) + 1]] = 1.0
        x = xn
        if k % snap_every == 0:
            np.savez_compressed(out, x=x, rho=np.where(w.fixed, 1.0, x[w.var_of]), setup=json.dumps(asdict(s), default=list),
                                r=w.r, z=w.z, nt=w.nt, hist=json.dumps(hist),
                                snaps=np.array([sn["x"] for sn in snaps]), snap_steps=[sn["step"] for sn in snaps])
    rho = np.where(w.fixed, 1.0, x[w.var_of])
    np.savez_compressed(out, x=x, rho=rho, rho_e=rho, beta=16.0, setup=json.dumps(asdict(s), default=list),
                        r=w.r, z=w.z, nt=w.nt, hist=json.dumps(hist),
                        snaps=np.array([sn["x"] for sn in snaps]), snap_steps=[sn["step"] for sn in snaps])
    return w, x, hist


if __name__ == "__main__":
    kw = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    out = sys.argv[2] if len(sys.argv) > 2 else "beso.npz"
    st = float(sys.argv[3]) if len(sys.argv) > 3 else None
    beso_kw = {k: kw.pop(k) for k in ("ER", "ER_max", "AR_max", "max_steps", "conv_window", "conv_tol") if k in kw}
    optimise_beso(topo.Setup(**kw), out, sigma_target=st, **beso_kw)
