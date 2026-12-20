"""
Run the fine topology-optimisation studies end to end:
  optimise (min inertia, stress-constrained)  ->  extract STL (min wall enforced, powder holes if the
  optimiser closed a cavity)  ->  full-accuracy check (P2 tets, all load angles, buckling, modes)  ->  renders

v2 improvements:
  - Width-agnostic render() slicing at mid-width W/2.
  - Non-destructive per-calibration-loop snapshots (cal_{k}_density.npz, cal_{k}_summary.json,
    cal_{k}_wheel.stl, cal_{k}_wheel.png) so an improved earlier pass is never overwritten.
  - Resonance-aware calibration: if rolling dynamics exceeds static stress by >4% near spoke mode,
    raises freq_min_hz instead of blindly lowering sigma_target (which can pull spoke frequency down).
  - Two-stage coarse-load symmetry breaking (`stage1_n_phi_iters`, `stage1_n_phi`).
  - Optional `ship_max_tris` decimation + hole-repair inside do_extract() BEFORE verify_organic so
    the exact shipped printable STL is verified end-to-end.
"""
import sys, os, json, time, shutil, traceback, platform
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
import topo, extract                                      # noqa: E402

RESULTS = os.path.join(HERE, "results")


def log_to(path):
    fh = open(path, "a")
    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True); fh.write(line + "\n"); fh.flush()
    return log


def do_extract(npz, stl, t_min, voxel, log, chamfer=0.0, ship_max_tris=0):
    s, r, z, nt, rho = extract.load(npz)
    phi0, axes = extract.field(s, r, z, nt, rho, voxel)
    phi = extract.enforce_min_thickness(phi0, axes, s, voxel, t_min) if t_min > 0 else phi0
    added = float(((phi > 0) & ~(phi0 > 0)).sum() * voxel**3 * s["rho"] * 1e-6)   # g added by the min-wall rule
    log(f"min-wall rule added {added:.3f} g ({'OK' if added < 0.05 * max(1e-9, float((phi0 > 0).sum() * voxel**3 * s['rho'] * 1e-6)) else 'LARGE: optimiser features thinner than t_min, raise rf'})")
    phi, n_small, v_small = extract.fill_small_voids(phi, axes, s)
    if n_small:
        log(f"filled {n_small} tiny enclosed voids ({v_small:.2f} mm^3 in total)")
    tol = min(0.08, 0.5 * voxel)                         # snap tolerance below half a voxel (no folds)
    m = extract.snap(extract.surface(phi, axes), s, tol=tol)
    holes = None
    if m.metadata.get("n_cavities", 0) > 0:             # enclosed cavity: SLS powder cannot get out
        phi, holes = extract.cavity_holes(phi, axes, s)
        m = extract.snap(extract.surface(phi, axes), s, tol=tol)
        log(f"closed cavity found -> powder holes (2 x dia 3.0 from the inner face) {holes}; cavities now "
            f"{m.metadata.get('n_cavities', 0)} ({'open' if m.metadata.get('n_cavities', 0) == 0 else 'STILL CLOSED - check by hand'})")
    if chamfer > 0:                                      # deburr the rim edges (after snapping)
        m = extract.chamfer(m, s, chamfer)
        log(f"rim edges chamfered {chamfer} mm x 45 deg; watertight {m.is_watertight}")
    if ship_max_tris and len(m.faces) > ship_max_tris:
        import trimesh, fast_simplification
        orig_tris = len(m.faces)
        for factor in (1.0, 0.85, 0.70, 0.50):
            target_tris = int(ship_max_tris / factor)
            red = 1.0 - min(0.95, float(target_tris) / max(1, orig_tris))
            if red <= 0.02:
                break
            v_out, f_out = fast_simplification.simplify(
                np.asarray(m.vertices, dtype=np.float32),
                np.asarray(m.faces, dtype=np.int32),
                target_reduction=red,
                agg=5,
            )
            m2 = trimesh.Trimesh(vertices=v_out, faces=f_out, process=True)
            trimesh.repair.fill_holes(m2)
            m2.fix_normals()
            if m2.is_watertight:
                m2.metadata = dict(m.metadata)
                m = m2
                log(f"decimated shipped STL before verify: {orig_tris} -> {len(m.faces)} tris (watertight=True)")
                break
    m.export(stl)
    t, _ = extract.ray_thickness(m, n=20000)
    t = t[np.isfinite(t)]
    if m.metadata.get("n_loose", 0):
        log(f"WARNING: {m.metadata['n_loose']} loose solid bodies not attached to the wheel (design not converged?)")
    info = dict(triangles=len(m.faces), shells=m.metadata.get("n_shells", 1), cavities=m.metadata.get("n_cavities", 0),
                loose_bodies=m.metadata.get("n_loose", 0), watertight=bool(m.is_watertight),
                volume_mm3=float(m.volume), mass_g=float(m.volume * s["rho"] * 1e-6), min_wall_added_g=added,
                wall_p1_mm=float(np.percentile(t, 1)) if len(t) else 0.0,
                wall_median_mm=float(np.median(t)) if len(t) else 0.0, holes=holes)
    log(f"extract: {info}")
    return info


def render(stl, png, title):
    import trimesh, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib import colors
    m = trimesh.load(stl)
    z_mid = float(m.bounds[:, 2].mean())
    def show(ax, mm, elev, azim, t):
        T = mm.vertices[mm.faces][:, :, [0, 2, 1]]
        n = mm.face_normals[:, [0, 2, 1]]
        L = np.array([0.35, -0.75, 0.55]); L /= np.linalg.norm(L)
        k = 0.35 + 0.65 * np.clip(np.abs(n @ L), 0, 1)
        ax.add_collection3d(Poly3DCollection(T, facecolors=np.clip(np.outer(k, colors.to_rgb("#d9cdb5")), 0, 1), edgecolors="none"))
        R = 14.5; ax.set_xlim(-R, R); ax.set_ylim(z_mid - R, z_mid + R); ax.set_zlim(-R, R); ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim); ax.set_axis_off(); ax.set_title(t, fontsize=9)
    f = plt.figure(figsize=(16, 5))
    show(f.add_subplot(1, 4, 1, projection="3d"), m, 20, -60, "outer side")
    show(f.add_subplot(1, 4, 2, projection="3d"), m, 20, 120, "inner side")
    show(f.add_subplot(1, 4, 3, projection="3d"), m.slice_plane([0, 0, 0], [-1, 0, 0]), 20, -30, "half cut-away")
    show(f.add_subplot(1, 4, 4, projection="3d"), m.slice_plane([0, 0, z_mid], [0, 0, 1]), 80, -90, "mid-width section")
    f.suptitle(title, fontsize=10); f.tight_layout(); f.savefig(png, dpi=120); plt.close(f)


def run_one(spec, smoke=False, verify=True, re_extract=False, continue_opt=False):
    name = spec["name"] + ("_smoke" if smoke else "")
    d = os.path.join(RESULTS, name); os.makedirs(d, exist_ok=True)
    log = log_to(os.path.join(d, "log.txt"))
    st = dict(spec["setup"])
    if smoke:
        st.update(h=1.2, h_rim=0.4, rf=1.5, iters=40)
    npz, stl = os.path.join(d, "density.npz"), os.path.join(d, "wheel.stl")
    summary_f = os.path.join(d, "summary.json")
    summary = json.load(open(summary_f)) if os.path.exists(summary_f) else dict(name=name, spec=spec)
    norm_spec = lambda d_in: {k: v for k, v in d_in.items() if k != "skip_verify"}
    if norm_spec(summary.get("spec", spec)) != norm_spec(spec) and not smoke:
        old_dir = d + "_stale_" + time.strftime("%Y%m%d%H%M%S")
        shutil.move(d, old_dir); os.makedirs(d, exist_ok=True)
        print(f"settings of {name} changed since the saved checkpoint -> old results moved to {old_dir}, starting fresh")
        summary = dict(name=name, spec=spec)
    summary["spec"] = spec
    if continue_opt and "optimise" in summary:
        for k in ("optimise", "extract", "verify", "rolling"):
            summary.pop(k, None)
        for fn in ("wheel.stl", "wheel.png"):
            if os.path.exists(os.path.join(d, fn)):
                os.remove(os.path.join(d, fn))
        log(f"continuing the optimisation of {name} from its checkpoint")
    if re_extract and "optimise" in summary:
        for k in ("extract", "verify", "rolling"):
            summary.pop(k, None)
        for fn in ("wheel.stl", "wheel.png"):
            if os.path.exists(os.path.join(d, fn)):
                os.remove(os.path.join(d, fn))
    log(f"=== {name}: {spec.get('note', '')} | {platform.platform()}, {os.cpu_count()} cpus")

    # Optional Stage 1 coarse-load symmetry breaking from uniform 0.5
    s1_iters = int(spec.get("stage1_n_phi_iters", 0))
    s1_npz = os.path.join(d, "stage1_seed.npz")
    if s1_iters > 0 and not os.path.exists(s1_npz) and not os.path.exists(npz) and not smoke:
        st1 = dict(st)
        st1["n_phi"] = int(spec.get("stage1_n_phi", 3))
        st1["iters"] = s1_iters
        log(f"stage1 symmetry-breaking: running {s1_iters} iters at n_phi={st1['n_phi']} from uniform 0.5")
        topo.optimise_inertia(topo.Setup(**st1), s1_npz, log=log, sigma_target=spec.get("sigma_target"), beta0=1.0)

    cal = summary.setdefault("calibration", dict(loop=0, sigma=spec.get("sigma_target"),
                                                  freq_min_hz=st.get("freq_min_hz", 0.0), history=[]))
    cal.setdefault("freq_min_hz", st.get("freq_min_hz", 0.0))

    while True:
        # 1. optimise (resumes automatically from density.npz)
        if spec.get("seed") and not os.path.exists(npz) and "optimise" not in summary:
            shutil.copy(os.path.join(HERE, spec["seed"]), npz)
            log(f"seeded from {spec['seed']}")
        if "optimise" not in summary:
            t0 = time.time()
            init = None
            beta0 = 1.0
            if s1_iters > 0 and os.path.exists(s1_npz) and not smoke:
                init = s1_npz
                beta0 = float(spec.get("beta0", 2.0))
            elif spec.get("init_from") and not smoke:
                init = os.path.join(HERE, spec["init_from"])
                beta0 = float(spec.get("beta0", 1.0))

            st_cur = dict(st)
            st_cur["freq_min_hz"] = float(cal.get("freq_min_hz", st.get("freq_min_hz", 0.0)))
            if cal["loop"] > 0 and os.path.exists(npz):
                done = len(json.loads(str(np.load(npz, allow_pickle=True)["hist"])))
                st_cur["iters"] = max(st_cur["iters"], done + spec.get("calibrate_iters", 150))
            w, x, pb, hist = topo.optimise_inertia(topo.Setup(**st_cur), npz, log=log, sigma_target=cal["sigma"],
                                                   init_from=init, beta0=beta0 if init else 1.0)
            converged = len(hist) < st_cur["iters"]
            summary["optimise"] = dict(iterations=len(hist), converged=converged, final=hist[-1],
                                       minutes=(time.time() - t0) / 60)
            if not converged:
                log(f"WARNING: iteration cap {st_cur['iters']} reached without convergence")
            json.dump(summary, open(summary_f, "w"), indent=1, default=float)

        # 2. extract geometry
        if "extract" in summary and not os.path.exists(stl):
            for k in ("extract", "verify", "rolling"):
                summary.pop(k, None)
        if "extract" not in summary:
            summary["extract"] = do_extract(npz, stl, spec.get("t_min", 0.6),
                                            spec.get("voxel", 0.15) if not smoke else 0.3, log,
                                            chamfer=spec.get("chamfer", 0.0),
                                            ship_max_tris=int(spec.get("ship_max_tris", 0)))
            json.dump(summary, open(summary_f, "w"), indent=1, default=float)

        # 3. full-accuracy verification of the real geometry
        if summary["extract"].get("loose_bodies", 0):
            log("design has loose (unattached) bodies -> not a valid wheel; verification skipped.")
            summary["verify"] = dict(invalid="loose bodies")
        do_verify = verify and not spec.get("skip_verify", False)
        if do_verify and "verify" not in summary:
            import verify_organic
            s = json.loads(str(np.load(npz, allow_pickle=True)["setup"]))
            s["chamfer"] = spec.get("chamfer", 0.0)
            h = spec.get("verify_h", 0.6) if not smoke else 1.2
            n_ang = max(2, int(round(360.0 / s["N"] / spec.get("verify_step_deg", 1.0))))
            log(f"verification: load every {360.0 / s['N'] / n_ang:.2f} deg across the sector ({n_ang} positions)")
            try:
                vres = verify_organic.run(stl, s, h=h, h_min=min(0.25, h / 2), n_ang=n_ang if not smoke else 2,
                                          buckle=3 if not smoke else 0, log=log, modes=not smoke)
            except Exception as e:
                log("verification FAILED: " + repr(e) + "\n" + traceback.format_exc())
                summary["verify"] = dict(invalid=f"verify error: {e}")
                json.dump(summary, open(summary_f, "w"), indent=1, default=float)
                break
            summary["verify"] = vres
            json.dump(summary, open(summary_f, "w"), indent=1, default=float)

        # 3b. rolling dynamics
        rl = spec.get("rolling")
        if rl and do_verify and not smoke and isinstance(summary.get("verify", {}).get("q_max"), float) \
                and "rolling" not in summary:
            import rolling_dynamics as rd
            s_r = json.loads(str(np.load(npz, allow_pickle=True)["setup"]))
            s_r["chamfer"] = spec.get("chamfer", 0.0)
            h = spec.get("verify_h", 0.6)
            rpm_max = rl.get("rpm_max", 20000.0)
            rr = rd.run(stl, s_r, h=h, h_min=min(0.25, h / 2), edge=None, n_modes=rl.get("n_modes", 80),
                        zeta=rl.get("zeta", 0.02), rpm_max=1.1 * rpm_max, rpm_step=rl.get("rpm_step", 250.0), log=log)
            inrange = [o for o in rr["sweep"] if o["rpm"] <= rpm_max + 1e-6]
            gate = max(inrange, key=lambda o: o["q_max"])
            summary["rolling"] = dict(rpm_max=rpm_max, zeta=rr["zeta"], n_modes=rr["n_modes"], static_q=rr["static_q"],
                                      q_max=gate["q_max"], at_rpm=gate["rpm"], at=gate["at"], driver=gate["driver"],
                                      worst_to_110pct=rr["worst"], modes_Hz=rr["modes_Hz"][:12],
                                      sweep=[[o["rpm"], o["q_max"]] for o in rr["sweep"]])
            log(f"rolling dynamics: worst {gate['q_max']:.3f} x allowable up to {rpm_max:.0f} rpm (at {gate['rpm']:.0f} rpm); "
                f"up to {1.1 * rpm_max:.0f} rpm {rr['worst']['q_max']:.3f} at {rr['worst']['rpm']:.0f} rpm")
            json.dump(summary, open(summary_f, "w"), indent=1, default=float)

        v = dict(summary.get("verify", {}))
        q_stat = v.get("q_max") if isinstance(v.get("q_max"), float) else None
        q_roll = summary.get("rolling", {}).get("q_max") if isinstance(summary.get("rolling", {}).get("q_max"), float) else None
        if q_roll is not None and q_stat is not None:
            v["q_max"] = max(q_stat, q_roll)
        band = spec.get("calibrate")
        if not (band and verify and not smoke and isinstance(v.get("q_max"), float)):
            break

        q = v["q_max"]
        if band[0] <= q <= band[1] or cal["loop"] >= spec.get("calibrate_loops", 3):
            if not band[0] <= q <= band[1]:
                log(f"calibration: {cal['loop']} loops used, check still {q:.3f} x allowable (band {band})")
            break

        # Non-destructive snapshot before launching next calibration loop!
        lp = cal["loop"]
        png_cur = os.path.join(d, f"cal_{lp}_wheel.png")
        try:
            title = (f"{name} cal{lp}: m_eq {v.get('m_eq_g', float('nan')):.3f} g, mass {v.get('mass_g', float('nan')):.2f} g, "
                     f"q {q:.2f} ({v.get('governing', '-')})")
            render(stl, png_cur, title)
        except Exception:
            pass
        for src, dst in [(npz, os.path.join(d, f"cal_{lp}_density.npz")),
                         (stl, os.path.join(d, f"cal_{lp}_wheel.stl")),
                         (summary_f, os.path.join(d, f"cal_{lp}_summary.json"))]:
            if os.path.exists(src):
                shutil.copy2(src, dst)

        allow = st.get("strength", 42.0) / 2
        old = cal["sigma"] or 0.9 * allow
        old_f = float(cal.get("freq_min_hz", st.get("freq_min_hz", 0.0)))
        mid = 0.5 * (band[0] + band[1])
        cal["history"].append(dict(loop=lp, sigma=old, freq_min_hz=old_f, q_max=q, q_static=q_stat,
                                   q_rolling=q_roll, m_eq_g=v.get("m_eq_g"), mass_g=v.get("mass_g")))

        # Resonance-aware controller: if dynamic magnification (>4% above static) causes failure, bump freq_min_hz
        rpm_max = rl.get("rpm_max", 20000.0) if rl else 20000.0
        dyn_gov = (q_roll is not None and q_stat is not None and q_roll > band[1] and q_roll > 1.04 * q_stat and old_f > 0)
        if dyn_gov:
            f_cap = 1.25 * st["N"] * rpm_max / 60.0
            new_f = min(f_cap, round(old_f * 1.08, 1))
            new = min(allow, max(old * 0.98, old * (1 + 0.25 * (mid / q - 1)))) if q_stat > 0.96 * band[1] else old
            log(f"calibration {lp + 1} (resonance-dominated rolling {q_roll:.3f} vs static {q_stat:.3f}): "
                f"freq_min {old_f:.0f} -> {new_f:.0f} Hz, sigma_target {old:.2f} -> {new:.2f} MPa")
        else:
            new_f = old_f
            pts = [(h["sigma"], h["q_max"]) for h in cal["history"]]
            s2, q2 = pts[-1]
            s1, q1 = pts[-2] if len(pts) > 1 else (s2, q2)
            if abs(q2 - q1) > 1e-3 and abs(s2 - s1) > 1e-6 and (q2 - q1) * (s2 - s1) > 0:
                new = s2 + (mid - q2) * (s2 - s1) / (q2 - q1)
            else:
                new = old * (1 + 0.5 * (mid / q - 1))
            new = min(allow, old * min(1.10, max(0.85, new / old)))
            log(f"calibration {lp + 1}: full check {q:.3f} x allowable is outside {band} -> stress target "
                f"{old:.2f} -> {new:.2f} MPa; continuing from checkpoint")

        cal.update(loop=lp + 1, sigma=new, freq_min_hz=new_f)
        for k in ("optimise", "extract", "verify", "rolling"):
            summary.pop(k, None)
        for fn in ("wheel.stl", "wheel.png"):
            if os.path.exists(os.path.join(d, fn)):
                os.remove(os.path.join(d, fn))
        json.dump(summary, open(summary_f, "w"), indent=1, default=float)

    # Record best passing loop in summary (if an earlier loop strictly passed with lower m_eq)
    v_cur = summary.get("verify", {})
    r_cur = summary.get("rolling", {})
    q_cur = max(v_cur.get("q_max", 9e9), r_cur.get("q_max", 0.0)) if isinstance(v_cur.get("q_max"), float) else 9e9
    all_loops = list(cal.get("history", []))
    if isinstance(v_cur.get("q_max"), float):
        all_loops.append(dict(loop=cal["loop"], sigma=cal["sigma"] or 0.9 * st.get("strength", 42.0) / 2,
                              freq_min_hz=cal.get("freq_min_hz"), q_max=q_cur, q_static=v_cur.get("q_max"),
                              q_rolling=r_cur.get("q_max"), m_eq_g=v_cur.get("m_eq_g"), mass_g=v_cur.get("mass_g")))
    passing = [h for h in all_loops if (h.get("q_max") or 9e9) <= 1.00]
    if passing:
        best_p = min(passing, key=lambda h: h.get("m_eq_g") or 9e9)
        summary["best_passing"] = best_p
        json.dump(summary, open(summary_f, "w"), indent=1, default=float)

    # 4. render
    png = os.path.join(d, "wheel.png")
    if not os.path.exists(png) and os.path.exists(stl):
        v = summary.get("verify", {}) if "invalid" not in summary.get("verify", {}) else {}
        q_show = max(v.get("q_max", float("nan")), summary.get("rolling", {}).get("q_max", 0.0)) if isinstance(v.get("q_max"), float) else float("nan")
        title = (f"{name}: m_eq {v.get('m_eq_g', float('nan')):.3f} g, mass {v.get('mass_g', float('nan')):.2f} g, "
                 f"worst q {q_show:.2f} ({v.get('governing', '-')})")
        render(stl, png, title)
    log(f"=== {name} done")
    return summary


def write_table():
    rows = []
    for n in sorted(os.listdir(RESULTS)):
        f = os.path.join(RESULTS, n, "summary.json")
        if not os.path.exists(f):
            continue
        s = json.load(open(f)); v = s.get("verify", {}); e = s.get("extract", {}); o = s.get("optimise", {}); rl = s.get("rolling", {})
        b = min([x[0] for x in v.get("buckling", [])], default=float("nan"))
        rows.append([n, o.get("iterations", ""), f"{o.get('minutes', float('nan')):.0f}",
                     f"{v.get('m_eq_g', float('nan')):.3f}", f"{v.get('mass_g', float('nan')):.3f}",
                     f"{v.get('q_max', float('nan')):.3f}", f"{rl.get('q_max', float('nan')):.3f}",
                     v.get("governing", ""), f"{b:.2f}",
                     f"{(v.get('modes_Hz') or [float('nan')])[0]:.0f}", f"{e.get('wall_p1_mm', float('nan')):.2f}",
                     e.get("shells", ""), e.get("holes", "")])
    hdr = ["run", "iters", "opt_min", "m_eq_g", "mass_g", "q_static", "q_rolling", "governing", "buckling_min", "f1_Hz",
           "wall_p1_mm", "shells", "holes"]
    with open(os.path.join(RESULTS, "summary.csv"), "w") as fh:
        fh.write(",".join(hdr) + "\n")
        for r in rows:
            fh.write(",".join(str(c).replace(",", ";") for c in r) + "\n")
    print(open(os.path.join(RESULTS, "summary.csv")).read())


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    smoke, verify = "--smoke" in sys.argv, "--no-verify" not in sys.argv
    re_extract = "--re-extract" in sys.argv
    continue_opt = "--continue-opt" in sys.argv
    spec_file = os.path.join(HERE, "runs.json")
    for a in sys.argv[1:]:
        if a.startswith("--runs-file="):
            spec_file = a.split("=", 1)[1]
    runs = json.load(open(spec_file))["runs"]
    if args:
        runs = [r for r in runs if any(r["name"].startswith(a) for a in args)]
    print(f"Running {len(runs)} job(s) from {spec_file} (smoke={smoke}, verify={verify})")
    for r in runs:
        try:
            run_one(r, smoke=smoke, verify=verify, re_extract=re_extract, continue_opt=continue_opt)
        except Exception:
            traceback.print_exc()
    write_table()
