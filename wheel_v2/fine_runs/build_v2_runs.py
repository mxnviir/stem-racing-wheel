"""Build runs_ctrl.json and runs_scr_{f1,f2,r1,r2}.json for Phase 1 Controls + Phase 2 Screening."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

N_PHI_BY_N = {4: 18, 5: 14, 6: 12, 7: 10, 8: 9}
RESIN = dict(E=2100.0, nu=0.38, rho=1150.0, strength=52.0,
             material="SLA resin (TDS: 1.15 g/cc, E 2100 MPa, UTS 52 MPa ASTM D638)")


def make_fine_spec(name, tag, N, init_from=None, beta0=4.0, rpm_max=20000.0, freq_mult=1.08,
                   stage1_iters=0, sigma_target=None, conv_tol=0.001, conv_window=45, iters=450):
    W = 13.2 if tag == "front" else 17.2
    seats = [[4.1, 9.1]] if tag == "front" else [[6.1, 11.1]]
    freq_min = round(freq_mult * N * rpm_max / 60.0, 1)
    sp = {
        "name": name,
        "note": f"{tag} W={W} N={N} rpm={rpm_max:.0f} freq>={freq_min} seed={init_from or 'stage1_nphi3'}",
        "setup": {
            "W": W, "seats": seats, "N": N,
            "t_rim": 0.3, "rim_zone": 2.5, "h": 0.5, "h_rim": 0.15, "rf": 1.2,
            "iters": iters, "lcs": ["press"], "n_phi": N_PHI_BY_N[N],
            **RESIN,
            "eta_e": 0.55, "rf_rim_r": 0.45, "rim_filter_depth": 1.2,
            "freq_min_hz": freq_min,
            "conv_window": conv_window, "conv_tol": conv_tol,
        },
        "t_min": 0.3, "voxel": 0.1, "verify_h": 0.6, "verify_step_deg": 1.0,
        "calibrate": [0.90, 0.99], "calibrate_loops": 4, "calibrate_iters": 180,
        "rolling": {"rpm_max": rpm_max, "zeta": 0.02, "n_modes": 80, "rpm_step": 250.0},
    }
    if init_from:
        sp["init_from"] = init_from
        sp["beta0"] = beta0
    if stage1_iters > 0:
        sp["stage1_n_phi_iters"] = stage1_iters
        sp["stage1_n_phi"] = 3
        sp["beta0"] = beta0
    if sigma_target is not None:
        sp["sigma_target"] = sigma_target
    return sp


def make_screen_spec(tag, N, kind):
    W = 13.2 if tag == "front" else 17.2
    seats = [[4.1, 9.1]] if tag == "front" else [[6.1, 11.1]]
    freq_min = round(1.08 * N * 20000.0 / 60.0, 1)  # 20k rpm clearance
    name = f"s2_{tag}_N{N}_{kind}"
    sp = {
        "name": name,
        "note": f"Phase2 coarse screen: {tag} W={W} N={N} seed={kind} (20k resonance gate)",
        "setup": {
            "W": W, "seats": seats, "N": N,
            "t_rim": 0.3, "rim_zone": 2.5, "h": 0.80, "h_rim": 0.25, "rf": 1.2,
            "iters": 160, "lcs": ["press"], "n_phi": N_PHI_BY_N[N],
            **RESIN,
            "eta_e": 0.55, "rf_rim_r": 0.50, "rim_filter_depth": 1.2,
            "freq_min_hz": freq_min,
            "conv_window": 25, "conv_tol": 0.002,
        },
        "t_min": 0.3, "voxel": 0.12, "verify_h": 0.75, "verify_step_deg": 2.0,
    }
    if kind == "nphi3":
        sp["stage1_n_phi_iters"] = 25
        sp["stage1_n_phi"] = 3
        sp["beta0"] = 2.0
    elif kind.startswith("pert"):
        sp["init_from"] = f"seeds/v2_{tag}_N{N}_{kind}.npz"
        sp["beta0"] = 1.0
    elif kind in ("vbrace", "tangent", "dish_truss"):
        sp["init_from"] = f"seeds/v2_{tag}_N{N}_{kind}.npz"
        sp["beta0"] = 2.0
    else:
        sp["init_from"] = f"seeds/v2_{tag}_N{N}_{kind}.npz"
        sp["beta0"] = 4.0
    return sp


def build():
    # Phase 1 Controls
    ctrl_runs = [
        make_fine_spec("c1a_N5_rear_r20_18k", "rear", 5, init_from="seeds/r20_pass1.npz", beta0=8.0,
                       rpm_max=18000.0, freq_mult=1.00),
        make_fine_spec("c1b_N5_rear_r20_20k", "rear", 5, init_from="seeds/r20_pass1.npz", beta0=8.0,
                       rpm_max=20000.0, freq_mult=1.08),
        make_fine_spec("c2a_N6_rear_pert", "rear", 6, init_from="seeds/v2_rear_N6_pert_hi.npz", beta0=1.0,
                       rpm_max=20000.0, freq_mult=1.08),
        make_fine_spec("c2b_N6_front_pert", "front", 6, init_from="seeds/v2_front_N6_pert_hi.npz", beta0=1.0,
                       rpm_max=20000.0, freq_mult=1.08),
    ]
    json.dump({"runs": ctrl_runs}, open(os.path.join(HERE, "runs_ctrl.json"), "w"), indent=1)

    # Phase 2 Coarse Screening (4 batches of 10 runs = 40 starts total)
    f1 = [
        make_screen_spec("front", 4, "r20"),
        make_screen_spec("front", 4, "vbrace"),
        make_screen_spec("front", 4, "tangent"),
        make_screen_spec("front", 4, "pert_hi"),
        make_screen_spec("front", 5, "r22"),
        make_screen_spec("front", 5, "vbrace"),
        make_screen_spec("front", 5, "tangent"),
        make_screen_spec("front", 6, "f23"),
        make_screen_spec("front", 6, "vbrace"),
        make_screen_spec("front", 6, "tangent"),
    ]
    f2 = [
        make_screen_spec("front", 6, "r28"),
        make_screen_spec("front", 6, "dish_truss"),
        make_screen_spec("front", 6, "pert_hi"),
        make_screen_spec("front", 6, "nphi3"),
        make_screen_spec("front", 7, "r28"),
        make_screen_spec("front", 7, "vbrace"),
        make_screen_spec("front", 7, "tangent"),
        make_screen_spec("front", 8, "r28"),
        make_screen_spec("front", 8, "vbrace"),
        make_screen_spec("front", 8, "nphi3"),
    ]
    r1 = [
        make_screen_spec("rear", 4, "r20"),
        make_screen_spec("rear", 4, "vbrace"),
        make_screen_spec("rear", 4, "tangent"),
        make_screen_spec("rear", 4, "pert_hi"),
        make_screen_spec("rear", 5, "r22"),
        make_screen_spec("rear", 5, "vbrace"),
        make_screen_spec("rear", 5, "tangent"),
        make_screen_spec("rear", 6, "r29"),
        make_screen_spec("rear", 6, "vbrace"),
        make_screen_spec("rear", 6, "tangent"),
    ]
    r2 = [
        make_screen_spec("rear", 6, "r28"),
        make_screen_spec("rear", 6, "dish_truss"),
        make_screen_spec("rear", 6, "pert_hi"),
        make_screen_spec("rear", 6, "nphi3"),
        make_screen_spec("rear", 7, "r28"),
        make_screen_spec("rear", 7, "vbrace"),
        make_screen_spec("rear", 7, "tangent"),
        make_screen_spec("rear", 8, "r28"),
        make_screen_spec("rear", 8, "vbrace"),
        make_screen_spec("rear", 8, "nphi3"),
    ]
    for k, lst in [("runs_scr_f1.json", f1), ("runs_scr_f2.json", f2),
                   ("runs_scr_r1.json", r1), ("runs_scr_r2.json", r2)]:
        json.dump({"runs": lst}, open(os.path.join(HERE, k), "w"), indent=1)
    print(f"Wrote runs_ctrl.json ({len(ctrl_runs)}) and 4 screening manifests (40 runs)")


if __name__ == "__main__":
    build()
