# STEM Racing Pro wheel: project report (methods, runs, results, status)

*Last updated 2026-12-05. A single overview of what was built, which methods were used and why, every run and what
happened, the spoke-count study, and what is running now. Detail lives in [`fine_runs/README.md`](../fine_runs/README.md)
(per-run notes) and [`DESIGN_LOG.md`](../DESIGN_LOG.md) (early stages).*

All masses and m_eq are for the **wheel body only** (bearings excluded). The figure of merit is the rotational
inertia about the axle, written as an equivalent mass **m_eq = I / R²** (R = 14.1 mm): the extra mass the car feels
when the wheel spins up. Lower is faster. "q" is peak stress divided by the allowable (≤ 1.0 passes).

---

## 1. Bottom line

**Make r22 round 1** (5 spokes, SLA resin, 0.3 mm rim):
`fine_runs/results_verified/r22_N5_resin_rim0.3_freq_rolling_cal1/cad/wheel_as_machined.step`
(and `wheel_as_printed.step`, +0.05 mm on the outer diameter for finish-turning).

| r22 round 1 | optimiser design (STL) | CAD (STEP, as machined) |
|---|---|---|
| m_eq | 0.926 g | **0.923 g** (I 183.5 g·mm²) |
| mass | 1.20 g | 1.20 g |
| static stress, 20 N press rolled every 1° | 0.80 × allowable | **0.76 ×** |
| rolling, wheel actually spinning, to 18,000 rpm | 0.85 × | **≤ 0.76 ×** (to 19,800 rpm) |
| spoke-passing mode / resonance | 1705 Hz / ~20,500 rpm | 1844 Hz / ~22,100 rpm |
| buckling factor | 3.35 | not yet run on the STEP (needs a coarser mesh locally) |

It is the lightest design that passes every check, including the full rolling-dynamics check. Nothing in the
spoke-count study (section 6) beat it. **No optimisation runs are in progress** (section 7).

---

## 2. The problem

- Rear wheel Ø28.2 × 17.2 mm (regulations T7.4/T7.5), two MR63 bearings on a fixed axle.
- **Loads:** 20 N radial press at the contact patch across the full width (the general design force, ~100× the
  real 0.19 N running load), applied at every angle as the wheel rolls; spin to 20,000 rpm (team top speed
  < 18,000 rpm, checks go to 19,800 = 1.1×).
- **Material:** SLA resin from the team TDS: ρ 1.15 g/cc, E 2100 MPa, UTS 52 MPa, ν 0.38 assumed.
  Allowable 26 MPa (safety factor 2 on UTS). Damping 2 % assumed (not in the TDS).
- **Geometry rules:** 0.3 mm rim skin and minimum wall; the bearing hub is fixed; everything between hub and rim
  is free for the optimiser.

---

## 3. Methods

### 3.1 The optimiser (`analysis/topo.py`): density topology optimisation

| Ingredient | What it does |
|---|---|
| **Density method (SIMP)** | The design region is ~220,000 small blocks, each with a density 0–1. Stiffness ∝ density³, so half-dense "grey" material is a bad deal and the design is driven to solid/void. |
| **Objective / constraint** | Minimise rotational inertia (m_eq) subject to peak stress ≤ target under every load case. |
| **Load cases** | The 20 N press at `n_phi` angles per symmetry sector (e.g. 14 for N = 5), so every contact position is designed for. |
| **Stress measure** | Smooth maximum (P-norm, p = 6) of von Mises stress; exact gradients by the adjoint method (one extra solve gives the gradient for every block). |
| **Update** | MMA (method of moving asymptotes): a constrained mathematical-programming step that moves every density a little each iteration. |
| **Filter (rf 1.2 mm)** | Averages each block with its neighbours: sets the minimum member size (≈ minimum wall). A finer radial filter in the rim band (`rf_rim_r` 0.45) lets it size the rim stiffening in thin steps. |
| **Projection (β 1 → 16)** | Gradually sharpens the "fog" into crisp solid/void (β doubles every 25 iterations). |
| **Robust design (`eta_e` 0.55)** | Stress is computed on a slightly eroded (thinner) shape, so the part built is a little stronger than the one analysed, and grey members are unprofitable. |
| **N-fold cyclic symmetry** | Only one 360/N° slice has variables; it is copied N times; the FE solve is the full wheel. Gives static balance. **N is fixed per run**, so the optimiser cannot change the spoke count by itself. |
| **Resonance rule (`freq_min_hz`)** | Second constraint: the in-plane, sector-repeating mode (the one the N-spokes-passing-the-contact rhythm drives) must stay ≥ N × rpm_max / 60 (+ margin). Exact eigenvalue gradient. The grid reads this mode ~12 % low, which is the margin. |
| **Convergence** | m_eq within 0.5 % over 30 iterations at β 16, at the current stress target. |
| **Warm starts** | `init_from` / `seed`: start from an earlier design instead of uniform density. All the best designs came from warm starts (r11 → r17/r20 → r22). |

### 3.2 Extraction (`analysis/extract.py`)
Density field → voxel level set (0.1–0.15 mm) united with the exact hub, rim skin and bore → marching cubes →
volume-preserving smoothing → watertight STL. Minimum wall enforced (0.3 mm resin). **Enclosed cavities get two
Ø3 mm drain holes** (resin/powder must get out of a sealed void); hole edges are kept inside the rim skin.

### 3.3 Full-accuracy check (`analysis/verify_organic.py`, `fem3d.py`)
The STL (or STEP) is meshed with quadratic tetrahedra (~0.4–0.7 M dof), full 360° model, the press applied every
1°, spin at 19,800 rpm, buckling of the worst cases, natural frequencies. `fem3d.solve` factorises once and solves
the load cases in batches of 24 (added 2026-12-03: the 3-spoke wheel's 240 load cases × 580k dof ran a CI runner out
of memory).

### 3.4 Rolling dynamics (`analysis/rolling_dynamics.py`)
The wheel actually rolling: it spins on clamped bearing seats while the contact travels round the rim in its frame.
Includes inertia, Coriolis coupling, spin softening, centrifugal stiffening and stress, in steady state at every
speed (250 rpm steps, refined to 25 rpm at peaks), 80 modes, 2 % damping. At 0 rpm it equals the static check.
This is the **gate**: worst stress up to 18,000 rpm must be ≤ the allowable.

### 3.5 Calibration loop (`fine_runs/run_all.py`)
The optimiser's coarse grid misreads peak stress by a location-dependent amount, so the full check (the worse of
static and rolling) sets the margin. If it lands outside **[0.90, 0.99] × allowable**, the stress target is rescaled
(half-proportional first step, then secant through the last two points) and the optimisation continues from its
checkpoint, up to 3 loops (`calibrate_loops`), each nominally with 150 more iterations (`calibrate_iters`).

### 3.6 CAD export (`analysis/to_step.py`)
Density field → manufacturable STEP: a revolved body (material present at every angle) plus a flat spoke plate
(1.0 mm, the median plate thickness) whose hole outlines are fitted as smooth periodic B-splines and patterned
exactly N times; 0.3 mm root fillets; as-machined and as-printed (+0.05 mm OD stock) solids; mass properties from
a fine triangulation. The STEP is re-checked with the same static and rolling checks.

### 3.7 Running it (GitHub Actions, `.github/workflows/fine-runs.yml`)
One matrix job per run on 4-CPU runners; 320-minute jobs that checkpoint and re-dispatch themselves
(`max_attempts`); a 30-minute checkpoint pusher to the `fine-run-results` branch; resume from the newest checkpoint.
The repo is public, so CI minutes are free. Each run ends with the full check, rolling check and renders.

---

## 4. Alternative methods considered (planned and assessed, not adopted)

The team asked whether a "start full and remove material step by step" optimiser, a "grow from nothing" one, or an
evolutionary / population method would do better. Assessment (a BESO prototype was smoke-tested on a coarse grid,
then removed at the team's request: it is in git history, commits a7ac0a4 / 47538d2):

| Approach | How it works | Searches widely? | Final quality | Cost | Verdict |
|---|---|---|---|---|---|
| **Current: SIMP + MMA, single start** | Exact gradients move every block; stress and frequency are hard constraints | No (finds the best design near its start) | High | ~5 h per run | **What we use** |
| **BESO** (start solid, remove) | Rank blocks by stress-rise per inertia, delete the lowest 2–6 %, add ~1 % back; every step a buildable wheel | Some (a different route) | Medium–high; usually equal or heavier on stress problems; known failure cases (Zhou & Rozvany 2001) | ~80–130 steps, ~4–7 h | Good only as an independent cross-check / seed |
| **Additive ESO** (grow from a seed) | Start from hub + rim + thin struts, add material where it lowers stress most | Little (copies the seed's layout) | Medium | ~5 h | Only as a seed generator |
| **Genetic algorithm on the grid** | Breed and mutate whole designs, no gradients | In theory | Low in practice | 44,100 variables per sector → ~10⁴–10⁶ FE solves, weeks | **Not feasible** (Sigmund 2011) |
| **Multi-start + selection ("memetic")** | A library of diverse seeds (past designs, 3–8 spokes, straight/curved/Y/V, BESO and growth results), each finished by the current optimiser, rank, optionally blend the best and repeat | **Yes** | **High** | ~1 h coarse (parallel) + ~5 h fine | **Recommended if anything** |

Why the ceiling is low: in r22 about 0.51 g of its 0.93 g m_eq is the fixed rim skin and hub. Even a 10 % better
spoke layout saves ~0.04 g m_eq per wheel (~0.15 g of effective car mass over four wheels, ~0.3 % of the car).

---

## 5. Run history

### 5.1 Before resin (PA12, 0.6 mm skin)
| run | what | outcome |
|---|---|---|
| coarse reference | organic branching spokes on a coarse grid | passes, m_eq 1.202 g |
| r01–r07 | press + pinch loads, N 4/5/6/8, PA12 and resin | **r02** (N 5) best: single thin central web, m_eq 1.075 g, q 0.80. Others heavy, failed, or lost to a resume bug (fixed; r01b/r07b) |
| r08–r10 | press only | r08 (rf 1.5) doubled material; r09 from scratch → heavier two-web layout; **r10** (warm start from r02) passes, m_eq 1.076 g |

### 5.2 Resin, 0.3 mm rim (the line that produced the final design)
| run | what | outcome |
|---|---|---|
| r11 | resin, warm start from r10 | passes, **5 organic spokes**, m_eq 0.985 g; f1 574 Hz flagged; rim edge bands ~1/3 deeper than needed |
| r11 trimmed | rim bands hand-trimmed to 0.75 mm + 0.1 mm chamfer | passes, I 188.6 g·mm² |
| r12, r14, r16 | the same from scratch | heavier layouts; r16 also exposed a drain-hole bug (fixed) |
| r13 | `eta_e` 0.5 | invalid (grey members) → 0.55 adopted |
| r15 | `eta_e` 0.55 from r10 | kept r10's solid web, m_eq 1.051 g |
| r17 | fixed optimiser, warm start from r11 | m_eq 0.872 g but q 1.0003 (fails by 0.03 %) |
| r18 | from r10 at β 2 | passes, m_eq 0.986 g, f1 967 Hz |
| r19 | r17 at 0.85 target | q 1.032: grid error is location-dependent → **calibration loop** built |
| r20 | r17 recipe + calibration | **passes, m_eq 0.882 g, no hand edits**; its STEP passes static 0.82. **But fails the rolling check: 1.85× at 18,000 rpm** (spoke-passing resonance at 1516 Hz) |
| r21 | r20 from r17 | runner lost, not re-run |
| **r22** | r20 + resonance rule (1500 Hz) + rolling gate | first convergence fails rolling (1.24); **round 1 passes** (m_eq 0.926 g, static 0.80, rolling 0.85); round 2 passes (0.922 g, rolling 0.92, less overspeed margin). **Round 1 chosen** |

### 5.3 Static-only vs full-dynamics design (r20 vs r22)
Same grid and seed. r20 (designed for static load only) looks lighter (0.882 g) but fails when the wheel actually
rolls at speed: its 5 spokes kick the contact 1,500 times a second at 18,000 rpm, matching the spoke mode (1,516 Hz).
r22 (resonance rule + rolling gate) is 94 % the same solid; the difference is one-cell thickening of the spoke edges
and under-rim web, +5 % m_eq, which moves the resonance above top speed. **The dynamic-aware design is the one that
works.** The full rolling dynamics is a check and a calibration input, not a constraint inside the optimiser
(documented limitation in `fine_runs/README.md`).

---

## 6. Spoke-count study (r23–r28, 2026-12-02 → 12-05)

**Question:** is 5 spokes right? The symmetry order N is fixed per run, so six runs were made identical to r22
except N = 3…8 (resonance rule scaled to N × 300 Hz, `n_phi` scaled to keep the angular load spacing), all
**started from a blank uniform design** so none inherits the 5-spoke lineage.

![spoke-count study](../fine_runs/results_verified/spoke_count_study.png)

| run | N | shape it converged to | converged | m_eq | mass | static q | rolling q ≤18k / ≤19.8k | buckling | lowest modes (Hz) |
|---|---|---|---|---|---|---|---|---|---|
| **r22 round 1** (seeded) | 5 | 5 spokes on a 1 mm plate | yes | **0.923 g** (STEP) | **1.20 g** | 0.76 | 0.76 / 0.76 | 3.35 | 1705 / 1536 (spoke) |
| r23 | 3 | twin sealed discs + 2 drain holes | yes, 3 calibration loops (ended at 0.998) | 1.012 | 1.56 | 0.95 | 1.00 / 1.01 | 6.1 | 1430, 2379 |
| r24 | 4 | twin perforated discs | yes, 2 loops | 1.011 | 1.54 | 0.94 | 0.94 / 0.94 | 7.8 | 2013, 2358 |
| r25 | 5 | twin sealed discs + 2 drain holes | yes, 1 loop | 0.957 | 1.47 | 0.92 | 0.92 / 0.92 | 4.0 | 2345, 2378 |
| r26 | 6 | twin sealed 0.48 mm discs + 2 drain holes | 300-iteration cap, check in band | 0.969 | 1.44 | 0.87 | 0.93 / 0.94 | 9.0 | 1349, 1800 |
| r27 | 7 | twin sealed discs + 2 drain holes | yes, 1 loop | 1.034 | 1.58 | 0.88 | 0.92 / 0.92 | 5.1 | 2346, 2381 |
| r28 | 8 | one 0.5 mm disc, perforated Y-ring under the rim | yes, 2 loops | 0.942 | 1.28 | 0.87 | 0.92 / 0.92 | 4.6 | **695**, 1288 |

**What happened**
1. **All six pass, none beats r22, and none has spokes.** From a blank design every N converged to an almost
   axisymmetric disc wheel: two thin discs running from the two ends of the bearing seats straight out to the rim
   (a sealed drum; the extractor added drain holes), or, for N 8, one disc that splits into a perforated ring.
   With nothing varying round the circumference, N barely matters; the 0.94–1.03 g spread is where each run
   happened to settle, not a trend.
2. **The starting design matters more than N.** N 5 from scratch: 0.957 g. N 5 from the spoked lineage (r22):
   0.923 g, 3.5 % lower inertia and 0.27 g lighter.
3. **Why discs come close in inertia.** m_eq counts each gram by (r/R)². Discs add their extra material at small
   radius (r 4–11 mm: +0.27 g mass but only +0.10 g m_eq vs r22) and, because they hold the rim along two
   continuous lines, need a lighter band under the rim than spokes do (−0.09 g m_eq). Net ≈ equal on the grid;
   +5 % on the real geometry. See `fine_runs/results_verified/r26_N6_spoke_count_scratch/web_section_vs_r22.png`.
4. **Discs are 0.1–0.4 g heavier in real mass**, which matters if the car is not ballasted to its minimum weight
   (for acceleration the car feels mass + m_eq per wheel).
5. **r28's thin disc has a 695 Hz axial wobble mode** that the in-plane resonance rule does not watch; the rolling
   check covers it and passes.

**To compare real 3/4/6/8-spoke wheels**, each run must start from a spoked seed with that many spokes (the
multi-start idea in section 4). Not started; needs the team's go-ahead.

---

## 7. What is running right now

**Nothing.** As of 2026-12-05 03:28 UTC every run has finished: the last two (r23, r24) completed in GitHub Actions
runs 47444430497 and 47449881055, both green. There are no queued or in-progress workflow runs and no scheduled
monitoring checks. All results are saved in `fine_runs/results_verified/` on branch `claude/jolly-goodall-p8c67d`;
raw logs and checkpoints are on the `fine-run-results` branch.

How the spoke-count study ran on CI (for the record):

| run | notes |
|---|---|
| r23 N3 | crashed once in the full check (out of memory; fixed by batched solves, re-dispatched); then cycled for ~150 iterations before converging; used all 3 calibration loops |
| r24 N4 | its runner was shut down by GitHub once (re-dispatched); hit `max_attempts` 5 once (re-dispatched, per the team's decision to run to convergence); 895 iterations in total |
| r25 N5, r27 N7, r28 N8 | clean; 1, 1 and 2 calibration loops |
| r26 N6 | clean; flagged only for reaching its 300-iteration cap (its first check was already in the band) |

---

## 8. Known issues and open items

**Known issues (not fixed yet)**
- **Calibration budget slides on every CI continuation.** `run_all.py` (~line 134) gives each calibration loop 150
  more iterations counted from the *current* iteration and recomputes that when a 320-minute job resumes, so a loop
  spanning job boundaries only ends by convergence. Fix: store the loop's cap in `summary["calibration"]` when the
  loop starts. Left alone during the study at the team's request (option a: run to convergence).
- **Limit cycle at β 16.** r23 dipped 1–3 % every 20–45 iterations (stress overshooting to 29–33 MPa, then
  recovering), resetting the convergence rule. A smaller MMA move limit near convergence would damp it.
- **`max_attempts` 5 (~27 h)** is too short for slow runs (N 3: 23 load cases, ~250 s/iteration); use 12.
- The full dynamics are not inside the optimiser (only the in-plane resonance rule + rolling gate + calibration);
  out-of-plane modes are only caught by the rolling check.

**Open items**
- Buckling and modes on the r22 round 1 STEP (needs a coarser mesh to fit in memory locally).
- Front wheel (13.2 mm wide) not designed yet.
- Bearing seat fit / bonding; Ansys Student cross-check; physical tests of a printed wheel (mass, runout, balance,
  spin-down, 20 N load).
- Optional: seeded multi-start for other spoke counts (section 4); fix the calibration-budget bug.

---

## 9. Where things are

| Path | What |
|---|---|
| `analysis/topo.py` | optimiser |
| `analysis/extract.py` | density → STL |
| `analysis/verify_organic.py`, `analysis/fem3d.py` | full-accuracy check, P2-tet solver |
| `analysis/rolling_dynamics.py` | rolling check |
| `analysis/to_step.py` | density → STEP |
| `fine_runs/run_all.py`, `fine_runs/runs.json` | pipeline driver, run definitions (r09–r28) |
| `.github/workflows/fine-runs.yml` | CI workflow |
| `fine_runs/results_verified/r22_N5_resin_rim0.3_freq_rolling_cal1/` | **final design** (density, log, render, `cad/` STEP files and checks) |
| `fine_runs/results_verified/r22_..._cal2/` | r22 round 2 (alternative) |
| `fine_runs/results_verified/r20_.../` | r20 (static-only design, STEP, rolling failure) |
| `fine_runs/results_verified/r23…r28_*_spoke_count_scratch/` | spoke-count study runs |
| `fine_runs/results_verified/spoke_count_study.png` | study comparison figure |
| `fine_runs/README.md` | per-run detail and how to run |
| `DESIGN_LOG.md` | early stages (closed-form physics, parametric concepts) |
