# Fine runs — organic wheel topology optimisation (run on your own PC)

Everything here is driven by `run_all.py` and the list in `runs.json`. Each run does, in order:

1. **Optimise** (`analysis/topo.py`, `optimise_inertia`). The optimiser decides where material goes between
   the fixed bearing hub and a thin fixed rim skin. It can also thicken the rim inwards from the skin, wherever
   that helps. It minimises the **rotational inertia** (m_eq = I/R²), subject to the **stress limit** under
   every load case at several angles. The limit is von Mises ≤ 0.9 × UTS/2 on SLS PA12. Minimum feature size
   comes from the density filter and robust projection.
2. **Extract** (`analysis/extract.py`) a smooth, watertight STL. Every wall is forced to be **≥ t_min**
   (0.6 mm for SLS PA12). If the optimiser closed a cavity, **powder-escape holes** are drilled to it from the
   inner face. Loose, unattached bodies make a run *invalid*.
3. **Verify** (`analysis/verify_organic.py`) the real STL at full accuracy:
   - quadratic tetrahedra, full 360° model
   - every load case every 1° across a symmetry sector (rolling)
   - running stiffness and 20 000 rpm spin
   - buckling of the 3 worst cases
   - natural frequencies
4. **Render** `wheel.png` (outside, inside, cut-away, mid-width section).

Loads (decided 2026-11-25): **20 N radial press at the contact, full width** — the design force on each wheel
with the car stationary or racing — plus 20 000 rpm spin. No pinch, edge, lip or axial loads. Edit `"lcs"` in
`runs.json` to change that: the available cases are `press`, `pinch`, `press_e0`, `press_eW`, `pinch_e0`,
`lip0` and `lipW`.

## Minimum wall: 0.6 mm by default (SLS PA12)

0.6 mm is the thinnest printable vertical SLS PA12 wall in the published guides:
- [Formlabs Fuse](https://formlabs.com/support/Design-specifications-for-3D-models-Fuse-1/): 0.6 mm
- [Stratasys](https://stratasys.com/uk/stratasysdirect/resources/articles/ls-design-tips-wall-thickness): 0.6 mm possible, 0.8 mm recommended
- [Murtfeldt](https://murtfeldt.de/en-GB/Additive-manufacturing/Design-tips/): > 0.6 mm
- service bureaus quote 0.7–1.0 mm for reliability ([Xometry](https://xometry.eu/en/?p=1593), [Protolabs](https://3dhubs.com/knowledge-base/designing-parts-sls-3d-printing), [Materialise](https://www.materialise.com/en/manufacturing/materials/pa-12-sls))

The rim is a vertical wall when the wheel prints lying flat. The fixed rim skin and the minimum wall on the
output geometry are therefore both 0.6 mm by default, with filter radius `rf` = 1.2 mm (2 × the minimum).
At 1.2 mm the optimiser left some members thinner than 0.6 mm in three of four press + pinch runs, and the
min-wall rule then added ~0.25 g; rf 1.5 (r08) avoids that but doubles the optimised material, which is worse. Raise `t_rim`/`t_min` in `runs.json` if your printer or bureau needs more.

**The rim thickens itself where needed.** Only the 0.6 mm skin is fixed. The 2.5 mm band inside it
(`rim_zone`, meshed at 0.15 mm) is design space, so the optimiser chooses the rim thickness at every angle
and every position across the width. In the reference result (`reference/rim_thickness.png`), 93 % of the
rim stays at the skin thickness. The other 7 % grows into 1–3 mm pads exactly where the spokes join.

## Loads: the wheel rolling on flat ground

The 20 N radial press is applied at every position the wheel can roll into.
Thanks to the N-fold symmetry, one sector covers all of them.

- **Optimiser:** a load every ~5° across the sector (`n_phi`; 14 per 72° sector for N 5). 20° spacing failed
  between the sampled angles and 10° needed a hand-lowered stress target; 5° is about half the load patch width.
- **Final check:** a load every 1° (`verify_step_deg`), which is effectively continuous.

There is no uniform pressure around the wheel, because there's no tyre to create one. Spin (20 000 rpm)
is the only uniform load, and it is included. Masses and m_eq are for the **wheel body only; bearings are
excluded**.

## Running on GitHub Actions

Use the `.github/workflows/fine-runs.yml` workflow (Actions tab, "Run workflow"). A job stops at 320 minutes,
uploads its checkpoint and **dispatches the workflow again by itself**; the new job resumes exactly from the
checkpoint. This repeats up to `max_attempts` (default 5) jobs per run.

- The job fails (red) if `run_all.py` crashes, the optimiser hits its iteration cap without converging, or the
  full check fails (stress ratio > 1, buckling < 2). f1 below 3 × rotation (1000 Hz) is a warning.
- `run_all.py` discards a checkpoint whose `runs.json` settings have changed.
- Small result files (summary, log, render, density field) are pushed to the `fine-run-results` branch.
- `extract` reports `min_wall_added_g`; if it's large, raise `rf`.

## Setup (once)

Python 3.11–3.13, 64-bit. From the repository root:

```bash
python -m venv .venv
```

```bash
.venv/bin/pip install -r fine_runs/requirements.txt
```

On Windows the interpreter is `.venv\Scripts\python` instead of `.venv/bin/python`.

On Linux, gmsh also needs the OpenGL libraries:

```bash
sudo apt-get install -y libglu1-mesa libxcursor1 libxft2 libxinerama1 libxrender1
```

- **Intel/AMD (Windows or Linux):** the MKL PARDISO solver (`pypardiso`) is used, which is fast.
- **Apple Silicon:** there's no MKL, so the code falls back to SciPy's SuperLU. That works but is much slower
  and needs much more RAM. Use a Windows or Linux x86 machine if you can.

## Check the install (2–3 min)

```bash
cd fine_runs
```

```bash
../.venv/bin/python run_all.py --smoke
```

It runs a 40-iteration very coarse version of `r01`. That is not converged, so the extract step is expected
to report *"loose bodies … verification skipped"*. It checks that the optimiser and extraction run.

To check that the verification stage (gmsh, P2 solver, buckling) also works on your machine, run the
reference case in `reference/`. It re-verifies a converged design that is shipped with the package:

```bash
../.venv/bin/python run_all.py --reference
```

## Run

```bash
../.venv/bin/python run_all.py
```

To run only some of them:

```bash
../.venv/bin/python run_all.py r01 r02
```

To optimise and extract without the verification step:

```bash
../.venv/bin/python run_all.py --no-verify
```

Everything is resumable. If you stop it with Ctrl-C or the PC sleeps, start the same command again. The
optimiser resumes from its last save (every 5 iterations), and finished stages are skipped.

## Runs in `runs.json`

| run | what it is |
|---|---|
| r09_N5_press_skin0.6 | SLS PA12, 0.6 mm skin and min wall, 5-fold symmetry, radial press only, rf 1.2, up to 300 iterations |
| r10_N5_press_from_r02 | r09's settings, started from r02's converged design (`seeds/r02_it117.npz`): r09 from scratch settled into a heavier two-web layout, while r02's single web already satisfies press-only |
| r11_N5_resin_rim0.3_from_r10 | SLA resin (team TDS: E 2100 MPa, UTS 52 MPa, 1.15 g/cc; nu 0.38 assumed), 0.3 mm rim skin and min wall, press only, N5, rf 1.2, warm start from r10 (`init_from`, `beta0` 8) |
| r12_N5_resin_rim0.3 | the same from scratch |
| r13_N5_resin_rim0.3_fixed_from_r10 | r11 with the two optimiser fixes: `eta_e` 0.5 (analyse the built design, no erosion margin) and `rf_rim_r` 0.45 (radial filter radius in the rim band, 3 × h_rim) |
| r14_N5_resin_rim0.3_fixed | r13 from scratch |
| r15_N5_resin_rim0.3_fixed_from_r10 | r13 with `eta_e` 0.55 |
| r16_N5_resin_rim0.3_fixed | r15 from scratch |
| r17_N5_resin_rim0.3_fixed_from_r11 | r15's settings, warm start from r11's converged spoked wheel |
| r18_N5_resin_rim0.3_fixed_from_r10_b2 | r15 with the warm start at beta 2 instead of 8 |
| r19_N5_resin_rim0.3_fixed_s085 | r17's converged design continued with `sigma_target` 22.1 MPa (0.85 × allowable) |
| r20_N5_resin_rim0.3_cal_from_r11 | r17's recipe + `rim_filter_depth` 1.2 + `calibrate` [0.90, 0.99] |
| r21_N5_resin_rim0.3_cal_from_r17 | the same, continuing r17's converged design |

**r20: passes — I 175.4 g·mm², with no hand edits** (`results_verified/r20_N5_resin_rim0.3_cal_from_r11_pass1/`):
m_eq 0.882 g, mass 1.13 g, stress 0.903 × allowable, buckling 2.9, f1 573 Hz; walls ≥ 0.30 mm, one body, no holes.
7 % below the hand-trimmed r11 (188.6) and 11 % below r11 (196). The first check read 0.900 (a hair under the band);
calibration raised the target 23.40 → 24.58 MPa, but the convergence test accepted stress within 5 % of the new
target after one iteration, so the extra margin was not used. Fixed: the 30-iteration window must now all be at the
current target. r20 continues (`continue_opt`) to use it.

**r20 calibration so far:** target 23.40 → check 0.900 (I 175.4, saved as pass 1); 24.58 → 1.006 (I 172.6). The
check is ~2× as sensitive to the target as the proportional rule assumed (+5 % target → +11.8 % check), so that
rule overshoots both ways. The update is now a half proportional step for the first loop and a secant through the
last two (target, check) points afterwards, step-limited to 0.85–1.10× (r20's two points give 23.90 MPa for 0.945).
r20's loop 2 (23.09 MPa) was already running with the old rule. r21's runner was lost mid-job (no log, no checkpoint);
not re-run.

**r19: converged (m_eq 0.895 g in the optimiser) but checked at 1.032 ×** — worse than r17 at a lower target. The
peak moved to the spoke-to-centre-ring junction (r 12.2, mid-width): the fine radial rim filter reached 2.5 mm under
the skin, deep enough to let that junction form a sharp notch the 0.5 mm grid cannot resolve, and the grid error is
location-dependent, so hand-picking the target does not converge. Two changes:
- `rim_filter_depth` — apply `rf_rim_r` only within this depth under the skin (1.2 mm: the edge bands need < 1 mm).
- `calibrate: [lo, hi]` — after each full check outside the band, the stress target is rescaled by the measured
  error (× mid-band / q, step limited to 0.8–1.15, ≤ allowable) and the optimisation continues from its checkpoint
  (`calibrate_loops` 3, `calibrate_iters` 150 more iterations each). History in `summary.json["calibration"]`.
  The trusted P2 check sets the margin, both ways: it also uses up margin a design leaves unused (r11: 0.81).

**r17 (fixed optimiser, warm start from r11's spokes): converged at iteration 150, I 173.4 g·mm²** (m_eq 0.872 g,
mass 1.12 g) — 12 % below r11 (196) and 8 % below the hand-trimmed r11 (188.6), with no hand edits. Full check:
stress **1.0003 ×** allowable (spoke, r 10.5, mid-width), buckling 2.65, f1 550 Hz; walls ≥ 0.30 mm, no holes.
Fails the ≤ 1 rule by 0.03 %: the optimiser's 0.5 mm grid reads thin-spoke stress ~10 % low, which the 0.9 target
used to cover with room to spare only because the old erosion gap added its own margin. r19 continues it at 0.85.

**r18 (from r10 at beta 2): passes** — m_eq 0.986 g (I 196, same as r11), stress 0.87, buckling 4.0, **f1 967 Hz**
(r11: 574 Hz). Converged at iteration 154. Same inertia as r11 but ~1.7× the first natural frequency.

**r16 (from scratch): failed the check at 2.8 × allowable — an extraction bug, not the optimiser.** Its design had
a closed cavity just under the rim (r 13.52); the drain-hole rule drilled a dia-3 hole there, which cut a 14 mm slot
through the 0.3 mm rim skin. Holes now keep their outer edge inside the skin (shrunk to ≥ 1 mm, then moved
inwards). r16 also hit the 300-iteration cap unconverged at m_eq ≈ 1.09 g, so it is not a candidate anyway.

**r15 first pass (valid, but stopped early):** m_eq 1.076 g, stress 0.88, buckling 4.2, f1 960 Hz. It was ahead of r11 at
every iteration (1.052 vs 1.077 g at iteration 83), but the convergence test (m_eq within 0.2 % over 10 iterations)
fired while it was still improving ~0.03 %/iteration with the design moving at the move limit. r11 got past that
point only because it was still falling faster there, and kept improving to 0.98 g. The test is now m_eq within
0.5 % over 30 iterations at full sharpness (`conv_window`, `conv_tol`), and `--continue-opt` / the workflow's
`continue_opt` input resumes a stopped optimisation from its checkpoint.

**r15 continued** with the new test: converged at iteration 97, m_eq 1.051 g — a real optimum, but of another
layout. The rim fix works (edge bands 0.29 mm instead of r11's 1.06, plus 0.15 mm thickening where needed), but r15
kept r10's solid web (m_eq 0.103 g between r 7 and 11 mm vs 0.025 g for r11's spokes). r11 broke the web into
spokes only because its old, conservative stress measure made the warm start look 2× overloaded (45 MPa) and it
churned; r15 started on target (22.9 MPa) and a gradient method at beta 8–16 does not open holes in a solid plate
that works. r17 / r18 test the layout question separately from the sizing fixes.

**Optimiser settings that set the minimum feature size and the margin** (see the r11 band study below for why):
- `rf` — filter radius (mm), isotropic. Minimum member ≈ rf. Keep ≥ ~2.4 × h in the bulk (rf 0.8 on h 0.5 never converged, r07).
- `rf_rim_r` — radial filter radius inside the rim band (meshed at `h_rim`). 0 = rf. With ~3 × h_rim the
  optimiser can size rim stiffening in h_rim steps; with rf 1.2 it could not make a band thinner than ~1 mm.
- `eta_e` — threshold of the analysed design (built design: 0.5). The old 0.6 checks stress on a design
  ~0.12 mm per side thinner than the one built and weighed (≈ Δη × filter radius), which left ~4 % of I unused on
  r11. **It cannot be 0.5:** with no gap the optimiser builds half-dense "grey" members that get stiffness credit in
  the analysis but sit exactly on the extraction threshold (r13: grey spokes at density 0.50, hub detached at
  extraction, invalid). Any gap above ~1/beta makes grey unprofitable; 0.55 halves the old gap (and with
  `rf_rim_r` 0.45 the rim-band gap is ~0.02 mm).

r08 (the same with rf 1.5) was stopped after 190 iterations: the larger filter doubled the optimised material
(m_eq 1.31 g vs 1.06 g for r02) and peak stress kept spiking 28–45 MPa, so it would not have converged.

The earlier runs r01–r07 (press **and pinch**) are recorded below and on the `fine-run-results` branch; their
settings are in git history.

Symmetry order N is a balance requirement: N-fold symmetry makes the wheel statically balanced. Inside each
sector the shape is completely free.

## Reference result computed here (coarse, `reference/`): a valid organic wheel

r01's setup on a coarse optimisation grid (h 0.9 mm, loads every 10°). The optimiser grew **organic,
branching spokes** between the hub and the thin rim (`reference/wheel.png`). Printable mesh:
`reference/organic_wheel_r01.stl`. Full-accuracy check of that STL:

| m_eq (wheel only) | mass (wheel only) | max stress / allowable | buckling | f1 | min wall |
|---|---|---|---|---|---|
| **1.202 g** | 1.53 g | **0.72** (0.73 at h 1.0, 0.72 at h 0.8) | ≥ 6.1 | 1015 Hz | no ray < 0.70 mm (60k rays) |

How it got there:
- **Load spacing.** A first attempt with loads every 20° failed (1.38) at the angles between the sampled ones.
- **Stress target.** With loads every 10°, the coarse grid under-read the real peak by about 5 %, so the
  stress target was lowered in two continuations, 16.8 → 15.5 → 14.5 MPa, until the full check passed.

The fine runs use a finer grid and loads every ~10° from the start; if one still fails, lower `sigma_target`.

## Fine result: r02 (N 5, PA12, 0.6 mm skin and min wall) — passes, best so far

Optimised on GitHub Actions (117 iterations, loads every 5°). Extracted and checked here with the
rim skin kept at its exact thickness. Files are in `results_verified/r02_N5_skin0.6/`.

| m_eq (wheel only) | mass | max stress / allowable (rolling, every 1°) | buckling | f1 | wall p1 |
|---|---|---|---|---|---|
| **1.075 g** (coarse reference 1.202 g) | 1.46 g | **0.80** (pinch@21) | 5.7 | 1080 Hz | 0.59 mm |

On the fine grid with N 5, the optimiser converged to a **single thin central web**: a near-axisymmetric
diaphragm with a thickened bearing seat. It did not grow discrete spokes. Under radial press and pinch,
a continuous web costs less inertia than spokes at this wall thickness.

The resin run (r07, Accura AMX, 0.3 mm) was at iteration 134 at its last checkpoint and is not yet final.
There, the optimiser formed a hollow box of two ~0.45 mm side walls (m_eq ≈ 1.06 g at the checkpoint).

## Resin result: r11 (SLA resin from the team TDS, 0.3 mm rim, radial press only, N 5) — passes, lightest so far

Files: `results_verified/r11_N5_resin_rim0.3_from_r10/`. Material: 1.15 g/cc, E 2100 MPa, UTS 52 MPa (ASTM D638),
nu 0.38 assumed; allowable 26 MPa (SF 2). Warm start from r10, converged at iteration 201. Full check: P2 tets
(407k dof), press rolled every 1°, spin, buckling, modes; wheel body only.

| I (g·mm²) | m_eq | mass | stress / allowable | buckling | f1 | min-wall rule added | wall p1 / median |
|---|---|---|---|---|---|---|---|
| **196** (r10: 214, −8 %) | 0.985 g | 1.26 g | **0.81** (press@69) | 3.3 | **574 Hz (1.7 × rotation)** | 0 g | 0.30 / 0.42 mm |

Shape: 0.3 mm rim skin with thickened bands at both rim edges, five organic branching spokes, bearing hub.

- **Watch f1:** the first two modes (574/577 Hz, a pair, i.e. rim ovalisation) are only 1.7 × the 333 Hz rotation
  frequency, below the 3 × guideline. r10 has 1085 Hz. Running stiffness is 1.7–3.7 µm/N (r10 0.6–0.8).
- **The rim edge bands are load-bearing** (checked by editing the density field, re-extracting and re-verifying,
  press every ~4°): each is ~1.06 mm deep × 1.5 mm wide all round and costs 0.17 g of m_eq. The spokes meet the rim
  only at mid-width, so the 0.3 mm skin overhangs ~8 mm to each free edge, and the free edge is where the press
  peaks. Bands removed: m_eq 0.807 g but stress 1.73 × allowable at the free edge (deflection 588 vs 187 µm).
  Trimmed to 0.5 mm deep: 0.901 g, 1.10 × (fail). Trimmed to 0.7 mm: 0.950 g, 0.90 × (pass). So they are
  ~1/3 deeper than needed (the 1.2 mm filter radius sets their minimum size), worth ~0.035 g (~3.5 % of I).
- **Hand-trimmed bands, full check (press every 1°)** — `analysis/trim_rim_bands.py`:

  | band depth | chamfer | I (g·mm²) | stress / allowable | buckling | f1 |
  |---|---|---|---|---|---|
  | ~1.06 mm (as optimised) | — | 196 | 0.81 | 3.3 | 574 Hz |
  | ~1.06 mm | 0.1 mm | 196 | 0.81 | 3.4 | 574 Hz |
  | 0.9 mm | — | 192.6 | 0.79 | — | — |
  | **0.75 mm** | **0.1 mm** | **188.6** | **0.91** | 3.25 | 590 Hz |
  | 0.75 mm | — | 188.9 | 0.90 | — | — |
  | 0.6 mm | — | 184.1 | 0.96 | — | — |
  | 0.6 mm | 0.1 mm | 184.0 | 0.99 | 2.85 | 601 Hz |
  | 0.5 mm (press every ~4°) | — | ≈179 | 1.10 ✗ | — | — |

  So the optimiser leaves ~4 % of I unused under its own 0.9 stress target (~6 % up to 1.0). The cause is the
  minimum length scale, not a bug: the 1.2 mm filter cannot draw a band thinner than ~1 mm, and the robust
  formulation sizes the built (blueprint) part from a thinner eroded one. Recommended candidate:
  `results_verified/r11_trimmed_bands0.75_chamfer0.1/` (I 188.6 g·mm², stress 0.91). The 0.1 mm chamfer is the
  largest T7.4 allows on a 17.2 mm wheel (contact width excludes chamfers); with the press on the flat tread only it
  changes nothing on the as-optimised wheel and costs ~0.03 in stress ratio on the trimmed one.
- The thin rim needs much more support than the 0.6 mm PA12 rim (optimised material ≈ 0.47 g of m_eq vs 0.26 g),
  and the resin is 24 % denser, so halving the rim saves only 8 % of I.
- **r12** (the same from scratch) was stopped at iteration ~177 at m_eq 1.25 g: like r09, the from-scratch run
  settles into a heavier layout than the warm start.
- The first check of r11 failed in the volume mesher: the extraction's snap tolerance (0.08 mm) was close to the
  0.1 mm voxel and folded 166 rim triangles. Fixed (tol ≤ voxel / 2) and re-checked with `--re-extract`.

## Current result: r10 (radial press only, N 5, PA12, 0.6 mm) — passes

Files: `results_verified/r10_N5_press_from_r02/` (summary, log, render). Full check: P2 tets, press rolled every 1°
(72 positions), spin, buckling, modes; wheel body only.

| I (g·mm²) | m_eq | mass | stress / allowable | buckling | f1 | min-wall rule added | wall p1 |
|---|---|---|---|---|---|---|---|
| **214** | 1.076 g | 1.46 g | **0.74** (press@47) | 6.2 | 1085 Hz (3.3 × rotation) | 0 g | 0.60 mm |

Shape: 0.6 mm rim, a single thin central web (diaphragm) and the bearing hub — no spokes.

How it was reached:
- **r08** (rf 1.5) was stopped at iteration 190: the larger filter doubled the optimised material (m_eq 1.31 g).
- **r09** (rf 1.2, from scratch) settled into a two-web layout at m_eq ≈ 1.24 g and was stopped at iteration ~115+.
  Topology optimisation finds a local optimum; the first ~20 iterations matched r02 exactly, then it branched.
- **r10** starts from r02's converged design with press only. It converged on its first iteration: the design did
  not move (max change 0.004) and the press stress was already on target (18.4 of 18.9 MPa).
  **Dropping pinch frees no material for this wheel:** in r02's 117 iterations the worst case was a press on all but
  one iteration, so the press always set the wall thicknesses.

### Earlier fine runs, press + pinch loads (full check: P2 tets, rolling every 1°, wheel only)

Headline figure: **moment of inertia I about the axle, in g·mm²** (wheel only, no bearings). Lower is better.

| run | **I (g·mm²)** | mass | stress / allowable | buckling | f1 | min-wall rule added | status |
|---|---|---|---|---|---|---|---|
| r02 N5, 0.6 mm | **214** | 1.46 g | 0.80 | 5.7 | 1080 Hz | 0 g | **pass, best valid** |
| r03 N4, 0.6 mm | 248 | 1.89 g | 0.49 | 16.5 | 1340 Hz | 0.27 g | pass, heavy |
| r04 N8, 0.6 mm | 248 | 1.79 g | 0.63 | 13.5 | 1617 Hz | 0.23 g | pass, heavy (iteration cap) |
| r05 N6, 0.4 mm | 176 | 1.25 g | **1.27** | 3.1 | 436 Hz | 0 g | FAIL: stress (pinch) |
| r01 N6, 0.6 mm | — | — | — | — | — | — | runner lost at iteration 104 → continued as **r01b** |
| r01b N6, 0.6 mm | 249 | 1.83 g | 0.53 | 17.3 | 1589 Hz | 0.25 g | pass, heavy (clean resume, converged at 164) |
| r05b N6, 0.4 mm, target 14 MPa | 207 | 1.46 g | 0.77 | 5.5 | **462 Hz** | 0 g | pass on stress, but f1 only 1.4 × rotation; no real process matches 0.4 mm walls with PA12 properties |
| r07 resin, 0.3 mm | ≈211 (checkpoint) | ≈1.60 g | — | — | — | — | its resume diverged → continued as **r07b** |
| r07b resin, 0.3 mm | — | — | — | — | — | — | stopped: oscillated (peak stress 22–132 MPa vs 22.9 target) for 80 iterations, never converged |
| *coarse reference (spoked)* | *239* | 1.53 g | 0.72 | 6.1 | 1015 Hz | — | pass |

- **r03/r04:** the optimiser drew features thinner than 0.6 mm. The min-wall rule then added 0.23–0.27 g at extraction,
  which makes both wheels heavy and over-strong. Even before that rule ran, their m_eq (1.15 g) was above r02's,
  so they are not worth re-running.
- **r05 (0.4 mm wall) is the only fine run with clear organic spokes** (6 branching spokes between two side walls).
  It also has the lowest inertia. The optimiser under-read its peak stress by about 27 %: 0.4 mm members sit on a
  0.5 mm grid. **r05b** re-runs it with `sigma_target` 14 MPa instead of 18.9 MPa.

### Resume bug (fixed): why r01b and r07b exist

Checkpoints used to save only the design. A resumed job restarted MMA with wide initial asymptotes and reset the
stress normalisation, so its first steps were over-confident and could cut a load path:
- r07 went from 23 to 891 MPa peak stress within 15 iterations, then recovered into a heavier design (m_eq 1.02 → 1.14 g).
- r04 jumped from 29 to 79 MPa.

Checkpoints now hold the full optimiser state, and a stop/resume reproduces the uninterrupted run bit for bit.
**r01b** and **r07b** continue r01 and r07 from their last healthy checkpoints (`seeds/`, via the `seed` field in
`runs.json`). They replace r01 and r07 in the workflow matrix.

## CAD export: density field -> manufacturable STEP (`analysis/to_step.py`)

```bash
cd analysis
../.venv/bin/python to_step.py <run>/density.npz <out_dir> 0.3 0.05     # fillet radius, OD stock (mm)
```
needs `cadquery-ocp` (OpenCASCADE). Writes `wheel_as_machined.step`, `wheel_as_printed.step` (+ OD stock shell for
finish-turning) and `step_report.json`. Check the as-machined part with the same full check:
`verify_organic.run("wheel_as_machined.step", setup, ...)` meshes the STEP directly (gmsh OCC import), with 0.2 mm
elements at the loaded rim edges (0.6 mm elements there over-read the 1 mm edge bands: 0.94 / 1.14 vs 0.84 converged).

How it works (decisions taken with the team: smooth spline surfaces, exact 5-fold symmetry, 0.3 mm root fillets,
0.05 mm OD stock):
1. **Revolved body** — material present at every angle (hub, rim skin, edge bands, centre ring; 82 % of r20). Its
   r-z section is the 0.5 iso-line of min over angle of the density, united with the exact skin and hub tube,
   concave corners rounded, smoothed (0.2 mm) and revolved: exact lines -> cylinders/planes, the rest B-splines.
2. **Spoke plate** — the rest is a flat plate at mid-width; its outline (seen along the axle) is the 0.5 iso-line of
   the plate density. The 2 hole shapes of one 72° sector are smoothed, fitted as periodic B-splines and patterned
   5× at exactly 72°; the holes reach 0.3 mm into the hub and rim so the spoke walls meet them cleanly.
3. Fuse, 0.3 mm fillets on every edge where the plate meets the revolved body, STEP export.
4. Mass properties from a fine triangulation (OCC's default volume integration was 7 % low on these surfaces).

**r20 result** (`results_verified/r20_N5_resin_rim0.3_cal_from_r11_pass1/cad/`, 22 root fillets of 0.3 mm, valid solid):

| | mass | I (g·mm²) | stress / allowable | buckling | f1 |
|---|---|---|---|---|---|
| optimised (STL) | 1.13 g | 175.4 | 0.90 | 2.9 | 573 Hz |
| **STEP, 1.0 mm plate, as machined** (`cad/`) | 1.136 g | **174.5** | **0.82** | 3.0 | 611 Hz |
| STEP, 1.0 mm plate, as printed (+0.05 mm OD) | 1.224 g | 192.0 | — | — | — |
| STEP, 1.26 mm plate, as machined (`cad_plate1.26/`) | 1.199 g | 181.6 | 0.84 | 4.4 | 788 Hz |

Geometry vs the optimised STL: median 0.002 mm, 99 % within 0.14 mm (1.0 mm plate; 0.23 mm with the 1.26 mm plate). 1.2 % of the volume (small non-axisymmetric
pads under the rim, m_eq 0.012 g) is neither revolved nor plate and is dropped. The CAD plate is a uniform 1.26 mm
(iso-line of the thickest plate column) vs ~1.0 mm in most of the optimised plate: +3.5 % I, more stress margin. **Decision (2026-11-30): use the typical ~1.0 mm plate** (`plate=median`, now the default); the 1.26 mm
variant above is `plate=max`. With `median`, the ring's deep part (same z band as the plate) is built as part of the
plate, so the plate faces meet the ring shoulders cleanly and all fillets build.

## Rolling dynamics and resonance (`analysis/rolling_dynamics.py`)

The static check applies the 20 N press as snapshots at every 1°. The rolling check solves the wheel actually
rolling: it spins on its clamped bearing seats, the patch travels round the rim in the wheel's frame, and the response
includes inertia, Coriolis coupling, spin softening, centrifugal stiffening and the centrifugal stress, in steady
state at every speed (250 rpm steps, refined to 25 rpm round peaks). Stresses by mode acceleration (exact static
field + 80-mode dynamic correction); 2 % modal damping (assumed: the resin TDS gives none; rigid SLA resins are
1.5-3 %). At 0 rpm it reproduces the static check exactly.

**r20 CAD wheel (1.0 mm plate):** 0.82-0.86 x allowable up to 18,000 rpm; a resonance at ~19,900 rpm reaches 1.51 x
(`results_verified/r20_N5_resin_rim0.3_cal_from_r11_pass1/cad/rolling_dynamics.png`): the 5 spokes passing the
contact (5 kicks per revolution) drive the in-plane sector-repeating mode at 1660 Hz. **Team decision: top speed
< 18,000 rpm (26.6 m/s), so this wheel passes**; above ~19,000 rpm it would not.

**Optimiser:**
- `freq_min_hz` — resonance rule, a second constraint: the lowest *in-plane* sector-repeating mode (the shape the
  spoke-passing rhythm drives; axial modes are ignored because the radial press hardly excites them) must stay at or
  above it. Computed every iteration on one sector with cyclic-symmetric coupling; exact eigenvalue gradient
  (checked against finite differences to 1e-8); mass interpolation guards against spurious void modes. The grid model
  reads this mode 12-20 % low (r20: 1322-1467 Hz vs 1660 Hz in the CAD), so `freq_min_hz` = N x rpm_max / 60
  (1500 Hz) gives ~12-20 % real margin.
- `rolling` in a run spec — the rolling check runs after the static check (0 to 1.1 x rpm_max); the gate is its worst
  stress up to rpm_max, and `calibrate` uses the worse of the two checks.

**r22 (r20 + the 1500 Hz rule + the rolling gate, resin, 0.3 mm rim):**

| step | stress target | m_eq | static q | rolling q to 18k rpm | to 19.8k rpm | buckling | spoke-passing mode (real / grid) | result |
|---|---|---|---|---|---|---|---|---|
| first convergence (it 86) | 23.4 MPa | 0.873 g | 1.02 | 1.24 | 1.89 | 3.30 | 1680 / 1500 Hz (resonance ~20,200 rpm) | fails |
| calibration round 1 (it 154) | 20.6 MPa | 0.926 g | 0.80 | 0.85 | 1.13 | 3.35 | 1705 / 1536 Hz (resonance ~20,500 rpm) | **passes** (`results_verified/r22_N5_resin_rim0.3_freq_rolling_cal1/`) |
| calibration round 2 (it 193) | 21.3 MPa | 0.922 g | 0.89 | 0.92 (at 10,950 rpm; 0.91 at 18k, 1.03 at 19k) | 1.39 | 3.43 | 1679 / 1501 Hz (resonance ~20,100 rpm) | passes, CI green (`results_verified/r22_N5_resin_rim0.3_freq_rolling_cal2/`) |

Round 2 is 0.4 % lower in m_eq than round 1 but has less margin: 0.92 vs 0.85 up to 18,000 rpm, and it already exceeds the allowable at 19,000 rpm. Its worst point below 18,000 rpm is a second, smaller resonance (1198 Hz mode, 6th harmonic, 10,950 rpm) that the frequency rule does not cover; the rolling gate catches it. **Recommended: round 1** (the 0.004 g m_eq difference is within the check's accuracy; the overspeed margin is not).

Static-only vs resonance-aware, same grid and seed: r20's raw design (no frequency rule) **fails** the rolling check, 1.85 x allowable at 18,000 rpm (resonance 18,225 rpm, 2.14 x; spoke-passing mode 1516 Hz; `results_verified/r20_N5_resin_rim0.3_cal_from_r11_pass1/rolling_dynamics_stl.json`). Its CAD conversion only passed (0.86 x) because the plate decomposition happened to stiffen that mode to 1660 Hz. r22 round 1 is 94 % the same solid as r20 (IoU of the solid voxels): it adds 63 mm3, removes 2 mm3, all as one-cell thickening of the spoke edges and the web under the rim (`r22_..._cal1/r20_vs_r22_difference.png`).

Lessons: (1) the rule moved the resonance from ~18,200 rpm (r20 STL: 1516 Hz) to ~20,200 rpm at no mass cost, but
1500 Hz on the grid is too close: at 18,000 rpm the spokes kick at 89 % of the mode and the rolling stress is 1.2 x
static. A grid rule of ~1650 Hz (real ~1800 Hz, 83 %) would leave the margin. (2) The calibration loop then fixes it
by lowering the stress target, which thickens everything (+6 % m_eq): it works but buys the dynamic margin with mass
in places that do not set the frequency.

**Not done (deliberately): full dynamics inside the optimiser.** The optimiser still sizes against static stress
snapshots; it sees dynamics only through the frequency rule and the calibration from the rolling check. A resonance of
another mode family (excited by another rhythm) would be caught by the rolling gate, but the optimiser could only
respond by raising margins everywhere, not by re-shaping that mode. A dynamic-stress constraint with frequency-response
gradients would close that gap; it is a larger build and slower per iteration. Steady state at each speed is
conservative where the car only passes through a speed while accelerating.

## Spoke-count study r23–r28: does N matter? (from scratch, 2026-12-02 → 12-05)

Six runs identical to r22 (resin, 0.3 mm rim, 20 N radial press, rolling gate to 18,000 rpm, spoke-mode rule
N × 300 Hz, calibration band [0.90, 0.99]) except the symmetry N = 3…8, and **started from a blank, uniform design**
(no seed), so none inherits the 5-spoke lineage of r11–r22. r25 (N = 5) is the control against r22.
Figure: `results_verified/spoke_count_study.png`; each run in `results_verified/rNN_*_spoke_count_scratch/`.

| run | N | shape | converged | m_eq (g) | mass (g) | static q | rolling q ≤18k | ≤19.8k | buckling | lowest modes (Hz) |
|---|---|---|---|---|---|---|---|---|---|---|
| r22 round 1 (seeded) | 5 | 5 spokes on a 1 mm plate | yes | **0.923** (STEP) | 1.20 | 0.76 (STEP) | 0.76 (STEP) | 0.76 | 3.35 | 1705 / 1536 (spoke mode) |
| r23 | 3 | twin sealed discs + 2 drain holes | yes (3 cal. loops, check 0.998) | 1.012 | 1.56 | 0.95 | 1.00 | 1.01 | 6.1 | 1430, 2379 |
| r24 | 4 | twin perforated discs | yes (2 loops) | 1.011 | 1.54 | 0.94 | 0.94 | 0.94 | 7.8 | 2013, 2358 |
| r25 | 5 | twin sealed discs + 2 drain holes | yes (1 loop) | 0.957 | 1.47 | 0.92 | 0.92 | 0.92 | 4.0 | 2345, 2378 |
| r26 | 6 | twin sealed 0.48 mm discs + 2 drain holes | 300-iteration cap (check in band) | 0.969 | 1.44 | 0.87 | 0.93 | 0.94 | 9.0 | 1349, 1800 |
| r27 | 7 | twin sealed discs + 2 drain holes | yes (1 loop) | 1.034 | 1.58 | 0.88 | 0.92 | 0.92 | 5.1 | 2346, 2381 |
| r28 | 8 | one 0.5 mm disc, perforated Y-ring under the rim | yes (2 loops) | 0.942 | 1.28 | 0.87 | 0.92 | 0.92 | 4.6 | **695**, 1288 |

All six pass the full check (q ≤ 1.0), but **none beats r22**, and none has spokes.

Findings:
1. **From scratch the optimiser does not find spokes.** Every N converges to an (almost) axisymmetric disc wheel:
   two thin discs running from the two bearing-seat ends straight to the rim (N 3, 5, 6, 7: a sealed drum, so the
   extractor drilled Ø3 drain holes; N 4: the discs are perforated), or one central disc that splits into a
   perforated ring under the rim (N 8). With nothing varying round the circumference, N barely matters: the spread
   (0.94–1.03 g) is the noise of where each run settled, not a trend with N.
2. **The seed matters more than N.** N 5 from scratch: 0.957 g; N 5 seeded from the earlier spoked lineage (r22):
   0.923 g, 3.5 % lighter and 0.27 g less mass. Spoked designs with another N need spoked seeds (or multi-start).
3. **Why discs come close in inertia but not in mass.** m_eq counts each gram by (r/R)². Discs put their extra
   material at small radius (r 4–11 mm: +0.27 g mass but only +0.10 g m_eq versus r22), and because they hold the
   rim along two continuous lines they need a lighter band under it than spokes do (−0.09 g m_eq at r 11–13.8).
   They are 0.1–0.4 g heavier in real mass, which matters if the car is not ballasted up to a minimum weight
   (`results_verified/r26_N6_spoke_count_scratch/web_section_vs_r22.png`).
4. **r28's 0.5 mm disc has a 695 Hz axial (wobble) mode.** The frequency rule only watches the in-plane spoke mode;
   the rolling check covers the wobble mode, and passes.

Known issues seen in this study (not fixed yet):
- **Calibration budget slides on every CI continuation.** `run_all.py` gives each calibration loop
  `calibrate_iters` (150) more iterations counted from the *current* iteration, and it recomputes that when a
  320-minute job resumes, so a loop that spans job boundaries only ends by convergence (r24 ran to it 895). Fix:
  store the loop's cap in `summary["calibration"]` when the loop starts.
- **Limit cycle at β 16.** r23 settled at ~1.007 g but dipped 1–3 % every 20–45 iterations (max vM overshooting to
  29–33 MPa, then recovering), which kept resetting the 0.5 %/30-iteration convergence rule for ~150 iterations.
- **`max_attempts` (5 jobs ≈ 27 h) stopped r24 before it converged**; it was re-dispatched by hand. Slow runs
  (N 3: 23 load cases, ~250 s/iteration) need `max_attempts` 12.
- r24's runner was shut down by GitHub once (exit 143); a plain re-dispatch resumed it from the branch checkpoint.

## Rim thickness vs process — read this

The rim skin can't be thinner than the process's minimum printable wall. Extraction forces every wall,
including the skin, to at least `t_min`. A full-width rim at R = 14.1 has m_eq of:

| rim skin | rim m_eq on its own |
|---|---|
| 0.6 mm (SLS PA12, default) | 0.79 g, the floor for r01–r04 |
| 0.4 mm | 0.54 g |
| 0.25 mm | 0.35 g |

**r05 (0.4 mm skin) is the run that matches "make the rim really thin"**, but only if your process can
print 0.4 mm walls. The optimiser thickens the rim inwards from the skin only where the loads need it.

## Time and memory (estimates, not yet measured on the fine grid)

These are extrapolated: the fine grid (h 0.5 with the 0.15 mm rim band, ~220k elements, ~700k DOF) has not
been run to completion on the development box.

The reference is the 4-core / 15 GB cloud box this was developed on.

| stage | h = 0.5 mm grid (r01–r05) | h = 0.4 mm grid (r06) |
|---|---|---|
| optimise, per iteration | ~60–75 s (4 cores) | ~2–3 min |
| optimise, total (~120–200 iterations) | ~2.5–4 h on 4 cores, ~1–1.5 h on 12–16 cores | 6–10 h |
| optimise RAM | ~10 GB | ~20 GB |
| verify (verify_h 0.8 mm) | ~10–20 min, ~12–16 GB | same |

On a 32 GB machine you can lower `verify_h` to 0.6 for a more accurate check (~25–30 GB). On a 16 GB machine
keep 0.8, or use `--no-verify` and send back the STLs.

## What to send back

The whole `fine_runs/results/` folder: `summary.csv`, plus per run `summary.json`, `log.txt`, `wheel.png`,
`wheel.stl` and `density.npz`. Commit it on a branch with `git add -f fine_runs/results` (the folder is git-ignored so half-finished runs are not committed by accident), or zip it. The STLs can be large (50–80 MB), so zip
them or leave them out if they're too big for git.

## Reading the results

`results/summary.csv` columns:

| column | meaning |
|---|---|
| `m_eq_g` | rotational inertia as equivalent mass of the **wheel body only, bearings excluded** (lower = faster car) |
| `stress_ratio` | max(σ₁, σ_vM) / allowable over all load cases and angles; must be ≤ 1 |
| `buckling_min` | lowest buckling load factor of the checked cases; must be ≥ 2 |
| `f1_Hz` | first natural frequency; should be ≫ 333 Hz (20 000 rpm) |
| `wall_p1_mm` | 1st-percentile wall thickness of the output; should be ≥ t_min |
| `holes` | powder holes added because the optimiser closed a cavity |

If `stress_ratio` comes out above 1, the coarse optimisation grid under-read a stress peak. Re-run that case
with a lower `sigma_target`: add `"sigma_target": 16.0` to its entry, next to `"setup"`.
