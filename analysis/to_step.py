"""
to_step: optimised density field -> exactly N-fold-symmetric, smooth CAD solid (STEP).

The organic wheels decompose into two parts (checked on r20: 82 % of the material is axisymmetric):
  1. AXISYMMETRIC BODY - material present at every angle (hub, rim skin, rim edge bands, centre ring).
     Its r-z cross-section is the 0.5 iso-line of min_theta(density), united with the exact rim skin and hub
     tube, with concave corners rounded (fillet radius) and then revolved 360 deg. Straight segments on the
     exact lines (bore, hub, rim OD, skin, end faces) become lines -> true cylinders/planes; the rest are
     B-splines -> smooth surfaces of revolution.
  2. SPOKE PLATE - the rest: a flat plate (z between z_lo and z_hi) whose organic shape is its outline seen
     along the axis. Outline = 0.5 iso-line of max_z-in-plate(density); the void between spokes ("holes") is
     extended radially a little into the hub and into the rim so the spoke walls meet those surfaces cleanly.
     Holes of ONE sector are fitted as smooth periodic B-spline curves and patterned N times at exactly
     360/N deg, so the plate is exactly N-fold symmetric. Convex hole corners (= concave spoke corners, e.g.
     at branch points) are rounded with the fillet radius in 2D.
  Then: fuse, 3D fillets of radius `fillet` on the edges where the plate meets the hub / centre ring / rim,
  and an optional OD stock (as-printed part = machined part + a shell of thickness `od_stock` on the OD).

    python to_step.py density.npz out_dir [fillet=0.3] [od_stock=0.05] [plate=median|max]
"""
import sys, os, json
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from skimage.measure import find_contours
import shapely
from shapely.geometry import Polygon, MultiPolygon, box, Point
from shapely.ops import unary_union
from shapely import affinity

STEP_2D = 0.02           # mm, resampling grid for the iso-lines
EXT = 0.3                # mm, how far the spoke holes reach into the hub / rim (hidden inside them)


def load(npz):
    d = np.load(npz, allow_pickle=True)
    s = json.loads(str(d["setup"]))
    r, z, nt = d["r"], d["z"], int(d["nt"])
    rho = d["rho"].reshape(len(r) - 1, nt, len(z) - 1)
    return s, r, z, nt, rho


def _region(values, xs, ys, iso=0.5):
    """Region {values >= iso} on a regular grid (values[i, j] at xs[i], ys[j]) as a shapely geometry.
    The grid is padded with void so every contour closes; nested contours are combined even-odd."""
    v = np.pad(values, 1, constant_values=-1.0)
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    geoms = []
    for c in find_contours(v, iso):
        x = xs[0] + (c[:, 0] - 1) * dx
        y = ys[0] + (c[:, 1] - 1) * dy
        if len(x) >= 4:
            p = Polygon(np.column_stack([x, y])).buffer(0)
            if p.area > 1e-4:
                geoms.append(p)
    out = Polygon()
    for g in geoms:
        out = out.symmetric_difference(g)
    return out.buffer(0)


def axisym_profile(s, r, z, rho, fillet):
    """r-z cross-section of the axisymmetric body (shapely, in (r, z))."""
    rc, zc = 0.5 * (r[1:] + r[:-1]), 0.5 * (z[1:] + z[:-1])
    A = rho.min(axis=1)                                            # present at every angle
    f = RegularGridInterpolator((rc, zc), A, bounds_error=False, fill_value=None)
    rs = np.arange(s["r_bore"], s["R"] + 1e-9, STEP_2D)
    zs = np.arange(0.0, s["W"] + 1e-9, STEP_2D)
    RR, ZZ = np.meshgrid(rs, zs, indexing="ij")
    vals = np.clip(f(np.column_stack([RR.ravel(), ZZ.ravel()])), 0, 1).reshape(RR.shape)
    dom = box(s["r_bore"], 0.0, s["R"], s["W"])
    reg = _region(vals, rs, zs)
    skin = box(s["R"] - s["t_rim"], 0.0, s["R"], s["W"])           # exact fixed parts of the optimiser
    hubs = [box(s["r_bore"], a, s["r_hub"], b) for a, b in s["seats"]]
    reg = unary_union([reg, skin] + hubs).intersection(dom)
    if fillet > 0:                                                 # round concave corners (closing)
        reg = reg.buffer(fillet, quad_segs=32).buffer(-fillet, quad_segs=32).intersection(dom)
        reg = unary_union([reg, skin] + hubs)
    reg = reg.simplify(0.002)
    return reg


def plate_band(s, r, z, rho, r_in, r_out, rule="median"):
    """z-range of the spoke plate: iso-0.5 of the largest non-axisymmetric density per z-row, looked for in
    the open gap between the hub part (r <= r_in) and the rim part (r >= r_out) of the axisymmetric body."""
    zc, rc = 0.5 * (z[1:] + z[:-1]), 0.5 * (r[1:] + r[:-1])
    axi = rho.min(axis=1, keepdims=True)
    rem = np.where(axi < 0.5, rho, 0.0)                            # material that is not at every angle
    gap = (rc > r_in + 0.2) & (rc < r_out - 0.2)
    cols = rem[gap].reshape(-1, len(zc))
    cols = cols[cols.max(1) >= 0.5]                                # columns through the plate
    # "median": the typical plate column (r20: 1.00 mm; 90 % of columns are 0.91-1.02 mm)
    # "max": the thickest column anywhere (r20: 1.26 mm, set by a few columns at the spoke roots)
    prof = np.median(cols, axis=0) if rule == "median" else cols.max(axis=0)
    on = np.where(prof >= 0.5)[0]
    if not len(on):
        return None
    k0, k1 = on.min(), on.max()
    def cross(ka, kb):                                             # linear iso crossing between centres
        pa, pb = prof[ka], prof[kb]
        return zc[ka] + (0.5 - pa) / (pb - pa) * (zc[kb] - zc[ka])
    z_lo = cross(k0 - 1, k0) if k0 > 0 else 0.0
    z_hi = cross(k1, k1 + 1) if k1 < len(zc) - 1 else s["W"]
    return z_lo, z_hi, (k0, k1)


def body_limits(prof, s):
    """Outer radius of the hub part and inner radius of the rim part of the axisymmetric body (any z)."""
    parts = list(prof.geoms) if isinstance(prof, MultiPolygon) else [prof]
    hub = unary_union([p for p in parts if p.bounds[0] <= s["r_bore"] + 1e-6])
    rim = unary_union([p for p in parts if p.bounds[2] >= s["R"] - 1e-6])
    return hub.bounds[2], rim.bounds[0]


def unrepresented(s, r, z, rho, z_lo, z_hi, r_in, r_out):
    """Solid that is neither axisymmetric nor in the plate band between hub and rim: what the CAD model drops
    (e.g. small non-axisymmetric pads under the rim skin). Returns (volume fraction, m_eq in g)."""
    rc, zc = 0.5 * (r[1:] + r[:-1]), 0.5 * (z[1:] + z[:-1]); nt = rho.shape[1]
    vol = (0.5 * (r[1:]**2 - r[:-1]**2))[:, None, None] * (2 * np.pi / nt) * np.diff(z)[None, None, :]
    sol = rho > 0.5
    axi = (rho.min(axis=1, keepdims=True) > 0.5)
    inband = ((zc > z_lo) & (zc < z_hi))[None, None, :] & ((rc > r_in - 1) & (rc < r_out + 1))[:, None, None]
    lost = sol & ~axi & ~inband
    I = (vol * rc[:, None, None]**2 * s["rho"] * 1e-6)
    return float((vol * lost).sum() / (vol * sol).sum()), float((I * lost).sum() / s["R"]**2)


def radial_limits(prof, z_lo, z_hi, s):
    """Outer radius of the hub part and inner radius of the rim part over the plate band."""
    band = box(s["r_bore"] - 1, z_lo, s["R"] + 1, z_hi)
    parts = list(prof.geoms) if isinstance(prof, MultiPolygon) else [prof]
    hub = [p for p in parts if p.bounds[0] <= s["r_bore"] + 1e-6]
    rim = [p for p in parts if p.bounds[2] >= s["R"] - 1e-6]
    r_hub = min(unary_union(hub).intersection(band).bounds[2], s["R"])   # hub surface reaches at least here
    r_ring = max(unary_union(rim).intersection(band).bounds[0], 0.0)     # rim surface starts at most here
    # over the band the surfaces may vary with z: use the radii valid for the whole band
    zs = np.linspace(z_lo + 1e-3, z_hi - 1e-3, 21)
    hub_u, rim_u = unary_union(hub), unary_union(rim)
    hub_r = [hub_u.intersection(box(0, zz, s["R"] + 1, zz + 1e-4)).bounds[2] for zz in zs]
    rim_r = [rim_u.intersection(box(0, zz, s["R"] + 1, zz + 1e-4)).bounds[0] for zz in zs]
    # (smallest hub radius, largest hub radius, smallest rim radius, largest rim radius) over the band
    return min(hub_r), max(hub_r), min(rim_r), max(rim_r)


def plate_holes(s, r, z, nt, rho, k0, k1, lim, fillet, merge_ring=False):
    """Canonical holes of the spoke plate (one sector), as shapely polygons in (x, y)."""
    rc = 0.5 * (r[1:] + r[:-1]); N = s["N"]; dth = 2 * np.pi / nt
    P = rho[:, :, k0:k1 + 1].max(axis=2)                           # plate field (r, theta)
    tc = (np.arange(nt) + 0.5) * dth
    Pp = np.concatenate([P[:, -1:], P, P[:, :1]], 1)               # periodic in theta
    tp = np.concatenate([[tc[0] - dth], tc, [tc[-1] + dth]])
    f = RegularGridInterpolator((rc, tp), Pp, bounds_error=False, fill_value=None)
    xs = np.arange(-s["R"], s["R"] + 1e-9, STEP_2D)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rr = np.hypot(X, Y); th = np.mod(np.arctan2(Y, X), 2 * np.pi)
    hub_lo, hub_hi, rim_lo, rim_hi = lim
    rq = np.clip(rr, hub_hi + 0.1, rim_lo - 0.1)                  # read the outline in the open gap only, then
    vals = np.clip(f(np.column_stack([rq.ravel(), th.ravel()])), 0, 1).reshape(X.shape)  # continue it radially
    r_a, r_b = hub_lo - EXT, min(rim_hi + EXT, s["R"] - s["t_rim"] - 0.02)  # plate annulus, ends inside hub / rim
    vals[(rr < r_a) | (rr > r_b)] = 1.0                            # outside the plate annulus: solid
    solid = _region(vals, xs, xs)
    ann = Point(0, 0).buffer(r_b, quad_segs=256).difference(Point(0, 0).buffer(r_a, quad_segs=256))
    if merge_ring:        # the plate itself is solid from the ring's inner radius out to the skin (see build)
        ann_h = Point(0, 0).buffer(rim_lo, quad_segs=256).difference(Point(0, 0).buffer(r_a, quad_segs=256))
        ann = Point(0, 0).buffer(rim_hi + 0.1, quad_segs=256).difference(Point(0, 0).buffer(r_a, quad_segs=256))
    else:
        ann_h = ann
    holes = ann_h.difference(solid)
    holes = [h for h in (holes.geoms if hasattr(holes, "geoms") else [holes]) if h.area > 0.01]
    if fillet > 0:                                                 # round hole corners = spoke concave corners
        holes = [h.buffer(-fillet, quad_segs=32).buffer(fillet, quad_segs=32) for h in holes]
        holes = [h for h in holes if not h.is_empty and h.area > 0.01]
    canon = []
    for h in holes:
        a = np.mod(np.arctan2(h.centroid.y, h.centroid.x), 2 * np.pi / N)
        ang = np.arctan2(h.centroid.y, h.centroid.x)
        if 0 <= np.mod(ang, 2 * np.pi) < 2 * np.pi / N:           # one representative per symmetry class
            canon.append(h)
    return canon, holes, ann


# ------------------------------------------------------------------------------------------------ CAD (OCC)
def _smooth_closed(xy, ds=0.05, sigma=0.2):
    """Resample a closed outline at ds and smooth it (periodic Gaussian, sigma in mm): removes the
    optimiser-grid ripple (cells ~0.5 mm) before the spline fit."""
    from scipy.ndimage import gaussian_filter1d
    p = np.asarray(xy)[:-1]
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T))]
    L = seg[-1]; t = np.arange(0, L, ds)
    q = np.column_stack([np.interp(t, seg, np.r_[p[:, k], p[0, k]]) for k in range(2)])
    return np.column_stack([gaussian_filter1d(q[:, k], sigma / ds, mode="wrap") for k in range(2)])


def _smooth_open(xy, ds=0.05, sigma=0.2):
    """Same for an open run, end points kept fixed."""
    from scipy.ndimage import gaussian_filter1d
    p = np.asarray(xy)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = max(2, int(seg[-1] / ds) + 1); t = np.linspace(0, seg[-1], n)
    q = np.column_stack([np.interp(t, seg, p[:, k]) for k in range(2)])
    if n > 6:
        sm = np.column_stack([gaussian_filter1d(q[:, k], sigma / ds, mode="nearest") for k in range(2)])
        w = np.clip(np.minimum(t, seg[-1] - t) / (3 * sigma), 0, 1)[:, None]   # blend to the fixed ends
        q = w * sm + (1 - w) * q
    return q


def _bspline(pts3, periodic=False, tol=0.005):
    from OCP.collections import HArray1_gp_Pnt, Array1_gp_Pnt
    from OCP.GeomAPI import GeomAPI_Interpolate, GeomAPI_PointsToBSpline
    from OCP.GeomAbs import GeomAbs_C2
    from OCP.Approx import Approx_ChordLength
    from OCP.gp import gp_Pnt
    if periodic:
        arr = HArray1_gp_Pnt(1, len(pts3))
        for k, p in enumerate(pts3):
            arr.SetValue(k + 1, gp_Pnt(*map(float, p)))
        it = GeomAPI_Interpolate(arr, True, 1e-6); it.Perform()
        return it.Curve()
    arr = Array1_gp_Pnt(1, len(pts3))
    for k, p in enumerate(pts3):
        arr.SetValue(k + 1, gp_Pnt(*map(float, p)))
    return GeomAPI_PointsToBSpline(arr, Approx_ChordLength, 3, 8, GeomAbs_C2, tol).Curve()


def _profile_face(poly, s, R_out):
    """OCC face in the XZ plane (x = r) from a shapely polygon of the r-z profile. Runs along the exact lines
    (bore, hub, skin, OD, end faces, seat ends) become straight edges, everything else smooth B-splines."""
    from OCP.gp import gp_Pnt
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace
    xr = [s["r_bore"], s["r_hub"], s["R"] - s["t_rim"], s["R"], R_out]
    zr = [0.0, s["W"]] + [v for ab in s["seats"] for v in ab]
    on = lambda a, b: (any(abs(a[0] - v) < 1e-6 and abs(b[0] - v) < 1e-6 for v in xr) or
                       any(abs(a[1] - v) < 1e-6 and abs(b[1] - v) < 1e-6 for v in zr))
    def wire(ring):
        c = np.asarray(ring.coords)[:-1]
        n = len(c)
        exact = [on(c[k], c[(k + 1) % n]) for k in range(n)]
        if not any(exact):                                         # free closed curve
            q = _smooth_closed(np.vstack([c, c[:1]]))[::5]
            crv = _bspline([(x, 0.0, y) for x, y in q], periodic=True)
            return BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(crv).Edge()).Wire()
        k0 = exact.index(True)                                     # start the loop at an exact segment
        order = [(k0 + j) % n for j in range(n)]
        mw = BRepBuilderAPI_MakeWire()
        run = []
        def flush(run_pts):
            if len(run_pts) < 2:
                return
            q = _smooth_open(run_pts)
            if len(q) > 4:
                q = np.vstack([q[0], q[1:-1][::4], q[-1]])
            crv = _bspline([(x, 0.0, y) for x, y in q])
            mw.Add(BRepBuilderAPI_MakeEdge(crv).Edge())
        for k in order:
            a, b = c[k], c[(k + 1) % n]
            if exact[k]:
                flush(run); run = []
                mw.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(a[0], 0, a[1]), gp_Pnt(b[0], 0, b[1])).Edge())
            else:
                if not run:
                    run = [a]
                run.append(b)
        flush(run)
        return mw.Wire()
    mf = BRepBuilderAPI_MakeFace(wire(poly.exterior), True)
    for hole in poly.interiors:
        mf.Add(wire(hole))
    return mf.Face()


def _revolve(face):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol
    from OCP.gp import gp_Ax1, gp_Pnt, gp_Dir
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2 * np.pi).Shape()


def _rotate(shape, ang):
    from OCP.gp import gp_Trsf, gp_Ax1, gp_Pnt, gp_Dir
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    t = gp_Trsf(); t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), ang)
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _fuse(shapes):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    out = shapes[0]
    for sh in shapes[1:]:
        f = BRepAlgoAPI_Fuse(out, sh); f.Build(); out = f.Shape()
    return out


def _plate(s, canon, ann, z_lo, z_hi):
    """Spoke plate: annulus prism minus the N-fold patterned spline holes."""
    from OCP.gp import gp_Pnt, gp_Vec, gp_Ax2, gp_Dir
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakeFace
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    r_b = float(np.sqrt(ann.exterior.coords[0][0]**2 + ann.exterior.coords[0][1]**2))
    r_a = float(np.sqrt(ann.interiors[0].coords[0][0]**2 + ann.interiors[0].coords[0][1]**2))
    ax = gp_Ax2(gp_Pnt(0, 0, z_lo), gp_Dir(0, 0, 1))
    outer = BRepPrimAPI_MakeCylinder(ax, r_b, z_hi - z_lo).Shape()
    inner = BRepPrimAPI_MakeCylinder(ax, r_a, z_hi - z_lo).Shape()
    plate = BRepAlgoAPI_Cut(outer, inner).Shape()
    tools = []
    for h in canon:
        q = _smooth_closed(np.asarray(h.exterior.coords))[::5]
        crv = _bspline([(x, y, z_lo - 0.05) for x, y in q], periodic=True)
        face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(crv).Edge()).Wire(), True).Face()
        prism = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, z_hi - z_lo + 0.1)).Shape()
        tools += [_rotate(prism, 2 * np.pi * k / s["N"]) for k in range(s["N"])]
    for t in tools:
        plate = BRepAlgoAPI_Cut(plate, t).Shape()
    return plate


def _fillet_junctions(shape, z_lo, z_hi, radius, log=print):
    """Fillet the concave edges where the plate meets the revolved body: an edge whose two faces are one plate
    face (plane z = z_lo / z_hi, or a hole wall = extrusion) and one revolved face."""
    from OCP.TopExp import TopExp
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCP.collections import IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher as EdgeFaceMap
    from OCP.TopoDS import TopoDS
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_SurfaceOfExtrusion, GeomAbs_BSplineSurface
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeFillet
    m = EdgeFaceMap()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, m)
    def kind(face):
        a = BRepAdaptor_Surface(TopoDS.Face(face))
        t = a.GetType()
        if t == GeomAbs_Plane:
            pl = a.Plane(); n = pl.Axis().Direction(); o = pl.Location()
            if abs(abs(n.Z()) - 1) < 1e-6 and (abs(o.Z() - z_lo) < 1e-5 or abs(o.Z() - z_hi) < 1e-5):
                return "plate"
            return "body"
        if t in (GeomAbs_SurfaceOfExtrusion,):
            return "plate"
        return "body"
    edges = []
    for k in range(1, m.Extent() + 1):
        faces = list(m.FindFromIndex(k))
        if len(faces) != 2:
            continue
        kinds = sorted(kind(f) for f in faces)
        if kinds == ["body", "plate"]:
            edges.append(TopoDS.Edge(m.FindKey(k)))
    log(f"fillet: {len(edges)} plate-to-body edges, radius {radius} mm")
    mk = BRepFilletAPI_MakeFillet(shape)
    for e in edges:
        mk.Add(radius, e)
    try:
        mk.Build()
        if mk.IsDone():
            return mk.Shape(), len(edges), 0
    except Exception as ex:
        log(f"fillet all at once failed ({ex}); trying edge by edge")
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    def where(e):
        c = BRepAdaptor_Curve(e); p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        return float(np.hypot(p.X(), p.Y())), float(p.Z())
    def attempt(sh, group, rad):
        try:
            mk = BRepFilletAPI_MakeFillet(sh)
            for e in group:
                mk.Add(rad, e)
            mk.Build()
            return mk.Shape() if mk.IsDone() else None
        except Exception:
            return None
    # 1. groups that share corners must be filleted together: hub side and rim side
    rs = [where(e)[0] for e in edges]
    r_mid = 0.5 * (min(rs) + max(rs))
    cur, left = shape, []
    for grp in ([e for e, r_ in zip(edges, rs) if r_ < r_mid], [e for e, r_ in zip(edges, rs) if r_ >= r_mid]):
        out = attempt(cur, grp, radius) if grp else cur
        if out is not None:
            cur = out
        else:
            left += grp
    # 2. what is left: one at a time, smaller radius if needed (edge references are re-found on the new shape)
    done_r = {}
    def remap(sh, e0):
        r0, z0 = where(e0)
        m2 = EdgeFaceMap(); TopExp.MapShapesAndAncestors_s(sh, TopAbs_EDGE, TopAbs_FACE, m2)
        best = None
        for k in range(1, m2.Extent() + 1):
            fs = list(m2.FindFromIndex(k))
            if len(fs) != 2 or sorted(kind(f) for f in fs) != ["body", "plate"]:
                continue
            e = TopoDS.Edge(m2.FindKey(k)); r1, z1 = where(e)
            d = abs(r1 - r0) + abs(z1 - z0)
            if d < 1e-3 and (best is None or d < best[0]):
                best = (d, e)
        return None if best is None else best[1]
    report = []
    for e0 in left:
        loc = tuple(round(v, 2) for v in where(e0))
        e = remap(cur, e0)
        got = None
        for rad in (radius, 0.2, 0.15, 0.1):
            if e is None:
                break
            out = attempt(cur, [e], rad)
            if out is not None:
                cur, got = out, rad
                break
        report.append((loc, got))
    reduced = [(l, g) for l, g in report if g is not None and g < radius]
    missing = [l for l, g in report if g is None]
    if reduced:
        log(f"fillet: {len(reduced)} edges needed a smaller radius: {sorted(set(reduced))[:10]}")
    if missing:
        log(f"fillet: {len(missing)} edges NOT filleted (sharp corner left) at (r, z): {sorted(set(missing))[:10]}")
    return cur, len(edges) - len(missing), len(missing)


def mass_props(shape, rho_kgm3, deflection=0.005):
    """Mass, Izz (axis z) and volume from a fine watertight triangulation of the solid. OCC's default volume
    integration is not reliable on these B-spline/fillet faces (r20: 967 mm^3 vs 1042 mm^3 from the
    triangulation and from the FE mesh), so it is not used."""
    import tempfile, trimesh
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.StlAPI import StlAPI_Writer
    BRepMesh_IncrementalMesh(shape, deflection, False, 0.1, True)
    fn = os.path.join(tempfile.mkdtemp(), "t.stl"); StlAPI_Writer().Write(shape, fn)
    m = trimesh.load(fn)
    dens = rho_kgm3 * 1e-6                                         # g/mm^3
    m.density = dens
    Izz = float(m.moment_inertia_frame(np.eye(4))[2, 2])
    return float(m.volume * dens), Izz, float(m.volume)


def write_step(shape, path):
    from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
    w = STEPControl_Writer(); w.Transfer(shape, STEPControl_AsIs)
    return str(w.Write(path))


def valid(shape):
    from OCP.BRepCheck import BRepCheck_Analyzer
    return BRepCheck_Analyzer(shape).IsValid()


def build(s, prof, canon, ann, z_lo, z_hi, fillet, od_stock=0.0, log=print, merge_ring=None):
    """Solid of the wheel. od_stock > 0 grows the rim OD outwards (as-printed part)."""
    R_out = s["R"] + od_stock
    if od_stock > 0:
        prof = unary_union([prof, box(s["R"] - s["t_rim"], 0.0, R_out, s["W"])])
    if merge_ring:        # inside the plate band the ring is part of the plate (solid annulus out to the skin)
        prof = prof.difference(box(merge_ring[0], z_lo, merge_ring[1], z_hi))   # plate overlaps 0.1 into the rest
    parts = [p for p in (list(prof.geoms) if hasattr(prof, "geoms") else [prof]) if p.area > 1e-3]      # drop slivers from the ring cut
    body = _fuse([_revolve(_profile_face(p, s, R_out)) for p in parts])
    plate = _plate(s, canon, ann, z_lo, z_hi)
    shape = _fuse([body, plate])
    info = dict(valid_before_fillet=valid(shape))
    if fillet > 0:
        shape, done, failed = _fillet_junctions(shape, z_lo, z_hi, fillet, log)
        info.update(fillets_done=done, fillets_failed=failed)
    info["valid"] = valid(shape)
    return shape, info


if __name__ == "__main__":
    npz, out = sys.argv[1], sys.argv[2]
    fillet = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    os.makedirs(out, exist_ok=True)
    s, r, z, nt, rho = load(npz)
    prof = axisym_profile(s, r, z, rho, fillet)
    r_in, r_out = body_limits(prof, s)
    rule = sys.argv[5] if len(sys.argv) > 5 else "median"
    z_lo, z_hi, (k0, k1) = plate_band(s, r, z, rho, r_in, r_out, rule)
    lost = unrepresented(s, r, z, rho, z_lo, z_hi, r_in, r_out)
    print(f"not represented by revolve + plate: {100 * lost[0]:.2f} % of the solid volume, m_eq {lost[1]:.4f} g")
    lim = radial_limits(prof, z_lo, z_hi, s)
    merge = (lim[2], lim[3]) if rule == "median" else None        # ring's inner radius range over the band
    canon, holes, ann = plate_holes(s, r, z, nt, rho, k0, k1, lim, fillet, merge_ring=bool(merge))
    print(f"plate z {z_lo:.3f}..{z_hi:.3f} (t {z_hi - z_lo:.3f}); over the plate band the hub surface is at r "
          f"{lim[0]:.3f}..{lim[1]:.3f}, the rim surface at r {lim[2]:.3f}..{lim[3]:.3f}; holes {len(holes)} -> {len(canon)} per sector")
    od = float(sys.argv[4]) if len(sys.argv) > 4 else 0.05
    rep = dict(plate_z=[z_lo, z_hi], hole_shapes_per_sector=len(canon), unrepresented_volume_frac=lost[0],
               unrepresented_meq_g=lost[1], fillet_mm=fillet, od_stock_mm=od, plate_rule=rule)
    machined, info_m = build(s, prof, canon, ann, z_lo, z_hi, fillet, merge_ring=merge)
    printed, how = machined, "none"
    if od > 0:                    # as printed = as machined + an OD stock shell; the boolean can silently drop the
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder        # shell (r22), so each try is checked by volume
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
        from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
        ax = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
        dv_want = np.pi * ((s["R"] + od)**2 - s["R"]**2) * s["W"]
        v0 = mass_props(machined, s["rho"])[2]
        def ok(sh):
            try:
                return valid(sh) and abs(mass_props(sh, s["rho"])[2] - v0 - dv_want) < 0.1 * dv_want
            except Exception:
                return False
        shell = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(ax, s["R"] + od, s["W"]).Shape(),
                                BRepPrimAPI_MakeCylinder(ax, s["R"], s["W"]).Shape()).Shape()
        cand = _fuse([machined, shell])
        if ok(cand):
            printed, how = cand, "machined + shell"
        else:                     # grow the revolved profile instead, then the same plate and fillets
            cand, _ = build(s, prof, canon, ann, z_lo, z_hi, fillet, od_stock=od, merge_ring=merge)
            if ok(cand):
                printed, how = cand, "profile grown by od_stock"
            else:
                print("WARNING: as-printed OD stock could not be added; as_printed = as_machined")
        rep["as_printed_method"] = how
    for tag, shape, info in (("as_machined", machined, info_m), ("as_printed", printed, dict(valid=valid(printed)))):
        m, Izz, V = mass_props(shape, s["rho"])
        path = os.path.join(out, f"wheel_{tag}.step")
        st = write_step(shape, path)
        rep[tag] = dict(info, mass_g=m, Izz_gmm2=Izz, m_eq_g=Izz / s["R"]**2, volume_mm3=V, step=path, write=st)
        print(tag, json.dumps(rep[tag], default=str))
    json.dump(rep, open(os.path.join(out, "step_report.json"), "w"), indent=1, default=str)
