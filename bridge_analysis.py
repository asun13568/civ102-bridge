"""CIV102 Rev. 3 moving-load analysis for uniform rectangular box girders.

All dimensions are mm, forces N, and stresses MPa. See --help for the workflow.
"""

import argparse
import csv
from dataclasses import asdict, dataclass
from functools import lru_cache
import gzip
import json
import math
from numbers import Real
from pathlib import Path

SPAN = 1200
THICKNESS = 1.27
E = 4000
NU = 0.2
G = E / (2 * (1 + NU))
PLATE = math.pi**2 * E / (12 * (1 - NU**2))
SHEET = (1016, 813)
AXLES = (0, 176, 340, 516, 680, 856)
LOADS = {
    "case1": (400, (1, 1, 1)),
    # Cars are ordered from left to right. The front leads toward increasing x.
    "case2_front": (452, (135, 135, 182)),
    "case2_rear": (452, (182, 135, 135)),
    "later_front": (None, (1.10, 1, 1.39 * 1.10)),
    "later_rear": (None, (1.39 * 1.10, 1, 1.10)),
}


@dataclass(frozen=True)
class Design:
    length: int = 1260
    depth: int = 100
    deck: int = 100
    box: int = 75
    top_plies: int = 1
    bottom_plies: int = 1
    web_plies: int = 1
    tab: int = 8
    bays: int = 6
    splice_lap: int = 35  # length on each side of a butt joint
    cement_ml_per_m2: float = 150  # total wet application to both faces

    def validate(self, benchmark=False):
        for key, value in asdict(self).items():
            if key != "cement_ml_per_m2" and not (benchmark and key == "depth") and type(value) is not int:
                raise ValueError(f"{key} must be an integer")
        if not (1250 <= self.length <= 1270):
            raise ValueError("Bridge length must be 1250–1270 mm")
        if not benchmark and not (0 < self.depth < 200 and self.depth % 20 == 0):
            raise ValueError("Track height must be a positive multiple of 20 mm below 200 mm")
        if not (self.deck >= 100 and 0 < self.box <= self.deck):
            raise ValueError("The deck must be at least 100 mm wide and cover the box")
        if min(self.top_plies, self.bottom_plies, self.web_plies, self.tab, self.bays,
               self.splice_lap) < 1:
            raise ValueError("Ply counts, tab, bays, and splice lap must be positive")
        if (self.clear_height <= 2 * THICKNESS or
                self.box <= 2 * (self.web_plies * THICKNESS + self.tab) + 4):
            raise ValueError("Insufficient clearance for folds and splice covers")
        if self.bays > SPAN // 2 or self.splice_lap > 100:
            raise ValueError("Bays and splice lap exceed the supported design space")
        if (isinstance(self.cement_ml_per_m2, bool) or
                not isinstance(self.cement_ml_per_m2, Real) or
                not math.isfinite(self.cement_ml_per_m2) or self.cement_ml_per_m2 <= 0):
            raise ValueError("Supply a positive finite cement application rate")

    @property
    def clear_height(self):
        return self.depth - THICKNESS * (self.top_plies + self.bottom_plies)


DESIGN_ZERO = Design(depth=76.27, box=80, tab=5, bays=3)


def read_design(path):
    return Design(**json.loads(Path(path).read_text()))


def cut_stock(d):
    """Generate rectangular blanks and a guillotine packing with 1 mm clearance."""
    d.validate()
    # Each rectangular girder has a flat, uninterrupted bearing plane.
    # This uniform section remains wholly above the support level in Figure 3.
    h = d.clear_height
    tw = d.web_plies * THICKNESS
    inner = d.box - 2 * tw
    lap = d.splice_lap
    cuts = []
    seams = []
    bond_area = 4 * d.tab * d.length
    bond_area += d.length * ((d.top_plies - 1) * d.deck +
                            (d.bottom_plies - 1) * d.box +
                            2 * (d.web_plies - 1) * h)
    members = [
        ("deck", d.deck, d.top_plies, inner - 2 * d.tab, -1, 370),
        ("bottom", d.box, d.bottom_plies, inner - 2 * d.tab, -1, 830),
        ("left_web", h, d.web_plies, h - 2 * THICKNESS, 0, 460),
        ("right_web", h, d.web_plies, h - 2 * THICKNESS, 0, 740),
    ]
    overhang = (d.length - SPAN) / 2
    for name, blank_width, plies, cover_width, axis, first in members:
        # Ply seams are staggered where possible. Covers are budgeted per seam.
        for ply in range(plies):
            seam = first + (2 * ply - plies + 1) * (lap + 1)
            width = blank_width
            if axis == 0 and ply == 0:
                width += 2 * d.tab
            first_length = seam + overhang
            if min(first_length, d.length - first_length) < lap:
                raise ValueError("A splice falls outside its member")
            label = f"{name}_{ply + 1}"
            cuts.extend([(label + "_a", first_length, width),
                         (label + "_b", d.length - first_length, width)])
            cuts.append((label + "_cover", 2 * lap, cover_width))
            seams.append((name, seam, cover_width, axis, ply))
            bond_area += 2 * lap * cover_width
    for i in range(d.bays + 1):
        # Four folded perimeter tabs, with corner notches. Budget the full blank.
        cuts.append((f"diaphragm_{i}", inner + 2 * d.tab, h + 2 * d.tab))
        bond_area += 2 * d.tab * (inner + h)
    cement = bond_area * d.cement_ml_per_m2 / 1e6
    if cement > 60:
        raise ValueError("Estimated cement usage exceeds 60 mL")
    area = sum(a * b for _, a, b in cuts)
    if area > math.prod(SHEET):
        raise ValueError("Rectangular cut blanks exceed the matboard area")
    layout = pack(cuts)
    # Diaphragm corner notches remove four tab-sized squares per blank.
    installed_area = area - (d.bays + 1) * 4 * d.tab**2
    return {"blank_area_mm2": area, "mass_upper_g": 750 * area / math.prod(SHEET),
            "estimated_mass_g": 750 * installed_area / math.prod(SHEET),
            "cement_ml": cement, "bond_area_mm2": bond_area,
            "diaphragm_stations_mm": [round(i * SPAN / d.bays) for i in range(d.bays + 1)],
            "cuts": layout}, seams


def pack(cuts):
    for key in (lambda c: max(c[1:]), lambda c: c[1] * c[2], lambda c: c[2]):
        free = [(0, 0, *SHEET)]
        plan = []
        for name, a, b in sorted(cuts, key=key, reverse=True):
            options = []
            for i, (x, y, w, h) in enumerate(free):
                for width, height in ((a, b), (b, a)):
                    if width + 1 <= w and height + 1 <= h:
                        options.append((min(w - width, h - height),
                                        w * h - width * height, i, width, height, width != a))
            if not options:
                break
            _, _, i, width, height, rotated = min(options)
            x, y, w, h = free.pop(i)
            plan.append(dict(part=name, x_mm=x, y_mm=y, width_mm=width, height_mm=height,
                             rotated_90=rotated))
            dw, dh = width + 1, height + 1
            if w - dw > h - dh:
                free.extend(((x + dw, y, w - dw, h), (x, y + dh, dw, h - dh)))
            else:
                free.extend(((x + dw, y, w - dw, dh), (x, y + dh, w, h - dh)))
        else:
            return plan
    raise ValueError("No one-sheet cut layout found by the packing heuristic")


def section(d, benchmark=False):
    """Rectangular component properties and unit-force stress coefficients."""
    tt = d.top_plies * THICKNESS
    tb = d.bottom_plies * THICKNESS
    tw = d.web_plies * THICKNESS
    h = d.clear_height
    top_joint = d.depth - tt
    rectangles = [(d.deck, tt, top_joint), (d.box, tb, 0),
                  (2 * tw, h, tb), (2 * d.tab, THICKNESS, top_joint - THICKNESS)]
    if not benchmark:
        rectangles.append((2 * d.tab, THICKNESS, tb))
    area = sum(b * t for b, t, _ in rectangles)
    y = sum(b * t * (z + t / 2) for b, t, z in rectangles) / area
    inertia = sum(b * t * (t**2 / 12 + (z + t / 2 - y)**2)
                  for b, t, z in rectangles)

    def q(level):
        return sum(b * (z + t - max(z, level)) * ((z + t + max(z, level)) / 2 - y)
                   for b, t, z in rectangles if z + t > level)

    # k = 4 for an internal flange, 0.425 for a free-edge outstand,
    # and 6 for the compressed web region under a bending stress gradient.
    modes = {}
    for side, flange, thickness, distance in (
            ("top", d.deck, tt, d.depth - y), ("bottom", d.box, tb, y)):
        compression_sign = 1 if side == "top" else -1
        fiber = distance / inertia
        modes[f"{side}_tension"] = ("M", -compression_sign, fiber, 30)
        modes[f"{side}_compression"] = ("M", compression_sign, fiber, 6)
        modes[f"{side}_internal_buckling"] = ("M", compression_sign, fiber,
                                              4 * PLATE * (thickness / (d.box - tw))**2)
        outstand = (flange - d.box + tw) / 2
        modes[f"{side}_outstand_buckling"] = ("M", compression_sign, fiber,
                                              .425 * PLATE * (thickness / outstand)**2)
        web_depth = distance - thickness
        if web_depth > 0:
            modes[f"{side}_web_buckling"] = ("M", compression_sign, web_depth / inertia,
                                            6 * PLATE * (tw / web_depth)**2)
    web_shear = q(y) / (inertia * 2 * tw)
    modes["web_shear"] = ("V", 0, web_shear, 4)
    modes["top_glue"] = ("V", 0, q(top_joint) / (inertia * 2 * d.tab), 2)
    if not benchmark:
        modes["bottom_glue"] = ("V", 0, q(tb) / (inertia * 2 * d.tab), 2)
    a = math.ceil(SPAN / d.bays)
    modes["web_shear_buckling"] = ("V", 0, web_shear,
                                   5 * PLATE * ((tw / h)**2 + (tw / a)**2))
    return {"area_mm2": area, "centroid_mm": y, "inertia_mm4": inertia,
            "q_neutral_mm3": q(y), "q_top_glue_mm3": q(top_joint),
            "q_bottom_glue_mm3": q(tb)}, modes


def train_positions(d, profile, span_only=False):
    """Yield axle positions and reactions for each 1 mm pose, per newton of train."""
    end = 0 if span_only else (d.length - SPAN) / 2
    lo, hi = -end, SPAN + end
    _, cars = LOADS[profile]
    weights = [w / (2 * sum(cars)) for w in cars for _ in range(2)]
    for step in range(d.length + AXLES[-1] + 1 if not span_only else SPAN + AXLES[-1] + 1):
        origin = lo - AXLES[-1] + step
        axles = [(origin + offset, weight) for offset, weight in zip(AXLES, weights)
                 if lo <= origin + offset <= hi]
        right = sum(x * weight for x, weight in axles) / SPAN
        left = sum(weight for _, weight in axles) - right
        yield origin, axles, left, right


def pose_diagram(stations, axles, left, right):
    events = sorted([*axles, (0, -left), (SPAN, -right)])
    next_event = 0
    shear = intercept = 0.0
    for x in stations:
        before = shear
        while next_event < len(events) and events[next_event][0] <= x:
            position, force = events[next_event]
            shear -= force
            intercept += position * force
            if position < x:
                before = shear
            next_event += 1
        yield before, shear, shear * x + intercept


@lru_cache(maxsize=32)
def envelopes(length, profile, span_only=False):
    d = Design(length=length)
    end = 0 if span_only else (length - SPAN) / 2
    # Include support faces and integer splice stations even for odd lengths.
    stations = sorted({*(i - end for i in range(int(SPAN + 2 * end) + 1)),
                       *range(SPAN + 1)})
    rows = [[0.0] * 4 for _ in stations]
    origins = [[None] * 4 for _ in stations]
    for origin, axles, left, right in train_positions(d, profile, span_only):
        for i, (v_before, v_after, m) in enumerate(pose_diagram(stations, axles, left, right)):
            demands = (max(v_before, v_after), -min(v_before, v_after), m, -m)
            for j, demand in enumerate(demands):
                if demand > rows[i][j]:
                    rows[i][j] = demand
                    origins[i][j] = origin
    maxima = [max(range(len(rows)), key=lambda i: rows[i][j]) for j in range(4)]
    return stations, rows, origins, maxima


def mode_results(stations, rows, origins, maxima, modes):
    results = {}
    for name, (action, sign, coefficient, limit) in modes.items():
        j = (2 if sign > 0 else 3) if action == "M" else max(
            (0, 1), key=lambda k: rows[maxima[k]][k])
        i = maxima[j]
        demand = rows[i][j] * coefficient
        active = demand > 1e-10
        results[name] = dict(failure_load_N=limit / demand if active else None,
                             station_mm=stations[i] if active else None,
                             train_left_axle_mm=origins[i][j] if active else None)
    return results


def analyze(d, profiles=tuple(LOADS), benchmark=False):
    if benchmark:
        d.validate(benchmark=True)
        stock, seams = None, []
    else:
        stock, seams = cut_stock(d)
    props, modes = section(d, benchmark)
    cases = {}
    for profile in profiles:
        canonical = profile.replace("_rear", "_front")
        stations, rows, origins, maxima = envelopes(d.length, canonical, benchmark)
        reverse = profile.endswith("_rear")
        results = mode_results(stations, rows, origins, maxima, modes)
        if reverse:
            for result in results.values():
                if result["station_mm"] is not None:
                    result["station_mm"] = SPAN - result["station_mm"]
                origin = result["train_left_axle_mm"]
                if origin is not None:
                    result["train_left_axle_mm"] = SPAN - AXLES[-1] - origin
        if not benchmark:
            # Each butt splice must transfer the severed ply's axial force
            # through one lap. For a web, integrate absolute bending stress
            # over its height and combine conservatively with its share of V.
            y = props["centroid_mm"]
            inertia = props["inertia_mm4"]
            for name, seam, width, axis, ply in seams:
                i = stations.index(SPAN - seam if reverse else seam)
                v_pos, v_neg, m_pos, m_neg = rows[i]
                if axis == 0:
                    low = d.bottom_plies * THICKNESS
                    high = low + d.clear_height
                    q_abs = THICKNESS * ((high - y)**2 + (y - low)**2) / 2
                    if ply == 0:
                        q_abs += d.tab * THICKNESS * (
                            abs(low + THICKNESS / 2 - y) + abs(high - THICKNESS / 2 - y))
                    demand = max(m_pos, m_neg) * q_abs / inertia
                    demand += max(v_pos, v_neg) / (2 * d.web_plies)
                else:
                    top = name == "deck"
                    flange_width = d.deck if top else d.box
                    distance = d.depth - y if top else y
                    demand = max(m_pos, m_neg) * THICKNESS * flange_width * distance / inertia
                results[f"splice_{name}_{seam}"] = dict(
                    failure_load_N=2 * d.splice_lap * width / demand if demand else None,
                    station_mm=seam, train_left_axle_mm=None)
        governing = min((r["failure_load_N"], name) for name, r in results.items()
                        if r["failure_load_N"] is not None)
        reference, _ = LOADS[profile]
        cases[profile] = dict(failure_load_N=governing[0], governing_mode=governing[1],
                              reference_load_N=reference,
                              factor_of_safety=governing[0] / reference if reference else None,
                              modes=results)
    worst = min(cases, key=lambda profile: cases[profile]["failure_load_N"])
    return {"design": asdict(d), "material": stock, "section": props,
            "failure_load_N": cases[worst]["failure_load_N"], "governing_profile": worst,
            "cases": cases}


def write_envelope(path, d, profile, load, benchmark):
    canonical = profile.replace("_rear", "_front")
    stations, rows, _, _ = envelopes(d.length, canonical, benchmark)
    if profile.endswith("_rear"):
        rows = [(vn, vp, mp, mn) for vp, vn, mp, mn in reversed(rows)]
    props, modes = section(d, benchmark)
    y = props["centroid_mm"]
    inertia = props["inertia_mm4"]
    top = load * (d.depth - y) / inertia
    bottom = load * y / inertia
    with Path(path).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["station_mm", "V_max_N", "V_min_N", "M_max_Nmm", "M_min_Nmm",
                         "top_min_MPa", "top_max_MPa", "bottom_min_MPa", "bottom_max_MPa",
                         "top_min_strain", "top_max_strain", "bottom_min_strain", "bottom_max_strain",
                         "web_max_abs_shear_MPa", "web_max_abs_shear_strain",
                         *(f"{name}_capacity_{action}" for name, (action, _, _, _) in modes.items()),
                         *(f"{name}_FOS" for name in modes)])
        for x, (vp, vn, mp, mn) in zip(stations, rows):
            capacities = []
            factors = []
            for action, sign, coefficient, limit in modes.values():
                demand = (mp if sign > 0 else mn) if action == "M" else max(vp, vn)
                capacities.append(limit / coefficient)
                factors.append(limit / (demand * coefficient * load) if demand > 1e-10 else "")
            stresses = (-mp * top, mn * top, -mn * bottom, mp * bottom)
            tau = max(vp, vn) * load * modes["web_shear"][2]
            writer.writerow([x, load * vp, -load * vn, load * mp, -load * mn,
                             *stresses, *(value / E for value in stresses), tau, tau / G,
                             *capacities, *factors])


def write_history(path, d, profile, load, benchmark):
    """Stream a full pose/station CSV or CSV.GZ. Tension is positive."""
    props, modes = section(d, benchmark)
    y = props["centroid_mm"]
    inertia = props["inertia_mm4"]
    stations = envelopes(d.length, profile.replace("_rear", "_front"), benchmark)[0]
    shear_modes = [name for name in ("web_shear", "top_glue", "bottom_glue") if name in modes]
    stream = (gzip.open(path, "wt", newline="", compresslevel=3)
              if str(path).endswith(".gz") else open(path, "w", newline=""))
    with stream:
        writer = csv.writer(stream)
        writer.writerow(["train_left_axle_mm", "station_mm", "left_reaction_N",
                         "right_reaction_N", "V_left_N", "V_right_N", "M_Nmm",
                         "top_MPa", "bottom_MPa", "top_strain", "bottom_strain",
                         *(f"{name}_MPa" for name in shear_modes), "web_shear_strain"])
        for origin, axles, left, right in train_positions(d, profile, benchmark):
            for x, (before, after, moment) in zip(stations, pose_diagram(stations, axles, left, right)):
                shear = max((before, after), key=abs) * load
                moment *= load
                top, bottom = -moment * (d.depth - y) / inertia, moment * y / inertia
                tau = [shear * modes[name][2] for name in shear_modes]
                row = (left * load, right * load, before * load, after * load, moment,
                       top, bottom, top / E, bottom / E, *tau, tau[0] / G)
                writer.writerow([origin, x, *(format(value, ".9g") for value in row)])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=("Coordinates are measured from the left support center. Design 0 is the "
                "Appendix II benchmark. Other designs include the built overhangs. "
                "Capacity is predicted first failure under quasi-static train loading. "
                "The cement model assumes a properly applied bond cured for at least 72 hours. "
                "Its wet application rate is editable in the design JSON. "
                "Self-weight, impact, bearing, uplift, distortion, and local splice effects "
                "beyond the lap shear estimate are outside this beam model."))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--design", type=Path, help="Bridge design JSON")
    source.add_argument("--design-zero", action="store_true",
                        help="Appendix II check using span-only loading and its 76.27 mm depth")
    parser.add_argument("--profile", choices=LOADS, help="Limit analysis to one loading distribution")
    parser.add_argument("--load", type=float, help="Train load for CSV output")
    parser.add_argument("--envelope", type=Path, help="Write section envelopes, capacities and FOS")
    parser.add_argument("--history", type=Path, help="Write all poses and stresses to CSV or CSV.GZ")
    parser.add_argument("--output", type=Path, help="Write analysis JSON")
    args = parser.parse_args()
    if (args.history or args.envelope) and not args.profile:
        parser.error("CSV output requires --profile")
    if args.load is not None and (not math.isfinite(args.load) or args.load <= 0):
        parser.error("--load must be positive and finite")
    try:
        benchmark = args.design_zero
        d = DESIGN_ZERO if benchmark else read_design(args.design)
        profiles = (args.profile,) if args.profile else (("case1",) if benchmark else tuple(LOADS))
        load = args.load or (LOADS[args.profile][0] if args.profile else None)
        if (args.history or args.envelope) and load is None:
            parser.error("Later loading profiles require --load for CSV output")
        report = analyze(d, profiles, benchmark)
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output)
        else:
            print(output, end="")
        if args.envelope:
            write_envelope(args.envelope, d, args.profile, load, benchmark)
        if args.history:
            write_history(args.history, d, args.profile, load, benchmark)
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
