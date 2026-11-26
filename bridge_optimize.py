"""Generate starter designs and optimize a CIV102 uniform box girder."""

import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import random
import sys

from bridge_analysis import LOADS, Design, analyze, cut_stock, read_design

# Discrete, readily measurable geometry. Bridge length and cement application
# rate come from the starters and remain fixed within each starter lineage.
GENES = {
    "depth": (40, 60, 80, 100, 120, 140, 160, 180),
    "deck": (100, 104, 108, 112, 116, 120),
    "box": tuple(range(48, 113, 2)),
    "top_plies": (1, 2, 3),
    "bottom_plies": (1, 2),
    "web_plies": (1, 2),
    "tab": (5, 6, 8, 10, 12, 15, 18),
    "bays": tuple(range(3, 17)),
    "splice_lap": tuple(range(20, 66, 5)),
}
STARTERS = (
    Design(),
    Design(depth=80, box=64, top_plies=2),
    Design(box=65, top_plies=2),
    Design(bottom_plies=2, bays=7),
    Design(depth=120, box=85, bays=5),
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def mutate(parent, rng, rate):
    changes = {}
    for name, choices in GENES.items():
        if rng.random() < rate:
            original = getattr(parent, name)
            neighbors = sorted((value for value in choices if value != original),
                               key=lambda value: abs(value - original))[:4]
            changes[name] = rng.choice(neighbors if rng.random() < .8 else choices)
    return replace(parent, **changes)


def starter_designs(count, rng):
    designs = dict.fromkeys(STARTERS[:count])
    while len(designs) < count:
        candidate = mutate(rng.choice(STARTERS), rng, .45)
        try:
            cut_stock(candidate)
        except ValueError:
            continue
        designs[candidate] = None
    return list(designs)


def optimize(seeds, rng, population_size, generations, retention, keep, minimum_load):
    archive = {}
    seen = set()

    def evaluate(d):
        if d in seen:
            return
        seen.add(d)
        try:
            report = analyze(d)
        except ValueError:
            return
        cases = report["cases"]
        strength = min(case["failure_load_N"] for case in cases.values())
        reference_margin = min(case["factor_of_safety"] for case in cases.values()
                               if case["factor_of_safety"] is not None)
        mass = report["material"]["estimated_mass_g"]
        ratio = strength / (mass / 1000 * 9.81)
        archive[d] = dict(design=asdict(d), strength_N=strength,
                          strength_to_weight=ratio, reference_margin=reference_margin,
                          estimated_mass_g=mass)

    def qualified(record):
        return record["reference_margin"] >= 1 and record["strength_N"] >= minimum_load

    def rank():
        eligible = [r["strength_N"] for r in archive.values() if qualified(r)]
        threshold = max(eligible, default=math.inf) * retention

        def order(d):
            r = archive[d]
            strength = r["strength_N"]
            if qualified(r):
                if strength >= threshold:
                    return (2, r["strength_to_weight"], strength)
                return (1, strength, r["strength_to_weight"])
            margin = min(r["reference_margin"], strength / minimum_load
                         if minimum_load else math.inf)
            return (0, margin, strength)

        return sorted(archive, key=order, reverse=True)

    for seed in seeds:
        evaluate(seed)
    for d in starter_designs(population_size, rng):
        if len(archive) >= population_size:
            break
        evaluate(d)

    for _ in range(generations):
        ranked = rank()
        parents = ranked[:max(2, population_size // 2)]
        # Keep strong lineages and sample the wider archive to recover diversity.
        alternatives = ranked[max(2, population_size // 2):]
        if alternatives:
            parents.extend(rng.sample(alternatives, min(len(alternatives), population_size // 5)))
        start_size = len(archive)
        for _ in range(population_size * 12):
            a, b = rng.choices(parents, k=2)
            other_genes = {name: getattr(b, name) for name in GENES if rng.random() < .35}
            child = mutate(replace(a, **other_genes), rng, .28)
            evaluate(child)
            if len(archive) >= start_size + population_size:
                break

    ranked = rank()
    strongest = max((d for d in ranked if qualified(archive[d])),
                    key=lambda d: archive[d]["strength_N"], default=None)
    if strongest is None:
        best = archive[ranked[0]]
        raise ValueError(f"No design met both prescribed train loads and the minimum strength. "
                         f"Best candidate: {best['strength_N']:.1f} N worst-profile capacity, "
                         f"{best['reference_margin']:.3f} reference factor of safety.")
    threshold = retention * archive[strongest]["strength_N"]
    finalists = [d for d in ranked if qualified(archive[d]) and
                 archive[d]["strength_N"] >= threshold][:keep]
    return strongest, finalists, archive, len(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    starters = commands.add_parser("starters", help="Write editable starter JSON designs")
    starters.add_argument("--count", type=int, default=12)
    starters.add_argument("--seed", type=int, default=102)
    starters.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("optimize", help="Run the seeded genetic search")
    run.add_argument("designs", type=Path, nargs="+", help="Starter design JSON files")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--seed", type=int, default=102)
    run.add_argument("--population", type=int, default=36)
    run.add_argument("--generations", type=int, default=30)
    run.add_argument("--retention", type=float, default=.98,
                     help="Fraction of the strongest feasible result required for ratio ranking")
    run.add_argument("--min-load", type=float, default=0,
                     help="Additional minimum predicted train load in N across all profiles")
    run.add_argument("--keep", type=int, default=5)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    try:
        if args.command == "starters":
            if args.count < 1:
                parser.error("--count must be positive")
            designs = starter_designs(args.count, rng)
            args.output.mkdir(parents=True, exist_ok=True)
            for i, d in enumerate(designs, 1):
                path = args.output / f"starter_{i:03}.json"
                with path.open("x") as stream:
                    json.dump(asdict(d), stream, indent=2, allow_nan=False)
                    stream.write("\n")
            print(f"Wrote {len(designs)} starter designs to {args.output}")
            return
        if (args.population < 4 or args.generations < 0 or args.keep < 1 or
                not 0 < args.retention <= 1 or not math.isfinite(args.min_load) or
                args.min_load < 0):
            parser.error("Invalid population, generations, retention, minimum load, or keep count")
        seeds = []
        for path in args.designs:
            try:
                d = read_design(path)
                cut_stock(d)
            except (ValueError, TypeError, OSError) as exc:
                print(f"Skipping {path}: {exc}", file=sys.stderr)
            else:
                seeds.append(d)
        if not seeds:
            parser.error("Supply at least one feasible starter design")
        strongest, finalists, archive, tried = optimize(
            seeds, rng, args.population, args.generations, args.retention, args.keep, args.min_load)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "strongest.json", asdict(strongest))
        for i, design in enumerate(finalists, 1):
            write_json(args.output / f"rank_{i:02}.json", asdict(design))
        write_json(args.output / "best_analysis.json", analyze(finalists[0], tuple(LOADS)))
        write_json(args.output / "optimization.json",
                   dict(seed=args.seed, evaluated=tried, feasible_materials=len(archive),
                        strength_retention=args.retention, strongest=archive[strongest],
                        finalists=[archive[d] for d in finalists]))
        print(f"Best ratio: {archive[finalists[0]]['strength_to_weight']:.1f}. "
              f"Predicted capacity: {archive[finalists[0]]['strength_N']:.1f} N. "
              f"Strongest candidate: {archive[strongest]['strength_N']:.1f} N.")
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
