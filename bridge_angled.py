"""Analyze and optimize CIV102 constant-section girders with angled webs.

Positive angles (degrees from vertical) make webs wider at the deck.
The Y family interprets the undimensioned group sketch as a two-ply deck,
two folded inclined panels joined into a laminated stem, and a flat bearing shoe.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import json
import math
from pathlib import Path
import random

from bridge_analysis import (AXLES, LOADS, PLATE, SHEET, SPAN, THICKNESS, envelopes,
                             mode_results, pack)

FAMILIES = {"trapezoid": range(-28, 29, 7), "vee": range(7, 43, 7),
            "y": range(7, 64, 7)}
LENGTH = 1260


@dataclass(frozen=True)
class AngledDesign:
    family: str
    angle_deg: int
    depth: int = 120
    deck: int = 110
    base: int = 44
    stem: int = 0
    top_plies: int = 2
    bottom_plies: int = 1
    web_plies: int = 1
    tab: int = 7
    bays: int = 8
    lap: int = 28
    cement_ml_per_m2: float = 150


def model(d):
    if d.family not in FAMILIES:
        raise ValueError("Choose trapezoid, vee, or y")
    for name, value in asdict(d).items():
        if name not in ("family", "cement_ml_per_m2") and type(value) is not int:
            raise ValueError(f"{name} must be an integer")
    if (d.deck < 100 or not 0 < d.depth < 200 or d.depth % 20 or
            not -63 <= d.angle_deg <= 63 or d.bays < 1 or d.bays > 30 or
            min(d.tab, d.lap, d.top_plies, d.bottom_plies, d.web_plies) <= 0 or
            max(d.top_plies, d.bottom_plies, d.web_plies) > 4 or
            not 0 < d.cement_ml_per_m2 < math.inf):
        raise ValueError("Dimensions, ply counts, or cement rate outside model bounds")
    if ((d.family == "y" and (d.stem < 20 or d.angle_deg <= 0)) or
            (d.family != "y" and d.stem != 0) or
            (d.family == "vee" and (not 16 <= d.base <= 30 or d.angle_deg <= 0)) or
            (d.family == "trapezoid" and d.base < 32)):
        raise ValueError("Geometry outside the selected family")
    t = THICKNESS
    tt, tb, tw = d.top_plies*t, d.bottom_plies*t, d.web_plies*t
    h = d.depth - tt - tb
    run = h - d.stem
    if run < 20:
        raise ValueError("Inclined web is too shallow")
    theta = math.radians(d.angle_deg)
    cosine = math.cos(theta)
    slope = math.tan(theta)
    low, high = tb + d.stem, d.depth - tt
    web_length = run / cosine
    if d.family == "y":
        root_width = tw / cosine
        foot_width = 2*tw
        if d.base < foot_width + 2*d.tab + 2:
            raise ValueError("Bearing shoe is too narrow for the stem tabs")
    else:
        root_width = d.base - tw / cosine
        if root_width < tw / cosine + 2*d.tab + 4:
            raise ValueError("Bottom flange is too narrow for two web tabs")
    top_centres = root_width + 2*run*slope
    if (top_centres < tw/cosine + 2*d.tab + 4 or
            top_centres + tw/cosine > d.deck):
        raise ValueError("Inclined webs and their tabs must fit beneath the deck")
    return tt, tb, tw, low, high, cosine, slope, web_length, root_width, top_centres


def section_properties(d, geometry):
    tt, tb, tw, lo, hi, cos, _, panel, root, centres = geometry
    t = THICKNESS
    # Horizontal slices of a sloping thin wall carry t/cos(theta) thickness.
    parts = [(d.deck, hi, d.depth), (d.base, 0, tb), (2*tw/cos, lo, hi),
             (2*d.tab, hi-t, hi), (2*d.tab, tb, tb+t)]
    if d.stem:
        parts.append((2*tw, tb, lo))
    area = sum(b*(v-u) for b,u,v in parts)
    y = sum(b*(v*v-u*u)/2 for b,u,v in parts)/area
    inertia = sum(b*((v-y)**3-(u-y)**3)/3 for b,u,v in parts)

    def q(level):
        return sum(b*(v-max(u,level))*((v+max(u,level))/2-y)
                   for b,u,v in parts if v > level)

    modes = {}
    for name, sign, distance, thick, width, gap in (
            ("deck", 1, d.depth-y, tt, d.deck, centres),
            ("base", -1, y, tb, d.base, root if not d.stem else 0)):
        coeff = distance/inertia
        modes[name+"_tension"] = ("M",-sign,coeff,30)
        modes[name+"_compression"] = ("M",sign,coeff,6)
        if gap:
            modes[name+"_internal_buckling"] = ("M",sign,coeff,4*PLATE*(thick/gap)**2)
        outstand = (width-gap)/2 if gap else (width-2*tw)/2
        modes[name+"_outstand_buckling"] = ("M",sign,coeff,.425*PLATE*(thick/outstand)**2)

    stations = [(lo,hi,cos,"inclined_web")]
    if d.stem:
        stations.append((tb,lo,1,"stem"))
    bay = math.ceil(SPAN/d.bays)
    for low,high,projection,name in stations:
        thickness = 2*tw if name=="stem" else tw
        for sign, extreme in ((1,high),(-1,low)):
            compression_depth = (extreme-y)*sign
            if compression_depth > 0:
                clip = min(high-low,compression_depth)/projection
                # The stem has a supported edge at the foot and the folded Y joint.
                k = 6 if compression_depth <= high-low else 4
                modes[f"{name}_flexural_buckling_{'top' if sign==1 else 'base'}"] = (
                    "M",sign,compression_depth/inertia,k*PLATE*(thickness/clip)**2)
        coeff = q(min(high,max(low,y)))/(inertia*2*tw)
        modes[name+"_shear"] = ("V",0,coeff,4)
        length = (high-low)/projection
        modes[name+"_shear_buckling"] = ("V",0,coeff,
                                         5*PLATE*((thickness/length)**2+(thickness/bay)**2))
    for name, level in (("top_glue",hi),("bottom_glue",tb)):
        modes[name] = ("V",0,q(level)/(inertia*2*d.tab),2)
    return {"area_mm2":area,"centroid_mm":y,"inertia_mm4":inertia,
            "q_neutral_mm3":q(y)}, modes


def stock_and_splices(d, geometry):
    tt,tb,tw,lo,hi,cos,slope,panel,root,centres=geometry
    cuts=[]
    seams=[]
    bonds=LENGTH*(4*d.tab+(d.top_plies-1)*d.deck+(d.bottom_plies-1)*d.base)
    bonds+=LENGTH*(2*(d.web_plies-1)*(panel+d.stem)+d.stem)
    deck_cover=centres-tw/cos-2*d.tab
    base_cover=d.base-2*d.tab-(2*tw if d.stem else 2*tw/cos)
    if base_cover <= 0:
        raise ValueError("Base splice cover does not fit")
    # The two Y webs are folded continuously through the stem junction.
    members = (("deck",d.deck,d.top_plies,deck_cover,370),
               ("base",d.base,d.bottom_plies,base_cover,830),
               ("left_web",panel+d.stem,d.web_plies,panel+d.stem-2*THICKNESS,460),
               ("right_web",panel+d.stem,d.web_plies,panel+d.stem-2*THICKNESS,740))
    def cut(tag, a, b):
        # Round each rectangular blank up to a tenth of a mm.
        cuts.append((tag,math.ceil(a*10-1e-8)/10,math.ceil(b*10-1e-8)/10))

    for name,width,plies,cover,centre in members:
        for ply in range(plies):
            x=centre+(2*ply-plies+1)*(d.lap+1)
            a=x+(LENGTH-SPAN)/2
            b=LENGTH-a
            if min(a,b)<d.lap:
                raise ValueError("Splice extends beyond the beam")
            tag=f"{name}_{ply+1}"
            blank=width+(2*d.tab if "web" in name and ply==0 else 0)
            cut(tag+"_a",a,blank)
            cut(tag+"_b",b,blank)
            cut(tag+"_cover",2*d.lap,cover)
            bonds+=2*d.lap*cover
            seams.append((name,x,cover,ply))
    # Diaphragm blank encloses the tapered panel and two side tabs.
    # A Y diaphragm includes an extension alongside the central stem.
    h=d.depth-tt-tb
    a=max(root,centres,d.base if d.stem else 0)-tw/cos
    for i in range(d.bays+1):
        cut(f"diaphragm_{i}",a+2*d.tab,h+2*d.tab)
        bonds+=d.tab*(centres+root+2*(panel+d.stem))
    cement=bonds*d.cement_ml_per_m2/1e6
    if cement>60:
        raise ValueError("Estimated cement exceeds 60 mL")
    area=sum(a*b for _,a,b in cuts)
    if area>math.prod(SHEET):
        raise ValueError("Cut blanks exceed one sheet")
    # Estimate installed area, removing the diagonal offcuts and corner notches.
    interior_top=centres-tw/cos
    interior_low=max(0,root-tw/cos)
    diaphragm_net=(hi-lo)*(interior_top+interior_low)/2+d.stem*(d.base-2*tw)
    diaphragm_net+=d.tab*(interior_top+interior_low+2*(panel+d.stem))
    blank_diaph=sum(a*b for name,a,b in cuts if name.startswith("diaphragm"))
    installed=area-blank_diaph+min(blank_diaph,(d.bays+1)*diaphragm_net)
    return {"cement_ml":cement,"blank_area_mm2":area,"estimated_mass_g":750*installed/math.prod(SHEET),
            "mass_upper_g":750*area/math.prod(SHEET),"cuts":pack(cuts),
            "diaphragm_stations_mm":[round(i*SPAN/d.bays) for i in range(d.bays+1)]},seams


@lru_cache(maxsize=3)
def loads(profile):
    return envelopes(LENGTH,profile)


@lru_cache(maxsize=3)
def station_index(profile):
    return {x:i for i,x in enumerate(loads(profile)[0])}


def analyze_angled(d):
    geometry=model(d)
    stock,seams=stock_and_splices(d,geometry)
    props,modes=section_properties(d,geometry)
    tt,tb,tw,lo,hi,cos,_,panel,root,centres=geometry
    y,I=props["centroid_mm"],props["inertia_mm4"]
    cases={}
    for profile,(reference,_) in LOADS.items():
        direct=profile.replace("_rear","_front")
        mirror=profile!=direct
        stations, rows, origins, maxima=loads(direct)
        results=mode_results(stations,rows,origins,maxima,modes)
        if mirror:
            for r in results.values():
                if r["station_mm"] is not None:
                    r["station_mm"]=SPAN-r["station_mm"]
                    r["train_left_axle_mm"]=SPAN-AXLES[-1]-r["train_left_axle_mm"]
        for name,x,width,ply in seams:
            v1,v2,m1,m2=rows[station_index(direct)[SPAN-x if mirror else x]]
            shear=0
            if "web" in name:
                # One web ply is interrupted. Use separate absolute V and M maxima.
                integral=lambda a,b: ((b-y)*abs(b-y)-(a-y)*abs(a-y))/2
                q=THICKNESS*(integral(lo,hi)/cos+integral(tb,lo))
                if ply==0:
                    q+=d.tab*THICKNESS*(abs(tb+THICKNESS/2-y)+abs(hi-THICKNESS/2-y))
                shear=max(v1,v2)/(2*d.web_plies)
            else:
                w,z=(d.deck,d.depth) if name=="deck" else (d.base,0)
                q=THICKNESS*w*abs(z-y)
            demand=max(m1,m2)*q/I+shear
            results[f"splice_{name}_{x}"]=dict(failure_load_N=2*d.lap*width/demand if demand else None,
                                               station_mm=x,train_left_axle_mm=None)
        capacity,key=min((value["failure_load_N"],key) for key,value in results.items()
                         if value["failure_load_N"] is not None)
        cases[profile]=dict(failure_load_N=capacity,governing_mode=key,reference_load_N=reference,
                            factor_of_safety=capacity/reference if reference else None,modes=results)
    worst=min(cases,key=lambda key:cases[key]["failure_load_N"])
    strength=cases[worst]["failure_load_N"]
    return {"design":asdict(d),"material":stock,"section":props,"span_mm":SPAN,"length_mm":LENGTH,
            "bottom_web_centres_mm":root,"top_web_centres_mm":centres,"inclined_web_length_mm":panel,
            "failure_load_N":strength,"governing_profile":worst,
            "strength_to_weight":strength/(.00981*stock["estimated_mass_g"]),
            "passes_reference_loads":all(c["factor_of_safety"]>=1 for c in cases.values()
                                         if c["reference_load_N"]),
            "cases":cases}


def gene_space(family):
    return {
        "depth": range(60,181,20), "deck": range(100,137,2),
        "base": {"trapezoid":range(32,115,2), "vee":range(16,31,2),
                 "y":range(24,57,2)}[family],
        "stem": range(20,121,5) if family=="y" else (0,),
        "top_plies": (1,2,3), "bottom_plies": (1,2), "web_plies": (1,2),
        "tab": range(4,11), "bays": range(4,16), "lap": range(15,51,5),
    }


def search(family, angle, trials, rng, starters=()):
    genes=gene_space(family)
    archive={}
    seen=set()
    strength=lambda row: (row["passes_reference_loads"],row["failure_load_N"])
    ratio=lambda row: (row["passes_reference_loads"],row["strength_to_weight"])

    def evaluate(d):
        if d in seen:
            return
        seen.add(d)
        try:
            result=analyze_angled(d)
        except ValueError:
            return
        archive[d]=dict(design=d, failure_load_N=result["failure_load_N"],
                        strength_to_weight=result["strength_to_weight"],
                        passes_reference_loads=result["passes_reference_loads"])

    for d in starters:
        evaluate(replace(d,angle_deg=angle))
    for _ in range(max(80,trials//3)):
        evaluate(AngledDesign(family,angle,**{k:rng.choice(v) for k,v in genes.items()}))
    for _ in range(12):
        records=list(archive.values())
        parents=([r["design"] for r in sorted(records,key=strength,reverse=True)[:12]]+
                 [r["design"] for r in sorted(records,key=ratio,reverse=True)[:12]])
        for _ in range(math.ceil(trials/12)):
            if not parents or rng.random()<.1:
                values={k:rng.choice(v) for k,v in genes.items()}
            else:
                first,second=rng.choices(parents,k=2)
                values={}
                for name,variants in genes.items():
                    original=getattr(first if rng.random()<.72 else second,name)
                    if rng.random()<.22:
                        ordered=sorted(variants,key=lambda value:abs(value-original))
                        original=rng.choice(ordered[:4] if rng.random()<.86 else variants)
                    values[name]=original
            evaluate(AngledDesign(family,angle,**values))
    choices=[]
    if archive:
        for score in (strength,ratio):
            choices.append(analyze_angled(max(archive.values(),key=score)["design"]))
    return choices,len(seen),len(archive)


def csv_row(result, objective, tried="", feasible=""):
    d=result["design"]
    case=result["cases"][result["governing_profile"]]
    return dict(family=d["family"],angle_deg=d["angle_deg"],objective=objective,
                strength_N=result["failure_load_N"],
                estimated_mass_g=result["material"]["estimated_mass_g"],
                strength_to_weight=result["strength_to_weight"],
                reference_pass=result["passes_reference_loads"],depth_mm=d["depth"],
                deck_mm=d["deck"],base_mm=d["base"],stem_mm=d["stem"],
                top_web_centres_mm=result["top_web_centres_mm"],
                panel_mm=result["inclined_web_length_mm"],bays=d["bays"],
                blank_area_mm2=result["material"]["blank_area_mm2"],
                cement_ml=result["material"]["cement_ml"],governing_mode=case["governing_mode"],
                tried=tried,packed=feasible)


def sweep(directory, trials, seed, refine=False):
    rng=random.Random(seed)
    all_results=[]
    table=[]
    designs=directory/"angle_designs"
    designs.mkdir(parents=True,exist_ok=False)
    for family,angles in FAMILIES.items():
        by_angle={}

        def try_angle(angle, budget, starters):
            result,tried,feasible=search(family,angle,budget,rng,starters)
            by_angle[angle]=(result,tried,feasible)

        prior=[]
        for angle in angles:
            try_angle(angle,trials,prior)
            prior=[AngledDesign(**r["design"]) for r in by_angle[angle][0]]
        if refine:
            winners=[r for result,_,_ in by_angle.values() for r in result
                     if r["passes_reference_loads"]]
            if winners:
                refined=set()
                for key in ("failure_load_N","strength_to_weight"):
                    center=max(winners,key=lambda r:r[key])["design"]["angle_deg"]
                    refined.update(range(center-6,center+7))
                for angle in sorted(refined-set(by_angle)):
                    if family!="trapezoid" and angle<=0:
                        continue
                    closest=sorted(by_angle,key=lambda a:abs(a-angle))[:3]
                    starters=[AngledDesign(**r["design"]) for a in closest for r in by_angle[a][0]]
                    try_angle(angle,max(600,trials//2),starters)
        for angle,(result,tried,feasible) in sorted(by_angle.items()):
            if not result:
                table.append(dict(family=family,angle_deg=angle,objective="no_packed_design",
                                  tried=tried,packed=feasible))
                continue
            for objective,d in zip(("strength","ratio"),result):
                name=f"{family}_{angle:+03d}_{objective}"
                (designs/(name+".json")).write_text(json.dumps(d["design"],indent=2)+"\n")
                table.append(csv_row(d,objective,tried,feasible))
                all_results.append(d)
    fieldnames=list(next(row for row in table if "strength_N" in row))
    with (directory/"angle_sweep.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table)
    selected={}
    controlled=[]
    for family,angles in FAMILIES.items():
        group=[r for r in all_results if r["design"]["family"]==family and r["passes_reference_loads"]]
        if not group:
            continue
        # Choose a packed anchor that can vary over several angles. Keep all
        # dimensions except angle fixed, including depth, ply counts and bays.
        sample=sorted(set(angles)|{int(row["angle_deg"]) for row in table if row["family"]==family})
        anchors={AngledDesign(**r["design"]) for r in group}
        best_key=(-1,0)
        best_rows=[]
        for anchor in sorted(anchors,key=lambda d:tuple(asdict(d).values())):
            rows=[]
            for angle in sample:
                try:
                    result=analyze_angled(replace(anchor,angle_deg=angle))
                except ValueError as exc:
                    rows.append(dict(family=family,angle_deg=angle,objective="fixed_geometry",
                                     status=str(exc)))
                else:
                    rows.append(dict(csv_row(result,"fixed_geometry"),status="packed"))
            valid=[row["strength_N"] for row in rows if row["status"]=="packed"]
            key=(len(valid),max(valid))
            if key>best_key:
                best_key,best_rows=key,rows
                (directory/f"{family}_fixed_anchor.json").write_text(json.dumps(asdict(anchor),indent=2)+"\n")
        controlled.extend(best_rows)
        for objective,key in (("strength","failure_load_N"),("ratio","strength_to_weight")):
            result=max(group,key=lambda r:r[key])
            name=f"{family}_best_{objective}"
            selected[name]=result
            (directory/(name+".json")).write_text(json.dumps(result["design"],indent=2)+"\n")
        if family=="trapezoid":
            nonzero=[r for r in group if r["design"]["angle_deg"]]
            if nonzero:
                name="trapezoid_best_nonzero"
                selected[name]=max(nonzero,key=lambda r:r["failure_load_N"])
                (directory/(name+".json")).write_text(json.dumps(selected[name]["design"],indent=2)+"\n")
    with (directory/"fixed_geometry_sweep.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=[*fieldnames,"status"])
        writer.writeheader()
        writer.writerows(controlled)
    (directory/"best_analyses.json").write_text(json.dumps(selected,indent=2,allow_nan=False)+"\n")
    for name,result in selected.items():
        print(f"{name:26} {result['design']['angle_deg']:+3} deg  "
              f"{result['failure_load_N']:7.1f} N  {result['strength_to_weight']:6.1f}:1",
              flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    report=sub.add_parser("analyze",help="Analyze an angled design JSON")
    report.add_argument("design",type=Path)
    run=sub.add_parser("sweep",help="Optimize strength and ratio at each angle")
    run.add_argument("--output",type=Path,required=True)
    run.add_argument("--trials",type=int,default=2600)
    run.add_argument("--seed",type=int,default=102)
    run.add_argument("--refine",action="store_true",help="Sweep at 1 degree near the coarse winners")
    args=parser.parse_args()
    try:
        if args.command=="analyze":
            d=AngledDesign(**json.loads(args.design.read_text()))
            print(json.dumps(analyze_angled(d),indent=2,allow_nan=False))
        else:
            if args.trials<100:
                raise ValueError("Use at least 100 trials")
            sweep(args.output,args.trials,args.seed,args.refine)
    except (ValueError,TypeError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
