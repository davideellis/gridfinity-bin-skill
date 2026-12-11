import sys, json, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gridfinity-tool-bins', 'scripts'))
from common import correct_parallax
from shapely.geometry import Polygon
tr=json.load(open(sys.argv[1])); truth=json.load(open(sys.argv[2])); frac=float(sys.argv[3]) if len(sys.argv)>3 else 0.5
for t in truth:
    tp=Polygon(t['outline'])
    best=max(tr['tools'], key=lambda x: Polygon(x['outline_mm']).intersection(tp).area)
    raw=Polygon(best['outline_mm'])
    cor=correct_parallax(best['outline_mm'], tr['camera'], t['height']*frac)
    for nm,g in (('raw',raw),('corrected',cor)):
        # symmetric distance stats
        over=g.difference(tp).area/tp.length; under=tp.difference(g).area/tp.length
        print(f"{t['name']:12s} {nm:10s} hausdorff={g.hausdorff_distance(tp):.2f}mm  avg_outside={over:.2f}mm avg_inside={under:.2f}mm area_err={(g.area-tp.area)/tp.area*100:+.1f}%")
