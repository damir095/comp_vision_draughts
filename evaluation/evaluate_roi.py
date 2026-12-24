import json
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
base=Path(__file__).parent
sys.path.insert(0,str(base.parent))
import vision
import v2_vision
refs=json.loads((base/'reference_corners.json').read_text())
refs.update(json.loads((base/'reference_holdout.json').read_text()))
rows=[]
for k,ref in refs.items():
    im=cv.imread(str(base/'board_frames'/(k+'.jpg')))
    q=None if ref is None else np.float32(ref)*im.shape[1]/480
    def score(b):
        if b is None:return {'detected':False,'correct':q is None,'iou':None}
        if q is None:return {'detected':True,'correct':False,'iou':None}
        common=cv.intersectConvexConvex(q,b.corners)[0]
        value=common/(cv.contourArea(q)+cv.contourArea(b.corners)-common)
        return {'detected':True,'correct':bool(value>=.85),'iou':round(value,3)}
    cv.setRNGSeed(123)
    a=v2_vision.detect(im)
    cv.setRNGSeed(123)
    b=vision.detect(im)
    row={'case':k,'board_visible':q is not None,'before':score(a),'after':score(b)}
    rows.append(row)
    print(k,row['before'],row['after'],flush=True)
(base/'roi_comparison.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
for suffix in ('-60','-180','-240'):
    group=[r for r in rows if r['board_visible'] and r['case'].endswith(suffix)]
    for label in ('before','after'):
        print(suffix,label,'correct',sum(r[label]['correct'] for r in group),
              'wrong',sum(r[label]['detected'] and not r[label]['correct'] for r in group),
              'missing',sum(not r[label]['detected'] for r in group))
