import argparse,sys,json,time
from pathlib import Path
import cv2 as cv,numpy as np
out=Path(__file__).parent
sys.path.insert(0,str(out))
sys.path.insert(0,str(out.parent))
import baseline_vision as old
import vision as new
parser=argparse.ArgumentParser()
parser.add_argument("--videos",type=Path, default=out.parent/'data'/'videos')
parser.add_argument("--holdout",action="store_true")
args=parser.parse_args()
refs=json.loads((out/('reference_holdout.json' if args.holdout else 'reference_corners.json')).read_text(encoding='utf-8'))
videos=args.videos
suffix="_holdout" if args.holdout else ""
def iou(a,b):
    common,_=cv.intersectConvexConvex(a,b)
    return common/(cv.contourArea(a)+cv.contourArea(b)-common)
def metric(board,q):
    if board is None:return {'detected':False,'correct':q is None,'iou':None,'corner_error':None}
    if q is None:return {'detected':True,'correct':False,'iou':None,'corner_error':None}
    q=np.float32(q)
    overlap=iou(board.corners,q)
    corner=float(np.mean(np.linalg.norm(board.corners-q,axis=1)))
    return {'detected':True,'correct':bool(overlap>=.85),'iou':round(overlap,3),'corner_error':round(corner,1)}
results=[]
panels=[]
for key,points in refs.items():
    stem,t=key.rsplit('-',1)
    with new.Video(videos/(stem+'.mp4')) as stream:im=stream.frame(float(t))
    q=None if points is None else np.float32(points)*im.shape[1]/480
    row={'case':key,'board_visible':q is not None}
    rendered=im.copy()
    if q is not None:cv.polylines(rendered,[q.astype(int).astype(np.int32)],True,(0,255,0),3)
    for detector,label,color in ((old.detect,'before',(0,0,255)),(new.detect,'after',(255,255,0))):
        now=time.perf_counter();b=detector(im);duration=time.perf_counter()-now
        row[label]=metric(b,q)
        row[label]['seconds']=round(duration,3)
        if b is not None:cv.polylines(rendered,[np.int32(b.corners)],True,color,3)
    print(key,row['before'],row['after'],flush=True)
    results.append(row)
    pane=cv.resize(rendered,(480,270));cv.putText(pane,key,(5,18),0,.55,(0,255,255),1,cv.LINE_AA);panels.append(pane)
    if len(panels)==4:
        cv.imwrite(str(out/('comparison'+suffix+'-'+key+'.jpg')),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
        panels=[]
(out/('results'+suffix+'.json')).write_text(json.dumps(results,indent=2),encoding='utf-8')
for label in ('before','after'):
    r=[a[label] for a in results if a['board_visible']]
    print(label,'correct',sum(x['correct'] for x in r),'wrong',sum(x['detected'] and not x['correct'] for x in r),'missing',sum(not x['detected'] for x in r),'median secs',round(float(np.median([x['seconds'] for x in r])),2))
