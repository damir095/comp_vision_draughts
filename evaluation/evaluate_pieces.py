import json
import sys
from pathlib import Path
import cv2 as cv
base=Path(__file__).parent
sys.path.insert(0,str(base.parent))
import vision
import v2_vision
from timeline import coord
references=json.loads((base/'piece_references.json').read_text(encoding='utf-8'))

def gold(ref):
    pos=[0]*64
    for cat,col in [('white',1),('black',-1)]:
        for s in ref[cat].split():
            pos[(8-int(s[1]))*8+ord(s[0])-97]=col
    return pos

def measure(pred, expected):
    return {'correct_cells':sum(a==b for a,b in zip(pred,expected)),
            'correct_pieces':sum(a==b and b!=0 for a,b in zip(pred,expected)),
            'missed':sum(a==0 and b!=0 for a,b in zip(pred,expected)),
            'false_pieces':sum(a!=0 and b==0 for a,b in zip(pred,expected)),
            'wrong_color':sum(a!=0 and b!=0 and a!=b for a,b in zip(pred,expected)),
            'errors':[{'cell':coord(i),'expected':b,'predicted':a}
                      for i,(a,b) in enumerate(zip(pred,expected)) if a!=b]}

results=[]
for ref in references:
    im=cv.imread(str(base/'piece_frames'/ref['file']))
    expected=gold(ref)
    parity=vision.checker(im)[1]
    row={'case':ref['case'],'group':ref['group'],'pieces':sum(bool(x) for x in expected)}
    row['before']=measure(v2_vision.read_position(im,parity),expected)
    row['after']=measure(vision.read_position(im,parity),expected)
    results.append(row)
    print(row['case'],row['before']['correct_cells'],row['after']['correct_cells'])
(base/'piece_results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
for group in ('development','holdout'):
    rows=[r for r in results if r['group']==group]
    print(group,len(rows)*64,'cells',sum(r['pieces'] for r in rows),'pieces')
    for label in ('before','after'):
        print(label,{key:sum(r[label][key] for r in rows) for key in
            ('correct_cells','correct_pieces','missed','false_pieces','wrong_color')})
