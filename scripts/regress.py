"""After any script changed: do the finished pages still come out the same?
regress.py [page ...]          rebuild them from the photo in a folder of their own; compare notes and picture with the accepted ones
regress.py --accept page ...   take what is in build/ now as correct
Nothing in build/ or dist/ is touched by the comparison."""
import json,os,subprocess,sys,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent.parent; A=[a for a in sys.argv[1:] if a!='--accept']
CHROME='/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'; KEYS=('tab','low','staff','t')
NEAR=3; SPECK=12      # picture 2100 px wide: ink may move this many px; smaller spots do not count
def notes(top,n): return [{k:b[k] for k in KEYS if k in b} for b in json.loads((top/'build'/n/'bars.json').read_text())['bars']]
def picture(svg,png):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        subprocess.run([CHROME,'--headless=new','--user-data-dir='+d,'--window-size=1050,1500','--force-device-scale-factor=2',f'--screenshot={png}',Path(svg).resolve().as_uri()],timeout=60,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    a=cv2.imread(str(png),0)
    if a is None or (a<128).mean()<.005: raise SystemExit(f'no picture of {svg}')
    return (a<128).astype(np.uint8)
def final(top,n): return next(f for f in (top/'build'/n/'out').glob('*.svg') if '模板版' in f.name)
def spots(a,b):
    """places where one picture has ink and the other has none nearby"""
    if a.shape!=b.shape: return [('size',a.shape,b.shape)]
    K=np.ones((2*NEAR+1,)*2,np.uint8); r=[]
    for name,x,y in(('gone',a,b),('new',b,a)):
        n,_,s,c=cv2.connectedComponentsWithStats(cv2.dilate(x&(1-cv2.dilate(y,K)),np.ones((9,9),np.uint8)))
        r+=[(name,int(c[i][0]),int(c[i][1])) for i in range(1,n) if s[i,4]>=81+SPECK]
    return r
def accept(n,svg=None):
    d=ROOT/'scores'/n; (d/'accepted.json').write_text('[\n'+',\n'.join(json.dumps(b,ensure_ascii=False) for b in notes(ROOT,n))+'\n]\n'); picture(svg or final(ROOT,n),d/'accepted.png'); print('accepted',n)
def one(n):
    d=ROOT/'scores'/n
    with tempfile.TemporaryDirectory() as t:
        top=Path(t)
        head=json.loads((d/'page.json').read_text())['dewarp'].get('head')      # its row starts come from that page: flatten it first
        for p,step in ([(head,'dewarp')] if head else [])+[(n,q) for q in('dewarp','vectorize','recognize','restamp','build')]:
            r=subprocess.run([sys.executable,ROOT/'scripts'/f'{step}.py',p],capture_output=True,text=True,env={**os.environ,'SCORE_OUT':t})
            if r.returncode: return n,[f'{step} failed: '+(r.stdout+r.stderr).strip()[-300:]]
        want,got=json.loads((d/'accepted.json').read_text()),notes(top,n)
        if json.loads((d/'page.json').read_text()).get('by_hand'): want=got      # it plays the hand-checked notes: what the script reads there is not used
        bad=[] if len(want)==len(got) else [f'{len(got)} bars, was {len(want)}']
        for i,(w,g) in enumerate(zip(want,got),1): bad+=[f'bar {i} {k}: was {w.get(k)}, now {g.get(k)}' for k in KEYS if w.get(k)!=g.get(k)]
        if (d/'accepted.png').exists():
            now=picture(final(top,n),ROOT/'build'/f'regress-{n}.png'); s=spots((cv2.imread(str(d/'accepted.png'),0)<128).astype(np.uint8),now); bad+=[f'picture {k} at x {x} y {y}' for k,x,y in s]
        else: bad.append('no accepted picture on this computer: run --accept first')
    return n,bad
if __name__=='__main__':
    if '--accept' in sys.argv:
        if not A: sys.exit('name the pages to accept')
        for n in A: accept(n)
        sys.exit()
    fail=0
    with ThreadPoolExecutor(3) as ex:
        for n,bad in ex.map(one,A or sorted(f.parent.name for f in (ROOT/'scores').glob('*/accepted.json'))): fail|=bool(bad); print(n,'same' if not bad else 'CHANGED (picture: build/regress-'+n+'.png)\n  '+'\n  '.join(bad),flush=True)
    sys.exit(fail)
