"""Name the symbols of a new page by comparing them with pages that already have names.
Only the names are borrowed; every page keeps its own shapes. Unsure ones are listed for a person (or agent) to name."""
import cv2,json,sys,numpy as np
from page import NAME,ROOT,SRC
import symbols
SURE=.78; AHEAD=.06        # how alike it must be, and how far ahead of the next name

def alike(a,b):
    """overlap after bringing both to the same height: another piece may be printed a little larger"""
    v=symbols.overlap(a,b); A,B=a['img'],b['img']; f=B.shape[0]/A.shape[0]
    if .78<f<1.28 and A.shape[0]>30: v=max(v,symbols.overlap(dict(img=cv2.resize(A*255,(max(1,round(A.shape[1]*f)),B.shape[0]),interpolation=cv2.INTER_AREA).__gt__(127).astype(np.uint8)),b))
    return v

def guess(P,pages):
    lib=[]
    for n in pages:
        z=np.load(ROOT/'build'/n/'library.npz'); lib+=[(str(k).split(':',1),dict(img=z[f'm{i}'])) for i,k in enumerate(z['names'])]
    out=[]
    for kind,ps in P.items():
        for i,p in enumerate(ps):
            m=(symbols.mean(p)>.5).astype(np.uint8)
            if not m.any(): continue
            me=dict(img=m[np.ix_(m.any(1),m.any(0))]); best={}
            for (k,n),o in lib:
                if k==kind: best[n]=max(best.get(n,0),alike(me,o))
            r=sorted(best.items(),key=lambda t:-t[1])[:2]+[('',0)]*2
            out.append((kind,i,p,r[0][0],float(r[0][1]),r[0][1]>=SURE and r[0][1]-r[1][1]>=AHEAD))
    return out

if __name__=='__main__':
    others=[d.name for d in sorted((ROOT/'scores').iterdir()) if d.name!=NAME and (d/'names.json').exists() and (ROOT/'build'/d.name/'library.npz').exists()]
    ink,geo,P=symbols.run(); f=SRC/'names.json'
    if '--set' in sys.argv:        # a person names piles by their number on piles.png:  name.py page --set t2=2 s41=whole
        N=json.loads(f.read_text()) if f.exists() else []
        for a in sys.argv[sys.argv.index('--set')+1:]:
            k,n=a.split('=',1); kind=dict(t='tab',s='staff')[k[0]]
            if ',' in k: x,y=map(int,k[1:].split(',')); p=min((i for q in P[kind] for i in q),key=lambda i:abs(i['cx']-x)+abs(i['cy']-y))      # or by its place:  s1696,5420=grace
            else: p=P[kind][int(k[1:])][0]
            N=[r for r in N if r[0]!=kind or abs(r[2]-p['cx'])>12 or abs(r[3]-p['cy'])>12]+[[kind,n,int(p['cx']),int(p['cy'])]]
        f.write_text('[\n'+',\n'.join(' '+json.dumps(r,ensure_ascii=False) for r in N)+'\n]\n'); symbols.run(); sys.exit()
    G=guess(P,others)
    if '--test' in sys.argv:       # how well would it have done on a page that is already named?
        ok=[g for g in G if g[5]]; bad=[g for g in ok if g[3]!=g[2][0]['name']]; todo=[g for g in G if not g[5] and g[2][0]['name']]; n=lambda L:sum(len(g[2]) for g in L)
        print(f"{NAME}: named {len(ok)} piles ({n(ok)} symbols), wrong {len(bad)} ({n(bad)}); left to a person {len(todo)} piles ({n(todo)} symbols)")
        for w,L in(('wrong',bad),('left',todo)):
            for k,i,p,g,v,_ in L: print(f"  {w} {k[0]}{i} n={len(p)} is {p[0]['name']}, looks like {g} {v:.2f}")
        sys.exit()
    N=json.loads(f.read_text()) if f.exists() else []
    new=[[k,g,int(p[0]['cx']),int(p[0]['cy'])] for k,i,p,g,v,ok in G if ok and not p[0]['name']]
    f.write_text('[\n'+',\n'.join(' '+json.dumps(r,ensure_ascii=False) for r in N+new)+'\n]\n')
    for k,i,p,g,v,ok in G:
        if ok and not p[0]['name']: p[0]['name']=g
    symbols.sheet(P,symbols.work('piles.png'))
    print(len(new),'piles named from',', '.join(others),'->',f)
    for k,i,p,g,v,ok in G:
        if not ok and not p[0]['name']: print(f"  not sure: {k[0]}{i} n={len(p)} at {int(p[0]['cx'])},{int(p[0]['cy'])}"+(f", perhaps {g} ({v:.2f})" if v>.6 else ''))
