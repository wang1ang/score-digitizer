"""Name the symbols of a new page by comparing them with pages that already have names.
Only the names are borrowed; every page keeps its own shapes. Finished pages also show what needs no name (bits of slurs, words,
the letters of TAB): what looks like that is left alone. Only what may be a symbol is listed for a person (or agent) to name."""
import cv2,json,sys,numpy as np
from page import NAME,ROOT,SRC
import symbols
SURE=.78; AHEAD=.06        # how alike it must be, and how far ahead of the next name
NEAR=.12; KNOWN=.5         # ask when a name fits nearly as well as "needs none"
SEEN=.65                   # less alike than this to everything: not seen before

def alike(a,b):
    """overlap after bringing both to the same height: another piece may be printed a little larger"""
    v=symbols.overlap(a,b); A,B=a['img'],b['img']; f=B.shape[0]/A.shape[0]
    if .78<f<1.28 and A.shape[0]>30: v=max(v,symbols.overlap(dict(img=cv2.resize(A*255,(max(1,round(A.shape[1]*f)),B.shape[0]),interpolation=cv2.INTER_AREA).__gt__(127).astype(np.uint8)),b))
    return v

def roundness(m):
    """share of the circle around it that is filled: a dot is round, a scrap of a slur or beam is not"""
    c=max(cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea); return cv2.contourArea(c)/(np.pi*cv2.minEnclosingCircle(c)[1]**2)

def guess(P,pages,gap):
    """for every pile: kind, number, pile, best name, how alike, and what to do: name / ask / leave"""
    lib=[]
    for n in pages:
        z=np.load(ROOT/'build'/n/'library.npz'); done=(ROOT/'scores'/n/'accepted.json').exists()      # an unfinished page cannot tell what needs no name
        lib+=[(k,n_,dict(img=z[f'm{i}'])) for i,(k,n_) in enumerate(str(s).split(':',1) for s in z['names']) if n_ or done]
    out=[]
    for kind,ps in P.items():
        for i,p in enumerate(ps):
            m=(symbols.mean(p)>.5).astype(np.uint8)
            if not m.any(): continue
            m=m[np.ix_(m.any(1),m.any(0))]; me=dict(img=m); h,w=m.shape; best={}
            for k,n,o in lib:
                if k==kind: best[n]=max(best.get(n,0),alike(me,o))
            none=best.pop('',0); full=roundness(m)
            if full<.6: best.pop('dot',None)
            r=sorted(best.items(),key=lambda t:-t[1])[:2]+[('',0)]*2; n,v=r[0]
            sure=v>=SURE and v-r[1][1]>=AHEAD and (full>=.75 if n=='dot' else v>=none)
            new=max(v,none)<SEEN and .95*gap<h<5*gap and .4*gap<w<3.5*gap      # as big as a symbol, and like nothing seen before
            fits=v>=KNOWN and v>none-NEAR and (n!='dot' or v>=SURE)
            out.append((kind,i,p,n,float(v),'name' if sure else 'ask' if fits or new else 'leave'))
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
    gap=np.median([(s['lines'][4]-s['lines'][0])/4 for s in geo['systems']]); G=guess(P,others,gap)
    if '--test' in sys.argv:       # how well would it have done on a page that is already named?
        real=lambda g:(g[2][0]['name'] or '').replace('ignore',''); n=lambda L:sum(len(g[2]) for g in L); of=lambda d:[g for g in G if g[5]==d]
        bad=[g for g in of('name') if g[3]!=real(g)]; lost=[g for g in of('leave') if real(g)]; ask=of('ask')
        print(f"{NAME}: named {len(of('name'))} piles ({n(of('name'))} symbols), wrong {len(bad)} ({n(bad)}); asks about {len(ask)} ({sum(map(bool,map(real,ask)))} need a name); leaves {len(of('leave'))}, wrongly {len(lost)}")
        for w,L in(('wrong',bad),('missed',lost),('asks',ask)):
            for k,i,p,g,v,_ in L: print(f"  {w} {k[0]}{i} n={len(p)} is {real((0,0,p)) or 'nothing'}, looks like {g} {v:.2f}")
        sys.exit()
    N=json.loads(f.read_text()) if f.exists() else []
    new=[[k,g,int(p[0]['cx']),int(p[0]['cy'])] for k,i,p,g,v,do in G if do=='name' and not p[0]['name']]
    f.write_text('[\n'+',\n'.join(' '+json.dumps(r,ensure_ascii=False) for r in N+new)+'\n]\n')
    ink,geo,P=symbols.run(); G=guess(P,others,gap)      # once more, now that the names have parted what was stuck together
    for *_,p,g,v,do in G: p[0]['leave']=do!='ask'
    symbols.sheet(P,symbols.work('piles.png'))
    print(len(new),'piles named from',', '.join(others),'->',f)
    for k,i,p,g,v,do in G:
        if do=='ask' and not p[0]['name']: print(f"  not sure: {k[0]}{i} n={len(p)} at {int(p[0]['cx'])},{int(p[0]['cy'])}, "+(f"perhaps {g} ({v:.2f})" if v>=KNOWN else 'like nothing known'))
    print(' ',sum(do!='ask' and not p[0]['name'] for *_,p,g,v,do in G),'piles look like nothing that needs a name: marked - on piles.png')
