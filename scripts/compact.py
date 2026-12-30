"""Outlines for the player: the same drawing in fewer characters, cut into strips, so that a phone opens and scrolls it quickly."""
import re
NUM=re.compile(r'[MLHVCZ]|-?[\d.]+(?:e-?\d+)?'); STEP={'M':2,'L':2,'H':1,'V':1,'C':6,'Z':0}
def short(d):
    """the same outline with 1 decimal (the page is some 1800 wide) and steps instead of positions; a list of closed outlines with their boxes"""
    if NUM.sub('',d).strip(' ,\n'): raise SystemExit('compact: unknown command in an outline: '+NUM.sub('',d).strip()[:20])
    t=NUM.findall(d); out=[]; i=0; x=y=x0=y0=0; op=''
    fmt=lambda v:(str(v//10) if v%10==0 else f'{v/10:.1f}').replace('0.','.',1) if abs(v)<10 else (str(v//10) if v%10==0 else f'{v/10:.1f}')
    def put(c,vs):
        s=''
        for v in map(fmt,vs): s+=v if not s or v[0]=='-' else ' '+v
        out[-1][0]+=c+s
    while i<len(t):
        if t[i].isalpha(): op=t[i]; i+=1
        n=STEP[op]; v=[round(float(q)*10) for q in t[i:i+n]]; i+=n
        if op=='Z': out[-1][0]+='z'; x,y=x0,y0; continue
        if op=='M': out.append(['',[],[]]); x,y=x0,y0=v; put('M',v); op='L'
        elif op=='H': put('h',[v[0]-x]); x=v[0]
        elif op=='V': put('v',[v[0]-y]); y=v[0]
        else: put(op.lower(),[a-(y if k%2 else x) for k,a in enumerate(v)]); x,y=v[-2:]
        out[-1][1]+=[x]+(v[::2] if op=='C' else []); out[-1][2]+=[y]+(v[1::2] if op=='C' else [])
    return out
def bands(parts,high=2500):
    """outlines in strips of the page, so that a phone paints only what is on the screen; outlines that touch stay in one path, holes stay holes"""
    q=sorted(([min(Y),max(Y),min(X),max(X),[k]] for k,(_,X,Y) in enumerate(parts)),key=lambda a:a[0]); done=[]
    while q:
        a=q.pop(0); hit=True
        while hit:
            hit=[b for b in q if b[0]<=a[1] and b[1]>=a[0] and b[2]<=a[3] and b[3]>=a[2]]
            for b in hit: q.remove(b); a=[min(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),max(a[3],b[3]),a[4]+b[4]]
        done.append(a)
    strips={}
    for a in done: strips.setdefault(a[0]//high,[]).extend(a[4])
    return [''.join(parts[k][0] for k in sorted(ks)) for _,ks in sorted(strips.items())]
