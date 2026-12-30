"""Signs for the left hand on a page with only a staff: barre signs "C.5 - - -" and string numbers in a circle, with how far their dashed line reaches."""
import cv2,json,numpy as np
from page import ROOT,work

def digits():
    """how the digits look, from all pages that have been named"""
    out=[]
    for f in sorted((ROOT/'build').glob('*/library.npz')):
        z=np.load(f)
        for i,n in enumerate(z['names']):
            k,n=str(n).split(':',1)
            if n.isdigit() and len(n)==1 or len(n)==2 and n[0]=='f' and n[1].isdigit(): out.append((n[-1],z[f'm{i}'].astype(np.float32)))
    return out
def fit(m,size=(40,60)): r,c=np.nonzero(m); return cv2.resize(m[r.min():r.max()+1,c.min():c.max()+1].astype(np.float32),size,interpolation=cv2.INTER_AREA)
def holes(m):
    """closed white areas, by where they are: 8 has two, 4 6 9 0 one, the others none"""
    n,_,st,_=cv2.connectedComponentsWithStats(1-np.pad(m.astype(np.uint8),2),connectivity=4); return sum(s[4]>m.sum()*.03 for s in st[2:])
def read(m,known,among):
    """which digit"""
    a=fit(m); w=m.shape[1]/m.shape[0]; best={}
    for n,o in known:
        if n not in among: continue
        b=fit(o); v=float(np.minimum(a,b).sum()/np.maximum(a,b).sum())-.5*abs(w-o.shape[1]/o.shape[0]); best[n]=max(best.get(n,0),v)
    r=sorted(best.items(),key=lambda t:-t[1]); return r[0][0],r[0][1],r[0][1]-r[1][1]

def dashes(st,x,y0,y1,gap):
    """follow a dashed line to the right: where it ends"""
    y=None
    while True:
        n=[s for s in st if 0<s[0]-x<gap*2 and s[2]<gap*1 and (y0<s[1]<y1 if y is None else abs(s[1]-y)<gap*.25) and (s[3]<gap*.3 and s[2]>gap*.12 or s[2]>gap*.2 and s[3]<gap*.7 and s[4]<s[2]*s[3]*.7)]
        if not n: return x if y is not None else None
        s=min(n,key=lambda s:s[0]); x,y=s[0]+s[2],s[1]
        if s[3]>gap*.3: return x      # the hook at the end

def signs(ink,geo,full):
    """ink: the symbols without the staff lines; full: with them, circles are whole there"""
    known=digits(); n,lab,st,_=cv2.connectedComponentsWithStats((ink>0).astype(np.uint8)); st=st[1:]; barre=[]; rings=[]; sy=geo['systems']; gap=(sy[0]['lines'][4]-sy[0]['lines'][0])/4
    part=lambda k:(lab[st[k][1]:st[k][1]+st[k][3],st[k][0]:st[k][0]+st[k][2]]==k+1).astype(np.uint8)
    for k,(x,y,w,h,a) in enumerate(st):
        q=next((q for q,s in enumerate(sy) if y+h<s['lines'][0]),None)
        if q is not None and gap*1.2<h<gap*2 and gap*.9<w<gap*1.7:                  # C . 5
            m=part(k); 
            if m[h//3:-(h//3),:w//4].mean()<.35 or m[h//3:-(h//3),w//2:].mean()>.12 or m[:h//4].any(0).mean()<.4: continue
            dot=[s for s in st if -gap*.1<s[0]-x-w<gap*.4 and s[2]<gap*.45 and s[3]<gap*.45 and abs(s[1]+s[3]-y-h)<gap*.35]
            num=[j for j,s in enumerate(st) if gap*.1<s[0]-x-w<gap*1 and abs(s[3]-h)<gap*.35 and abs(s[1]-y)<gap*.35]
            if not dot or not num: continue
            s=st[num[0]]; d=read(part(num[0]),known,'123456789'); x1=dashes(st,s[0]+s[2]-3,y+h*.4,y+h*1.3,gap); barre.append(dict(sys=q,x=int(x),y=int(y+h/2),n=int(d[0]),end=int(x1 or s[0]+s[2]+gap*.5),dashed=bool(x1),sure=round(d[1],2),ahead=round(d[2],2)))
    # circles: a thin ring, whatever touches it
    g=[(full>0).astype(np.float32),(ink>0).astype(np.float32)]
    def look(Rs,least):
        hits=[]
        for R in Rs:
            z=R+int(gap*.12); Y,X=np.mgrid[-z:z+1,-z:z+1]; D=np.hypot(X,Y); on=(abs(D-R)<2.5).astype(np.float32); inn=((D<R-4)&(D>R-9)).astype(np.float32)
            v=np.maximum(*(cv2.filter2D(i,-1,on/on.sum())-cv2.filter2D(i,-1,inn/inn.sum())*.8 for i in g))
            while True:
                y,x=np.unravel_index(v.argmax(),v.shape)
                if v[y,x]<least: break
                hits.append((float(v[y,x]),x,y,R)); v[max(0,y-R):y+R,max(0,x-R):x+R]=-1
        return hits
    sure=look(range(int(gap*.55),int(gap*.75),2),.8); size=int(np.median([h[3] for h in sure])) if sure else 0
    for c,x,y,R in sorted(look((size-2,size,size+2),.5) if sure else [],reverse=True):      # all circles of a page are the same size
        if any(np.hypot(x-r['x'],y-r['y'])<gap for r in rings): continue
        r=R-6; Y,X=np.mgrid[-r:r+1,-r:r+1]; m=(ink[y-r:y+r+1,x-r:x+r+1]>0)&(np.hypot(X,Y)<r)
        nn,lb,ss,_=cv2.connectedComponentsWithStats(m.astype(np.uint8)); keep=[i for i in range(1,nn) if ss[i][4]>25]
        if not keep or not .1<m.mean()<.6: continue
        m=np.isin(lb,keep).astype(np.uint8); a,b=np.nonzero(m)
        if not R*.7<np.ptp(a)<R*1.75 or abs((a.min()+a.max())/2-r)>R*.3 or abs((b.min()+b.max())/2-r)>R*.3: continue
        d=read(m,known,'123456')
        if c<.68 and d[1]<.5: continue
        q=min(range(len(sy)),key=lambda q:abs((sy[q]['lines'][0]+sy[q]['lines'][4])/2-y))
        x1=dashes(st,x+R-3,y-R*.6,y+R*1.3,gap); rings.append(dict(sys=q,x=int(x),y=int(y),r=R,n=int(d[0]),end=int(x1) if x1 else None,ring=round(c,2),sure=round(d[1],2),ahead=round(d[2],2)))
    return sorted(barre,key=lambda b:(b['sys'],b['x'])),sorted(rings,key=lambda b:(b['sys'],b['x']))
def fingers(ink,looks,geo,skip,least=.66):
    """finger numbers 0-4 (looks: number -> the average look of that number on this page) wherever they stand, also when they touch something. skip: places (x, y, how far) that hold another kind of number"""
    gap=(geo['systems'][0]['lines'][4]-geo['systems'][0]['lines'][0])/4; f=.5; small=cv2.resize(ink.astype(np.float32),None,fx=f,fy=f,interpolation=cv2.INTER_AREA); hits=[]
    for n,m in looks.items():
        t=np.pad(cv2.resize(m.astype(np.float32),None,fx=f,fy=f,interpolation=cv2.INTER_AREA),3); v=cv2.matchTemplate(small,t,cv2.TM_CCOEFF_NORMED); h,w=t.shape
        for y,x in np.argwhere((v>least)&(v==cv2.dilate(v,np.ones((15,15))))): hits.append((float(v[y,x]),n,(x+w/2)/f,(y+h/2)/f))
    out=[]
    for c,n,x,y in sorted(hits,reverse=True):
        if any(abs(x-o['x'])<gap*.6 and abs(y-o['y'])<gap*.8 for o in out) or any(np.hypot(x-a,y-b)<d for a,b,d in skip): continue
        out.append(dict(n=n,x=x,y=y,sure=round(c,2)))
    return out
if __name__=='__main__':
    b,r=signs(cv2.imread(work('symbols.png'),0)<128,json.load(open(work('geometry.json'))),cv2.imread(work('ink.png'),0)<128); print(len(b),'barre'); [print(' ',v) for v in b]; print(len(r),'circled'); [print(' ',v) for v in r]
