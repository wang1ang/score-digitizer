"""What does not belong to the page: its dark edge, scraps of the next page or a drawing, the shadow of the fold.
Told by where it is, not by what it looks like: it hangs on the edge of the picture, stands above the heading, or beside the staves."""
import cv2,numpy as np
def dirt(ink,LY,xL,XE,crop):
    """mask of the dirt in ink (staff lines already taken out). LY: line heights of each system, XE: right end of each, crop: x0,y0,x1,y1"""
    gap=(LY[0][4]-LY[0][0])/4; xR=max(XE); x0,y0,x1,y1=crop; H,W=ink.shape; x1=min(x1,W); y1=min(y1,H)
    n,l,s,_=cv2.connectedComponentsWithStats(ink,connectivity=8); X,Y,w,h=s[:,:4].T; X2=X+w; Y2=Y+h
    music=np.zeros(n,bool); row=music.copy(); bracket=music.copy()
    for L,e in zip(LY,XE):
        music|=(X2>xL+gap)&(X<e-gap)&(Y2>L[0]-4*gap)&(Y<L[10]+gap)|(X>=e-gap)&(X2<e+gap*.4)&(Y2>L[0])&(Y<L[10])      # reaches into a system, or is its last bar line
        row|=(Y2>L[0]+3)&(Y<L[10]-3); bracket|=(X<xL-gap*.5)&(X2>x0+3)&(Y<L[5]+gap)&(Y2>L[10]-gap)
    music|=row&(abs(X-xL)<gap*.4)&(w<gap*.6)              # the line the staves begin with
    music[0]=row[0]=bracket[0]=False                     # 0 is the paper
    # words: signs of one height side by side. They may touch the edge, and a heading at the side of the page has nothing above it
    c=[i for i in range(1,n) if not music[i] and gap*1.1<h[i]<gap*2.4 and w[i]<gap*2.6]; word=np.zeros(n,bool)
    for i in c:
        for j in c:
            if i!=j and abs(Y[i]-Y[j])<gap*.4 and abs(Y2[i]-Y2[j])<gap*.4 and -gap<X[j]-X2[i]<gap*1.5: word[[i,j]]=True
    while True:                                          # and what stands in the same line: the ring around a number
        new=[j for j in range(1,n) if not music[j] and not word[j] and gap*.3<h[j]<gap*2.6 and w[j]<gap*2.6 and any(min(Y2[i],Y2[j])-max(Y[i],Y[j])>.7*min(h[i],h[j]) and max(X[i],X[j])-min(X2[i],X2[j])<gap*.8 for i in np.flatnonzero(word))]
        if not new: break
        word[new]=True
    bad=~music&~word&((Y<=y0+gap/2)|(Y2>=y1-2)|(X<=x0+2)|(X2>=x1-2)); bad[0]=False      # on the edge, and what lies close to that
    def grow():
        while True:
            new=[i for i in np.unique(l[cv2.dilate(bad[l].astype(np.uint8),np.ones((2*int(gap*1.5)+1,)*2,np.uint8))>0]) if i and not(music[i] or word[i] or bracket[i] or bad[i])]
            if not new: break
            bad[new]=True
    grow()
    top=[i for i in np.flatnonzero(word) if Y2[i]<LY[0][0]-4*gap]
    if top:
        i=min(top,key=lambda i:Y[i]); a,b,t,u=X[i],X2[i],Y[i],Y2[i]; head={i}
        while True:
            new=[j for j in range(1,n) if j not in head and not bad[j] and Y[j]<u and Y2[j]>t and h[j]<gap*3 and X[j]<b+gap*2.5 and X2[j]>a-gap*2.5]
            if not new: break
            head|=set(new); a=min(a,*X[new]); b=max(b,*X2[new])
        alike=[j for j in range(1,n) if j not in head and not music[j] and not bad[j] and any(h[i]>gap*1.1 and abs(Y2[i]-Y2[j])<gap*.25 and abs(h[i]-h[j])<gap*.2 for i in head)]
        if len(alike)>1: pass                            # more letters of the same height further along: a row of chord names
        elif a<xL+gap*2 or b>xR-gap*2:                   # at the side: a heading; in the middle it would be the lines under a title
            z=(Y<u)&~music; z[list(head)]=False; z[0]=False; bad|=z
    d,lw,sw,_=cv2.connectedComponentsWithStats(cv2.dilate(ink,np.ones((1,2*int(gap*.6)+1),np.uint8)),connectivity=8); own=np.zeros(n,int); q=ink>0; own[l[q]]=lw[q]; p=int(gap*.6)      # letters of one word hold together
    out=(sw[own,0]+p>xR+3)|(sw[own,0]+sw[own,2]-p<xL-gap)|(X>xR-gap*1.2)&(h>gap*1.5)&(h>2*w)&(~row|(X2>xR+gap*.6))      # wholly beside the staves, or an upright stroke at their end
    out[0]=False; bad|=out&~music&~bracket
    B=np.flatnonzero(bracket); E=int(np.median(X[B])) if len(B) else 0; bad[B]|=X[B]<E-gap*.3      # brackets stand one below the other
    grow(); m=bad[l]
    for i in B[bad[B]]:                                  # dirt stuck to a bracket: what is left of the others goes
        for L in LY:
            if Y[i]<L[5]+gap and Y2[i]>L[10]-gap: r=slice(int(L[5]-gap*.8),int(L[10]+gap*.8)); m[r,E-3:int(xL)]&=l[r,E-3:int(xL)]!=i
    return m
