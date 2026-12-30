"""Which string and fret for every note of a page that has only a staff.
Printed signs are binding: circled string numbers, finger numbers (0 = open string), barre signs C.n. What is left open is settled
by the least effort over the whole piece: small stretches, few moves of the hand, no string taken away from a note that still sounds."""
import itertools
SPAN=4                     # frets under the hand without stretching: finger 1 at the hand's fret, finger 4 three higher
W=dict(move=1.0,shift=.6,stretch=3.0,finger=4.0,barre=6.0,high=.12,cut=5.0,same=.5,open=-.5,treble=.7,under=1.5,slur=3.0)

def places(n,O,top=19):
    """all (string, fret) for a note dict(p=midi, finger, string)"""
    r=[(s,n['p']-o) for s,o in enumerate(O,1) if 0<=n['p']-o<=top]
    if n.get('string'): r=[v for v in r if v[0]==n['string']] or r
    if n.get('finger')==0: r=[v for v in r if v[1]==0] or r
    elif n.get('finger'): r=[v for v in r if v[1]>0] or r
    return r

def shapes(c,O):
    """all ways to hold one column: list of ((string,fret) per note, hand, cost)"""
    ns=c['notes']; out=[]; B=c.get('barre')
    for v in itertools.product(*(places(n,O) for n in ns)):
        if len({s for (s,f),n in zip(v,ns) if not n.get('grace')})<sum(not n.get('grace') for n in ns): continue       # one string, one note
        fr=[f for s,f in v if f]
        for hand in range(max(1,min(fr,default=1)-3),min(fr,default=12)+1) if not B else (B,):
            k=sum(0 if n.get('finger')==0 else W['open'] if s>3 else W['treble']+(W['under'] if B else 0) for (s,f),n in zip(v,ns) if f==0)+W['high']*hand
            if c.get('on') and any(not n.get('grace') and (not c['on'][1] or n['stem']&c['on'][1]) for n in ns) and c['on'][0] not in [s for s,_ in v]: k+=W['slur']*2      # under the dashed line of a string number
            for (s,f),n in zip(v,ns):
                if not f: continue
                k+=W['stretch']*max(0,f-hand-SPAN+(0 if n.get('grace') else 1))+W['barre']*max(0,hand-f)
                if n.get('finger'): k+=W['finger']*max(0,abs(f-hand-(n['finger']-1))-.5)      # finger n sits n-1 frets above the hand, give or take
            out.append((v,hand,k))
    return out

def solve(cols,O,keep=60):
    """cols: dict(t, notes=[dict(p,d,finger,string,grace,slur)], barre). Returns the (string, fret) of every note."""
    beam=[(0,None,{},None,())]              # cost, hand, string -> (end, fret), last column, choices
    for c in cols:
        t=c['t']; new={}
        S=sorted(shapes(c,O),key=lambda s:s[2])[:120]
        if not S:                  # more notes than strings, or out of reach: read wrongly
            print('  CHECK no way to play',[n.get('n',n['p']) for n in c['notes']],'bar',c.get('bar',0)+1); v=tuple((places(n,O) or [(1,0)])[0] for n in c['notes']); beam=[(k,h,b,v,p+(v,)) for k,h,b,_,p in beam]; continue
        for cost,hand,busy,last,path in beam:
            for v,h,k in S:
                a=cost+k
                if hand and any(f for s,f in v): a+=W['move']*(h!=hand)+W['shift']*abs(h-hand)
                elif hand: h=hand
                for (s,f),n in zip(v,c['notes']):
                    e=busy.get(s)
                    if e and e[0]>t+1e-6 and e[1]!=f: a+=W['cut']*min(2,e[0]-t)       # the string is still sounding
                gr=[s for (s,f),n in zip(v,c['notes']) if n.get('grace')]
                if gr: a+=W['slur']*(len({s for s in gr if s not in {s for (s,f),n in zip(v,c['notes']) if not n.get('grace')}})+(any(f==0 for (s,f),n in zip(v,c['notes']) if n.get('grace'))))      # grace notes are slurred: on the string of the note they lead to
                for s,(e,f) in busy.items():
                    if e>t+1e-6 and f and not any(q==s for q,_ in v): a+=W['stretch']*(max(0,f-h-SPAN+1)+max(0,h-f))      # a held note keeps a finger
                if a>beam[0][0]+60: continue
                b={s:e for s,e in busy.items() if e[0]>t+1e-6}
                for (s,f),n in zip(v,c['notes']):
                    if not n.get('grace'): b[s]=(t+n.get('d',1),f)
                key=(h,tuple(sorted(b.items())),v)
                if key not in new or new[key][0]>a: new[key]=(a,h,b,v,path+(v,))
        beam=sorted(new.values(),key=lambda s:s[0])[:keep]
    return beam[0][4]
