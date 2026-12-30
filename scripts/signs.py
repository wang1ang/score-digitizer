"""Printed playing signs that the notes to be played say nothing about: slides, arrows, arpeggios. A list to look at, nothing is changed.
python scripts/signs.py <page>    (after recognize.py)"""
import json
from page import BARS,PAGE,NAME,work
FOUND=json.load(open(work('bars.json')))['bars']; B=BARS or FOUND; signs=json.load(open(work('signs.json'))); todo=[]
if len(B)!=len(FOUND): raise SystemExit(f'{NAME}: {len(FOUND)} bars found, {len(B)} in bars.json: signs cannot be placed, look at the photo')
for n,k,x in sorted(signs):
    b=B[n-1]; X=b['x']; t=b.get('t') or list(range(len(X))); way=b.get('strum','')
    left=[i for i,v in enumerate(X) if v<=x+3]; right=[i for i,v in enumerate(X) if v>x+3]; near=min(range(len(X)),key=lambda i:abs(X[i]-x))
    glides={float(v) for v in b.get('to',{})}|{-float(v) for v in b.get('from',{})}
    if k=='S':        # the finger glides: from the stroke before the sign, or into the one after it
        if not (left and float(t[left[-1]]) in glides or right and -float(t[right[0]]) in glides): todo.append((n,x,'slide: no "to" or "from"'))
    elif k in('up','down'):
        want='^A' if k=='up' else 'vV'
        if not way[near:near+1] or way[near] not in want: todo.append((n,x,f'arrow {k}: strum says {way[near:near+1] or "nothing"}'))
    elif k=='arpeggio' and not b.get('arpeggio') and not any(way[i:i+1] in('A','V') for i in (near,*right[:1])): todo.append((n,x,'arpeggio: not rolled'))
if any(set(b.get('strum','-'))-{'-'} for b in B):        # arrows are printed once and go on in the same rhythm
    for n,b in enumerate(B,1):
        for i,q in enumerate(b['tab']):
            c=[v for v in q.split() if v[0] not in'dlgxnt']
            if len(c)>3 and b.get('strum','')[i:i+1] in('','-') and not(b.get('arpeggio') and i==0): todo.append((n,b['x'][i],f'chord of {len(c)} strings with no direction'))
for n,x,s in todo: print(f'{NAME} bar {n} x {x}: {s}')
print(NAME,len(signs),'signs,',len(todo),'to look at')
