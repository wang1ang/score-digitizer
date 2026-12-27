"""Shared paths. Every script is called as: python scripts/<name>.py <score>"""
import json,os,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
if len(sys.argv)<2: sys.exit('usage: python '+sys.argv[0]+' <score folder name under scores/>')
NAME=sys.argv[1]
TOP=Path(os.environ.get('SCORE_OUT',ROOT))     # regress.py builds in a folder of its own, finished pages stay untouched
SRC=ROOT/'scores'/NAME
WORK=TOP/'build'/NAME          # intermediate files
OUT=WORK/'out'                  # svg / mid of this page
OUT.mkdir(parents=True,exist_ok=True)
PAGE=json.loads((SRC/'page.json').read_text())
BARS=json.loads((SRC/'bars.json').read_text()) if (SRC/'bars.json').exists() else None      # hand-checked notes, optional
work=lambda f:str(WORK/f)
PIECE=PAGE.get('piece',PAGE['title'])           # pages of one piece share a player
DIST=TOP/'dist'/PIECE; DIST.mkdir(parents=True,exist_ok=True)
def copy_player():
    """the player and its sounds, next to the pages"""
    for f in('player.js','guitar.js'): shutil.copyfile(ROOT/'player'/f,DIST/f)
def piece_pages():
    """score folders of this piece, in playing order"""
    q=[(json.loads(f.read_text()),f.parent.name) for f in (ROOT/'scores').glob('*/page.json')]
    return [n for _,n in sorted((p.get('part',1),n) for p,n in q if p.get('piece',p['title'])==PIECE)]
HARM={12:12,7:19,5:24,4:28,9:28}      # harmonics: fret -> semitones above the open string
def above(k,f): return HARM[f] if k=='n' else f+12 if k=='r' else f      # semitones above the open string: n = natural harmonic, r = harmonic of a stopped string (octave above it)
