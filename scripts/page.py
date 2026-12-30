"""Shared paths. Every script is called as: python scripts/<name>.py <score>"""
import hashlib,html,json,os,shutil,subprocess,sys,tempfile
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
def photo(out,zoom=1):
    """the photo as an array, also left at out; a book in small print is enlarged by zoom, so that its lines are as far apart as everywhere else"""
    import cv2
    subprocess.run(['sips','-s','format','jpeg','-s','formatOptions','95',str(SRC/PAGE['photo']),'--out',work(out)],check=True,stdout=subprocess.DEVNULL); im=cv2.imread(work(out))
    if zoom!=1: im=cv2.resize(im,None,fx=zoom,fy=zoom,interpolation=cv2.INTER_CUBIC); cv2.imwrite(work(out),im)
    return im
PIECE=PAGE.get('piece',PAGE['title'])           # pages of one piece share a player
DIST=TOP/'dist'/PIECE; DIST.mkdir(parents=True,exist_ok=True)
def old_syntax(f):
    """player.js rewritten for the browsers inside phone apps (Chrome 61); kept in build/ until it changes"""
    s=f.read_bytes(); to=ROOT/'build'/f'player-{hashlib.sha1(s).hexdigest()[:12]}.js'
    if not to.exists():
        t=Path(tempfile.mkdtemp(dir=to.parent))/'player.js'
        subprocess.run(['npx','--yes','esbuild@0.28.2',str(f),'--target=chrome61,es2017','--charset=utf8','--log-level=warning',f'--outfile={t}'],check=True); t.replace(to); t.parent.rmdir()
        for q in to.parent.glob('player-*.js'):
            if q!=to: q.unlink(missing_ok=True)
    return to
def copy_player():
    """the page, the player and the recorded notes this piece uses, next to the notes"""
    shutil.copyfile(old_syntax(ROOT/'player'/'player.js'),DIST/'player.js'); shutil.copyfile(ROOT/'player'/'style.css',DIST/'style.css')
    (DIST/f'{PIECE}.html').write_text((ROOT/'player'/'page.html').read_text().replace('{{title}}',html.escape(PIECE)).replace('{{scripts}}','\n'.join(f'<script src="./{n}.js"></script>' for n in ['player','guitar',*piece_pages()])))
    all_=(ROOT/'player'/'guitar.js').read_text()
    js=(DIST/'player.js').read_text()+all_+''.join((DIST/f'{n}.js').read_text() for n in piece_pages() if (DIST/f'{n}.js').exists())
    keys=json.loads(subprocess.run(['node','-'],input=js+'console.log(JSON.stringify(Score.used(Score.pages)))',stdout=subprocess.PIPE,check=True,text=True).stdout)
    head,*notes=all_.splitlines(True)         # one note a line
    (DIST/'guitar.js').write_text(head+''.join(q for q in notes if q.split('"')[1] in keys))
def piece_pages():
    """score folders of this piece, in playing order"""
    q=[(json.loads(f.read_text()),f.parent.name) for f in (ROOT/'scores').glob('*/page.json')]
    return [n for _,n in sorted((p.get('part',1),n) for p,n in q if p.get('piece',p['title'])==PIECE)]
HARM={12:12,7:19,19:19,5:24,4:28,9:28}      # harmonics: fret -> semitones above the open string
TAPPED={12:12,14:12,7:19,19:19,5:24,24:24,4:28,9:28,16:28}      # the same for a harmonic tapped over a held fret: frets between the two -> semitones above the held note
def above(k,f,at=0): return HARM[f] if k=='n' else f+12 if k=='r' else f+TAPPED[at-f] if k=='t' else f      # semitones above the open string: n = natural harmonic, r = harmonic of a stopped string (octave above it), t = tapped at fret `at` over the held fret
NOTE=r'(\D?)(\d)\.(\d+)(?:\.(\d+))?'          # prefix, string, fret, tapped fret
def bars_in(n):
    """how many bars a page has"""
    f=ROOT/'scores'/n/'bars.json'; return len(json.loads(f.read_text())) if f.exists() else len(json.loads((ROOT/'build'/n/'bars.json').read_text())['bars'])
