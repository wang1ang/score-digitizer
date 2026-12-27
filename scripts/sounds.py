"""Recorded guitar notes -> player/guitar.js (one mp3 per semitone, even loudness). Only needed once:
python scripts/sounds.py <folder with D2.wav ... D5.wav>
Recordings: tonejs-instruments, guitar-acoustic, by Nicholaus Brosowsky, CC BY 3.0, https://github.com/nbrosowsky/tonejs-instruments"""
import base64,json,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
SR=44100; N=dict(C=0,Cs=1,D=2,Ds=3,E=4,F=5,Fs=6,G=7,Gs=8,A=9,As=10,B=11)
SKIP={45}                                     # A2 dies away much sooner than its neighbours: the player bends A#2 instead
def one(f):
    m=N[f.stem[:-1]]+12*(int(f.stem[-1])+1)
    x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],stdout=-1,check=True).stdout,np.float32)
    on=np.flatnonzero(abs(x)>abs(x).max()*.1)[0]; x=x[max(0,on-int(.006*SR)):][:7*SR].copy()
    x*=.11/np.sqrt((x[:SR//2]**2).mean())                                # every note equally loud
    n=min(len(x),2*SR); x[-n:]*=np.cos(np.linspace(0,np.pi/2,n)); x[:100]*=np.linspace(0,1,100)
    if abs(x).max()>1: print('  loud peak',f.stem,round(float(abs(x).max()),2))
    mp3=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','1','-i','-','-c:a','libmp3lame','-b:a','96k','-f','mp3','-'],input=x.tobytes(),stdout=-1,check=True).stdout
    return m,base64.b64encode(mp3).decode()
with ThreadPoolExecutor(4) as p: S={m:d for m,d in sorted(p.map(one,Path(sys.argv[1]).glob('*.wav'))) if m not in SKIP}
f=Path(__file__).parent.parent/'player'/'guitar.js'
f.write_text('/* Acoustic guitar recordings from tonejs-instruments by Nicholaus Brosowsky, CC BY 3.0 (creativecommons.org/licenses/by/3.0), trimmed and levelled.\n   https://github.com/nbrosowsky/tonejs-instruments */\nScore.sounds('+json.dumps(S)+')\n'); print(len(S),'notes',f.stat().st_size//1024,'KB')
