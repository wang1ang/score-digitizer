"""Recorded guitar notes -> player/guitar.js (every string, every fret; one note a line). Only needed once:
python scripts/sounds.py <folder with the Vel02 wav files>
Recordings: Meta Steel Guitar 1.0.1, CC0, https://github.com/facebookincubator/Meta-open-sound"""
import base64,json,re,subprocess,sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
SR=48000; N=dict(C=0,Cs=1,D=2,Ds=3,E=4,F=5,Fs=6,G=7,Gs=8,A=9,As=10,B=11); STRING=dict(HighE=1,B=2,G=3,D=4,A=5,LowE=6)
def cents(x,m):
    """how far off pitch: the strongest of the first partials"""
    b=x[SR//10:][:SR]*np.hanning(SR); F=abs(np.fft.rfft(b,1<<19)); hz=np.arange(len(F))*SR/(1<<19); f=440*2**((m-69)/12); r=[]
    for h in(1,2,3): c=(hz>f*h*.96)&(hz<f*h*1.04); r.append((F[c].max(),1200*np.log2(hz[c][F[c].argmax()]/f/h)))
    return max(r)[1]
HIGH=71; TREBLE,LOUD=-20,-3; SOFT=.5      # string 1 from here up is too bright as recorded: share above 2.5 kHz, and loudness to the ear, dB; go only this part of the way there (all the way is too dark)
def softer(x):
    """less treble, towards TREBLE; then quieter, towards LOUD (never brighter or louder)"""
    n=SR//2; hz=np.fft.rfftfreq(n,1/SR); full=np.fft.rfftfreq(2*len(x),1/SR); db=lambda v:10*np.log10(v)
    P=abs(np.fft.rfft(x[:n]))**2; cut=lambda h,g:10**(-g/20*np.clip(np.log2(np.maximum(h,1)/1200)/np.log2(2500/1200),0,1))      # nothing below 1200 Hz, all of g from 2500 Hz up
    share=lambda g:(lambda Q:db(Q[hz>2500].sum()/Q.sum()))(P*cut(hz,g)**2)
    g=SOFT*next((g for g in np.arange(0,18,.5) if share(g)<=TREBLE),18)
    y=np.fft.irfft(np.fft.rfft(x,2*len(x))*cut(full,g))[:len(x)]; y*=.11/np.sqrt((y[:n]**2).mean())
    q=hz**2; ear=1.585*(12194**2*q*q/((q+20.6**2)*np.sqrt((q+107.7**2)*(q+737.9**2))*(q+12194**2)))**2; Q=abs(np.fft.rfft(y[:n]))**2      # A-weighting
    return y*10**(SOFT*min(0,LOUD-db((Q*ear).sum()/Q.sum()))/20)
def one(f):
    s,n,o=re.search(r'String(\w+?)_Vel02_([A-G]s?)(\d)_',f.name).groups(); m=N[n]+12*(int(o)+1)
    x=np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],stdout=-1,check=True).stdout,np.float32)
    on=np.flatnonzero(abs(x)>abs(x).max()*.1)[0]; x=x[max(0,on-int(.006*SR)):]
    x=np.interp(np.arange(0,len(x)-1,2**(-cents(x,m)/1200)),np.arange(len(x)),x)[:7*SR]      # in tune
    x*=.11/np.sqrt((x[:SR//2]**2).mean())                                # every note equally loud
    if STRING[s]==1 and m>=HIGH: x=softer(x)
    k=min(len(x),2*SR); x[-k:]*=np.cos(np.linspace(0,np.pi/2,k)); x[:100]*=np.linspace(0,1,100)
    if abs(x).max()>1: print('  loud peak',f.stem,round(float(abs(x).max()),2))
    mp3=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','1','-i','-','-c:a','libmp3lame','-b:a','96k','-f','mp3','-'],input=x.astype(np.float32).tobytes(),stdout=-1,check=True).stdout
    return (STRING[s],m),base64.b64encode(mp3).decode()
with ThreadPoolExecutor(6) as p: S=sorted(p.map(one,Path(sys.argv[1]).glob('*_Vel02_*.wav')))
f=Path(__file__).parent.parent/'player'/'guitar.js'
strokes=[q for q in f.read_text().splitlines(1) if '{"0 ' in q] if f.exists() else []      # made by strokes.py
f.write_text('/* Meta Steel Guitar, CC0, https://github.com/facebookincubator/Meta-open-sound : trimmed, tuned and levelled. "string midi" */\n'+''.join(f'Score.sounds({json.dumps({f"{s} {m}":d})})\n' for (s,m),d in S)+''.join(strokes)); print(len(S),'notes',f.stat().st_size//1024,'KB')
