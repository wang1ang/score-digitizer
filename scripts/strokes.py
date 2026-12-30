"""Strokes over muted strings (frailing) -> the "0 n" lines of player/guitar.js, by the strings they go over. Only needed once:
python scripts/strokes.py <570837.mp3> <81403.mp3> <353605.mp3>
All are recordings of a real guitar, CC0. High strings (1-8): percussive strums, https://freesound.org/s/570837/.
Low strings (9-12): https://freesound.org/s/81403/ (bsumusictech, three of them) and https://freesound.org/s/353605/ (chiller345).
The bit of pitch left under the left hand is added by the player (MUTE). Strokes made from noise were tried: they sound like a snare."""
import base64,json,subprocess,sys
from pathlib import Path
import numpy as np
SR=48000; f=Path(__file__).parent.parent/'player'/'guitar.js'
HIGH=[2.407,.812,7.207,11.987,7.817,11.007,2.997,11.207]      # where the strokes are (s)
LOW=[(0,5.45,5.95),(0,7.4,7.9),(0,9.65,10.2),(1,0,.3)]      # file, from, to (s)
HZ=[100,200,400,800,1600,3200,6400,12800]; WANT=[-8,0,2,1,-6,-8,-11,-17]      # low strings, dB by octave: dull below, a soft rustle above
def load(f): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar',str(SR),'-f','f32le','-'],stdout=-1,check=True).stdout,np.float32).astype(float)
def loud(y): # as the ear weighs it (A)
    hz=np.fft.rfftfreq(len(y),1/SR); q=hz**2; A=1.585*(12194**2*q*q/((q+20.6**2)*np.sqrt((q+107.7**2)*(q+737.9**2))*(q+12194**2)+1e-9)); return np.sqrt((np.fft.irfft(np.fft.rfft(y)*A,len(y))**2).sum()/SR)
def high(x,at):
    i=int(at*SR); d=np.convolve(np.diff(x[i-600:i+700],prepend=0)**2,np.ones(96),'same'); i+=np.flatnonzero(d>d.max()*.2)[0]-600      # the stroke itself, not the hand landing 20 ms before it
    x=x[i-72:i+int(.2*SR)]; n=2*len(x); hz=np.fft.rfftfreq(n,1/SR); F=np.fft.rfft(x,n)/np.sqrt(1+(180/np.maximum(hz,1))**4)
    y=np.fft.irfft(F*10**(-5*np.clip(np.log2(np.maximum(hz,1)/3000),0,1.5)/20))[:int(.13*SR)]      # a little softer on top, and short
    t=np.arange(len(y))/SR; y*=np.where(t<.028,1,np.exp(-(t-.028)/.016)); y[:48]*=np.linspace(0,1,48); y[-480:]*=np.linspace(1,0,480); return y*.018/loud(y)
def low(x):
    e=np.sqrt(np.convolve(np.diff(x,prepend=0)**2,np.ones(480)/480,'same'))      # its fullest moment is the stroke
    x=x[max(0,e.argmax()-int(.022*SR)):][:int(.15*SR)]; n=1<<14; F=np.fft.rfft(x,n); hz=np.fft.rfftfreq(n,1/SR); P=abs(F)**2
    g=np.array(WANT)-[10*np.log10(P[(hz>=h/2**.5)&(hz<h*2**.5)].sum()+1e-12) for h in HZ]; g=np.clip(g-np.median(g),-14,14)
    y=np.fft.irfft(F*10**(np.interp(np.log2(np.maximum(hz,20)),np.log2(HZ),g)/20)/(1+(70/np.maximum(hz,1))**4))[:len(x)]
    t=np.arange(len(y))/SR; y*=np.minimum(1,t/.006)*np.where(t<.045,1,np.exp(-(t-.045)/.028)); y[-480:]*=np.linspace(1,0,480)
    return y*.226/np.sqrt((y[:int(.06*SR)]**2).mean())
top,*deep=[load(q) for q in sys.argv[1:4]]; out=[]
for i,y in enumerate([high(top,a) for a in HIGH]+[low(deep[k][int(a*SR):int(b*SR)]) for k,a,b in LOW],1):
    print(i,'peak',round(float(abs(y).max()),2))
    mp3=subprocess.run(['ffmpeg','-v','error','-f','f32le','-ar',str(SR),'-ac','1','-i','-','-c:a','libmp3lame','-b:a','128k','-f','mp3','-'],input=np.clip(y,-1,1).astype(np.float32).tobytes(),stdout=-1,check=True).stdout
    out.append(f'Score.sounds({json.dumps({f"0 {i}":base64.b64encode(mp3).decode()})})\n')
f.write_text(''.join([q for q in f.read_text().splitlines(1) if '{"0 ' not in q]+out))
