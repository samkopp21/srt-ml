import json, numpy as np, subprocess, importlib.util
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
SR=48000
W=json.load(open('voice/warp.json')); total=W['total']
raw=subprocess.run(['ffmpeg','-loglevel','error','-i','voice/full.mp3','-f','f32le','-ac','1','-ar',str(SR),'-'],capture_output=True).stdout
v=np.frombuffer(raw,np.float32).astype(float)
N=int((total+0.5)*SR); voice=np.zeros(N)
for (a,b),at in zip(W['seg'],W['voice_at']):
    a0=max(0,a-0.06); b0=b+0.12
    clip=v[int(a0*SR):int(b0*SR)].copy()
    f=int(0.02*SR); clip[:f]*=np.linspace(0,1,f); clip[-f:]*=np.linspace(1,0,f)
    i=int((at-0.06)*SR); voice[i:i+len(clip)]+=clip[:N-i]
voice*=0.89/np.abs(voice).max()
# SFX on the new timeline
spec=importlib.util.spec_from_file_location('sfx','sfx.py'); sfx=importlib.util.module_from_spec(spec); spec.loader.exec_module(sfx)
K=np.array(W['knots']); kn=K[:,0]; ko=K[:,1]+np.arange(len(K))*1e-7
inv=lambda t: float(np.interp(t,ko,kn))
sfx.render(total+0.5,inv,'sfx_new.wav')
sr,s=wavfile.read('sfx_new.wav'); s=s.astype(float)/32767; s=s[:N] if len(s)>=N else np.pad(s,((0,N-len(s)),(0,0)))
# ducking: sfx -7 dB while voice speaks (smoothed envelope)
env=np.sqrt(np.convolve(voice**2,np.ones(int(0.05*SR))/int(0.05*SR),'same'))
act=(env>0.02).astype(float); k=int(0.25*SR); act=np.convolve(act,np.ones(k)/k,'same'); act=np.clip(act*1.5,0,1)
duck=1-0.55*act
mix=np.stack([voice,voice],1)*1.0 + s*duck[:,None]*0.65
mix*=0.95/np.abs(mix).max()
wavfile.write('mix.wav',SR,(mix*32767).astype(np.int16))
print('ok',total)
