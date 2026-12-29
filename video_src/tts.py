import json,sys,soundfile as sf,numpy as np,os
from kokoro_onnx import Kokoro
from script import V
os.makedirs("audio",exist_ok=True); D=os.environ.get("KOKORO_DIR",".")+"/"
k=Kokoro(D+"kokoro-v1.0.onnx",D+"voices-v1.0.bin"); L={}
for n,t in V.items():
    x,sr=k.create(t.replace("JEPA","Jeppa").replace("Qwen","Quen"),voice="am_michael",speed=1.5,lang="en-us"); sf.write(f"audio/{n}.wav",x,sr); L[n]=round(len(x)/sr,2)
json.dump(L,open("audio/len.json","w")); print(L); print("total",sum(L.values()),"words",sum(len(t.split()) for t in V.values()))
