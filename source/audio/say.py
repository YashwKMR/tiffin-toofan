# Voice lines: original text, spoken by Kokoro's stock Hindi voices (pip install kokoro-onnx soundfile).
# Needs kokoro-v1.0.fp16.onnx and voices-v1.0.bin from the kokoro-onnx releases page beside this file.
import numpy as np, soundfile as sf
from kokoro_onnx import Kokoro
k=Kokoro('kokoro-v1.0.fp16.onnx','voices-v1.0.bin')
L={ # name: (voice, speed, text)
 'paan':  ('hm_omega',1.06,'मुँह में पान, सड़क पे ध्यान!'),
 'paan2': ('hm_omega',1.06,'स्क्रीन लाल, बुरा हाल!'),
 'thoo':  ('hm_omega',1.0,'आक्थू!'),
 'chai':  ('hm_psi',1.0,'एक कटिंग!'),
 'dabba': ('hm_psi',1.1,'ए, डब्बा दे!'),
 'waah':  ('hm_omega',1.05,'वाह! कड़क!'),
 'bhook': ('hf_alpha',1.05,'भूख लगी है!'),
 'khana': ('hf_beta',1.05,'खाना आ गया!'),
 'arre':  ('hm_omega',1.15,'अरे! देख के चल!'),
 'ekbaj': ('hf_alpha',1.0,'एक बज गया!'),
}
for n,(v,s,t) in L.items():
    a,sr=k.create(t,voice=v,speed=s,lang='hi'); i=np.flatnonzero(np.abs(a)>.02); a=a[max(0,i[0]-600):i[-1]+1800]; sf.write(f'voice/{n}.wav',a,sr); print(n,round(len(a)/sr,2),'s')
