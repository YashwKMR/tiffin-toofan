# renders both skies and stores sqrt(light/3.2)
import subprocess,numpy as np,cv2,os,tempfile
T=tempfile.mkdtemp()+'/'; subprocess.run('gcc -O3 -march=native -ffast-math -fopenmp sky2.c -o sky2 -lm'.split(),check=True)
W=6144;H=W*3//8;O='../../'
import sys
for n,a in(('sky','252 38 0 240 .650'),('sky2','70 36 0.22 320 .650')):
    if sys.argv[1:] and n not in sys.argv[1:]: continue
    subprocess.run(['./sky2',f'{T}{n}.f32',*a.split(),str(W)],check=True); s=np.fromfile(f'{T}{n}.f32',np.float32).reshape(H,W,3); i=np.sqrt(np.clip(s/3.2,0,1)); i=cv2.medianBlur(i,3); i=cv2.resize(i,(4096,1536),interpolation=cv2.INTER_AREA); h,w=i.shape[:2]; r=np.random.default_rng(1).normal(0,.6,(h,w,1)).astype(np.float32); cv2.imwrite(O+n+'.webp',np.clip(i*255+r+.5,0,255).astype(np.uint8)[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,87]); print(n,os.path.getsize(O+n+'.webp')//1024,'KB')
