// Ray-marched fair-weather cloud. Arguments: file, sun azimuth and height in degrees, gold (0 blue noon, 1 golden and against the light). Writes a linear float panorama: 360 degrees wide, elevation -6..90 degrees.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define N 128
static float V[N][N][N]; typedef struct{float x,y,z;}v3;
static float nz(float x,float y,float z){int i=(int)floorf(x),j=(int)floorf(y),k=(int)floorf(z);float a=x-i,b=y-j,c=z-k;a=a*a*(3-2*a);b=b*b*(3-2*b);c=c*c*(3-2*c);
#define G(p,q,r) V[(i+p)&127][(j+q)&127][(k+r)&127]
 return ((G(0,0,0)*(1-a)+G(1,0,0)*a)*(1-b)+(G(0,1,0)*(1-a)+G(1,1,0)*a)*b)*(1-c)+((G(0,0,1)*(1-a)+G(1,0,1)*a)*(1-b)+(G(0,1,1)*(1-a)+G(1,1,1)*a)*b)*c;}
static float fb(float x,float y,float z,int o){float s=0,a=.5,n=0;for(int i=0;i<o;i++){s+=a*nz(x,y,z);n+=a;a*=.5;x*=2.03f;y*=2.07f;z*=2.01f;x+=17;z+=9;}return s/n;}
static float bill(float x,float y,float z,int o){float s=0,a=.5,n=0;for(int i=0;i<o;i++){float q=fabsf(2*nz(x,y,z)-1);s+=a*(1-q)*(1-q);n+=a;a*=.56f;x*=2.17f;y*=2.23f;z*=2.13f;x+=11;y+=5;}return s/n;}
static float COV=.632f,cR=1,sR=0,DET=.20f; static float dens(float X,float y,float Z,int o){float x=X*cR-Z*sR,z=X*sR+Z*cR;float h=(y-1.1f)/2.3f;if(h<0||h>1)return 0;float cov=fb(x*.21f+3,0.5f,z*.21f+8,3);float prof=fminf(1,h*7)*fminf(1,(1-h)*2.2f)*(1-.55f*h);float d=fb(x*.80f,y*.95f,z*.80f,o>3?3:o)*.62f+cov*.62f-COV-.23f*(1-prof);if(d<=-.004f)return 0;if(o>3){float e=bill(x*2.6f+y*.4f,y*2.9f,z*2.6f,o);d-=DET*(e-.12f)*(1-fminf(1,d*4.f))+.006f;}else d-=DET*.16f;return d>0?fminf(1,d*13.f):0;}
int main(int c,char**v){int W=c>7?atoi(v[7]):3072,H=W*3/8;unsigned s=9;for(int i=0;i<N*N*N;i++){s=s*1664525u+1013904223u;((float*)V)[i]=(s>>8)/16777216.f;}
 float*o=malloc(W*H*12);float A=atof(v[2])*.01745329f,E=atof(v[3])*.01745329f,gold=atof(v[4]),rot=atof(v[5])*.01745329f,lx=sinf(A)*cosf(E),ly=sinf(E),lz=-cosf(A)*cosf(E);
#define MX(a,b) ((a)+((b)-(a))*gold)
 cR=cosf(rot);sR=sinf(rot);COV=atof(v[6]); float hr=MX(.60f,1.02f),hg=MX(.80f,.90f),hb=MX(.98f,.76f);
 #pragma omp parallel for schedule(dynamic,4)
 for(int j=0;j<H;j++)for(int i=0;i<W;i++){float w=(i+.5f)/W*2-1,az=3.14159265f*.35f*w/(1-fabsf(w)*.65f),q0=1-(j+.5f)/H,el=((q0<.72f?q0*.42f/.72f:.42f+(q0-.72f)*.58f/.28f)*96-6)*.01745329f, /* finer near straight ahead and near the horizon; sky() in the page undoes it */ce=cosf(el);float dx=sinf(az)*ce,dy=sinf(el),dz=-cosf(az)*ce;float mu=dx*lx+dy*ly+dz*lz,e=fmaxf(0,dy);
  float hz=expf(-e*MX(7.5f,6.0f));float r=MX(.058f,.070f)*(1-hz)+hr*hz,g=MX(.200f,.230f)*(1-hz)+hg*hz,b=MX(.570f,.560f)*(1-hz)+hb*hz;float m=powf(fmaxf(0,mu),6)*.30f+powf(fmaxf(0,mu),40)*.55f+powf(fmaxf(0,mu),400)*2.2f;r+=m*1.10f;g+=m*MX(.95f,.86f);b+=m*MX(.74f,.50f);
  float T=1,R=0,Gc=0,B=0;if(dy>.012f){float t0=1.1f/dy,t1=fminf(3.4f/dy,46);if(t0<44){float fine=fmaxf(.020f,(t1-t0)/150),big=fine*5,t=t0+big*nz(i*.73f+j*.31f,j*.77f,i*.11f),st=fine;int in=0;while(t<t1&&T>.010f){float x=dx*t,y=dy*t,z=dz*t;if(!in){if(dens(x,y,z,3)<=0&&dens(x+dx*fine*2,y+dy*fine*2,z+dz*fine*2,3)<=0){t+=big;continue;}t-=big*.8f;in=14;continue;}float d=dens(x,y,z,6);t+=st;if(d<=0){in--;continue;}in=14;float L=0;for(int q=1;q<7;q++){float u=q*q*.030f+.018f;L+=dens(x+lx*u,y+ly*u,z+lz*u,q<3?5:3)*(.030f*(2*q-1)+.012f);}
    float be=expf(-L*11.f)*1.08f+.26f*expf(-L*2.0f);float ph=.55f+.9f*powf(fmaxf(0,mu),5)+.35f*powf(fmaxf(0,mu),24);float h=(y-1.1f)/2.3f;float amb=.20f+.44f*h;float a=1-expf(-d*st*9.5f);float cr=be*ph*MX(2.45f,2.5f)+amb*MX(.60f,.66f),cg=be*ph*MX(2.28f,1.95f)+amb*MX(.76f,.66f),cb=be*ph*MX(2.02f,1.45f)+amb*MX(1.02f,.94f);
    float ae=1-expf(-t*.052f);cr=cr*(1-ae)+hr*1.06f*ae;cg=cg*(1-ae)+hg*1.04f*ae;cb=cb*(1-ae)+hb*ae;R+=T*a*cr;Gc+=T*a*cg;B+=T*a*cb;T*=1-a;}}}
  float*p=o+(j*W+i)*3;p[0]=r*T+R;p[1]=g*T+Gc;p[2]=b*T+B;}
 FILE*f=fopen(v[1],"wb");fwrite(o,4,W*H*3,f);fclose(f);return 0;}
