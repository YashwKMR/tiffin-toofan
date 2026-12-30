# ray-traced pictures of the game's own chai, vada pav and dabba, for the buttons
import bpy, mathutils, numpy as np, sys, time
from props import *; from bike import dabba
from PIL import Image
def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=int(sys.argv[1]) if len(sys.argv)>1 else 96; sc.cycles.use_denoising=True; sc.render.film_transparent=True; sc.cycles.film_transparent_glass=True; sc.cycles.film_transparent_roughness=.2; sc.cycles.max_bounces=14; sc.cycles.transmission_bounces=12; sc.view_settings.view_transform='AgX'; sc.view_settings.look='AgX - Medium High Contrast'; sc.view_settings.exposure=.55
    w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; nt=w.node_tree; bg=nt.nodes['Background']; tc=nt.nodes.new('ShaderNodeTexCoord'); sp=nt.nodes.new('ShaderNodeSeparateXYZ'); rp=nt.nodes.new('ShaderNodeValToRGB'); nt.links.new(tc.outputs['Generated'],sp.inputs[0]); nt.links.new(sp.outputs['Z'],rp.inputs[0]); nt.links.new(rp.outputs[0],bg.inputs[0]); e=rp.color_ramp.elements; e[0].position=.30; e[0].color=(.05,.045,.04,1); e[1].position=.75; e[1].color=(.62,.70,.80,1); m=rp.color_ramp.elements.new(.5); m.color=(.32,.30,.28,1); bg.inputs[1].default_value=.8
    for loc,en,sz,c in(((-2.2,-2.0,2.6),150,1.4,(1,.93,.82)),((2.4,1.6,1.9),190,.9,(1,.97,.92)),((1.8,-2.6,.9),40,1.6,(.8,.88,1))):
        l=bpy.data.lights.new('l','AREA'); l.energy=en; l.size=sz; l.color=c; o=bpy.data.objects.new('l',l); o.location=loc; o.rotation_euler=mathutils.Vector(loc).to_track_quat('Z','Y').to_euler(); bpy.context.collection.objects.link(o)
    return sc
SS=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
g=lambda p:np.stack([p[:,0],-p[:,2],p[:,1]],1)
def put(p,name='o',**k): # part with its own colour, roughness and metal per vertex, or overrides
    m=bpy.data.meshes.new(name); m.from_pydata(g(p['v']).tolist(),[],p['t'].tolist()); m.shade_smooth(); m.normals_split_custom_set_from_vertices(g(p['n']).tolist()); o=bpy.data.objects.new(name,m); bpy.context.collection.objects.link(o); mt=bpy.data.materials.new(name); mt.use_nodes=True; nt=mt.node_tree; b=nt.nodes['Principled BSDF']
    for nm,dat,sock in(('c',np.c_[p['c']**2.2,np.ones(len(p['v']))],'Base Color'),('r',np.c_[p['m'][:,[0,0,0]],np.ones(len(p['v']))],'Roughness'),('mt',np.c_[p['m'][:,[1,1,1]],np.ones(len(p['v']))],'Metallic')):
        a=m.color_attributes.new(nm,'FLOAT_COLOR','POINT'); a.data.foreach_set('color',dat.ravel()); at=nt.nodes.new('ShaderNodeVertexColor'); at.layer_name=nm; nt.links.new(at.outputs[0],b.inputs[sock])
    for s,v in k.items():
        s=s.replace('_',' '); [nt.links.remove(l) for l in b.inputs[s].links]; b.inputs[s].default_value=v
    m.materials.append(mt); return o
def shot(sc,file,d,c,size,res=384):
    cm=bpy.data.cameras.new('c'); cm.lens=85; co=bpy.data.objects.new('c',cm); bpy.context.collection.objects.link(co); sc.camera=co; dd=mathutils.Vector((d[0],-d[2],d[1])).normalized(); dist=size*85/36; co.location=mathutils.Vector((c[0],-c[2],c[1]))+dd*dist; co.rotation_euler=dd.to_track_quat('Z','Y').to_euler(); sc.render.resolution_x=sc.render.resolution_y=res; sc.render.filepath='/tmp/ic.png'; sc.render.image_settings.color_mode='RGBA'; bpy.ops.render.render(write_still=True); im=Image.open('/tmp/ic.png').convert('RGBA'); im.save(file); return im
K=10. # glass is modelled at 10x so the lights suit every icon
def chai_icon():
    sc=scene(); f=lambda r,a,k:r*(1+k*np.cos(a*12)); a=np.linspace(0,2*np.pi,144,endpoint=False)
    def turn(prof,c,flute=0,**kw): return grid(np.array([[[f(r,x,flute*min(1,max(0,(.074-y)/.01)) if r>.001 else 0)*np.cos(x)*K,y*K,f(r,x,flute*min(1,max(0,(.074-y)/.01)) if r>.001 else 0)*np.sin(x)*K] for x in a] for r,y in prof]),c,35,wrap=True,**kw)
    glass=turn([(0,0),(.0225,0),(.0242,.0015),(.0248,.004),(.0275,.040),(.0312,.080),(.0318,.0855),(.0310,.0868),(.0300,.0855),(.0290,.074),(.0262,.040),(.0236,.0095),(.0220,.0080),(0,.0080)],'#ffffff',.022,rough=.02)
    put(glass,'glass',Transmission_Weight=1.,IOR=1.47,Roughness=.015,Base_Color=(.97,1,.985,1))
    tea=turn([(0,.0078),(.0221,.0078),(.0238,.0095),(.0264,.040),(.0279,.0605),(.0268,.0612),(0,.0610)],'#8f5226',.0,rough=.18); y=tea['v'][:,1]/K; rr=np.hypot(tea['v'][:,0],tea['v'][:,2])/K; top=(y>.0600); tea['c']=np.where(top[:,None],hexc('#b9773f')+(hexc('#d9a873')-hexc('#b9773f'))*SS(.020,.0275,rr)[:,None],tea['c']); put(tea,'tea',Subsurface_Weight=.25,Subsurface_Radius=(.5,.22,.1),Coat_Weight=.3)
    return shot(sc,'ic_chai.png',(.0,.30,-1),(0,.0435*K,0),.103*K)
def soft(rx,ry,rz,e,c,lo,hi,n=72,m=40): # rounded-square roll, y from lo to hi of its half height
    a=np.linspace(0,2*np.pi,n,endpoint=False); q=lambda v:np.sign(v)*np.abs(v)**e; P=[]
    for t in np.linspace(lo,hi,m): r=np.sqrt(max(0,1-abs(t)**2.6)); P.append([[rx*r*q(np.cos(x)),ry*t,rz*r*q(np.sin(x))] for x in a])
    return grid(np.array(P),c,60,wrap=True)
def vada_icon():
    sc=scene(); crust=lambda o,f=1:o.update(v=o['v']+o['n']*((noise3(o['v'],9,3,2)-.5)*.010*f)[:,None])
    cream,gold,brown=hexc('#efcf9a'),hexc('#c07a2c'),hexc('#8a4a16')
    low=soft(.178,.075,.165,.62,'#efcf9a',-1,.45); crust(low); y=low['v'][:,1]; low['c']=cream*(1-.30*SS(-.02,-.075,y))[:,None]; low['m'][:,0]=.75; low['v'][:,1]+=.062
    topb=soft(.182,.115,.168,.62,'#c07a2c',-.18,1); crust(topb,1.4); y=topb['v'][:,1]; nn=noise3(topb['v'],14,3,8)[:,None]; topb['c']=cream+(gold-cream)*SS(.0,.055,y)[:,None]; topb['c']=topb['c']+(brown-topb['c'])*(SS(.055,.115,y)[:,None]*(.35+.55*nn)); topb['m'][:,0]=.34; topb['v']=topb['v']@np.array([[1,0,0],[0,np.cos(.10),np.sin(.10)],[0,-np.sin(.10),np.cos(.10)]]).T; topb['v'][:,1]+=.196
    v=ell(.176,.074,.166,'#d8941f',90,rough=.6); n1=noise3(v['v'],26,3,3); n2=noise3(v['v'],70,2,5); v['v']+=v['n']*((n1-.45)*.040+(n2-.5)*.012)[:,None]; nrm=np.zeros_like(v['v']); T=v['t']; fn=np.cross(v['v'][T[:,1]]-v['v'][T[:,0]],v['v'][T[:,2]]-v['v'][T[:,0]]); [np.add.at(nrm,T[:,k],fn) for k in range(3)]; v['n']=nrm/np.maximum(np.linalg.norm(nrm,axis=1,keepdims=True),1e-9); v['c']=hexc('#e0a128')*(.55+.75*n1[:,None]*(.6+.6*n2[:,None])); v['v'][:,1]+=.146
    g1=ell(.176,.016,.164,'#4f8a2a',60,rough=.35); g1['v']+=g1['n']*((noise3(g1['v'],22,2,9)-.45)*.030)[:,None]; g1['v'][:,1]+=.100; r1=ell(.166,.012,.154,'#b5371a',60,rough=.8); r1['v']+=r1['n']*((noise3(r1['v'],40,2,4)-.45)*.022)[:,None]; r1['v'][:,1]+=.196
    c=bez((-.095,.030,-.205),(-.02,.012,-.245),(.075,.020,-.235),(.145,.050,-.200),n=26); R=.0185*np.sin(np.linspace(.42,3.05,26))**.55; ch=tube(c,R,'#4e8f2c',22,rough=.28); st=tube(bez((-.095,.030,-.205),(-.118,.038,-.195),(-.140,.056,-.19),n=8),.006,'#7c9a44',10,rough=.5)
    cap=ell(.168,.014,.155,'#efcf9a',48,rough=.8); cap['v'][:,1]+=.090
    for q in(low,topb,cap): put(q,'bun',Subsurface_Weight=.10,Subsurface_Radius=(.05,.025,.012))
    put(v,'vada',Coat_Weight=.15); put(g1,'g',Coat_Weight=.4); put(r1,'r'); put(ch,'ch',Coat_Weight=.6); put(st,'st'); return shot(sc,'ic_vada.png',(-.30,.27,-1),(0,.137,0),.475)
def dabba_icon():
    sc=scene(); sc.world.node_tree.nodes['Background'].inputs[1].default_value=1.7
    for loc,en,sx,sy in(((-1.7,-2.2,.7),95,.5,2.4),((2.0,-1.9,.6),70,.35,2.4),((.2,-3.,1.9),40,1.6,.5)):
        l=bpy.data.lights.new('l','AREA'); l.shape='RECTANGLE'; l.energy=en; l.size=sx; l.size_y=sy; o=bpy.data.objects.new('l',l); o.location=loc; o.rotation_euler=(mathutils.Vector(loc)-mathutils.Vector((0,0,.13))).to_track_quat('Z','Y').to_euler(); bpy.context.collection.objects.link(o)
    st=dict(rough=.20,metal=1.); S='#d3d6da'; P=[(0,0),(.100,0),(.107,.006),(.108,.012),(.108,.070),(.110,.073),(.110,.079),(.108,.082),(.108,.142),(.110,.145),(.110,.151),(.108,.154),(.108,.205),(.112,.207),(.113,.214),(.113,.232),(.108,.241),(.080,.248),(.0,.252)]
    put(lathe(P,S,120,30,**st),'body',Roughness=.20); put(grid(np.array([[[.1086*np.cos(a),yy,.1086*np.sin(a)] for a in np.linspace(0,2*np.pi,120,endpoint=False)] for yy in(.088,.138)]),'#b3241b',60,wrap=True,rough=.35),'band',Coat_Weight=.5)
    for a in(.25,np.pi+.25): put(move(rbox(.012,.20,.026,.004,'#c9ccd1',2,**st),.118*np.cos(a),.125,.118*np.sin(a),rot=(0,-a,0)),'clip')
    put(tube(np.array([[.066*np.cos(t)*np.cos(.25),.248+.052*np.sin(t),.066*np.cos(t)*np.sin(.25)] for t in np.linspace(0,np.pi,40)]),.0058,'#c9ccd1',18,**st),'h'); return shot(sc,'ic_dabba.png',(-.10,.24,-1),(0,.150,0),.335)
if __name__=='__main__':
    t=time.time(); I=[chai_icon(),vada_icon(),dabba_icon()]; [im.resize((224,224),Image.LANCZOS).save('../../'+n+'.webp',quality=88,method=6) for n,im in zip(('chai','vada','dabba'),I)]; w=Image.new('RGBA',(1200,400),(24,22,20,255)); [w.alpha_composite(im,(400*i+8,8)) for i,im in enumerate(I)]; w.convert('RGB').save('h.png'); print('took',round(time.time()-t))
