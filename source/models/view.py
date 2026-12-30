# Quick studio preview: view({name:(verts,tris,rgb or per-vertex rgb)}, file, cam=(dir), centre, size)
import bpy, mathutils, numpy as np
def view(objs,file,d=(-.7,.5,-1),c=(0,1,0),size=2.2,res=(700,700),spp=12,sun=(-.5,1,-.7)):
    bpy.ops.wm.read_factory_settings(use_empty=True); g=lambda p:np.stack([p[:,0],-p[:,2],p[:,1]],1); col=bpy.context.collection
    for n,(v,t,k) in objs.items():
        m=bpy.data.meshes.new(n); m.from_pydata(g(np.asarray(v)).tolist(),[],np.asarray(t).tolist()); m.shade_smooth(); o=bpy.data.objects.new(n,m); col.objects.link(o); mt=bpy.data.materials.new(n); mt.use_nodes=True; b=mt.node_tree.nodes['Principled BSDF']; b.inputs['Roughness'].default_value=.6; k=np.asarray(k,float)
        if k.ndim==1: b.inputs['Base Color'].default_value=(*(k**2.2),1)
        else:
            a=m.color_attributes.new('c','FLOAT_COLOR','POINT'); a.data.foreach_set('color',np.c_[k[:,:3]**2.2,np.ones(len(k))].ravel()); at=mt.node_tree.nodes.new('ShaderNodeVertexColor'); at.layer_name='c'; mt.node_tree.links.new(at.outputs[0],b.inputs['Base Color'])
        m.materials.append(mt)
    sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=spp; sc.cycles.use_denoising=True; w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.32,.4,.5,1); sc.view_settings.view_transform='Standard'
    s=bpy.data.lights.new('s','SUN'); s.energy=3.4; s.angle=.05; so=bpy.data.objects.new('s',s); so.rotation_euler=mathutils.Vector((sun[0],-sun[2],sun[1])).to_track_quat('Z','Y').to_euler(); col.objects.link(so)
    cm=bpy.data.cameras.new('c'); cm.type='ORTHO'; cm.ortho_scale=size; co=bpy.data.objects.new('c',cm); col.objects.link(co); sc.camera=co; dd=mathutils.Vector((d[0],-d[2],d[1])).normalized(); co.location=mathutils.Vector((c[0],-c[2],c[1]))+dd*9; co.rotation_euler=dd.to_track_quat('Z','Y').to_euler(); sc.render.resolution_x,sc.render.resolution_y=res; sc.render.filepath=file; bpy.ops.render.render(write_still=True)
