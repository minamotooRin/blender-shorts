"""Blender 公共工具：场景重置、渲染设置、numpy→点云/体积/图片、节点搭建、后期。"""
import bpy, numpy as np, time, os, math
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene; s.render.engine='CYCLES'; w=bpy.data.worlds.new('W'); s.world=w
    w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(0,0,0,1)
    return s
def device(s):
    """SHORTS_GPU=cpu 只用处理器；=gpu 必须用上显卡，用不上就报错退出，绝不悄悄退回处理器；其他情况有显卡就用。"""
    want=os.environ.get('SHORTS_GPU','auto'); s.cycles.device='CPU'
    if want in ('0','cpu'): return 'CPU'
    p=bpy.context.preferences.addons['cycles'].preferences; why=[]
    for t in os.environ.get('SHORTS_CYCLES','OPTIX,CUDA,HIP,METAL,ONEAPI').split(','):
        try: p.compute_device_type=t; p.get_devices()
        except Exception as e: why.append(f'{t}: {e}'); continue
        g=[d for d in p.devices if d.type==t]
        if g:
            for d in p.devices: d.use=d.type==t
            if p.has_active_device(): s.cycles.device='GPU'; return t
        why.append(f'{t}: 没有可用设备')
    if want=='gpu': raise SystemExit('指定了显卡，但 Cycles 找不到可用的显卡（'+'；'.join(why)+f'）。bpy {bpy.app.version_string}：5.2 起要求 NVIDIA 驱动 580 以上，驱动较旧请装 bpy<5.2')
    return 'CPU'
def setup(s,w=1920,h=960,spp=64,denoise=True,bounces=4,vol=0,transp=8,view='AgX',look='None',exposure=0,tile=None):
    r=s.render; r.resolution_x,r.resolution_y=w,h; r.resolution_percentage=100; c=s.cycles
    c.samples=spp; c.use_adaptive_sampling=True; c.adaptive_threshold=.02; c.use_denoising=denoise
    if denoise: c.denoiser='OPENIMAGEDENOISE'
    c.max_bounces=bounces; c.diffuse_bounces=min(bounces,3); c.glossy_bounces=bounces; c.transmission_bounces=bounces
    c.volume_bounces=vol; c.transparent_max_bounces=transp; c.caustics_reflective=False; c.caustics_refractive=False
    s.view_settings.view_transform=view; s.view_settings.look=look; s.view_settings.exposure=exposure
    r.image_settings.file_format='OPEN_EXR'; r.image_settings.color_depth='16'
    r.film_transparent=False; r.filter_size=1.5; return device(s)
def ortho(s,width,loc=(0,0,50),rot=(0,0,0),clip=1000):
    c=bpy.data.cameras.new('cam'); c.type='ORTHO'; c.ortho_scale=width; c.clip_end=clip; c.clip_start=.01
    o=bpy.data.objects.new('cam',c); o.location=loc; o.rotation_euler=rot; s.collection.objects.link(o); s.camera=o; return o
def render(s,path):
    s.render.filepath=path; t=time.time(); bpy.ops.render.render(write_still=True); dt=time.time()-t
    print(f'RENDER {os.path.basename(path)} {dt:.1f}s'); return dt
def exr(path):
    im=bpy.data.images.load(path); w,h=im.size; a=np.empty(w*h*4,np.float32); im.pixels.foreach_get(a)
    bpy.data.images.remove(im); return a.reshape(h,w,4)[::-1,:,:3].copy()
def link(s,o): s.collection.objects.link(o); return o
def points(s,pos,radius,name='pts',attrs=None,mat=None):
    pc=bpy.data.pointclouds.new(name); n=len(pos); pc.resize(n)
    pc.attributes['position'].data.foreach_set('vector',np.asarray(pos,np.float32).ravel())
    a=pc.attributes.get('radius') or pc.attributes.new('radius','FLOAT','POINT')
    a.data.foreach_set('value',np.broadcast_to(np.asarray(radius,np.float32),(n,)).copy())
    for k,v in (attrs or {}).items():
        v=np.asarray(v,np.float32)
        if v.ndim==1: pc.attributes.new(k,'FLOAT','POINT').data.foreach_set('value',v)
        else: pc.attributes.new(k,'FLOAT_VECTOR','POINT').data.foreach_set('vector',v.ravel())
    if mat: pc.materials.append(mat)
    return link(s,bpy.data.objects.new(name,pc))
def mesh(s,verts,faces,name='mesh',attrs=None,mat=None,smooth=True,uv=None):
    m=bpy.data.meshes.new(name); verts=np.asarray(verts,np.float32); faces=np.asarray(faces,np.int32)
    m.vertices.add(len(verts)); m.vertices.foreach_set('co',verts.ravel())
    k=faces.shape[1]; m.loops.add(faces.size); m.loops.foreach_set('vertex_index',faces.ravel())
    m.polygons.add(len(faces)); m.polygons.foreach_set('loop_start',np.arange(0,faces.size,k,dtype=np.int32))
    m.polygons.foreach_set('use_smooth',np.full(len(faces),smooth))
    for kk,v in (attrs or {}).items():
        v=np.asarray(v,np.float32)
        if v.ndim==1: m.attributes.new(kk,'FLOAT','POINT').data.foreach_set('value',v)
        else: m.attributes.new(kk,'FLOAT_VECTOR','POINT').data.foreach_set('vector',v.ravel())
    m.update(calc_edges=True); m.validate()
    if mat: m.materials.append(mat)
    return link(s,bpy.data.objects.new(name,m))
def grid_faces(ny,nx,wrap_x=False):
    i=np.arange(ny*nx).reshape(ny,nx)
    if wrap_x: i=np.concatenate([i,i[:,:1]],1)
    return np.stack([i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]],-1).reshape(-1,4)
def heightmesh(s,Z,wx,wy,name='hf',attrs=None,mat=None):
    ny,nx=Z.shape; x=np.linspace(-wx/2,wx/2,nx); y=np.linspace(-wy/2,wy/2,ny); X,Y=np.meshgrid(x,y)
    v=np.stack([X,Y,Z],-1).reshape(-1,3)
    return mesh(s,v,grid_faces(ny,nx),name,{k:a.reshape(-1) if a.ndim==2 else a.reshape(-1,3) for k,a in (attrs or {}).items()},mat)
def image(name,arr,path=None,cs='Non-Color'):
    arr=np.asarray(arr,np.float32); 
    if arr.ndim==2: arr=np.repeat(arr[...,None],3,-1)
    h,w=arr.shape[:2]; im=bpy.data.images.new(name,w,h,alpha=False,float_buffer=True); im.colorspace_settings.name=cs
    im.pixels.foreach_set(np.concatenate([arr[...,:3],np.ones((h,w,1),np.float32)],-1).ravel()); im.update(); im.pack(); return im
class N:
    """极简节点搭建器: n=N(tree); a=n('ShaderNodeTexNoise',Scale=3); n.link(a,'Fac',b,'Strength')"""
    def __init__(s,tree,clear=True):
        s.t=tree
        if clear: tree.nodes.clear()
    def __call__(s,typ,_p=None,**kw):
        nd=s.t.nodes.new(typ)
        for k,v in (_p or {}).items(): setattr(nd,k,v)
        for k,v in kw.items(): s.set(nd,k.replace('_',' '),v)
        return nd
    def sock(s,col,k):
        if isinstance(k,int): return col[k]
        for x in col:
            if (x.name==k or x.identifier==k) and x.enabled: return x
        raise KeyError(k+str([x.name for x in col]))
    def set(s,nd,k,v):
        so=s.sock(nd.inputs,k)
        if hasattr(v,'bl_rna') and hasattr(v,'is_linked'): s.t.links.new(v,so)
        elif isinstance(v,bpy.types.Node): s.t.links.new(v.outputs[0],so)
        else: so.default_value=v
    def o(s,nd,k=0): return s.sock(nd.outputs,k)
    def m(s,op,a,b=None,c=None,clamp=False):
        nd=s.t.nodes.new('ShaderNodeMath'); nd.operation=op; nd.use_clamp=clamp
        for i,v in enumerate((a,b,c)):
            if v is not None: s.set(nd,i,v)
        return nd.outputs[0]
    def attr(s,name,out='Fac'):
        nd=s.t.nodes.new('ShaderNodeAttribute'); nd.attribute_name=name; return s.sock(nd.outputs,out)
    def ramp(s,fac,stops,interp='LINEAR'):
        nd=s.t.nodes.new('ShaderNodeValToRGB'); s.set(nd,'Fac',fac); e=nd.color_ramp; e.interpolation=interp
        while len(e.elements)<len(stops): e.elements.new(.5)
        for el,(p,c) in zip(e.elements,stops): el.position=p; el.color=(*c,1) if len(c)==3 else c
        return nd.outputs[0]
def material(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; n=N(m.node_tree); out=n('ShaderNodeOutputMaterial'); return m,n,out
def write_vdb(arr,path,name='density',size=(2,2,2)):
    """numpy 三维数组 → .vdb 文件。借几何节点 Volume Cube 采样，不依赖 openvdb 模块。"""
    nx,ny,nz=arr.shape; sc=bpy.context.scene; hx,hy,hz=[v/2 for v in size]
    me=bpy.data.meshes.new('d'); me.vertices.add(arr.size); me.attributes.new('v','FLOAT','POINT').data.foreach_set('value',arr.astype(np.float32).ravel())
    ob=bpy.data.objects.new('d',me); sc.collection.objects.link(ob); t=bpy.data.node_groups.new('gn','GeometryNodeTree')
    t.interface.new_socket('Geometry',in_out='INPUT',socket_type='NodeSocketGeometry'); t.interface.new_socket('Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
    n=N(t); gi=n('NodeGroupInput'); go=n('NodeGroupOutput'); p=n('ShaderNodeSeparateXYZ'); t.links.new(n('GeometryNodeInputPosition').outputs[0],p.inputs[0])
    ix=[n.m('ROUND',n.m('MULTIPLY',n.m('ADD',p.outputs[k],h),(m-1)/(2*h))) for k,(h,m) in enumerate(((hx,nx),(hy,ny),(hz,nz)))]
    fi=n('FunctionNodeFloatToInt'); idx=None
    # 整数运算避免大索引的浮点误差
    I=[]
    for v in ix:
        q=n('FunctionNodeFloatToInt',{'rounding_mode':'ROUND'}); t.links.new(v,q.inputs[0]); I.append(q.outputs[0])
    def im(op,a,b):
        q=n('FunctionNodeIntegerMath',{'operation':op}); 
        for j,v in enumerate((a,b)):
            if isinstance(v,int): q.inputs[j].default_value=v
            else: t.links.new(v,q.inputs[j])
        return q.outputs[0]
    idx=im('ADD',im('MULTIPLY',im('ADD',im('MULTIPLY',I[0],ny),I[1]),nz),I[2])
    na=n('GeometryNodeInputNamedAttribute',{'data_type':'FLOAT'}); na.inputs[0].default_value='v'
    si=n('GeometryNodeSampleIndex',{'data_type':'FLOAT','domain':'POINT'}); t.links.new(gi.outputs[0],si.inputs[0]); t.links.new(na.outputs[0],n.sock(si.inputs,'Value')); t.links.new(idx,n.sock(si.inputs,'Index'))
    vc=n('GeometryNodeVolumeCube'); t.links.new(si.outputs[0],vc.inputs['Density']); vc.inputs['Min'].default_value=(-hx,-hy,-hz); vc.inputs['Max'].default_value=(hx,hy,hz)
    for k,m in zip('XYZ',(nx,ny,nz)): vc.inputs['Resolution '+k].default_value=m
    t.links.new(vc.outputs[0],go.inputs[0]); md=ob.modifiers.new('g','NODES'); md.node_group=t
    dg=bpy.context.evaluated_depsgraph_get(); ev=ob.evaluated_get(dg); gs=ev.evaluated_geometry(); v=gs.volume
    v.grids.load() if len(v.grids)==0 else None; ok=v.grids.save(path)
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me); bpy.data.node_groups.remove(t); return ok
def load_vdb(s,path,name='vol',mat=None):
    v=bpy.data.volumes.new(name); v.filepath=path; v.grids.load()
    if mat: v.materials.append(mat)
    return link(s,bpy.data.objects.new(name,v))
def veil(name,L=(-.75,.35,.55),tau=.05,gain=1.,amb=.12,wrap=1.6,fade=None,col=(1,.985,.96),rim=.04):
    """薄壳材质：把等值面当作一层很薄的散射介质，柱密度 ∝ 1/|n·v|，侧光按朝向照亮。没有光线弹射，几乎无噪点。
    fade=(z0,z1)：在此深度区间内由暗变亮，模拟介质对纵深的吸收。"""
    m,n,out=material(name); lk=m.node_tree.links; geo=n('ShaderNodeNewGeometry')
    dv=n('ShaderNodeVectorMath',{'operation':'DOT_PRODUCT'}); lk.new(geo.outputs['Normal'],dv.inputs[0]); lk.new(geo.outputs['Incoming'],dv.inputs[1])
    nv=n.m('MAXIMUM',n.m('ABSOLUTE',dv.outputs['Value']),rim); t=n.m('DIVIDE',tau,nv); al=n.m('SUBTRACT',1.,n.m('POWER',2.71828,n.m('MULTIPLY',t,-1.)))
    dl=n('ShaderNodeVectorMath',{'operation':'DOT_PRODUCT'}); lk.new(geo.outputs['Normal'],dl.inputs[0]); q=np.array(L)/np.linalg.norm(L); dl.inputs[1].default_value=q
    li=n.m('MULTIPLY_ADD',dl.outputs['Value'],.5,.5); li=n.m('ADD',n.m('POWER',li,wrap),amb)
    if fade:
        x=n('ShaderNodeSeparateXYZ'); lk.new(geo.outputs['Position'],x.inputs[0]); mr=n('ShaderNodeMapRange',{'interpolation_type':'SMOOTHSTEP'}); lk.new(x.outputs[2],mr.inputs['Value']); mr.inputs['From Min'].default_value=fade[0]; mr.inputs['From Max'].default_value=fade[1]
        li=n.m('MULTIPLY',li,mr.outputs['Result']); al=n.m('MULTIPLY',al,n.m('MULTIPLY_ADD',mr.outputs['Result'],.8,.2))
    em=n('ShaderNodeEmission'); em.inputs[0].default_value=(*col,1); n.set(em,'Strength',n.m('MULTIPLY',li,gain)); tr=n('ShaderNodeBsdfTransparent'); mx=n('ShaderNodeMixShader'); n.set(mx,0,al); n.set(mx,1,tr); n.set(mx,2,em); n.set(out,'Surface',mx); return m
