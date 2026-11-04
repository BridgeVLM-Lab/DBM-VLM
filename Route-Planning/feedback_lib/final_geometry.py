"""Final-round geometry extensions of the existing experiment Scene class.
Coordinates retain the project's X,Y-up,Z convention throughout.
"""
from pathlib import Path
import sys, copy, math
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
sys.path.insert(0,str(Path(__file__).resolve().parent/'base'))
import 执行实验 as ex
from 执行实验 import unit, grid
from numba import njit

@njit(cache=True)
def _triangle_d2(p,tri):
    a,b,c=tri;ab=b-a;ac=c-a;ap=p-a
    n=np.cross(ab,ac);nn=np.dot(n,n);height=np.dot(ap,n)
    proj=p-n*(height/max(nn,1e-30));v=proj-a
    aa=np.dot(ab,ab);bb=np.dot(ab,ac);cc=np.dot(ac,ac);det=aa*cc-bb*bb
    u=(np.dot(v,ab)*cc-np.dot(v,ac)*bb)/max(det,1e-30);w=(np.dot(v,ac)*aa-np.dot(v,ab)*bb)/max(det,1e-30)
    if u>=0 and w>=0 and u+w<=1:return height*height/max(nn,1e-30)
    best=1e100
    for j in range(3):
        x=tri[j];d=tri[(j+1)%3]-x;t=max(0.,min(1.,np.dot(p-x,d)/max(np.dot(d,d),1e-30)));r=p-x-t*d;best=min(best,np.dot(r,r))
    return best

def mesh_bvh(triangles):
    boxes=[];links=[];order=[];centers=triangles.mean(1)
    def build(ids):
        idx=len(boxes);boxes.append(np.array([triangles[ids].min((0,1)),triangles[ids].max((0,1))]));links.append([-1,-1,0,0])
        if len(ids)<=8:
            start=len(order);order.extend(ids);links[idx]=[-1,-1,start,len(ids)]
        else:
            axis=np.argmax(np.ptp(centers[ids],axis=0));ids=ids[np.argsort(centers[ids,axis])];m=len(ids)//2;left=build(ids[:m]);right=build(ids[m:]);links[idx]=[left,right,0,0]
        return idx
    build(np.arange(len(triangles)));return np.array(boxes),np.array(links,dtype=np.int64),triangles[np.array(order)]

@njit(cache=True)
def mesh_distance(points,boxes,links,triangles):
    result=np.empty(len(points))
    for k in range(len(points)):
        p=points[k];stack=np.empty(128,np.int64);stack[0]=0;size=1;best=1e100
        while size:
            size-=1;i=stack[size];bound=0.
            for j in range(3):bound+=max(boxes[i,0,j]-p[j],0.,p[j]-boxes[i,1,j])**2
            if bound>=best:continue
            l,r,start,count=links[i]
            if l<0:
                for t in range(start,start+count):best=min(best,_triangle_d2(p,triangles[t]))
            else:
                dl=0.;dr=0.
                for j in range(3):
                    dl+=max(boxes[l,0,j]-p[j],0.,p[j]-boxes[l,1,j])**2;dr+=max(boxes[r,0,j]-p[j],0.,p[j]-boxes[r,1,j])**2
                if dl<dr:stack[size]=r;stack[size+1]=l
                else:stack[size]=l;stack[size+1]=r
                size+=2
        result[k]=np.sqrt(best)
    return result

@njit(cache=True)
def mesh_rays(eye,targets,boxes,links,triangles,endpoint_tolerance=.02):
    blocked=np.zeros(len(targets),np.bool_)
    for k in range(len(targets)):
        d=targets[k]-eye;length=np.sqrt(np.dot(d,d));limit=1.-min(endpoint_tolerance/length,.1);stack=np.empty(128,np.int64);stack[0]=0;size=1
        while size:
            size-=1;i=stack[size];lo=1e-7;hi=limit
            for j in range(3):
                if abs(d[j])<1e-14:
                    if eye[j]<boxes[i,0,j] or eye[j]>boxes[i,1,j]:hi=-1
                else:
                    a=(boxes[i,0,j]-eye[j])/d[j];b=(boxes[i,1,j]-eye[j])/d[j];lo=max(lo,min(a,b));hi=min(hi,max(a,b))
            if lo>hi:continue
            l,r,start,count=links[i]
            if l>=0:stack[size]=l;stack[size+1]=r;size+=2;continue
            for j in range(start,start+count):
                a,b,c=triangles[j];e1=b-a;e2=c-a;h=np.cross(d,e2);det=np.dot(e1,h)
                if abs(det)<1e-12:continue
                s=eye-a;u=np.dot(s,h)/det
                if u<0 or u>1:continue
                q=np.cross(s,e1);v=np.dot(d,q)/det;t=np.dot(e2,q)/det
                if v>=0 and u+v<=1 and 1e-7<t<limit:blocked[k]=True;break
            if blocked[k]:break
    return blocked

class FullSurfaceScene(ex.Scene):
    """Four measured surface ROIs from the full LAS; no synthesized cloud cells.
    The registered RealityScan mesh is used only for independent visibility and
    safety geometry. Evaluation cells retain exact original LAS point indices.
    """
    def __init__(self):
        import json,hashlib,trimesh
        super().__init__('S1');self.full_surface=True;self.measured_surface=True
        audit=Path('H:\\0.博士-研究\\航线\\2.AstraUltra_Final\\04_复现与核验\\输入重建')
        z=np.load(audit/'S1实测四表面输入.npz')
        self.cloud=z['points'];self.surf=z['surface'];self.normals=z['normals'];self.weights=z['weights'];self.face_uv=z['face_uv'];self.component=z['component'];self.raw_las_indices=z['raw_las_indices'];self.surface_bounds=z['bounds']
        self.surface_names=['桥面','右桥侧','梁底','左桥侧'];self.surface_ranges=[];self.face_trees=[];self.face_ids=[];self.uv=self.face_uv.copy();shift=0.
        for f in range(4):
            ids=np.flatnonzero(self.component==f);self.face_ids.append(ids);self.face_trees.append(cKDTree(self.face_uv[ids]));width=float(np.ptp(self.face_uv[ids,1]));self.surface_ranges.append([shift,shift+width]);self.uv[ids,1]+=shift;shift+=width+.5
        self.target_tree=cKDTree(self.surf);self.vmin=float(np.min(self.local(self.surf)[:,1]));self.vmax=float(np.max(self.local(self.surf)[:,1]));self.W=self.vmax-self.vmin
        self.top_coef=np.linalg.lstsq(np.column_stack([self.local(self.surf[self.component==0]),np.ones((self.component==0).sum())]),self.surf[self.component==0,1],rcond=None)[0]
        source=Path('H:\\0.博士-研究\\航线\\1.做实验\\code\\base\\原始点云与方案')
        mesh=trimesh.load(source/'bridge_m4e.glb').to_geometry()
        self.mesh_triangles=np.asarray(mesh.triangles)[:,:,[0,2,1]].copy();self.mesh_triangles[:,:,2]*=-1
        self.bvh=mesh_bvh(self.mesh_triangles)
        center=self.mesh_triangles.mean(1);near_dist,near=self.target_tree.query(center);self.face_bvhs=[]
        for f in range(4):
            tri=self.mesh_triangles[(self.component[near]==f)&(near_dist<.45)]
            if len(tri)<100:raise RuntimeError(f'S1 face {f} lacks registered measured mesh support')
            self.face_bvhs.append(mesh_bvh(tri))
        distance=mesh_distance(self.surf,*self.bvh);self.ray_tolerance=float(max(.025,np.quantile(distance,.99)+.015))
        if np.quantile(distance,.95)>.12:raise RuntimeError('LAS/GLB registration failed')
        self.fit_report={'实测分面核验':json.loads((audit/'S1实测四表面核验.json').read_text(encoding='utf-8')),'LAS与网格配准距离95分位_m':float(np.quantile(distance,.95)),'射线终点容差_m':self.ray_tolerance,'评价单元均来自原始LAS':True,'未观测网格未补点':True}
        self.source={'source':str(source/'bridge_m4e.las'),'raw_count':5001861,'sample_count':len(self.cloud),'sha256':hashlib.sha256((source/'bridge_m4e.las').read_bytes()).hexdigest(),'mesh_sha256':hashlib.sha256((source/'bridge_m4e.glb').read_bytes()).hexdigest(),'synthetic':False,'transform':'X=X_las,Y=Z_las,Z=-Y_las; metre','task':'同一实测上部结构四表面连续巡检','model_origin':'原始LAS分面单元及同源RealityScan三角网格，缺测网格不计入ROI'}
        self.structure={**self.structure,'full_surface':True,'surface_names':self.surface_names,'surface_ranges':self.surface_ranges,'oriented_size':[self.L,self.W,float(np.ptp(self.cloud[:,1]))]}
    def top_height(self,u,v):return self.top_coef[0]*u+self.top_coef[1]*v+self.top_coef[2]
    def surface_point(self,face,u,w):
        u,w=np.broadcast_arrays(np.asarray(u,float),np.asarray(w,float))
        if getattr(self,'measured_surface',False):
            ix=self.face_trees[face].query(np.column_stack([u.ravel(),w.ravel()]))[1]
            return self.surf[self.face_ids[face][ix]].reshape(*u.shape,3)
        if face in [0,2]:
            v=self.vmin+w if face==0 else self.vmax-w;p=self.world(u,v)
            if face==0:p[...,1]=self.top_height(u,v)
        else:
            v=np.full(u.shape,self.vmax if face==1 else self.vmin);p=self.world(u,v);top=self.top_height(u,v);fraction=w/(self.surface_ranges[face][1]-self.surface_ranges[face][0]);p[...,1]=top-fraction*(top-p[...,1]) if face==1 else p[...,1]+fraction*(top-p[...,1])
        return p
    def make_full_surface(self,step):
        pp=[];nn=[];ww=[];uv=[];cc=[]
        for f,(low,high) in enumerate(self.surface_ranges):
            ue=grid(self.umin,self.umax,step);ve=grid(0,high-low,step);u,v=np.meshgrid((ue[:-1]+ue[1:])/2,(ve[:-1]+ve[1:])/2);u=u.ravel();v=v.ravel();p=self.surface_point(f,u,v);eps=.005
            du=(self.surface_point(f,u+eps,v)-self.surface_point(f,u-eps,v))/(2*eps);dv=(self.surface_point(f,u,v+eps)-self.surface_point(f,u,v-eps))/(2*eps);normal=np.cross(du,dv);hint=np.array([0,1,0]) if f==0 else (self.cross if f==1 else (np.array([0,-1,0]) if f==2 else -self.cross));normal[np.sum(normal*hint,axis=1)<0]*=-1;size=np.linalg.norm(normal,axis=1)
            pp.append(p);nn.append(normal/size[:,None]);ww.append(size*(ue[1]-ue[0])*(ve[1]-ve[0]));uv.append(np.column_stack([u,v+low]));cc.append(np.full(len(p),f))
        self.surf=np.vstack(pp);self.normals=np.vstack(nn);self.weights=np.concatenate(ww);self.uv=np.vstack(uv);self.component=np.concatenate(cc)
    def make_full_mesh(self):
        ue=grid(self.umin,self.umax,.4);ve=grid(self.vmin,self.vmax,.4);u,v=np.meshgrid(ue,ve);bottom=self.world(u,v);top=bottom.copy();top[...,1]=self.top_height(u,v);tri=[]
        for arr in [bottom,top]:
            a=arr[:-1,:-1].reshape(-1,3);b=arr[:-1,1:].reshape(-1,3);c=arr[1:,1:].reshape(-1,3);d=arr[1:,:-1].reshape(-1,3);tri.extend(np.stack([a,b,c],1));tri.extend(np.stack([a,c,d],1))
        for bot,roof in [(bottom[0],top[0]),(bottom[-1],top[-1]),(bottom[:,0],top[:,0]),(bottom[:,-1],top[:,-1])]:
            tri.extend(np.stack([bot[:-1],bot[1:],roof[1:]],1));tri.extend(np.stack([bot[:-1],roof[1:],roof[:-1]],1))
        self.mesh_triangles=np.array(tri);self.bvh=mesh_bvh(self.mesh_triangles)
    def target_distance(self,q):
        if not getattr(self,'full_surface',False):return super().target_distance(q)
        if getattr(self,'measured_surface',False):
            q=np.atleast_2d(q);d=mesh_distance(q,*self.bvh)
            # Interior of the deck/girder body is occupied; use measured upper/lower
            # envelopes only for the sign, and the registered mesh for metric distance.
            uv=self.local(q);bf=self.surface_bounds[2];tf=self.surface_bounds[0]
            bottom=self.surface_point(2,uv[:,0],bf[1,1]-uv[:,1])[:,1]
            top=self.surface_point(0,uv[:,0],uv[:,1]-tf[1,0])[:,1]
            inside=(uv[:,0]>self.umin)&(uv[:,0]<self.umax)&(uv[:,1]>max(bf[1,0],tf[1,0]))&(uv[:,1]<min(bf[1,1],tf[1,1]))&(q[:,1]>bottom+.08)&(q[:,1]<top-.08)
            d[inside]*=-1;return d
        q=np.atleast_2d(q);d=mesh_distance(q,*self.bvh);uv=self.local(q);bottom=self.interp(uv[:,[1,0]]);top=self.top_height(uv[:,0],uv[:,1]);inside=(uv[:,0]>self.umin)&(uv[:,0]<self.umax)&(uv[:,1]>self.vmin)&(uv[:,1]<self.vmax)&(q[:,1]>bottom)&(q[:,1]<top);d[inside]*=-1;return d
    def blocked_rays(self,p,targets):return mesh_rays(np.asarray(p),np.asarray(targets),*self.bvh,getattr(self,'ray_tolerance',.02))
    def metric_distance(self,r):
        d=self.target_distance(r['q']);photo=r['roles']=='inspection'
        for face in range(4):
            ix=np.flatnonzero(photo&(r['surface_id']==face))
            if len(ix):d[ix]=mesh_distance(r['q'][ix],*self.face_bvhs[face])
        return d
    def planning_scene(self):return self

def basis(axis,psi=0.):
    e=unit(np.array([1.,0,0])-axis*axis[0]);f=unit(np.cross(e,axis))
    return e*np.cos(psi)+f*np.sin(psi),-e*np.sin(psi)+f*np.cos(psi)

def ellipse_closest(x,z,a,b):
    x,z=np.asarray(x),np.asarray(z);xx,zz=abs(x),abs(z)
    lo=np.zeros_like(xx);hi=np.full_like(xx,np.pi/2)
    for _ in range(32):
        t=(lo+hi)/2;s=np.sin(t);c=np.cos(t)
        f=(b*b-a*a)*s*c+a*xx*s-b*zz*c
        lo=np.where(f<0,t,lo);hi=np.where(f>=0,t,hi)
    t=(lo+hi)/2
    cs=np.stack([np.column_stack([a*np.cos(t),b*np.sin(t)]),np.tile([a,0.],(len(xx),1)),np.tile([0.,b],(len(xx),1))],axis=1)
    dd=((cs-np.column_stack([xx,zz])[:,None])**2).sum(axis=2);i=dd.argmin(axis=1);p=cs[np.arange(len(xx)),i]*np.column_stack([np.where(x<0,-1,1),np.where(z<0,-1,1)])
    dist=np.sqrt(dd[np.arange(len(xx)),i]);dist=np.where((x/a)**2+(z/b)**2<1,-dist,dist)
    return dist,p

def body_distance(q,g,nearest=False):
    q=np.atleast_2d(q);B=np.array(g['bottom_center']);a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector']);H=g['height'];x=g['section_axis_size']/2;z=g['section_cross_size']/2
    v=q-B;u=v@e;h=v@a;w=v@f
    if g.get('shape')=='ellipse':sd,foot=ellipse_closest(u,w,x,z)
    else:
        out=np.column_stack([abs(u)-x,abs(w)-z]);sd=np.linalg.norm(np.maximum(out,0),axis=1)+np.minimum(out.max(axis=1),0)
        foot=np.column_stack([np.clip(u,-x,x),np.clip(w,-z,z)])
    end=np.maximum(-h,h-H);v2=np.column_stack([sd,end]);d=np.linalg.norm(np.maximum(v2,0),axis=1)+np.minimum(v2.max(axis=1),0)
    if not nearest:return d
    # Nearest point on the solid for exterior observation points.
    interior=sd<0;foot[interior]=np.column_stack([u,w])[interior]
    t=B+foot[:,0,None]*e+np.clip(h,0,H)[:,None]*a+foot[:,1,None]*f
    return d,t

def fit_ellipse(points):
    C=np.median(points,axis=0);vals,vec=np.linalg.eigh(np.cov(points.T));axis=unit(vec[:,-1]);axis*=np.sign(axis[1]);theta=np.arccos(axis[1]);phi=np.arctan2(axis[2],axis[0]);e,f=basis(axis)
    uv=np.column_stack([(points-C)@e,(points-C)@f]);_,vv=np.linalg.eigh(np.cov(uv.T));psi=np.arctan2(vv[1,-1],vv[0,-1]);dims=np.sqrt(2*np.linalg.eigvalsh(np.cov(uv.T))[::-1])
    def unpack(p):
        th,ph,ps,dx,dz,la,lb=p;ax=np.array([np.sin(th)*np.cos(ph),np.cos(th),np.sin(th)*np.sin(ph)]);ee,ff=basis(ax,ps);return C+np.array([dx,0,dz]),ax,ee,ff,np.exp(la),np.exp(lb)
    def residual(p):
        c,ax,ee,ff,ra,rb=unpack(p);v=points-c
        return (np.sqrt(((v@ee)/ra)**2+((v@ff)/rb)**2)-1)*np.sqrt(ra*rb)
    p0=[theta,phi,psi,0,0,np.log(dims[0]),np.log(dims[1])]
    fit=least_squares(residual,p0,loss='soft_l1',f_scale=.012,max_nfev=80,xtol=1e-10,ftol=1e-10,gtol=1e-10)
    c,ax,e,f,ra,rb=unpack(fit.x)
    if rb>ra:ra,rb=rb,ra;e,f=f,-e
    t=(points-c)@ax;low,high=np.quantile(t,[.001,.999]);B=c+low*ax;T=c+high*ax
    g={'shape':'ellipse','bottom_center':B.tolist(),'top_center':T.tolist(),'center':((B+T)/2).tolist(),'centerline_origin':((B+T)/2).tolist(),'vertical_axis':ax.tolist(),'section_axis_vector':e.tolist(),'section_cross_vector':f.tolist(),'section_axis_size':2*ra,'section_cross_size':2*rb,'height':float(high-low),'bottom_y':float(B[1]),'top_y':float(T[1]),'id':'pier-1','label':'椭圆斜墩','collision_radius':ra}
    return g,{'优化成功':bool(fit.success),'拟合残差均方根_m':float(np.sqrt(np.mean(residual(fit.x)**2))),'函数调用次数':int(fit.nfev)}

def finite_ellipse_ray_blocked(eye,targets,g,endpoint_tolerance=1e-6):
    """Analytic finite elliptical-cylinder intersection including parallel rays."""
    eye=np.asarray(eye,float);targets=np.asarray(targets,float)
    if len(targets)==0:return np.zeros(0,bool)
    B=np.array(g['bottom_center']);axis=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector'])
    ra=g['section_axis_size']/2;rb=g['section_cross_size']/2;delta=targets-eye;v=eye-B
    x,z=(v@e)/ra,(v@f)/rb;dx,dz=(delta@e)/ra,(delta@f)/rb
    A=dx*dx+dz*dz;bb=2*(x*dx+z*dz);C=x*x+z*z-1;disc=bb*bb-4*A*C
    regular=A>1e-14;valid=((~regular)&(C<=0))|(regular&(disc>=-1e-12))
    root=np.sqrt(np.maximum(disc,0));denom=np.where(regular,2*A,1.)
    enter=np.where(regular,(-bb-root)/denom,-np.inf);leave=np.where(regular,(-bb+root)/denom,np.inf)
    h=v@axis;dh=delta@axis;regular_h=abs(dh)>1e-14;denom=np.where(regular_h,dh,1.)
    t0=-h/denom;t1=(g['height']-h)/denom
    enter=np.maximum(enter,np.where(regular_h,np.minimum(t0,t1),-np.inf));leave=np.minimum(leave,np.where(regular_h,np.maximum(t0,t1),np.inf))
    valid&=regular_h|((h>=0)&(h<=g['height']))
    length=np.linalg.norm(delta,axis=1);limit=1-np.minimum(endpoint_tolerance/np.maximum(length,1e-12),.1)
    return valid&(np.maximum(enter,1e-9)<np.minimum(leave,limit))

def box_ray_blocked(eye,targets,boxes,endpoint_tolerance=.001):
    """Analytic segment/OBB slab overlap, with a 1 mm terminal tolerance.

    S2 fitted basis vectors and centers are stored to six decimal places. The
    terminal tolerance absorbs that representation error at a surface endpoint;
    it does not permit arbitrary 0.1 m penetration along the viewing ray.
    """
    targets=np.asarray(targets,float);eye=np.asarray(eye,float)
    if len(targets)==0:return np.zeros(0,bool)
    delta=targets-eye;length=np.linalg.norm(delta,axis=1)
    limit=1-np.minimum(endpoint_tolerance/np.maximum(length,1e-12),.1)
    blocked=np.zeros(len(targets),bool)
    for center,rotation,half in boxes:
        p=(eye-np.asarray(center))@np.asarray(rotation);v=delta@np.asarray(rotation);half=np.asarray(half)
        parallel=abs(v)<1e-12;denom=np.where(parallel,1.,v)
        t0=(-half-p)/denom;t1=(half-p)/denom
        low=np.where(parallel,-np.inf,np.minimum(t0,t1));high=np.where(parallel,np.inf,np.maximum(t0,t1))
        disjoint=np.any(parallel&(abs(p)>half),axis=1)
        enter=low.max(axis=1);leave=high.min(axis=1)
        blocked|=(~disjoint)&(np.maximum(enter,1e-9)<np.minimum(leave,limit))
    return blocked

class FinalScene(ex.Scene):
    def __init__(self,sid):
        if sid!='S3':
            super().__init__(sid);self.fit_report={};return
        self.sid=sid;self.obstacles=[];self.ground=None;self.cap=None
        theta=np.deg2rad(20);phi=np.arctan2(.13,.34);a=np.array([np.sin(theta)*np.cos(phi),np.cos(theta),np.sin(theta)*np.sin(phi)]);e,f=basis(a)
        g={'shape':'ellipse','id':'pier-1','label':'椭圆斜墩真值','bottom_center':[0.,0,0],'top_center':(a*8).tolist(),'center':(a*4).tolist(),'vertical_axis':a.tolist(),'section_axis_vector':e.tolist(),'section_cross_vector':f.tolist(),'section_axis_size':2.4,'section_cross_size':1.6,'height':8.,'bottom_y':0.,'top_y':float(a[1]*8)}
        self.piers=[g];rng=np.random.default_rng(20260913);ang=rng.uniform(0,2*np.pi,32000);h=rng.uniform(0,8,32000)
        clean=h[:,None]*a+1.2*np.cos(ang)[:,None]*e+.8*np.sin(ang)[:,None]*f
        self.cloud=clean+rng.normal(0,.008,clean.shape)
        est,self.fit_report=fit_ellipse(self.cloud)
        self.structure={'pier_instances':[est],'axis_vector':est['vertical_axis'],'cross_vector':est['section_axis_vector'],'underside_normal':est['section_cross_vector'],'surface_origin':est['center'],'route_center':est['center'],'oriented_size':[est['height'],est['section_axis_size'],est['section_cross_size']]}
        self.origin=np.array(est['center']);self.axis=unit(est['vertical_axis']);self.cross=unit(est['section_axis_vector'])
        self.source={'source':'椭圆柱侧面均匀参数采样；独立高斯坐标噪声','synthetic':True,'raw_count':32000,'sample_count':32000,'seed':20260913,'noise_sd_m':.008}
        self.make_surface(.12);self.target_tree=cKDTree(self.surf)
        self.fit_report.update({'真值倾角_度':20.,'估计倾角_度':float(np.degrees(np.arccos(self.axis[1]))),'轴向夹角_度':float(np.degrees(np.arccos(np.clip(self.axis@a,-1,1)))),'长轴估计_m':est['section_axis_size'],'短轴估计_m':est['section_cross_size'],'轴长估计_m':est['height']})
    def planning_scene(self):
        if self.sid!='S3':return self
        sc=copy.copy(self);sc.piers=copy.deepcopy(self.structure['pier_instances']);sc.make_surface(.12);sc.target_tree=cKDTree(sc.surf);return sc
    def make_surface(self,step):
        if self.sid!='S3':return super().make_surface(step)
        g=self.piers[0];B=np.array(g['bottom_center']);a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector']);ra=g['section_axis_size']/2;rb=g['section_cross_size']/2;H=g['height']
        dense=np.linspace(0,2*np.pi,8193);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(np.column_stack([ra*np.cos(dense),rb*np.sin(dense)]),axis=0),axis=1))]
        te=np.linspace(0,2*np.pi,int(np.ceil(arc[-1]/step))+1);tt=(te[:-1]+te[1:])/2;sec=ra*np.cos(tt)[:,None]*e+rb*np.sin(tt)[:,None]*f
        radY=np.hypot(ra*e[1],rb*f[1]);ye=grid(B[1]-radY,B[1]+H*a[1]+radY,step);yc=(ye[:-1]+ye[1:])/2;T,Y=np.meshgrid(tt,yc);low=B[1]+sec[:,1];high=low+H*a[1]
        yl=np.maximum(ye[:-1,None],low);yh=np.minimum(ye[1:,None],high);valid=yh>yl;ym=(yl+yh)/2;axial=(ym-low)/a[1]
        points=B+axial[...,None]*a+sec[None];normal=np.cos(tt)[:,None]/ra*e+np.sin(tt)[:,None]/rb*f;normal/=np.linalg.norm(normal,axis=1,keepdims=True)
        ds=np.diff(np.interp(te,dense,arc));weight=(yh-yl)/a[1]*ds[None];S=np.tile(np.interp(tt,dense,arc),(len(yc),1))
        self.surf=points[valid];self.normals=np.broadcast_to(normal,points.shape)[valid];self.weights=weight[valid];self.uv=np.column_stack([S[valid],Y[valid]]);self.component=np.zeros(valid.sum(),int)
        self.surface_grid={'s_edges':np.interp(te,dense,arc),'height_edges':ye,'valid':valid,'theta':tt,'shape':valid.shape}
    def target_distance(self,q):
        if self.sid!='S3':return super().target_distance(q)
        return body_distance(q,self.piers[0])
    def blocked_rays(self,p,targets):
        if self.sid=='S2':
            boxes=[]
            for g in self.piers:
                a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector'])
                boxes.append((np.asarray(g['bottom_center'])+a*g['height']/2,np.column_stack([e,a,f]),[g['section_axis_size']/2,g['height']/2,g['section_cross_size']/2]))
            if self.cap is not None:boxes.append(self.cap)
            for ob in self.obstacles:boxes.append((np.asarray(ob['center']),np.eye(3),np.asarray(ob['size'])/2))
            blocked=box_ray_blocked(p,targets,boxes,.001)
            if self.ground is not None:
                targets=np.asarray(targets);length=np.linalg.norm(targets-p,axis=1);limit=1-np.minimum(.001/np.maximum(length,1e-12),.1)
                blocked|=np.minimum(p[1],p[1]+limit*(targets[:,1]-p[1]))<self.ground
            return blocked
        if self.sid!='S3':return super().blocked_rays(p,targets)
        return finite_ellipse_ray_blocked(p,targets,self.piers[0],1e-6)


def horizontal_ring(g,y,d,step):
    B=np.array(g['bottom_center']);a=unit(g['vertical_axis']);center=B+a*((y-B[1])/a[1]);th=np.linspace(0,2*np.pi,721);direction=np.column_stack([np.cos(th),np.zeros(len(th)),np.sin(th)])
    lo=np.zeros(len(th));hi=np.full(len(th),8+d)
    for _ in range(33):
        mid=(lo+hi)/2;dist=body_distance(center+mid[:,None]*direction,g)
        lo=np.where(dist<d,mid,lo);hi=np.where(dist>=d,mid,hi)
    q=center+((lo+hi)/2)[:,None]*direction;length=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))];s=np.linspace(0,length[-1],int(np.ceil(length[-1]/step))+1)
    points=np.column_stack([np.interp(s,length,q[:,i]) for i in range(3)]);points[:,1]=y
    _,target=body_distance(points,g,nearest=True)
    return points,target,center
