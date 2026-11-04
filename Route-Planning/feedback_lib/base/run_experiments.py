"""Run the v2 chapter-four protocol. No measurement is manually assigned.
All figures use computed routes. S3 and optional S1 obstacle are synthetic.
"""
from pathlib import Path
import sys, json, math, copy, subprocess, hashlib, time, heapq, itertools, pickle
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, distance, Voronoi
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, Border, Side, Alignment, PatternFill
from openpyxl.utils import get_column_letter

ROOT=Path('H:\\0.博士-研究\\航线\\1.做实验\\code\\base')
OUT=ROOT/'交付材料'
ARCH=Path('H:\\0.博士-研究\\航线\\2.AstraUltra_Final\\04_复现与核验\\运行记录')
SECTIONS=['4.1_实验设置与评价方法','4.2_典型结构下的航线规划结果','4.3_观测任务驱动的航线自适应','4.4_安全约束下的航线可执行性','4.5_航线规划方法对比']
SRC=ROOT/'输入代码' if (ROOT/'输入代码').exists() else Path(r'D:\Desktop\航线\做实验\第四章实验_点云结构感知自适应航线规划\代码')
OLD=ROOT/'调用程序' if (ROOT/'调用程序').exists() else Path(r'D:\Desktop\航线\做实验\实验\第4章算法验证_生产逻辑复核_20260903\00_任务与生产调用契约')
NODE=r'C:\Users\zjw19\.cache\codex-runtimes\codex-primary-runtime\dependencies\node\bin\node.exe'
SEED=20260913
SAFE=.25
STEP=.08
ASPECT=5280/3956
TV=math.tan(math.radians(42))/math.sqrt(ASPECT**2+1)
TH=TV*ASPECT
METRICS=['覆盖率_C_%','平均离面误差_Ed_m','离面标准差_σd_m','最小安全净空_dmin_m','总航线长度_Lr_m']
METHODS=['M1 固定模板','M2 往复覆盖','M3 OBB/PCA','M4 DPSO适配','M5 GA+A*适配','M6 Voronoi-FOV适配','M7 精细化规划适配','M8 本文方法']
NAMES={'S1':'梁底','S2':'连续墩柱','S3':'倾斜墩柱（可控测试）'}
TASKS=[('T1','标准定检',2.,70,50),('T2','标准快速普查',2.,60,40),('T3','标准高覆盖复查',2.,80,60),('T4','近距细查',1.5,70,40),('T5','近距旁向强化',1.5,60,60),('T6','近距精细复查',1.5,80,50),('T7','远距高覆盖巡查',2.5,70,60),('T8','远距快速巡查',2.5,60,50),('T9','远距前向强化',2.5,80,40)]
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'font.size':8,'axes.unicode_minus':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def dump(path,obj):
    def safe(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x))
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=safe),encoding='utf-8')
def unit(x):
    x=np.asarray(x,float);return x/max(np.linalg.norm(x),1e-12)
def camera(d=2.,rf=70,rs=50):
    return {'gsd':2*d*TH/5280*1000,'sf':2*d*TV*(1-rf/100),'ss':2*d*TH*(1-rs/100),'width':2*d*TH,'height':2*d*TV}
def grid(a,b,step):return np.linspace(a,b,max(2,int(np.ceil((b-a)/step))+1))
def swapxyz(q):return np.asarray(q)[:,[0,2,1]]

class Scene:
    def __init__(self,sid):
        self.sid=sid;self.obstacles=[];self.ground=None;self.cap=None
        if sid in ['S1','S2']:
            self.cloud=np.load(ROOT/(sid+'_input.npz'))['points']
            self.structure=json.loads((ROOT/(sid+'_structure.json')).read_text(encoding='utf-8'))
            self.source=json.loads((ROOT/(sid+'_source.json')).read_text(encoding='utf-8'))
        else:
            axis=unit([.34,1,.13]);e1=unit(np.array([1.,0,0])-axis*axis[0]);e2=unit(np.cross(e1,axis))
            g={'id':'pier-1','label':'合成倾斜墩柱','bottom_center':[0.,0,0],'top_center':(axis*8).tolist(),'vertical_axis':axis.tolist(),'section_axis_vector':e1.tolist(),'section_cross_vector':e2.tolist(),'section_axis_size':2.4,'section_cross_size':1.6,'height':8.,'collision_radius':math.hypot(1.2,.8),'center':(axis*4).tolist(),'centerline_origin':(axis*4).tolist(),'bottom_y':0,'top_y':float(axis[1]*8)}
            self.structure={'pier_instances':[g],'axis_vector':axis.tolist(),'cross_vector':e1.tolist(),'underside_normal':e2.tolist(),'route_center':g['center'],'surface_origin':g['center'],'oriented_size':[8,2.4,1.6]}
            self.source={'source':'可控测试场景：2.4×1.6 m矩形截面，轴长8 m，倾角19.99°；种子20260913，表面加0.008 m高斯噪声','raw_count':32000,'sample_count':32000,'synthetic':True}
        s=self.structure
        self.origin=np.array(s['surface_origin']);self.axis=unit(s['axis_vector']);self.cross=unit(s['cross_vector'])
        self.piers=s.get('pier_instances',[])
        if sid=='S1':
            self.L,self.W,self.H=s['oriented_size']; prof=s['surface_profile']
            self.ua=np.array(prof['axis_positions']);self.va=np.array(prof['cross_positions']);self.h=np.array(prof['offsets'])+self.origin[1]
            self.interp=RegularGridInterpolator((self.va,self.ua),self.h,bounds_error=False,fill_value=None)
            self.origin=self.origin.copy()
            self.umin,self.umax=-self.L/2,self.L/2;self.vmin,self.vmax=-self.W/2,self.W/2
            local=self.local(self.cloud)
            self.cloud=self.cloud[(abs(local[:,0])<=self.L/2)&(abs(local[:,1])<=self.W/2)]
            self.make_surface(.22)
            # Dense independent distance grid. Does not call the production coverage function.
            u,v=np.meshgrid(grid(self.umin,self.umax,.08),grid(self.vmin,self.vmax,.08)); q=self.world(u.ravel(),v.ravel()); self.surface_tree=cKDTree(q)
        else:
            self.make_surface(.12)
            if sid=='S2':
                # Ground and cap dimensions are point-cloud fitted obstacles, not surveyed truth.
                self.ground=float(np.median(self.cloud[self.cloud[:,1]<1,1]))
                capbottom=float(np.median([p['deck_underside_y'] for p in self.piers])); captop=float(np.percentile(self.cloud[:,1],99.5))
                self.cap=(np.array([self.origin[0],(capbottom+captop)/2,self.origin[2]]),np.column_stack([self.axis,[0,1,0],self.cross]),np.array([s['oriented_size'][0]/2,(captop-capbottom)/2,s['oriented_size'][1]/2]))
            if sid=='S3':
                rng=np.random.default_rng(SEED);ids=rng.integers(0,len(self.surf),32000);self.cloud=self.surf[ids]+rng.normal(0,.008,(32000,3))
                # Keep analytic truth for evaluation, but give every planner only geometry
                # estimated from noisy input points. Never use truth as the proposed input.
                import importlib.util
                spec=importlib.util.spec_from_file_location('input_analysis',SRC/'点云结构分析.py');pc=importlib.util.module_from_spec(spec);spec.loader.exec_module(pc)
                self.structure=pc.analyze_pier_structure(self.cloud)
                dump(ARCH/'S3_含噪输入的结构识别.json',self.structure)
        self.target_tree=cKDTree(self.surf)
    def planning_scene(self):
        if self.sid!='S3':return self
        sc=copy.copy(self);sc.piers=self.structure['pier_instances'];sc.make_surface(.12);sc.target_tree=cKDTree(sc.surf)
        sc.origin=np.array(self.structure['surface_origin']);sc.axis=unit(self.structure['axis_vector']);sc.cross=unit(self.structure['cross_vector'])
        return sc
    def local(self,q):
        r=np.asarray(q)-self.origin;return np.column_stack([r@self.axis,r@self.cross])
    def world(self,u,v):
        u=np.asarray(u);v=np.asarray(v);p=self.origin+u[...,None]*self.axis+v[...,None]*self.cross;p[...,1]=self.interp(np.column_stack([v.ravel(),u.ravel()])).reshape(u.shape);return p
    def make_surface(self,step):
        if self.sid=='S1':
            # Cell centres, with Jacobian area weights for the fitted surface.
            ue=grid(self.umin,self.umax,step);ve=grid(self.vmin,self.vmax,step);u,v=np.meshgrid((ue[:-1]+ue[1:])/2,(ve[:-1]+ve[1:])/2)
            self.surf=self.world(u.ravel(),v.ravel()); eps=.04
            a=(self.world(u.ravel()+eps,v.ravel())-self.world(u.ravel()-eps,v.ravel()))/(2*eps)
            b=(self.world(u.ravel(),v.ravel()+eps)-self.world(u.ravel(),v.ravel()-eps))/(2*eps)
            normal=np.cross(a,b);normal[normal[:,1]>0]*=-1; norm=np.linalg.norm(normal,axis=1)
            self.normals=normal/norm[:,None];self.weights=norm*(ue[1]-ue[0])*(ve[1]-ve[0]);self.uv=np.column_stack([u.ravel(),v.ravel()]);self.component=np.zeros(len(self.surf),int)
        else:
            ss=[];nn=[];ww=[];uv=[];cc=[];shift=0
            for j,g in enumerate(self.piers):
                B=np.asarray(g['bottom_center']);a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector']);H=g['height'];x=g['section_axis_size']/2;z=g['section_cross_size']/2
                he=grid(0,H,step);hh=(he[:-1]+he[1:])/2;along=0
                for p0,p1,n in [(np.array([-x,z]),np.array([x,z]),f),(np.array([x,z]),np.array([x,-z]),e),(np.array([x,-z]),np.array([-x,-z]),-f),(np.array([-x,-z]),np.array([-x,z]),-e)]:
                    le=np.linalg.norm(p1-p0);te=grid(0,1,step/le);tt=(te[:-1]+te[1:])/2;t,h=np.meshgrid(tt,hh);sec=p0+t.ravel()[:,None]*(p1-p0)
                    ss.append(B+h.ravel()[:,None]*a+sec[:,0,None]*e+sec[:,1,None]*f);nn.append(np.tile(n,(len(t.ravel()),1)));ww.append(np.full(len(t.ravel()),(he[1]-he[0])*le*(te[1]-te[0])));uv.append(np.column_stack([shift+along+t.ravel()*le,h.ravel()]));cc.append(np.full(t.size,j));along+=le
                shift+=along+.5
            self.surf=np.vstack(ss);self.normals=np.vstack(nn);self.weights=np.concatenate(ww);self.uv=np.vstack(uv);self.component=np.concatenate(cc)
    @staticmethod
    def boxdist(q,c,basis,half):
        d=np.abs((np.atleast_2d(q)-c)@basis)-half
        return np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(np.max(d,axis=1),0)
    def target_distance(self,q):
        q=np.atleast_2d(q)
        if self.sid=='S1':
            dis=self.surface_tree.query(q,workers=1)[0];uv=self.local(q);inside=(abs(uv[:,0])<=self.L/2)&(abs(uv[:,1])<=self.W/2);h=self.interp(uv[:,[1,0]]);dis[inside&(q[:,1]>h)]*=-1;return dis
        ds=[]
        for g in self.piers:
            B=np.asarray(g['bottom_center']);a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector']);H=g['height']
            ds.append(self.boxdist(q,B+a*H/2,np.column_stack([e,a,f]),[g['section_axis_size']/2,H/2,g['section_cross_size']/2]))
        return np.min(ds,axis=0)
    def clearance(self,q):
        q=np.atleast_2d(q);d=self.target_distance(q)
        if self.ground is not None:d=np.minimum(d,q[:,1]-self.ground)
        if self.cap is not None:d=np.minimum(d,self.boxdist(q,*self.cap))
        for ob in self.obstacles:d=np.minimum(d,self.boxdist(q,np.array(ob['center']),np.eye(3),np.array(ob['size'])/2))
        return d
    def blocked_rays(self,p,targets):
        if len(targets)==0:return np.zeros(0,bool)
        # Visibility ray sampling; exclude only final 0.12 m model-grid tolerance.
        delta=targets-p;length=np.linalg.norm(delta,axis=1);blocked=np.zeros(len(targets),bool)
        for f in np.linspace(.08,.94,13):
            q=p+delta*f
            d=self.clearance(q)
            blocked|=d<-.10
        return blocked

def build_production():
    source=(OLD/'生产航线规划_编译版.js').read_text(encoding='utf-8')
    # Remove only UI maximum from isolated experiment copy; all geometry kept identical.
    import re
    source,n=re.subn(r'if \(points.length > 2000\)\s*throw new Error\([^;]+;', '',source)
    if n!=1:raise RuntimeError('Cannot identify UI-only waypoint count guard')
    dst=ARCH/'规划器研究运行副本.js';dst.write_text(source,encoding='utf-8')
    runner=OLD/'生产航线批处理器.cjs'
    return subprocess.Popen([NODE,str(runner),str(dst)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8')

def production(sc,proc,d=2.,rf=70,rs=50):
    s=sc.structure;L,W,H=s['oriented_size']
    pl={'model_scale':1,'bridge_length_m':L,'bridge_width_m':W,'bridge_height_m':H,'route_center':s['route_center'],'surface_origin':s['surface_origin'],'axis_vector':s['axis_vector'],'surface_normal':s['underside_normal'],'route_axis':'x','inspection_surface':'underside' if sc.sid=='S1' else 'side-left','route_pattern':'longitudinal' if sc.sid=='S1' else 'pier-orbit','stand_off_distance':d,'forward_overlap':rf,'side_overlap':rs,'spacing_mode':'overlap','finish_action':'noAction','pier_instances':s.get('pier_instances',[]),'surface_profile':s.get('surface_profile')}
    inp={'id':f'{sc.sid}_{d}_{rf}_{rs}','route':{'id':'experiment','name':'研究航线','origin_altitude':0,'speed_mps':3,'planning':pl,'waypoints':[]}}
    proc.stdin.write(json.dumps(inp)+'\n');proc.stdin.flush();res=json.loads(proc.stdout.readline())
    if res['status']!='ok':raise RuntimeError(res)
    dump(ARCH/(inp['id']+'_输入输出.json'),{'input':inp,'output':res})
    w=res['route']['waypoints'];q=np.array([[p['x'],p['y'],p['z']] for p in w]);t=np.array([p['camera_target'] for p in w]);roles=np.array([p.get('role','inspection') for p in w])
    return route(q,t,roles,d+.45 if sc.sid!='S1' else d,'原规划几何；仅取消2000航点界面上限')
def route(q,t,roles=None,ref=2.,note=''):
    q=np.asarray(q,float);return {'q':q,'t':np.asarray(t,float),'roles':np.array(roles if roles is not None else ['inspection']*len(q)),'ref':ref,'note':note}

def cover_matrix(sc,r):
    ids=np.where(r['roles']=='inspection')[0];p=r['q'][ids];targets=r['t'][ids];m=np.zeros((len(p),len(sc.surf)),bool)
    for j,(eye,target) in enumerate(zip(p,targets)):
        view=unit(target-eye);up=np.array([0.,1,0]);right=np.cross(view,up)
        if np.linalg.norm(right)<.05:right=sc.cross if sc.sid=='S1' else np.array([1.,0,0])
        right=unit(right);vertical=unit(np.cross(right,view));delta=sc.surf-eye;depth=delta@view
        good=(depth>.05)&(abs(delta@right)<=depth*TH)&(abs(delta@vertical)<=depth*TV)&(np.sum((eye-sc.surf)*sc.normals,axis=1)>0)
        ii=np.flatnonzero(good)
        if len(ii):good[ii[sc.blocked_rays(eye,sc.surf[ii])]]=False
        m[j]=good
    return m
def segment_diag(sc,q,step=STEP):
    lengths=np.linalg.norm(np.diff(q,axis=0),axis=1);allpts=[];n=[]
    for a,b,l in zip(q[:-1],q[1:],lengths):
        k=max(1,int(np.ceil(l/step)));allpts.append(a+np.linspace(0,1,k+1)[:,None]*(b-a));n.append(k+1)
    vals=sc.clearance(np.vstack(allpts));starts=np.r_[0,np.cumsum(n)[:-1]];mins=np.minimum.reduceat(vals,starts)
    return lengths,mins
def evaluate(sc,r,coverage=True):
    d=sc.target_distance(r['q']);clear=sc.clearance(r['q']);lens,seg=segment_diag(sc,r['q']);mask=r['roles']=='inspection';m=cover_matrix(sc,r) if coverage else None
    counts=m.sum(axis=0) if m is not None else None
    metrics={METRICS[0]:float(np.clip(np.dot(counts>0,sc.weights)/sc.weights.sum()*100,0,100)) if counts is not None else np.nan,METRICS[1]:float(np.mean(abs(d[mask]-r['ref']))),METRICS[2]:float(np.std(d[mask])),METRICS[3]:float(min(seg.min(),clear.min())),METRICS[4]:float(lens.sum()),'拍照航点数':int(mask.sum()),'转场航点数':int((~mask).sum()),'巡检航段长度_m':float(lens[mask[:-1]&mask[1:]].sum()),'碰撞航段数':int((seg<=0).sum()),'不安全航段数':int((seg<SAFE).sum()),'不安全航点数':int((clear<SAFE).sum()),'有效参考距离_m':r['ref']}
    return {'metrics':metrics,'distance':d,'clearance':clear,'segment_clearance':seg,'segment_length':lens,'counts':counts}

def planar(sc,method):
    c=camera();u=grid(-sc.L/2,sc.L/2,c['sf']);v=grid(-sc.W/2,sc.W/2,c['ss']);q=[];targets=[];groups=[]
    for i,b in enumerate(v):
        a=u if i%2==0 else u[::-1]
        if method==1:
            # World-axis fixed plane, bounds cover all target projections (not clipped by PCA).
            bounds=np.percentile(sc.cloud[:,[0,2]],[2,98],axis=0)
            xs=grid(bounds[0,0],bounds[1,0],c['sf']);zs=grid(bounds[0,1],bounds[1,1],c['ss'])
            q=[];targets=[];groups=[]
            for j,z in enumerate(zs):
                x=xs if j%2==0 else xs[::-1];h=float(np.median(sc.h));tmp=np.column_stack([x,np.full(len(x),h-2),np.full(len(x),z)]);groups.append(np.arange(len(q),len(q)+len(tmp)));q.extend(tmp);targets.extend(tmp+[0,2,0])
            break
        h=float(np.mean(sc.h) if method==2 else np.median(sc.h))
        p=sc.origin+a[:,None]*sc.axis+b*sc.cross;p[:,1]=h-2
        groups.append(np.arange(len(q),len(q)+len(p)));q.extend(p);targets.extend(p+[0,2,0])
    r=route(q,targets);r['groups']=groups;return r
def pier_baseline(sc,method):
    c=camera();q=[];targets=[];groups=[]
    for g in sc.piers:
        B=np.array(g['bottom_center']);T=np.array(g['top_center']);center=(B+T)/2
        x=g['section_axis_size']/2;z=g['section_cross_size']/2;H=T[1]-B[1]
        e=unit(np.array(g['section_axis_vector'])*[1,0,1]);f=unit(np.cross(e,[0,1,0]));radius=math.hypot(x,z)+2
        levels=(np.linspace(B[1]+.1*H,T[1]-.1*H,3 if H<=4.5 else 4) if method==1 else grid(B[1]+min(.1*H,.3),T[1]-min(.1*H,.3),c['ss']))
        for k,h in enumerate(levels):
            if method in (1,2):
                n=max(12,int(np.ceil(2*np.pi*radius/c['sf'])));th=np.linspace(0,2*np.pi,n+1);sec=np.column_stack([np.sin(th)*radius,np.cos(th)*radius])
            else:
                corners=np.array([[0,z+2],[x+2,z+2],[x+2,-z-2],[-x-2,-z-2],[-x-2,z+2],[0,z+2]])
                sec=np.vstack([a+np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/c['sf']))+1))[:-1,None]*(b-a) for a,b in zip(corners[:-1],corners[1:])]);sec=np.vstack([sec,sec[0]])
            p=center+sec[:,0,None]*e+sec[:,1,None]*f;p[:,1]=h;t=np.tile([center[0],h,center[2]],(len(p),1))
            groups.append(np.arange(len(q),len(q)+len(p)));q.extend(p);targets.extend(t)
    r=route(q,targets);r['groups']=groups;return r

def candidates(sc,expanded=False,voronoi=False):
    c=camera();p=[];t=[]
    if sc.sid=='S1':
        u,v=np.meshgrid(grid(-sc.L/2,sc.L/2,c['sf']),grid(-sc.W/2,sc.W/2,c['ss']));t0=sc.world(u.ravel(),v.ravel());ix=sc.target_tree.query(t0)[1];norm=sc.normals[ix]
    else:
        # Generic surface-normal candidates, independent of the proposed orbit module.
        ids=[]
        for j in range(len(sc.piers)):
            sub=np.flatnonzero(sc.component==j);uv=sc.uv[sub];key=np.floor(uv/np.array([c['sf'],c['ss']])).astype(int);_,idx=np.unique(key,axis=0,return_index=True);ids.extend(sub[idx])
        t0=sc.surf[ids];norm=sc.normals[ids]
    p0=t0+2*norm
    if voronoi:
        # Centroidal Voronoi partition on the unwrapped target coordinates, one Lloyd update.
        uv=sc.local(t0) if sc.sid=='S1' else sc.uv[sc.target_tree.query(t0)[1]]
        if len(uv)>4:
            vd=Voronoi(uv,qhull_options='Qbb Qc Qz QJ'); lab=cKDTree(uv).query(sc.uv)[1]
            for k in range(len(t0)):
                ii=np.flatnonzero(lab==k)
                if len(ii):t0[k]=np.average(sc.surf[ii],axis=0,weights=sc.weights[ii]);norm[k]=unit(np.mean(sc.normals[ii],axis=0))
            p0=t0+2*norm
    p.extend(p0);t.extend(t0)
    if expanded:
        for side in (-1,1):
            tangent=np.cross(norm,np.array([0,1.,0]));bad=np.linalg.norm(tangent,axis=1)<.1;tangent[bad]=sc.cross
            tangent=tangent/np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-9)
            new=p0+.55*side*tangent
            # Repulsive correction from occupied geometry; target attraction retained.
            for _ in range(8):
                d=sc.clearance(new);bad=d<SAFE+.1
                if not bad.any():break
                eps=.03;grad=np.column_stack([(sc.clearance(new+np.eye(3)[a]*eps)-sc.clearance(new-np.eye(3)[a]*eps))/(2*eps) for a in range(3)])
                grad/=np.maximum(np.linalg.norm(grad,axis=1,keepdims=True),1e-8);new[bad]+=(SAFE+.1-d[bad,None])*grad[bad]
            p.extend(new);t.extend(t0)
    p=np.asarray(p);t=np.asarray(t);ok=sc.clearance(p)>=SAFE+.04
    return route(p[ok],t[ok],note='通用表面法向候选视点；不调用本文随形或转场模块')

def nearest_order(q):
    n=len(q);used=np.zeros(n,bool);order=[int(np.argmin(q[:,0]))];used[order[0]]=True
    for _ in range(n-1):
        d=np.linalg.norm(q-q[order[-1]],axis=1);d[used]=np.inf;i=int(np.argmin(d));order.append(i);used[i]=True
    return np.array(order)
def opt_order(q,kind,seed,turn=False):
    rng=np.random.default_rng(seed);D=distance.cdist(q,q);n=len(q);base=nearest_order(q)
    def cost(o):
        v=q[o];val=D[o[:-1],o[1:]].sum()
        if turn and n>2:
            d=np.diff(v,axis=0);dn=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9);val+=.4*np.arccos(np.clip(np.sum(dn[:-1]*dn[1:],axis=1),-1,1)).sum()+.2*abs(d[:,1]).sum()
        return val
    if kind=='sa':
        cur=base.copy();current=cost(cur);best=cur.copy();bv=current;hist=[]
        for it in range(1200):
            a,b=sorted(rng.choice(n,2,False));p=cur.copy();p[a:b+1]=p[a:b+1][::-1];val=cost(p);temp=max(.005,3*(1-it/1200)**2)
            if val<current or rng.random()<math.exp(min(0,(current-val)/temp)):cur=p;current=val
            if current<bv:best=cur.copy();bv=current
            if it%20==0:hist.append(bv)
        return best,hist
    pop=[base.copy() for _ in range(20)]
    for o in pop[1:]:
        for _ in range(max(3,n//8)):
            a,b=sorted(rng.choice(n,2,False));o[a:b+1]=o[a:b+1][::-1]
    personal=[p.copy() for p in pop];scores=np.array([cost(p) for p in pop]);best=pop[int(scores.argmin())].copy();bestcost=min(scores);history=[]
    for it in range(60):
        for j,o in enumerate(pop):
            p=o.copy()
            if kind=='pso':
                # Discrete velocity: sampled swap sequences toward personal and global tours.
                for target in [personal[j],best]:
                    for ix in rng.choice(n,min(6,n),False):
                        if rng.random()<.55:
                            k=int(np.flatnonzero(p==target[ix])[0]);p[ix],p[k]=p[k],p[ix]
            else:
                # Order crossover, tournament elite parent, inversion mutation.
                other=pop[int(rng.integers(len(pop)))];a,b=sorted(rng.choice(n,2,False));segment=p[a:b+1];rest=[x for x in other if x not in set(segment)];p=np.array(rest[:a]+list(segment)+rest[a:])
            a,b=sorted(rng.choice(n,2,False));p[a:b+1]=p[a:b+1][::-1];val=cost(p)
            if val<cost(o):pop[j]=p
            if val<scores[j]:scores[j]=val;personal[j]=p.copy()
            if val<bestcost:bestcost=val;best=p.copy()
        history.append(bestcost)
    return best,history

def astar_connector(sc,a,b):
    # Voxel A*: generic geometry only; no proposed external-corridor routine.
    if min(sc.clearance(a+np.linspace(0,1,max(3,int(np.linalg.norm(b-a)/.12)+1))[:,None]*(b-a)))>=SAFE+.02:return [a,b]
    res=.4;lo=np.minimum(a,b)-4.;hi=np.maximum(a,b)+4.;start=tuple(np.rint((a-lo)/res).astype(int));goal=tuple(np.rint((b-lo)/res).astype(int));bounds=np.ceil((hi-lo)/res).astype(int)
    moves=[v for v in itertools.product((-1,0,1),repeat=3) if v!=(0,0,0)];move_array=np.array(moves);move_cost=np.linalg.norm(move_array,axis=1)*res;cache={};midcache={}
    def good(k):
        if k not in cache:cache[k]=bool(sc.clearance(lo+np.array(k)*res)[0]>=SAFE+.08)
        return cache[k]
    if not good(start) or not good(goal):return [a,b]
    queue=[(0.,start)];cost={start:0.};parent={};closed=set()
    while queue and len(closed)<40000:
        _,cur=heapq.heappop(queue)
        if cur in closed:continue
        if cur==goal:
            ids=[cur]
            while cur in parent:cur=parent[cur];ids.append(cur)
            pts=[a]+[lo+np.array(k)*res for k in ids[::-1]]+[b]
            # Line-of-sight shortening uses densely checked segments.
            result=[pts[0]];i=0
            while i<len(pts)-1:
                nxt=i+1
                for j in range(len(pts)-1,i,-1):
                    q=pts[i]+np.linspace(0,1,max(3,int(np.linalg.norm(pts[j]-pts[i])/.1)+1))[:,None]*(pts[j]-pts[i])
                    if np.min(sc.clearance(q))>=SAFE+.01:nxt=j;break
                result.append(pts[nxt]);i=nxt
            return result
        closed.add(cur)
        # Same 26-neighbour graph and thresholds; batch identical geometry queries.
        cur_array=np.array(cur);neighbors=cur_array+move_array;valid=np.flatnonzero(np.all((neighbors>=0)&(neighbors<=bounds),axis=1));keys=[tuple(neighbors[j]) for j in valid]
        missing=[k for k in keys if k not in cache]
        if missing:
            distances=sc.clearance(lo+np.array(missing)*res)
            cache.update((k,bool(d>=SAFE+.08)) for k,d in zip(missing,distances))
        candidates=[(j,k) for j,k in zip(valid,keys) if cache[k]];midkeys=[tuple(cur_array+neighbors[j]) for j,k in candidates];missing_mid=list(dict.fromkeys(k for k in midkeys if k not in midcache))
        if missing_mid:
            distances=sc.clearance(lo+np.array(missing_mid)*res/2)
            midcache.update((k,bool(d>=SAFE+.02)) for k,d in zip(missing_mid,distances))
        for (j,nb),midkey in zip(candidates,midkeys):
            if not midcache[midkey]:continue
            g=cost[cur]+move_cost[j]
            if g<cost.get(nb,np.inf):cost[nb]=g;parent[nb]=cur;heapq.heappush(queue,(g+np.linalg.norm(neighbors[j]-goal)*res,nb))
    return [a,b]
def connect(sc,r,order,use_astar):
    q=[];t=[];roles=[]
    for idx in order:
        p=r['q'][idx];tar=r['t'][idx]
        if q and use_astar:
            for mid in astar_connector(sc,q[-1],p)[1:-1]:q.append(mid);t.append(tar);roles.append('transition')
        q.append(p);t.append(tar);roles.append('inspection')
    return route(q,t,roles,note=r['note'])
def generic_method(sc,method,seed):
    cand=candidates(sc,expanded=method==7,voronoi=method==6)
    if method in (4,5):
        # Preserve all dense viewpoints. Optimize block order for scalable adaptation.
        order=nearest_order(cand['q']);blocks=np.array_split(order,max(2,int(np.ceil(len(order)/24))));centres=np.array([cand['q'][b].mean(0) for b in blocks]);o,hist=opt_order(centres,'pso' if method==4 else 'ga',seed);order=np.concatenate([blocks[i] for i in o])
    else:
        mat=cover_matrix(sc,cand);remaining=np.ones(len(sc.surf),bool);selected=[]
        while remaining.any():
            gain=mat[:,remaining]@sc.weights[remaining]
            if selected:gain[selected]=-1
            idx=int(np.argmax(gain))
            if gain[idx]<=1e-10:break
            selected.append(idx);remaining[mat[idx]]=False
        if len(selected)<2:raise RuntimeError('Insufficient visible candidates')
        sub=cand['q'][selected];o,hist=opt_order(sub,'pso' if method==6 else 'sa',seed,turn=True);order=np.array(selected)[o]
    dump(ARCH/f'{sc.sid}_M{method}_{seed}_收敛.json',{'objective':hist,'seed':seed,'candidate_count':len(cand['q']),'selected_count':len(order),'population':20,'iterations':60})
    return connect(sc,cand,order,method in (5,6,7))

def safety_route(sc,r,level):
    r=copy.deepcopy(r)
    if level==2 and sc.sid!='S1':return r
    if sc.sid!='S1':
        # Remove body margin and external transitions. Preserve photo order and same layer topology.
        mask=r['roles']=='inspection';r=route(r['q'][mask],r['t'][mask],ref=2.)
        vec=r['q']-r['t'];r['q']-=.45*vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-8)
    if level==0:return r
    q=r['q'].copy()
    if sc.sid=='S1' and level==2:
        # Envelope of known stress-test obstacles; modify an isolated research path only.
        for ob in sc.obstacles:
            c=np.array(ob['center']);size=np.array(ob['size']);uv=sc.local(q);ocu=sc.local(c[None])[0];a=abs(uv[:,0]-ocu[0]);b=abs(uv[:,1]-ocu[1]);halo=2.
            w=np.clip(1-np.maximum((a-size[0]/2)/halo,(b-size[2]/2)/halo),0,1)
            required=c[1]-size[1]/2-r['ref'];q[:,1]=np.minimum(q[:,1],q[:,1]*(1-w)+required*w)
    for _ in range(20):
        d=sc.clearance(q);bad=d<SAFE+.02
        if not bad.any():break
        if sc.sid=='S1':q[bad,1]-=SAFE+.03-d[bad]
        else:
            eps=.02;grad=np.column_stack([(sc.clearance(q+np.eye(3)[a]*eps)-sc.clearance(q-np.eye(3)[a]*eps))/(2*eps) for a in range(3)]);grad/=np.maximum(np.linalg.norm(grad,axis=1,keepdims=True),1e-9);q[bad]+=(SAFE+.03-d[bad,None])*grad[bad]
    r['q']=q;return r

def run():
    start=time.time();scenes={s:Scene(s) for s in NAMES};proc=build_production();results={};routes={};std=[];tasks=[];safety=[];comparison=[]
    for sid,sc in scenes.items():
        print('STANDARD',sid,flush=True);r=production(sc,proc);e=evaluate(sc,r);results[(sid,'T1')]=e;routes[(sid,'T1')]=r;std.append({'场景':sid+' '+NAMES[sid],**e['metrics']});print(e['metrics'],flush=True)
    for tid,name,d,rf,rs in TASKS:
        print('TASK',tid,flush=True)
        if tid=='T1':r=routes[('S1','T1')];e=results[('S1','T1')]
        else:r=production(scenes['S1'],proc,d,rf,rs);e=evaluate(scenes['S1'],r);routes[('S1',tid)]=r;results[('S1',tid)]=e
        c=camera(d,rf,rs);tasks.append({'工况':tid,'任务名称':name,'离面距离_do_m':d,'前向重叠率_rf_%':rf,'旁向重叠率_rs_%':rs,'GSD_mm每px':c['gsd'],'拍照间距_sf_m':c['sf'],'航带间距_ss_m':c['ss'],'拍照航点数':e['metrics']['拍照航点数'],'覆盖率_C_%':e['metrics'][METRICS[0]]})
    # Fixed, explicitly labelled obstacle for S1 safety pressure test.
    stress=copy.deepcopy(scenes['S1']);q=routes[('S1','T1')]['q'];i=len(q)//2+10;c=(q[i]+q[i+1])/2;stress.obstacles=[{'center':c.tolist(),'size':[.45,1.3,.45],'category':'可控安全测试障碍（非实桥观测）'}];scenes['S1安全']=stress
    for sid in NAMES:
        sc=stress if sid=='S1' else scenes[sid]
        for a in range(3):
            key=f'A{a}';print('SAFETY',sid,key,flush=True);r=safety_route(sc,routes[(sid,'T1')],a);e=evaluate(sc,r,False);routes[(sid,key)]=r;results[(sid,key)]=e;safety.append({'编号':f'SF{len(safety)+1}','结构':sid+' '+NAMES[sid],'安全策略':['A0 无安全约束','A1 航点安全','A2 完整安全（本文）'][a],**e['metrics'],'安全判定':'通过' if e['metrics'][METRICS[3]]>=SAFE else '未通过'})
    for sid in NAMES:
        sc=scenes[sid]
        for method in range(1,9):
            key=f'M{method}';print('COMPARE',sid,key,flush=True)
            if method==8:r=routes[(sid,'T1')];e=results[(sid,'T1')]
            elif method<=3:r=planar(sc.planning_scene(),method) if sid=='S1' else pier_baseline(sc.planning_scene(),method);e=evaluate(sc,r)
            else:r=generic_method(sc.planning_scene(),method,SEED+method);e=evaluate(sc,r)
            routes[(sid,key)]=r;results[(sid,key)]=e;comparison.append({'结构':sid+' '+NAMES[sid],'方法':METHODS[method-1],**e['metrics']});print(e['metrics'],flush=True)
            with (ARCH/'运行检查点.pkl').open('wb') as f:pickle.dump((scenes,routes,results,std,tasks,safety,comparison),f)
    proc.terminate();dump(ARCH/'执行摘要.json',{'seconds':time.time()-start,'standard_runs':3,'task_runs':9,'safety_runs':9,'comparison_runs':24,'seed':SEED,'safe':SAFE,'segment_step':STEP})
    with (ARCH/'完整结果.pkl').open('wb') as f:pickle.dump((scenes,routes,results,std,tasks,safety,comparison),f)
    return scenes,routes,results,std,tasks,safety,comparison

if __name__=='__main__':run()
