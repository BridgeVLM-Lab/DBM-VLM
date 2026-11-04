"""Final protocol runner, extending the existing second-round engine.
Never loads route/result pickles or workbook metrics from previous rounds.
"""
from pathlib import Path
import sys, copy, json, hashlib, pickle, time, itertools, argparse
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from 最终几何 import FinalScene, FullSurfaceScene, body_distance, horizontal_ring, unit, grid, ex
import 第二轮实验 as previous

CODE=Path(__file__).resolve().parent
W=Path('H:\\0.博士-研究\\航线\\2.AstraUltra_Final\\04_复现与核验');W.mkdir(exist_ok=True)
RAW=W/'运行记录';RAW.mkdir(exist_ok=True)
STAGE=Path('H:\\0.博士-研究\\航线\\2.AstraUltra_Final\\02_最终实验数据');STAGE.mkdir(exist_ok=True)
previous.W=W;previous.ex.ARCH=RAW;ex.ARCH=RAW;ex.SAFE=previous.SAFE=1.0
(W/'method_runs_raw').mkdir(exist_ok=True)
SEEDS=list(range(202609130,202609140))
SECTIONS=ex.SECTIONS;METRICS=ex.METRICS;METHODS=ex.METHODS
NAMES={'S1':'桥梁上部结构全表面','S2':'连续桥墩','S3':'椭圆斜墩'}
COUNTS={}
VIEW_COUNTS={}
POINT_CLEARANCE={}

def dump(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    def enc(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,Path):return str(x)
        raise TypeError(type(x))
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=enc),encoding='utf-8')
def snapshot(name,x):
    with (RAW/(name+'.pkl')).open('wb') as f:pickle.dump(x,f)
def route(q,t,roles=None,ref=2.,right=None):
    r=ex.route(q,t,roles,ref);r['right']=np.asarray(right) if right is not None else np.tile([0,1.,0],(len(q),1));return r
def uniform_counts(sc,r):
    ids=np.flatnonzero(r['roles']=='inspection');ix=ids[np.lexsort(np.column_stack([r['q'][ids],r['t'][ids],r['right'][ids]]).T)]
    h=hashlib.sha256(sc.surf.tobytes()+sc.normals.tobytes()+str(sc.obstacles).encode())
    scene_key=h.digest()+str(getattr(sc,'ray_tolerance',.12)).encode()
    for name in ['q','t','right']:h.update(np.ascontiguousarray(r[name][ix]).tobytes())
    if getattr(sc,'measured_surface',False):
        faces=np.asarray(r['surface_id']);assert np.all(np.isin(faces[ids],[0,1,2,3]))
        h.update(faces[ix].tobytes());h.update(str(sc.ray_tolerance).encode())
    key=h.hexdigest()
    if key in COUNTS:return COUNTS[key].copy(),key
    counts=np.zeros(len(sc.surf),dtype=np.int32);assigned=np.asarray(r.get('surface_id',np.full(len(r['q']),-1)))
    for i in ids:
        view_key=(scene_key,tuple(r['q'][i]),tuple(r['t'][i]),tuple(r['right'][i]),int(assigned[i]))
        if view_key in VIEW_COUNTS:
            counts[VIEW_COUNTS[view_key]]+=1;continue
        eye=r['q'][i];view,right,up=previous.independent_frame(r,i);delta=sc.surf-eye;depth=delta@view
        visible=(depth>.05)&(abs(delta@right)<=depth*ex.TH)&(abs(delta@up)<=depth*ex.TV)&(np.sum((eye-sc.surf)*sc.normals,axis=1)>0)
        if getattr(sc,'full_surface',False):visible&=sc.component==r['surface_id'][i]
        j=np.flatnonzero(visible)
        if len(j):visible[j[sc.blocked_rays(eye,sc.surf[j])]]=False
        counts+=visible;VIEW_COUNTS[view_key]=np.flatnonzero(visible).astype(np.int32)
    COUNTS[key]=counts.copy();return counts,key
def evaluate(sc,r,roi=None):
    start=time.perf_counter();d=sc.metric_distance(r) if getattr(sc,'measured_surface',False) else sc.target_distance(r['q']);clear=sc.clearance(r['q']);length,mins=previous.segments(sc,r['q']);mask=r['roles']=='inspection';counts,key=uniform_counts(sc,r)
    roi=np.ones(len(sc.surf),bool) if roi is None else np.asarray(roi,bool);weights=sc.weights[roi];c=counts[roi];mean=np.average(c,weights=weights);sd=np.sqrt(np.average((c-mean)**2,weights=weights));ref=r['ref']
    metrics={METRICS[0]:float(np.average(c>0,weights=weights)*100),METRICS[1]:float(np.mean(abs(d[mask]-ref))) if mask.any() else None,METRICS[2]:float(np.std(d[mask])) if mask.any() else None,METRICS[3]:float(min(mins.min(),clear.min())),METRICS[4]:float(length.sum()),'拍照航点数':int(mask.sum()),'转场航点数':int((~mask).sum()),'不安全航段数':int((mins<1-1e-7).sum()),'不安全航点数':int((clear<1-1e-7).sum()),'碰撞航段数':int((mins<=0).sum()),'有效参考距离_m':ref,'观测次数均值':float(mean),'观测次数标准差':float(sd),'观测次数变异系数':float(sd/mean) if mean else None,'计数原始最小值':int(c.min()),'计数原始最大值':int(c.max()),'评价面积_m2':float(weights.sum()),'评价耗时_s':time.perf_counter()-start}
    if r.get('evaluation_mode')=='discrete_targets':
        target_counts=np.zeros(len(r['target_xyz']),int)
        for i in np.flatnonzero(mask):
            eye=r['q'][i];v,rr,up=previous.independent_frame(r,i);delta=r['target_xyz']-eye;depth=delta@v
            visible=(depth>.05)&(abs(delta@rr)<=depth*ex.TH)&(abs(delta@up)<=depth*ex.TV)&(r['target_faces']==r['surface_id'][i])
            j=np.flatnonzero(visible)
            if len(j):visible[j[sc.blocked_rays(eye,r['target_xyz'][j])]]=False
            target_counts+=visible
        metrics.update({METRICS[0]:None,'评价面积_m2':None,'有效观测目标数':int((target_counts>0).sum()),'目标总数':len(target_counts),'目标完成率_%':float(np.mean(target_counts>0)*100),'评价类型':'离散目标，不采用面域覆盖率'})
    else:target_counts=None
    return {'metrics':metrics,'counts':counts,'distance':d,'clearance':clear,'segment_clearance':mins,'segment_length':length,'roi':roi,'observation_hash':key,'target_counts':target_counts}
def safe_edge(sc,a,b,margin=.025):
    length=float(np.linalg.norm(b-a));values=[]
    for p in [a,b]:
        key=(id(sc),tuple(np.asarray(p,float)))
        if key not in POINT_CLEARANCE:POINT_CLEARANCE[key]=float(sc.clearance(np.asarray(p)[None])[0])
        values.append(POINT_CLEARANCE[key])
    # Exact distance is 1-Lipschitz: this bound certifies short segments without
    # thousands of redundant queries. It never relaxes the safety threshold.
    if min(values)-length/2>=1+margin:return True
    if min(values)<1+margin:return False
    n=max(2,int(np.ceil(length/.04))+1);return sc.clearance(a+np.linspace(0,1,n)[:,None]*(b-a)).min()>=1+margin
def center_y(g,y):
    B=np.array(g['bottom_center']);a=unit(g['vertical_axis']);return B+a*((y-B[1])/a[1])
def proposed_connection(sc,a,b):
    if safe_edge(sc,a,b):return np.array([a,b])
    if getattr(sc,'full_surface',False):return full_surface_connection(sc,a,b)
    if sc.sid!='S3':return previous.author_connector(sc,a,b)
    g=sc.structure['pier_instances'][0];ca=center_y(g,a[1]);cb=center_y(g,b[1]);va=unit((a-ca)*[1,0,1]);vb=unit((b-cb)*[1,0,1])
    # Mandatory three-phase layer transfer: horizontal outward move, vertical
    # altitude change in one exterior shaft, horizontal entry to the next ring.
    choices=[];midcenter=(ca+cb)/2;base_radius=max(np.linalg.norm((a-ca)*[1,0,1]),np.linalg.norm((b-cb)*[1,0,1]))+np.linalg.norm((ca-cb)*[1,0,1])*.5+.3
    for radius in base_radius+np.array([0.,.5,1.,2.,3.,5.]):
        for angle in np.linspace(0,2*np.pi,48,endpoint=False):
            gate=midcenter+radius*np.array([np.cos(angle),0.,np.sin(angle)]);ga=gate.copy();gb=gate.copy();ga[1]=a[1];gb[1]=b[1];candidate=np.array([a,ga,gb,b]);length=np.linalg.norm(np.diff(candidate,axis=0),axis=1).sum()
            choices.append((length,candidate))
    for _,candidate in sorted(choices,key=lambda v:v[0]):
        if all(safe_edge(sc,p,q,.025) for p,q in zip(candidate[:-1],candidate[1:])):return candidate
    raise RuntimeError('S3水平外移—竖直转层—水平进入连接失败，禁止降级为穿体直连')
def connect_proposed(sc,r):
    q=[];t=[];roles=[];right=[];groups=[];component=[];faces=[];regions=[];edge_roles=[]
    for p,d in zip(r['q'],sc.clearance(r['q'])):POINT_CLEARANCE[id(sc),tuple(np.asarray(p,float))]=float(d)
    for i,p in enumerate(r['q']):
        if i:
            path=proposed_connection(sc,q[-1],p)
            for mid in path[1:-1]:q.append(mid);t.append(r['t'][i]);roles.append('transition');right.append(r['right'][i]);groups.append(-1);component.append(-1);faces.append(-1);regions.append(0);edge_roles.append('transition')
            trans=(r['roles'][i-1]!='inspection' or r['roles'][i]!='inspection' or r.get('surface_id',np.zeros(len(r['q'])))[i-1]!=r.get('surface_id',np.zeros(len(r['q'])))[i] or len(path)>2)
            if 'region_id' in r:trans|=bool(r['region_id'][i-1]!=r['region_id'][i])
            edge_roles.append('transition' if trans else r.get('segment_role',['inspection']*(len(r['q'])-1))[i-1])
        q.append(p);t.append(r['t'][i]);roles.append(r['roles'][i]);right.append(r['right'][i]);groups.append(r.get('ring_id',np.full(len(r['q']),-1))[i]);component.append(r.get('component_id',np.full(len(r['q']),-1))[i])
        faces.append(r.get('surface_id',np.full(len(r['q']),-1))[i]);regions.append(r.get('region_id',np.zeros(len(r['q']),int))[i])
    out=route(q,t,roles,r['ref'],right);out['ring_id']=np.array(groups);out['component_id']=np.array(component);out['groups']=r.get('groups',[])
    if getattr(sc,'full_surface',False):out.update(surface_id=np.array(faces),region_id=np.array(regions),segment_role=np.array(edge_roles))
    for key in ['regions','task_name','roi_bounds','lanes','target_uv','target_xyz','target_faces','evaluation_mode','visit_order']:
        if key in r:out[key]=r[key]
    return out
def pier_photos(sc,d=2.,rf=70,rs=50,stress=False):
    cam=ex.camera(d,rf,rs);q=[];t=[];right=[];roles=[];gids=[];cids=[];groups=[]
    for j,g in enumerate(sc.structure['pier_instances']):
        B=np.array(g['bottom_center']);T=np.array(g['top_center']);lo=B[1]+.1*(T[1]-B[1]);hi=T[1]-.1*(T[1]-B[1])
        if sc.ground is not None:lo=max(lo,sc.ground+1.06);hi=min(hi,sc.cap[0][1]-sc.cap[2][1]-1.06)
        if hi<lo:raise RuntimeError('墩柱没有满足顶底净空的观测层')
        for k,y in enumerate(grid(lo,hi,cam['ss'])):
            pts,tar,c=horizontal_ring(g,y,d,cam['sf']);pts=pts[:-1];tar=tar[:-1]
            if sc.sid=='S3':tar=np.tile(c,(len(pts),1))
            if stress:
                start=(int(np.argmin(pts[:,0])) if j==0 else int(np.argmax(pts[:,0]))) if sc.sid=='S2' else (0 if k%2==0 else len(pts)//2)
                pts=np.roll(pts,-start,axis=0);tar=np.roll(tar,-start,axis=0)
            n=len(pts);pts=np.vstack([pts,pts[0]]);tar=np.vstack([tar,tar[0]]);gid=len(groups)
            groups.append({'ring_id':gid,'component':j,'height_m':float(y),'center':c.tolist(),'photos':n})
            q.extend(pts);t.extend(tar);right.extend(np.tile([0,1.,0],(n+1,1)));roles.extend(['inspection']*n+['transition']);gids.extend([gid]*(n+1));cids.extend([j]*(n+1))
    r=route(q,t,roles,d,right);r['ring_id']=np.array(gids);r['component_id']=np.array(cids);r['groups']=groups;return r
def proposed(sc,proc,d=2.,rf=70,rs=50):
    ps=sc.planning_scene()
    if getattr(ps,'full_surface',False):return full_surface_route(ps,proc,d,rf,rs)
    if sc.sid=='S1':r=ex.production(ps,proc,d,rf,rs);r['ref']=d;r['right']=np.tile(ps.cross,(len(r['q']),1))
    else:r=pier_photos(ps,d,rf,rs)
    r=previous.repair_points(ps,r,margin=.035);return connect_proposed(ps,r)
def task_roi_route(sc,bounds,d,rf,rs):
    u0,u1,v0,v1=bounds;cam=ex.camera(d,rf,rs);u=grid(u0,u1,cam['sf']);v=grid(v0,v1,cam['ss']);targets=[];groups=[]
    for i,vv in enumerate(v):
        uu=u if i%2==0 else u[::-1];pts=sc.world(uu,np.full(len(uu),vv));groups.append({'lane':i,'v':vv});targets.extend(pts)
    t=np.array(targets);r=route(t-[0,d,0],t,ref=d,right=np.tile(sc.cross,(len(t),1)));r=previous.repair_points(sc,r,margin=.035);r=connect_proposed(sc,r);r['roi_bounds']=bounds;r['lanes']=len(v)
    mask=(sc.uv[:,0]>=u0)&(sc.uv[:,0]<=u1)&(sc.uv[:,1]>=v0)&(sc.uv[:,1]<=v1)
    return r,mask

def full_surface_connection(sc,a,b):
    """Visibility graph on outside offset planes, tested against closed 3D mesh."""
    import heapq
    basis=np.column_stack([sc.axis,[0,1.,0],sc.cross]);aa=(a-sc.origin)@basis;bb=(b-sc.origin)@basis
    local=(sc.mesh_triangles.reshape(-1,3)-sc.origin)@basis;lo=local.min(0)-1.30;hi=local.max(0)+1.30
    nodes=[aa,bb]
    for p in [aa,bb]:
        for j in range(3):
            for bound in [lo[j],hi[j]]:v=p.copy();v[j]=bound;nodes.append(v)
    nodes.extend(np.array(x) for x in itertools.product(*zip(lo,hi)))
    nodes=sc.origin+np.array(nodes)@basis.T;D=ex.distance.cdist(nodes,nodes);cost={0:0.};parent={};heap=[(0.,0)];closed=set()
    while heap:
        value,i=heapq.heappop(heap)
        if i in closed:continue
        if i==1:
            ids=[i]
            while i in parent:i=parent[i];ids.append(i)
            return nodes[ids[::-1]]
        closed.add(i)
        for j in np.argsort(D[i])[1:]:
            nd=value+D[i,j]
            if j not in closed and nd<cost.get(j,np.inf) and safe_edge(sc,nodes[i],nodes[j],.035):cost[j]=nd;parent[j]=i;heapq.heappush(heap,(nd,int(j)))
    raise RuntimeError('全表面桥体外侧没有找到安全转场，禁止输出穿结构直线')

def face_route(sc,face,bounds,d,rf,rs,flat=False):
    cam=ex.camera(d,rf,rs);u0,u1,w0,w1=bounds;us=np.array([u0]) if u0==u1 else grid(u0,u1,cam['sf']);ws=np.array([w0]) if w0==w1 else grid(w0,w1,cam['ss']);uv=[]
    for i,w in enumerate(ws):uv.extend(np.column_stack([us if i%2==0 else us[::-1],np.full(len(us),w)]))
    uv=np.array(uv);t=sc.surface_point(face,uv[:,0],uv[:,1])
    if flat and face==2:t[:,1]=np.median(t[:,1]) if flat==1 else np.mean(t[:,1])
    if face==0:
        normal=unit(np.array([0,1.,0])-sc.top_coef[0]*sc.axis-sc.top_coef[1]*sc.cross);right=sc.cross
    elif face==2:normal=np.array([0,-1.,0]);right=sc.cross
    else:normal=sc.cross*(1 if face==1 else -1);right=np.array([0,1.,0])
    q=t+d*normal
    if getattr(sc,'measured_surface',False) and not flat:
        from 最终几何 import mesh_distance
        for _ in range(8):
            error=d-mesh_distance(q,*sc.face_bvhs[face]);q+=error[:,None]*normal
    r=route(q,t,ref=d,right=np.tile(right,(len(t),1)));r['surface_id']=np.full(len(t),face);r['lanes']=len(ws);return r

def merge_faces(parts,d=2.):
    r=route(np.vstack([p['q'] for p in parts]),np.vstack([p['t'] for p in parts]),np.concatenate([p['roles'] for p in parts]),d,np.vstack([p['right'] for p in parts]));r['surface_id']=np.concatenate([p['surface_id'] for p in parts]);r['region_id']=np.concatenate([p.get('region_id',np.zeros(len(p['q']),int)) for p in parts]);return r

def pca_face_route(sc,face,d,rf,rs):
    """M3: independent per-face PCA plane and bounding-box raster, no conforming envelope."""
    width=sc.surface_ranges[face][1]-sc.surface_ranges[face][0]
    u,w=np.meshgrid(np.linspace(sc.umin,sc.umax,41),np.linspace(0,width,37))
    points=sc.surface_point(face,u.ravel(),w.ravel());center=points.mean(0)
    _,vectors=np.linalg.eigh(np.cov((points-center).T));normal=vectors[:,0];e=vectors[:,2]
    hint=np.array([0,1.,0]) if face==0 else (np.array([0,-1.,0]) if face==2 else sc.cross*(1 if face==1 else -1))
    if normal@hint<0:normal=-normal
    if e@sc.axis<0:e=-e
    cross=np.cross(normal,e);uv=np.column_stack([(points-center)@e,(points-center)@cross]);cam=ex.camera(d,rf,rs)
    lo=uv.min(0);hi=uv.max(0);xs=np.linspace(lo[0],hi[0],int(np.ceil((hi[0]-lo[0])/cam['sf']))+1);ys=np.linspace(lo[1],hi[1],int(np.ceil((hi[1]-lo[1])/cam['ss']))+1)
    grid=np.array([(x,y) for j,y in enumerate(ys) for x in (xs if j%2==0 else xs[::-1])]);targets=center+grid[:,0,None]*e+grid[:,1,None]*cross
    r=route(targets+d*normal,targets,ref=d,right=np.tile(cross,(len(targets),1)));r['surface_id']=np.full(len(targets),face);return r

def full_surface_route(sc,proc,d=2.,rf=70,rs=50,method=8):
    parts=[]
    for face in range(4):
        if method==3:
            parts.append(pca_face_route(sc,face,d,rf,rs));continue
        if face==2 and method==8 and not getattr(sc,'measured_surface',False):
            p=ex.production(sc,proc,d,rf,rs);p['ref']=d;p['right']=np.tile(sc.cross,(len(p['q']),1));p['surface_id']=np.full(len(p['q']),2)
        else:
            width=sc.surface_ranges[face][1]-sc.surface_ranges[face][0]
            p=face_route(sc,face,[sc.umin,sc.umax,0,width],d,rf,rs,flat=method if method<4 else False)
            if method==1:
                # Original fixed world-axis template, independently on each common face.
                # Project global-X onto the face for its raster orientation.
                normal=unit(p['q'][0]-p['t'][0]);direction=unit(np.array([1.,0,0])-normal*normal[0]);trans=unit(np.cross(normal,direction));c=p['t'].mean(0);xyz=p['t']-c;limits=np.array([np.min(xyz@direction),np.max(xyz@direction),np.min(xyz@trans),np.max(xyz@trans)]);cam=ex.camera();a=grid(limits[0],limits[1],cam['sf']);b=grid(limits[2],limits[3],cam['ss']);tar=[]
                for i,v in enumerate(b):tar.extend(c+(a if i%2==0 else a[::-1])[:,None]*direction+v*trans)
                tar=np.array(tar);p=route(tar+d*normal,tar,ref=d,right=np.tile(trans,(len(tar),1)));p['surface_id']=np.full(len(tar),face)
        parts.append(p)
    r=merge_faces(parts,d)
    if method==8:r=previous.repair_points(sc,r,margin=.045);r=connect_proposed(sc,r)
    return r

def legacy_full_supplemental(sc):
    answer={};regions=[];parts=[];union=np.zeros(len(sc.surf),bool)
    # P1 retains one underside patch at the same physical location as before.
    w=sc.W/2;r=face_route(sc,2,[-3,3,w-2.5,w+2.5],1.5,70,50);r['roi_bounds']=[-3,3,-2.5,2.5];r=connect_proposed(sc,previous.repair_points(sc,r,.035));mask=(sc.component==2)&(abs(sc.uv[:,0])<=3)&(abs(sc.uv[:,1]-(sc.surface_ranges[2][0]+w))<=2.5);answer['P1']=(r,mask)
    # Five distinct physical targets across deck, both sides and underside.
    specs=[(0,-8,sc.W*.30),(1,6,(sc.surface_ranges[1][1]-sc.surface_ranges[1][0])*.5),(2,-6,sc.W*.65),(3,7,(sc.surface_ranges[3][1]-sc.surface_ranges[3][0])*.5),(0,8,sc.W*.70)]
    tar=[];q=[];rights=[];faces=[]
    for f,u,w in specs:
        tt=sc.surface_point(f,np.array([u]),np.array([w]))[0];normal=np.array([0,1.,0]) if f==0 else (np.array([0,-1.,0]) if f==2 else sc.cross*(1 if f==1 else -1));tar.append(tt);q.append(tt+2*normal);rights.append(sc.cross if f in [0,2] else [0,1.,0]);faces.append(f)
    tar=np.array(tar);q=np.array(q);cost=np.zeros((5,5))
    for i in range(5):
        for j in range(i+1,5):path=proposed_connection(sc,q[i],q[j]);cost[i,j]=cost[j,i]=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    order=min(([0]+list(p) for p in itertools.permutations(range(1,5))),key=lambda o:sum(cost[o[i-1],o[i]] for i in range(1,5)))
    r=route(q[order],tar[order],right=np.array(rights)[order]);r['surface_id']=np.array(faces)[order];r.update(target_xyz=tar,visit_order=[i+1 for i in order]);r=connect_proposed(sc,r);mask=np.zeros(len(sc.surf),bool);mask[sc.target_tree.query(tar)[1]]=True;answer['P2']=(r,mask)
    # P3 one patch on deck, right side, and underside, with safe outside transfers.
    for i,(f,u,w) in enumerate([(0,-7,sc.W*.3),(1,0,(sc.surface_ranges[1][1]-sc.surface_ranges[1][0])*.5),(2,7,sc.W*.65)]):
        width=min(3.,(sc.surface_ranges[f][1]-sc.surface_ranges[f][0])*.8);bounds=[u-2,u+2,w-width/2,w+width/2];r=face_route(sc,f,bounds,2.,70,50);r['region_id']=np.full(len(r['q']),i+1);parts.append(r);regions.append({'id':i+1,'surface_id':f,'surface_name':sc.surface_names[f],'bounds':bounds,'lanes':r['lanes']});union|=(sc.component==f)&(sc.uv[:,0]>=bounds[0])&(sc.uv[:,0]<=bounds[1])&(sc.uv[:,1]>=sc.surface_ranges[f][0]+bounds[2])&(sc.uv[:,1]<=sc.surface_ranges[f][0]+bounds[3])
    r=merge_faces(parts);r.update(regions=regions,task_name='三局域面精检');r=connect_proposed(sc,previous.repair_points(sc,r,.035));answer['P3']=(r,union);return answer
def full_supplemental(sc):
    """Five latest tasks; ROI union and discrete targets are different estimands."""
    results={}
    def patch(face,u,frac,du=2.5,dw=1.5):
        width=sc.surface_ranges[face][1]-sc.surface_ranges[face][0]
        w=frac*width;half=min(dw,width*.38)
        return face,[u-du,u+du,max(0,w-half),min(width,w+half)]
    specs={'P1':[patch(2,0,.5,3,2.5)],'P2':[patch(1,0,.5,3,1.3)],
           'P4':[patch(2,-8,.25,2,1.5),patch(2,0,.7,2,1.5),patch(2,8,.4,2,1.5)],
           'P5':[patch(0,-7,.3,2,1.5),patch(1,0,.5,2,1.2),patch(2,7,.65,2,1.5)]}
    names={'P1':'梁底单面域精查','P2':'桥侧单面域精查','P3':'五目标定点复核','P4':'同表面三局域精检','P5':'跨表面三局域精检'}
    for key,items in specs.items():
        parts=[];regions=[];roi=np.zeros(len(sc.surf),bool);d=1.5 if key in ['P1','P2'] else 2.
        for i,(face,bounds) in enumerate(items):
            r=face_route(sc,face,bounds,d,70,50);r['region_id']=np.full(len(r['q']),i+1);parts.append(r)
            u,w=sc.face_uv.T
            roi|=(sc.component==face)&(u>=bounds[0])&(u<=bounds[1])&(w>=bounds[2])&(w<=bounds[3])
            regions.append({'id':i+1,'surface_id':face,'surface_name':sc.surface_names[face],'bounds':bounds,'lanes':r['lanes']})
        r=merge_faces(parts,d);r.update(regions=regions,task_name=names[key]);r=connect_proposed(sc,previous.repair_points(sc,r,.035));results[key]=(r,roi)
    # Five individual measured points, not five small area ROIs.
    faces=np.array([0,1,2,3,0]);us=[-8,6,-6,7,8];fractions=[.3,.5,.65,.5,.7];parts=[]
    for face,u,fraction in zip(faces,us,fractions):
        w=fraction*(sc.surface_ranges[face][1]-sc.surface_ranges[face][0]);parts.append(face_route(sc,int(face),[u,u,w,w],2.,70,50))
    r=previous.repair_points(sc,merge_faces(parts),.035);targets=r['t'].copy();cost=np.zeros((5,5))
    for i in range(5):
        for j in range(i+1,5):
            path=proposed_connection(sc,r['q'][i],r['q'][j]);cost[i,j]=cost[j,i]=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    order=min(itertools.permutations(range(5)),key=lambda o:sum(cost[o[i-1],o[i]] for i in range(1,5)));order=np.array(order)
    for key in ['q','t','right','roles','surface_id','region_id']:r[key]=r[key][order]
    r.update(target_xyz=targets,target_faces=faces,visit_order=(order+1).tolist(),task_name=names['P3'],evaluation_mode='discrete_targets')
    r=connect_proposed(sc,r);roi=np.zeros(len(sc.surf),bool);roi[sc.target_tree.query(targets)[1]]=True;results['P3']=(r,roi)
    return {key:results[key] for key in ['P1','P2','P3','P4','P5']}

def supplemental(sc):
    if getattr(sc,'full_surface',False):return full_supplemental(sc)
    results={};u=(sc.umin+sc.umax)/2;v=(sc.vmin+sc.vmax)/2
    r,mask=task_roi_route(sc,[u-3,u+3,v-2.5,v+2.5],1.5,70,50);results['P1']=(r,mask)
    # Fixed separated targets use the same surface/coordinate definition as the full task.
    uv=np.array([[-.30,-.25],[.25,-.22],[-.2,.26],[.30,.27],[.02,.03]])*np.array([sc.L,sc.W]);target=sc.world(uv[:,0],uv[:,1]);q=target-[0,2.,0];anchor=q[0]
    costs=np.zeros((5,5))
    for i in range(5):
        for j in range(i+1,5):
            path=proposed_connection(sc,q[i],q[j]);costs[i,j]=costs[j,i]=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    candidates=list(itertools.permutations(range(1,5)));order=min(([0]+list(p) for p in candidates),key=lambda ids:sum(costs[ids[i-1],ids[i]] for i in range(1,5)))
    r=route(q[order],target[order],right=np.tile(sc.cross,(5,1)));r=connect_proposed(sc,r);r['target_uv']=uv;r['target_xyz']=target;r['visit_order']=[i+1 for i in order]
    mask=np.zeros(len(sc.surf),bool);mask[sc.target_tree.query(target)[1]]=True;results['P2']=(r,mask)
    r,mask=multi_roi_route(sc);results['P3']=(r,mask)
    return results

def multi_roi_route(sc):
    """P3: three separated 4x3 m patches, using existing camera and connectors."""
    centers=np.array([[-7.,-6.],[0.,5.],[7.,-4.]])
    parts=[];regions=[];roi=np.zeros(len(sc.surf),bool)
    for i,(u,v) in enumerate(centers):
        bounds=[u-2,u+2,v-1.5,v+1.5]
        assert sc.umin<=bounds[0]<bounds[1]<=sc.umax and sc.vmin<=bounds[2]<bounds[3]<=sc.vmax
        r,mask=task_roi_route(sc,bounds,2.,70,50)
        assert not np.any(roi&mask)
        roi|=mask;parts.append(r);regions.append({'id':i+1,'bounds':bounds,'lanes':r['lanes']})
    q=[];t=[];roles=[];right=[];region_id=[];segment_role=[]
    def append(point,target,role,camera_right,region,edge_role=None):
        if q:segment_role.append(edge_role or 'inspection')
        q.append(point);t.append(target);roles.append(role);right.append(camera_right);region_id.append(region)
    for i,r in enumerate(parts):
        if i:
            connection=proposed_connection(sc,np.asarray(q[-1]),r['q'][0])
            for point in connection[1:-1]:append(point,r['t'][0],'transition',r['right'][0],0,'transition')
        for j,point in enumerate(r['q']):
            edge='transition' if (j==0 and i) or (j and (r['roles'][j-1]!='inspection' or r['roles'][j]!='inspection')) else 'inspection'
            append(point,r['t'][j],r['roles'][j],r['right'][j],i+1,edge)
    result=route(q,t,roles,2.,right);result.update(region_id=np.array(region_id),segment_role=np.array(segment_role),regions=regions,task_name='三局域面精检',lanes=sum(r['lanes'] for r in parts))
    return result,roi
def real_beam_stress(sc):
    if getattr(sc,'full_surface',False):
        u=0.;width=sc.surface_ranges[0][1];top=sc.surface_point(0,u,width-1.5);side=sc.surface_point(1,u,(sc.surface_ranges[1][1]-sc.surface_ranges[1][0])*.85)
        r=route([top+[0,2.,0],side+sc.cross*2.],[top,side],roles=['transition','transition'],right=[sc.cross,[0,1.,0]])
        r['surface_id']=np.array([0,1]);r['stress_definition']={'type':'跨表面：桥面至右桥侧','shared_endpoints':True};return r
    # Search real fitted underside relief for safe endpoints with an unsafe chord.
    rng=np.random.default_rng(20260913);ids=rng.choice(len(sc.surf),min(2400,len(sc.surf)),replace=False);base=sc.surf[ids]
    best=None
    for off in [2.,1.5,1.15,1.08]:
        q=base-[0,off,0];q=q[sc.clearance(q)>=1.04]
        for _ in range(3000):
            a,b=q[rng.choice(len(q),2,replace=False)];span=np.linalg.norm(a-b)
            if not 2<span<18:continue
            ss=a+np.linspace(0,1,81)[:,None]*(b-a);mn=sc.clearance(ss).min()
            if mn<.92:
                best=(mn,a,b,off);break
        if best is not None:break
    if best is None:raise RuntimeError('在实际梁底包络上未找到规定的安全压力连接，不能用虚构胶囊代替')
    _,a,b,off=best;targets=sc.surf[sc.target_tree.query([a,b])[1]];r=route([a,b],targets,roles=['transition','transition'],right=np.tile(sc.cross,(2,1)))
    r['stress_definition']={'endpoint_vertical_offset_m':off,'derived_from':'实际梁底包络；安全转场端点，不是2米标准拍照点'};return r
def geometry_checks(sc):
    g=sc.piers[0];test=copy.deepcopy(g);test.update(bottom_center=[0,0,0],top_center=[0,8,0],vertical_axis=[0,1,0],section_axis_vector=[1,0,0],section_cross_vector=[0,0,1])
    q=np.array([[3.2,4,0],[0,4,2.8],[0,4,0],[0,10,0]]);d=body_distance(q,test);assert np.allclose(d,[2,2,-.8,2],atol=1e-7),d
    fit=sc.fit_report;assert fit['轴向夹角_度']<.2 and abs(fit['长轴估计_m']-2.4)<.03 and abs(fit['短轴估计_m']-1.6)<.03
    return {'椭圆柱已知点距':d.tolist(),'点距检查通过':True,**fit}
def save_route(sid,key,r,e,seed=None):
    suffix=f'_{seed}' if seed is not None else '';snapshot(f'{sid}_{key}{suffix}',(r,e));dump(RAW/f'{sid}_{key}{suffix}_统计.json',e['metrics'])
def run():
    COUNTS.clear();previous._cover_cache.clear();previous._astar_cache.clear();begin=datetime.now().isoformat();dump(W/'运行状态.json',{'状态':'运行中','开始时间':begin,'旧缓存读取':False})
    scenes={s:FinalScene(s) for s in NAMES};snapshot('本轮场景',scenes);dump(W/'几何单元测试.json',geometry_checks(scenes['S3']))
    for sid,sc in scenes.items():np.savez_compressed(RAW/f'{sid}_点云与统一评价网格.npz',points=sc.cloud,surface=sc.surf,normals=sc.normals,weights=sc.weights,uv=sc.uv,component=sc.component)
    contracts={s:{'任务':{'do_m':2,'rf_pct':70,'rs_pct':50},'安全净空_m':1.,'ROI哈希':hashlib.sha256(sc.surf.tobytes()+sc.weights.tobytes()).hexdigest(),'相机':{'width_px':5280,'height_px':3956,'diagonal_fov_deg':84},'场景来源':sc.source} for s,sc in scenes.items()};dump(W/'统一任务约定.json',contracts)
    proc=ex.build_production();routes={};evaluations={};standard=[];tasks=[];supp=[];safety=[];records=[]
    try:
        for sid,sc in scenes.items():
            r=proposed(sc,proc);e=evaluate(sc,r);routes[sid,'T1']=r;evaluations[sid,'T1']=e;standard.append({'场景':sid,**e['metrics']});save_route(sid,'T1',r,e);print('FINAL_STANDARD',sid,e['metrics'],flush=True)
            if sid=='S3':
                for group in r['groups']:
                    mask=r['ring_id']==group['ring_id'];assert np.ptp(r['q'][mask,1])<1e-9
                assert e['metrics'][METRICS[1]]<.15 and e['metrics'][METRICS[2]]<.15 and e['metrics']['不安全航段数']==0
        for key,name,d,rf,rs in ex.TASKS:
            sc=scenes['S1'];r=proposed(sc,proc,d,rf,rs);e=evaluate(sc,r);routes['S1',key]=r;evaluations['S1',key]=e;cam=ex.camera(d,rf,rs);tasks.append({'工况':key,'任务名称':name,'离面距离_do_m':d,'前向重叠率_rf_%':rf,'旁向重叠率_rs_%':rs,'GSD_mm每px':cam['gsd'],'拍照间距_sf_m':cam['sf'],'航带间距_ss_m':cam['ss'],**e['metrics']});save_route('S1',key,r,e);print('FINAL_TASK',key,e['metrics'],flush=True)
        for key,(r,mask) in supplemental(scenes['S1']).items():
            e=evaluate(scenes['S1'],r,mask);routes['S1',key]=r;evaluations['S1',key]=e;supp.append({'工况':key,**e['metrics']});save_route('S1',key,r,e);print('FINAL_SUPPLEMENT',key,e['metrics'],flush=True)
        for sid,sc in scenes.items():
            ps=sc.planning_scene();raw=real_beam_stress(ps) if sid=='S1' else pier_photos(ps,stress=True)
            for mode in range(3):
                r=copy.deepcopy(raw) if mode==0 else previous.repair_points(ps,raw,margin=.035 if mode==2 else 0)
                if mode==2:r=connect_proposed(ps,r)
                e=evaluate(sc,r);key=f'A{mode}';routes[sid,key]=r;evaluations[sid,key]=e;m=e['metrics'];safety.append({'场景':sid,'策略':key,**m,'是否通过':m['不安全航段数']==0 and m['不安全航点数']==0});save_route(sid,key,r,e);print('FINAL_SAFETY',sid,key,m[METRICS[3]],m['不安全航段数'],m['不安全航点数'],flush=True)
                if mode==1:assert m['不安全航点数']==0 and m['不安全航段数']>0
                if mode==2:assert m['不安全航段数']==0 and m[METRICS[3]]>=1
        snapshot('标准任务补拍安全结果',(scenes,routes,evaluations,standard,tasks,supp,safety))
        for sid,sc in scenes.items():
            ps=sc.planning_scene();prep=time.perf_counter();model=previous.GenericCloudModel(sc);cands={m:model.candidates(m) for m in [4,5,6,7]};prep=time.perf_counter()-prep;anchor=previous.anchor_for(ps)
            for method in range(1,9):
                for seed in SEEDS if method in [4,5,6,7] else SEEDS[:1]:
                    start=time.perf_counter()
                    if method<=3:r=previous.basic_baseline(sc,method)
                    elif method<=7:r=previous.generic_run(model,cands[method],method,seed)
                    else:r=copy.deepcopy(routes[sid,'T1'])
                    history=r.get('history',[]);r=previous.anchored(r,anchor);r['ref']=2.
                    if method==8:r=connect_proposed(ps,r)
                    elif method in [5,6,7]:r=previous.generic_connect(model,r)
                    seconds=time.perf_counter()-start+(prep if method in [4,5,6,7] else 0)
                    e=evaluate(sc,r);m=e['metrics'];feasible=bool(m[METRICS[0]]>=95 and m[METRICS[1]]<=.2 and m['不安全航段数']==0 and m[METRICS[3]]>=1)
                    record={'场景':sid,'方法':f'M{method}','方法名称':METHODS[method-1],'随机种子':seed,'规划时间_s':seconds,**m,'可行':feasible};records.append(record);save_route(sid,f'M{method}',r,e,seed);dump(RAW/f'{sid}_M{method}_{seed}_收敛.json',history)
                    if seed==SEEDS[0]:routes[sid,f'M{method}']=r;evaluations[sid,f'M{method}']=e
                    print('FINAL_METHOD',sid,method,seed,'C',round(m[METRICS[0]],3),'Ed',round(m[METRICS[1]],4),'dmin',round(m[METRICS[3]],4),'N',m['拍照航点数'],'L',round(m[METRICS[4]],2),'sec',round(seconds,2),flush=True)
                    pd.DataFrame(records).to_csv(RAW/'方法逐种子记录.csv',index=False,encoding='utf-8-sig')
        snapshot('最终全部实验结果',(scenes,routes,evaluations,standard,tasks,supp,safety,records));assert len(records)==132
        dump(W/'运行状态.json',{'状态':'计算完成待制图验收','开始时间':begin,'结束时间':datetime.now().isoformat(),'旧缓存读取':False,'方法运行数':len(records),'统一评价器':'最终实验.uniform_counts/evaluate','本轮实际计算的唯一观测集合数':len(COUNTS)})
    finally:proc.terminate();proc.wait(timeout=10)
def verify_transfers(sc,r):
    q=np.array(r['q']);gid=np.array(r.get('ring_id',[-1]*len(q)));roles=np.array(r['roles']);mask=((roles[:-1]!='inspection')|(roles[1:]!='inspection'))
    if 'segment_role' in r:mask|=np.array(r['segment_role'])=='transition'
    if sc.sid=='S3':mask&=(gid[:-1]!=gid[1:])|(gid[:-1]<0)|(gid[1:]<0)
    checks=[]
    for i in np.flatnonzero(mask):
        a,b=q[i:i+2];length=np.linalg.norm(b-a);n=max(2,int(np.ceil(length/.02)));values=sc.clearance(a+np.linspace(0,1,n+1)[:,None]*(b-a));lower=float(values.min()-length/(2*n))
        checks.append({'航段':int(i),'采样最小三维净空_m':float(values.min()),'连续净空保守下界_m':lower,'安全':lower>=1-1e-7})
    return checks

def run_upgrade():
    """Replace S1 results; independently re-evaluate retained S2/S3 runs."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);COUNTS.clear();previous._astar_cache.clear()
    with (RAW/'最终全部实验结果.pkl').open('rb') as f:old=pickle.load(f)
    scenes=dict(old[0]);scenes['S1']=FullSurfaceScene();routes=dict(old[1]);evals=dict(old[2]);standard=[];tasks=[];supp=[];safety=[];records=[]
    proc=ex.build_production();checks={}
    try:
        for sid,sc in scenes.items():
            r=copy.deepcopy(routes[sid,'T1']) if sid=='S2' else proposed(sc,proc);ev=evaluate(sc,r);routes[sid,'T1']=r;evals[sid,'T1']=ev;standard.append({'场景':sid,**ev['metrics']});save_route(sid,'T1',r,ev);print('STANDARD',sid,ev['metrics'],flush=True)
            assert ev['metrics']['不安全航段数']==0
            if sid=='S3':
                checks['S3标准层间']=verify_transfers(sc,r);assert all(x['安全'] for x in checks['S3标准层间'])
                for g in r['groups']:
                    ids=r['ring_id']==g['ring_id'];assert np.ptp(r['q'][ids,1])<1e-9
        for key,name,d,rf,rs in ex.TASKS:
            sc=scenes['S1'];r=routes['S1','T1'] if key=='T1' else proposed(sc,proc,d,rf,rs);ev=evals['S1','T1'] if key=='T1' else evaluate(sc,r);routes['S1',key]=r;evals['S1',key]=ev;cam=ex.camera(d,rf,rs);tasks.append({'工况':key,'任务名称':name,'离面距离_do_m':d,'前向重叠率_rf_%':rf,'旁向重叠率_rs_%':rs,'GSD_mm每px':cam['gsd'],'拍照间距_sf_m':cam['sf'],'航带间距_ss_m':cam['ss'],**ev['metrics']});save_route('S1',key,r,ev);assert ev['metrics']['不安全航段数']==0;print('TASK',key,ev['metrics'],flush=True)
        for key,(r,roi) in supplemental(scenes['S1']).items():
            ev=evaluate(scenes['S1'],r,roi);routes['S1',key]=r;evals['S1',key]=ev;supp.append({'工况':key,**ev['metrics']});save_route('S1',key,r,ev);assert ev['metrics']['不安全航段数']==0;print('SUPPLEMENT',key,ev['metrics'],flush=True)
        for sid,sc in scenes.items():
            raw=real_beam_stress(sc) if sid=='S1' else (None if sid=='S2' else pier_photos(sc.planning_scene(),stress=True))
            for mode in range(3):
                key=f'A{mode}'
                if sid=='S2':r=copy.deepcopy(routes[sid,key])
                else:
                    r=copy.deepcopy(raw) if mode==0 else previous.repair_points(sc.planning_scene(),raw,margin=.035 if mode==2 else 0)
                    if mode==2:r=connect_proposed(sc.planning_scene(),r)
                ev=evaluate(sc,r);routes[sid,key]=r;evals[sid,key]=ev;m=ev['metrics'];safety.append({'场景':sid,'策略':key,**m,'是否通过':m['不安全航段数']==0 and m['不安全航点数']==0});save_route(sid,key,r,ev)
                if mode==2:
                    checks[sid+'安全转场']=verify_transfers(sc,r);assert all(x['安全'] for x in checks[sid+'安全转场'])
                print('SAFETY',sid,key,m[METRICS[3]],m['不安全航段数'],flush=True)
        snapshot('本轮场景',scenes);snapshot('标准任务补拍安全结果',(scenes,routes,evals,standard,tasks,supp,safety));dump(W/'几何单元测试.json',checks)
        model=previous.GenericCloudModel(scenes['S1']);cands={m:model.candidates(m) for m in [4,5,6,7]};anchor=previous.anchor_for(scenes['S1'])
        for sid,sc in scenes.items():
            for method in range(1,9):
                for seed in SEEDS if method in [4,5,6,7] else SEEDS[:1]:
                    start=time.perf_counter()
                    if sid=='S1':
                        if method<4:r=full_surface_route(sc,proc,method=method)
                        elif method<8:r=previous.generic_run(model,cands[method],method,seed)
                        else:r=copy.deepcopy(routes[sid,'T1'])
                        r=previous.anchored(r,anchor);r['ref']=2.
                        if method==8:r=connect_proposed(sc,r)
                        elif method in [5,6,7]:r=previous.generic_connect(model,r)
                        seconds=time.perf_counter()-start
                    elif sid=='S3' and method==8:
                        r=connect_proposed(sc.planning_scene(),previous.anchored(routes[sid,'T1'],previous.anchor_for(sc)));seconds=time.perf_counter()-start
                    else:
                        with (RAW/f'{sid}_M{method}_{seed}.pkl').open('rb') as f:r,_=pickle.load(f)
                        seconds=next(x['规划时间_s'] for x in old[7] if x['场景']==sid and x['方法']==f'M{method}' and x['随机种子']==seed)
                    ev=evaluate(sc,r);m=ev['metrics'];record={'场景':sid,'方法':f'M{method}','方法名称':METHODS[method-1],'随机种子':seed,'规划时间_s':seconds,**m,'可行':bool(m[METRICS[0]]>=95 and m[METRICS[1]]<=.2 and m['不安全航段数']==0 and m[METRICS[3]]>=1)};records.append(record);save_route(sid,f'M{method}',r,ev,seed)
                    if method==8:assert record['可行'];checks[sid+'M8转场']=verify_transfers(sc,r);assert all(x['安全'] for x in checks[sid+'M8转场'])
                    if seed==SEEDS[0]:routes[sid,f'M{method}']=r;evals[sid,f'M{method}']=ev
                    print('METHOD',sid,method,seed,m,flush=True);pd.DataFrame(records).to_csv(RAW/'方法逐种子记录.csv',index=False,encoding='utf-8-sig')
        snapshot('最终全部实验结果',(scenes,routes,evals,standard,tasks,supp,safety,records));dump(W/'几何单元测试.json',checks)
        contracts={s:{'任务':{'do_m':2,'rf_pct':70,'rs_pct':50},'安全净空_m':1.,'ROI哈希':hashlib.sha256(sc.surf.tobytes()+sc.weights.tobytes()).hexdigest(),'相机':{'width_px':5280,'height_px':3956,'diagonal_fov_deg':84},'场景来源':sc.source} for s,sc in scenes.items()};dump(W/'统一任务约定.json',contracts)
        for sid,sc in scenes.items():
            data={'points':sc.cloud,'surface':sc.surf,'normals':sc.normals,'weights':sc.weights,'uv':sc.uv,'component':sc.component}
            if sid=='S1':data['closed_mesh_triangles']=sc.mesh_triangles
            np.savez_compressed(RAW/f'{sid}_点云与统一评价网格.npz',**data)
        dump(W/'运行状态.json',{'状态':'全表面升级计算完成','方法运行数':len(records),'S1任务':'四表面连续联合巡检','S3连续净空复核通过':True,'评价器':'闭合三维网格/实际椭圆几何，统一相机计数'})
    finally:proc.terminate();proc.wait(timeout=10)

def finalize_upgrade():
    """Refresh independent PCA baseline and certify all newly introduced transfers."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    with (RAW/'最终全部实验结果.pkl').open('rb') as f:state=pickle.load(f)
    scenes,routes,evals,standard,tasks,supp,safety,records=state;sc=scenes['S1'];assert getattr(sc,'full_surface',False)
    sc3=scenes['S3'];raw=pier_photos(sc3.planning_scene(),stress=True);r3=connect_proposed(sc3.planning_scene(),previous.repair_points(sc3.planning_scene(),raw,margin=.035));ev3=evaluate(sc3,r3);routes['S3','A2']=r3;evals['S3','A2']=ev3;save_route('S3','A2',r3,ev3)
    indices=[v['航段'] for v in verify_transfers(sc3,r3)];assert len(indices)==15
    for j in range(0,len(indices),3):
        changes=[r3['q'][i+1]-r3['q'][i] for i in indices[j:j+3]];assert abs(changes[0][1])<1e-10 and np.linalg.norm(changes[1][[0,2]])<1e-10 and abs(changes[2][1])<1e-10
    next(x for x in safety if x['场景']=='S3' and x['策略']=='A2').update({**ev3['metrics'],'是否通过':ev3['metrics']['不安全航段数']==0})
    begin=time.perf_counter();r3=connect_proposed(sc3.planning_scene(),previous.anchored(routes['S3','T1'],previous.anchor_for(sc3)));elapsed=time.perf_counter()-begin;ev3=evaluate(sc3,r3);routes['S3','M8']=r3;evals['S3','M8']=ev3;save_route('S3','M8',r3,ev3,SEEDS[0]);next(x for x in records if x['场景']=='S3' and x['方法']=='M8').update({**ev3['metrics'],'规划时间_s':elapsed,'可行':bool(ev3['metrics'][METRICS[0]]>=95 and ev3['metrics'][METRICS[1]]<=.2 and ev3['metrics']['不安全航段数']==0 and ev3['metrics'][METRICS[3]]>=1)})
    begin=time.perf_counter();r=previous.anchored(full_surface_route(sc,None,method=3),previous.anchor_for(sc));r['ref']=2.;seconds=time.perf_counter()-begin;ev=evaluate(sc,r);m=ev['metrics'];seed=SEEDS[0]
    row=next(x for x in records if x['场景']=='S1' and x['方法']=='M3');row.update({'规划时间_s':seconds,**m,'可行':bool(m[METRICS[0]]>=95 and m[METRICS[1]]<=.2 and m['不安全航段数']==0 and m[METRICS[3]]>=1)})
    routes['S1','M3']=r;evals['S1','M3']=ev;save_route('S1','M3',r,ev,seed);checks={}
    for sid in scenes:
        for key in ([f'T{i}' for i in range(1,10)]+['P1','P2','P3','A2','M8'] if sid=='S1' else ['T1','A2','M8']):
            r=routes[sid,key];checks[sid+'_'+key]=verify_transfers(scenes[sid],r);assert all(x['安全'] for x in checks[sid+'_'+key]),(sid,key)
            if sid=='S3':
                ids=np.array(r['ring_id'])
                for layer in np.unique(ids[ids>=0]):assert np.ptp(r['q'][ids==layer,1])<1e-9
    assert len(tasks)==9 and len(records)==132
    records.sort(key=lambda x:(x['场景'],int(x['方法'][1:]),x['随机种子']))
    assert {z['surface_id'] for z in routes['S1','P3']['regions']}=={0,1,2}
    snapshot('最终全部实验结果',state);snapshot('标准任务补拍安全结果',state[:7]);dump(W/'几何单元测试.json',checks);pd.DataFrame(records).to_csv(RAW/'方法逐种子记录.csv',index=False,encoding='utf-8-sig')
    print('FINALIZE',m,'continuous_transfer_checks',sum(len(x) for x in checks.values()),flush=True)

def upgrade_method_worker(model,candidate,method,seed,anchor,warm):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);previous._astar_cache.update(warm);COUNTS.clear();start=time.perf_counter()
    sc=model.occupancy;r=previous.generic_run(model,candidate,method,seed);r=previous.anchored(r,anchor);r['ref']=2.
    if method in [5,6,7]:r=previous.generic_connect(model,r)
    seconds=time.perf_counter()-start;ev=evaluate(sc,r);m=ev['metrics']
    row={'场景':'S1','方法':f'M{method}','方法名称':METHODS[method-1],'随机种子':seed,'规划时间_s':seconds,**m,'可行':bool(m[METRICS[0]]>=95 and m[METRICS[1]]<=.2 and m['不安全航段数']==0 and m[METRICS[3]]>=1)}
    return r,ev,row

def resume_upgrade():
    """Resume this same all-surface computation, validating each completed record."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);COUNTS.clear();previous._astar_cache.clear()
    with (RAW/'标准任务补拍安全结果.pkl').open('rb') as f:partial=pickle.load(f)
    scenes,routes,evals,standard,tasks,supp,safety=partial;assert getattr(scenes['S1'],'full_surface',False)
    with (RAW/'最终全部实验结果.pkl').open('rb') as f:old=pickle.load(f)
    records=pd.read_csv(RAW/'方法逐种子记录.csv').to_dict('records');done={(r['场景'],r['方法'],r['随机种子']) for r in records}
    for row in records:
        with (RAW/f"{row['场景']}_{row['方法']}_{row['随机种子']}.pkl").open('rb') as f:r,e=pickle.load(f)
        assert len(e['counts'])==len(scenes[row['场景']].surf)
        for k in METRICS:assert np.isclose(e['metrics'][k],row[k],equal_nan=True)
        COUNTS[e['observation_hash']]=e['counts']
        if row['随机种子']==SEEDS[0]:routes[row['场景'],row['方法']]=r;evals[row['场景'],row['方法']]=e
    print('RESUME_VALIDATED',len(records),flush=True)
    model=previous.GenericCloudModel(scenes['S1']);cands={m:model.candidates(m) for m in [4,5,6,7]};anchor=previous.anchor_for(scenes['S1'])
    if '--parallel' in sys.argv:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        jobs=[(m,seed) for m in [4,5,6,7] for seed in SEEDS if ('S1',f'M{m}',seed) not in done]
        warm={}
        for row in records:
            if row['场景']!='S1' or row['方法'] not in ['M5','M6','M7']:continue
            with (RAW/f"S1_{row['方法']}_{row['随机种子']}.pkl").open('rb') as stream:rr,_=pickle.load(stream)
            ids=np.unique(np.r_[0,np.flatnonzero(rr['roles']=='inspection'),len(rr['q'])-1])
            for ia,ib in zip(ids[:-1],ids[1:]):
                aa,bb=rr['q'][[ia,ib]];warm[('S1',tuple(np.round(aa,8)),tuple(np.round(bb,8)))]=rr['q'][ia:ib+1]
        print('GENERIC_CONNECTORS_RESTORED',len(warm),flush=True)
        with ProcessPoolExecutor(max_workers=3) as pool:
            pending={pool.submit(upgrade_method_worker,model,cands[m],m,seed,anchor,warm):(m,seed) for m,seed in jobs}
            for future in as_completed(pending):
                m,seed=pending[future];r,ev,row=future.result();records.append(row);save_route('S1',f'M{m}',r,ev,seed);done.add(('S1',f'M{m}',seed));pd.DataFrame(records).to_csv(RAW/'方法逐种子记录.csv',index=False,encoding='utf-8-sig');print('METHOD_PARALLEL',m,seed,ev['metrics'],flush=True)
                if seed==SEEDS[0]:routes['S1',f'M{m}']=r;evals['S1',f'M{m}']=ev
    for sid,sc in scenes.items():
        for method in range(1,9):
            for seed in SEEDS if method in [4,5,6,7] else SEEDS[:1]:
                if (sid,f'M{method}',seed) in done:continue
                start=time.perf_counter()
                if sid=='S1':
                    if method<4:r=full_surface_route(sc,None,method=method)
                    elif method<8:r=previous.generic_run(model,cands[method],method,seed)
                    else:r=copy.deepcopy(routes[sid,'T1'])
                    r=previous.anchored(r,anchor);r['ref']=2.
                    if method==8:r=connect_proposed(sc,r)
                    elif method in [5,6,7]:r=previous.generic_connect(model,r)
                    seconds=time.perf_counter()-start
                elif sid=='S3' and method==8:
                    r=connect_proposed(sc.planning_scene(),previous.anchored(routes[sid,'T1'],previous.anchor_for(sc)));seconds=time.perf_counter()-start
                else:
                    with (RAW/f'{sid}_M{method}_{seed}.pkl').open('rb') as f:r,_=pickle.load(f)
                    seconds=next(x['规划时间_s'] for x in old[7] if x['场景']==sid and x['方法']==f'M{method}' and x['随机种子']==seed)
                ev=evaluate(sc,r);m=ev['metrics'];record={'场景':sid,'方法':f'M{method}','方法名称':METHODS[method-1],'随机种子':seed,'规划时间_s':seconds,**m,'可行':bool(m[METRICS[0]]>=95 and m[METRICS[1]]<=.2 and m['不安全航段数']==0 and m[METRICS[3]]>=1)};records.append(record);save_route(sid,f'M{method}',r,ev,seed)
                if method==8:assert record['可行'];assert all(x['安全'] for x in verify_transfers(sc,r))
                if seed==SEEDS[0]:routes[sid,f'M{method}']=r;evals[sid,f'M{method}']=ev
                print('METHOD',sid,method,seed,m,flush=True);pd.DataFrame(records).to_csv(RAW/'方法逐种子记录.csv',index=False,encoding='utf-8-sig')
    snapshot('最终全部实验结果',(scenes,routes,evals,standard,tasks,supp,safety,records))
    contracts={s:{'任务':{'do_m':2,'rf_pct':70,'rs_pct':50},'安全净空_m':1.,'ROI哈希':hashlib.sha256(sc.surf.tobytes()+sc.weights.tobytes()).hexdigest(),'相机':{'width_px':5280,'height_px':3956,'diagonal_fov_deg':84},'场景来源':sc.source} for s,sc in scenes.items()};dump(W/'统一任务约定.json',contracts)
    for sid,sc in scenes.items():
        data={'points':sc.cloud,'surface':sc.surf,'normals':sc.normals,'weights':sc.weights,'uv':sc.uv,'component':sc.component}
        if sid=='S1':data['closed_mesh_triangles']=sc.mesh_triangles
        np.savez_compressed(RAW/f'{sid}_点云与统一评价网格.npz',**data)
    dump(W/'运行状态.json',{'状态':'全表面升级计算完成','方法运行数':len(records),'S1任务':'四表面连续联合巡检','S3连续净空复核通过':True,'评价器':'闭合三维网格/实际椭圆几何，统一相机计数'})

def finalize_latest_metadata():
    """Classify direct links between disjoint ROIs without moving any waypoint."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    with (RAW/'最终全部实验结果.pkl').open('rb') as f:state=pickle.load(f)
    scenes,routes,evals,standard,tasks,supp,safety,records=state
    for key in ['P1','P2','P3','P4','P5']:
        r=routes['S1',key];before=hashlib.sha256(r['q'].tobytes()).hexdigest()
        if 'region_id' in r:
            segments=np.asarray(r['segment_role']).astype('U16');segments[np.diff(r['region_id'])!=0]='transition';r['segment_role']=segments
        assert hashlib.sha256(r['q'].tobytes()).hexdigest()==before
        save_route('S1',key,r,evals['S1',key])
    checks={}
    for sid,sc in scenes.items():
        for key in (['T1','A2','M8']+([f'T{i}' for i in range(2,10)]+[f'P{i}' for i in range(1,6)] if sid=='S1' else [])):
            checks[sid+'_'+key]=verify_transfers(sc,routes[sid,key])
    snapshot('最终全部实验结果',state);dump(W/'几何单元测试.json',checks)
    print('METADATA_AND_CONTINUOUS_CHECKS',sum(len(v) for v in checks.values()),flush=True)

def run_latest():
    """Latest measured-surface protocol, keeping the existing planner/evaluator engine."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);COUNTS.clear();previous._astar_cache.clear()
    with (RAW/'最终全部实验结果.pkl').open('rb') as f:old=pickle.load(f)
    checkpoint=RAW/'最新任务计算状态.pkl'
    if checkpoint.exists():
        with checkpoint.open('rb') as f:state=pickle.load(f)
        scenes,routes,evals,standard,tasks,supp,safety,records=state
        assert getattr(scenes['S1'],'measured_surface',False)
        for ev in evals.values():COUNTS[ev['observation_hash']]=ev['counts']
    else:
        scenes=dict(old[0]);routes={};evals={};standard=[];tasks=[];supp=[];safety=[];records=[]
        with (RAW/'实测S1标准检查.pkl').open('rb') as f:sc,r,ev=pickle.load(f)
        assert getattr(sc,'measured_surface',False)
        scenes['S1']=sc;routes['S1','T1']=r;evals['S1','T1']=ev;standard.append({'场景':'S1',**ev['metrics']})
    def persist():snapshot('最新任务计算状态',(scenes,routes,evals,standard,tasks,supp,safety,records))
    def store(sid,key,r,roi=None):
        ev=evaluate(scenes[sid],r,roi);routes[sid,key]=r;evals[sid,key]=ev;save_route(sid,key,r,ev)
        print('LATEST',sid,key,ev['metrics'],flush=True);return ev
    for sid,sc in scenes.items():
        if (sid,'T1') in routes:continue
        r=full_surface_route(sc,None) if sid=='S1' else connect_proposed(sc.planning_scene(),pier_photos(sc.planning_scene()))
        ev=store(sid,'T1',r);standard.append({'场景':sid,**ev['metrics']});persist()
    for key,name,d,rf,rs in ex.TASKS:
        if any(x['工况']==key for x in tasks):continue
        r=routes['S1','T1'] if key=='T1' else full_surface_route(scenes['S1'],None,d,rf,rs)
        ev=evals['S1','T1'] if key=='T1' else store('S1',key,r);cam=ex.camera(d,rf,rs)
        tasks.append({'工况':key,'任务名称':name,'离面距离_do_m':d,'前向重叠率_rf_%':rf,'旁向重叠率_rs_%':rs,'GSD_mm每px':cam['gsd'],'拍照间距_sf_m':cam['sf'],'航带间距_ss_m':cam['ss'],**ev['metrics']});persist()
    if len(supp)<5:
        for key,(r,roi) in full_supplemental(scenes['S1']).items():
            if any(x['工况']==key for x in supp):continue
            ev=store('S1',key,r,roi);supp.append({'工况':key,**ev['metrics']});persist()
    checks={}
    for sid,sc in scenes.items():
        if sid=='S1':
            base=routes[sid,'T1'];ids=np.flatnonzero(base['roles']=='inspection');faces=base['surface_id'][ids];changes=np.flatnonzero(faces[:-1]!=faces[1:]);choices=[]
            for k in changes:
                pair=ids[k:k+2];a,b=base['q'][pair];_,mins=previous.segments(sc,np.array([a,b]));choices.append((float(mins.min()),pair))
            _,pair=min(choices,key=lambda x:x[0]);raw=route(base['q'][pair],base['t'][pair],ref=2.,right=base['right'][pair]);raw['surface_id']=base['surface_id'][pair]
        else:raw=pier_photos(sc.planning_scene(),stress=True)
        for mode in range(3):
            key=f'A{mode}'
            if (sid,key) in routes:continue
            # A1 diagnoses waypoint feasibility without moving any original endpoints.
            r=copy.deepcopy(raw) if mode<2 else connect_proposed(sc.planning_scene(),raw)
            original=r['q'][r['roles']=='inspection'];assert np.array_equal(original,raw['q'][raw['roles']=='inspection'])
            assert np.array_equal(r['q'][0],raw['q'][0]) and np.array_equal(r['q'][-1],raw['q'][-1])
            ev=store(sid,key,r);m=ev['metrics'];safety.append({'场景':sid,'策略':key,**m,'是否通过':m['不安全航段数']==0 and m['不安全航点数']==0,'同原始任务端点':True});persist()
    model=None;cands={}
    for sid,sc in scenes.items():
        anchor=previous.anchor_for(sc)
        for method in range(1,9):
            for seed in SEEDS if method in [4,5,6,7] else SEEDS[:1]:
                if any(x['场景']==sid and x['方法']==f'M{method}' and x['随机种子']==seed for x in records):continue
                start=time.perf_counter()
                if sid=='S1':
                    if method<4:r=full_surface_route(sc,None,method=method)
                    elif method<8:
                        if model is None:model=previous.GenericCloudModel(sc);cands={m:model.candidates(m) for m in [4,5,6,7]}
                        r=previous.generic_run(model,cands[method],method,seed)
                    else:r=copy.deepcopy(routes[sid,'T1'])
                    r=previous.anchored(r,anchor);r['ref']=2.
                    if method==8:r=connect_proposed(sc,r)
                    elif method in [5,6,7]:r=previous.generic_connect(model,r)
                    seconds=time.perf_counter()-start
                else:
                    with (RAW/f'{sid}_M{method}_{seed}.pkl').open('rb') as f:r,_=pickle.load(f)
                    if method==8:r=connect_proposed(sc.planning_scene(),previous.anchored(routes[sid,'T1'],anchor))
                    seconds=next(x['规划时间_s'] for x in old[7] if x['场景']==sid and x['方法']==f'M{method}' and x['随机种子']==seed)
                ev=evaluate(sc,r);m=ev['metrics'];feasible=bool(m[METRICS[0]]>=95 and m[METRICS[1]]<=.2 and m['不安全航段数']==0 and m[METRICS[3]]>=1)
                records.append({'场景':sid,'方法':f'M{method}','方法名称':METHODS[method-1],'随机种子':seed,'规划时间_s':seconds,**m,'可行':feasible})
                save_route(sid,f'M{method}',r,ev,seed)
                if seed==SEEDS[0]:routes[sid,f'M{method}']=r;evals[sid,f'M{method}']=ev
                print('LATEST_METHOD',sid,method,seed,m,flush=True);persist()
    for sid,sc in scenes.items():
        for key in (['T1','A2','M8']+([f'T{i}' for i in range(2,10)]+[f'P{i}' for i in range(1,6)] if sid=='S1' else [])):
            checks[sid+'_'+key]=verify_transfers(sc,routes[sid,key])
    snapshot('最终全部实验结果',(scenes,routes,evals,standard,tasks,supp,safety,records));dump(W/'几何单元测试.json',checks)
    pd.DataFrame(records).to_csv(RAW/'方法逐种子记录.csv',index=False,encoding='utf-8-sig')
    dump(W/'运行状态.json',{'状态':'最新任务实测四面计算完成，等待图表验收','方法运行数':len(records),'整体任务数':len(tasks),'局部任务数':len(supp),'分面独立计数':True,'安全策略未移动原始端点':True})

if __name__=='__main__':
    raise SystemExit('This module is a library. Use run_all.py standard / geometry / methods; historical resume entries are disabled.')
