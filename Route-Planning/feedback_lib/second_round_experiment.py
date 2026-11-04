"""Second-round executable protocol. All metrics are computed, never hand assigned."""
from pathlib import Path
import sys,copy,json,pickle,time,hashlib,math,itertools
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, ConvexHull
from scipy.optimize import minimize_scalar
W=Path('H:\\0.博士-研究\\航线\\2.AstraUltra_Final\\04_复现与核验')
sys.path.insert(0,str(Path(__file__).resolve().parent/'base'))
import 执行实验 as ex
import 整理图表 as fmt
from 执行实验 import unit,grid,camera,route,METRICS,NAMES,METHODS,SECTIONS
ex.SAFE=1.0
ex.ARCH=W/'运行数据';ex.ARCH.mkdir(exist_ok=True)
SAFE=1.0
OUT=Path('H:\\0.博士-研究\\航线\\2.AstraUltra_Final\\02_最终实验数据')
def dump(name,obj):ex.dump(W/name,obj)
def load_first():
    sys.modules['__main__'].Scene=ex.Scene
    source=W/'输入基准.pkl' if (W/'输入基准.pkl').exists() else W/'base'/'执行记录'/'完整结果.pkl'
    with source.open('rb') as f:return pickle.load(f)
def basis_axis(a):
    e=unit(np.array([1.,0,0])-a*a[0]);return e,unit(np.cross(e,a))
def fit_axis_section(points):
    """Iterated robust slice centres, no persistent vertical prior or known truth."""
    a=np.array([0.,1,0]);diag=[]
    for it in range(8):
        u=points@a;edges=np.linspace(*np.quantile(u,[.12,.88]),17);centres=[]
        e,f=basis_axis(a)
        for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            p=points[(u>=lo)&(u<hi)]
            if len(p)<30:continue
            # Midrange is robust to unequal sampling of the four visible faces.
            xyz=np.median(p,axis=0)
            b=np.column_stack([e,a,f]);uv=p@b
            mid=(np.quantile(uv,.03,axis=0)+np.quantile(uv,.97,axis=0))/2
            c=mid@b.T;centres.append(c)
            diag.append({'迭代':it,'层号':j+1,'点数':len(p),'中位中心X':xyz[0],'中位中心Y':xyz[1],'中位中心Z':xyz[2],'稳健中心X':c[0],'稳健中心Y':c[1],'稳健中心Z':c[2]})
        cc=np.array(centres);vals,vec=np.linalg.eigh(np.cov(cc.T));fit=unit(vec[:,-1]);fit*=1 if fit[1]>=0 else -1
        angle=math.degrees(math.acos(np.clip(fit[1],-1,1)))
        for row in diag:
            if row['迭代']==it:
                row.update({'输入轴X':a[0],'输入轴Y':a[1],'输入轴Z':a[2],'数据拟合轴X':fit[0],'数据拟合轴Y':fit[1],'数据拟合轴Z':fit[2],'数据拟合倾角_度':angle,'最终融合权重':1.0,'竖直持续融合权重':0.0})
        if angle>50 or vals[-1]/max(vals[-2],1e-12)<12:raise RuntimeError('Slice axis failed anomaly gate')
        diff=math.degrees(math.acos(np.clip(a@fit,-1,1)));a=fit
        if diff<.005:break
    e,f=basis_axis(a);uv=np.column_stack([points@e,points@f])
    def bounds(t):
        R=np.array([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]]);v=uv@R;lo,hi=np.quantile(v,[.03,.97],axis=0);return (hi-lo).prod(),R,lo,hi
    ts=np.linspace(0,np.pi/2,181);t=ts[np.argmin([bounds(t)[0] for t in ts])]
    opt=minimize_scalar(lambda t:bounds(t)[0],bounds=(t-.02,t+.02),method='bounded');_,R,lo,hi=bounds(opt.x)
    b=np.column_stack([e,f])@R;dims=hi-lo;order=np.argsort(-dims);b=b[:,order];dims=dims[order];mid=((lo+hi)/2)[order]
    axial=points@a;ab,at=np.quantile(axial,[.002,.998]);center=b@mid+a*((ab+at)/2);bottom=b@mid+a*ab;top=b@mid+a*at
    g={'id':'pier-1','label':'倾斜墩柱','bottom_center':bottom.tolist(),'top_center':top.tolist(),'vertical_axis':a.tolist(),'section_axis_vector':b[:,0].tolist(),'section_cross_vector':b[:,1].tolist(),'section_axis_size':float(dims[0]),'section_cross_size':float(dims[1]),'height':float(at-ab),'center':center.tolist(),'centerline_origin':center.tolist(),'bottom_y':float(bottom[1]),'top_y':float(top[1]),'collision_radius':float(np.linalg.norm(dims)/2)}
    return g,diag
def orbit2d(x,z,d,step):
    out=[[0,z+d]]
    def line(v):
        p=np.array(out[-1]);v=np.array(v);n=max(1,int(np.ceil(np.linalg.norm(v-p)/step)));out.extend(p+np.arange(1,n+1)[:,None]/n*(v-p))
    def arc(c,start,end):
        n=max(2,int(np.ceil(abs(end-start)*d/step)));ang=np.linspace(start,end,n+1)[1:];out.extend(np.array(c)+d*np.column_stack([np.cos(ang),np.sin(ang)]))
    line([x,z+d]);arc([x,z],np.pi/2,0);line([x+d,-z]);arc([x,-z],0,-np.pi/2);line([-x,-z-d]);arc([-x,-z],-np.pi/2,-np.pi);line([-x-d,z]);arc([-x,z],np.pi,np.pi/2);line([0,z+d]);return np.array(out)
def photo_route(sc,gs=None):
    """Author's rounded cross-section orbit, nominal distance exactly do.
    Layer spacing is now bounded by the camera side-overlap spacing, not 3/4 layers.
    """
    gs=gs or sc.structure['pier_instances'];q=[];t=[];rights=[];groups=[]
    cam=camera()
    for j,g in enumerate(gs):
        a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector']);B=np.array(g['bottom_center']);H=g['height'];x=g['section_axis_size']/2;z=g['section_cross_size']/2
        # End rows cover the target boundaries; retain enough clearance to cap/ground.
        low=.1*H;high=.9*H
        if sc.ground is not None:
            low=max(low,(sc.ground+SAFE+.06-B[1])/a[1]);high=min(high,(sc.cap[0][1]-sc.cap[2][1]-SAFE-.06-B[1])/a[1])
        if high<low:raise RuntimeError(f'{sc.sid}: no safe imaging level between ground and cap')
        sec=orbit2d(x,z,2.,cam['sf'])
        if sc.ground is not None:
            offsets=sec[:,0]*e[1]+sec[:,1]*f[1]
            low=max(low,(sc.ground+SAFE+.06-B[1]-offsets.min())/a[1]);high=min(high,(sc.cap[0][1]-sc.cap[2][1]-SAFE-.06-B[1]-offsets.max())/a[1])
        if high<low:raise RuntimeError(f'{sc.sid}: section orbit cannot fit safe vertical interval')
        levels=grid(low,high,cam['ss'])
        for k,h in enumerate(levels):
            center=B+a*h;pts=center+sec[:,0,None]*e+sec[:,1,None]*f
            target=center+np.clip(sec[:,0],-x,x)[:,None]*e+np.clip(sec[:,1],-z,z)[:,None]*f
            groups.append({'pier':j,'level':k,'ids':np.arange(len(q),len(q)+len(pts))})
            q.extend(pts);t.extend(target);rights.extend(np.tile(a,(len(pts),1)))
    r=route(q,t);r['right']=np.array(rights);r['groups']=groups;r['note']='名义光心离面距离2.0m；圆角等距截面；按T1层距上界采样；相机长边沿轴'
    return r
def independent_frame(r,i):
    v=unit(r['t'][i]-r['q'][i]);hint=r.get('right',None)
    if hint is not None:h=hint[i];right=unit(h-v*(h@v))
    else:
        right=np.cross(v,[0,1.,0])
        if np.linalg.norm(right)<.05:right=np.array([1.,0,0])
        right=unit(right)
    return v,right,unit(np.cross(right,v))
_segment_cache={}
def segments(sc,q,step=.04):
    # Reuse only identical geometric edges within this live scene. Keeping the
    # scene reference prevents object-id reuse; no cache survives a process run.
    if id(sc) not in _segment_cache:_segment_cache[id(sc)]=(sc,{})
    cache=_segment_cache[id(sc)][1];lens=np.linalg.norm(np.diff(q,axis=0),axis=1);keys=[];missing={}
    for a,b,length in zip(q[:-1],q[1:],lens):
        aa,bb=tuple(a),tuple(b)
        if bb<aa:aa,bb=bb,aa
        key=(step,aa,bb);keys.append(key)
        if key not in cache:missing[key]=length
    if missing:
        pts=[];starts=[];idx=0;ns=[]
        for key,length in missing.items():
            a,b=np.array(key[1]),np.array(key[2]);n=max(1,int(np.ceil(length/step)));starts.append(idx);idx+=n+1;ns.append(n);pts.append(a+np.linspace(0,1,n+1)[:,None]*(b-a))
        ds=sc.clearance(np.vstack(pts))
        for key,start,n,length in zip(missing,starts,ns,missing.values()):
            values=ds[start:start+n+1];k=int(np.argmin(values));cache[key]=[float(values[k]),max(0,(k-1)/n),min(1,(k+1)/n),length<1e-12]
    mins=np.array([cache[k][0] for k in keys]);select=np.unique(np.r_[np.flatnonzero(mins<SAFE+.06),np.argmin(mins)])
    for i in select:
        key=keys[i];record=cache[key]
        if not record[3]:
            a,b=np.array(key[1]),np.array(key[2]);op=minimize_scalar(lambda t:float(sc.clearance(a+t*(b-a))[0]),bounds=(record[1],record[2]),method='bounded',options={'xatol':1e-9});record[0]=min(record[0],float(op.fun));record[3]=True
    return lens,np.array([cache[k][0] for k in keys])
_cover_cache={}
def coverage(sc,r):
    ids=np.flatnonzero(r['roles']=='inspection');digest=hashlib.sha256()
    # Order-independent cache only reuses exactly identical observation sets.
    keys=np.lexsort(r['q'][ids].T);ii=ids[keys]
    for name in ['q','t','right']:
        if name in r:digest.update(np.ascontiguousarray(r[name][ii]).tobytes())
    scene_digest=hashlib.sha256(sc.surf.tobytes()+sc.normals.tobytes()).hexdigest()
    key=(sc.sid,scene_digest,str(sc.obstacles),digest.hexdigest())
    if key in _cover_cache:return _cover_cache[key]
    counts=np.zeros(len(sc.surf),np.int32)
    for i in ids:
        eye=r['q'][i];view,right,vertical=independent_frame(r,i);delta=sc.surf-eye;depth=delta@view
        good=(depth>.05)&(abs(delta@right)<=depth*ex.TH)&(abs(delta@vertical)<=depth*ex.TV)&(np.sum((eye-sc.surf)*sc.normals,axis=1)>0)
        ix=np.flatnonzero(good)
        if len(ix):good[ix[sc.blocked_rays(eye,sc.surf[ix])]]=False
        counts+=good
    _cover_cache[key]=counts;return counts
def evaluate(sc,r,cover=True):
    d=sc.target_distance(r['q']);clear=sc.clearance(r['q']);lens,mins=segments(sc,r['q']);mask=r['roles']=='inspection';counts=coverage(sc,r) if cover else np.zeros(len(sc.surf),np.int32)
    m={METRICS[0]:float(np.clip(np.dot(counts>0,sc.weights)/sc.weights.sum()*100,0,100)),METRICS[1]:float(np.mean(abs(d[mask]-2))),METRICS[2]:float(np.std(d[mask])),METRICS[3]:float(mins.min()),METRICS[4]:float(lens.sum()),'拍照航点数':int(mask.sum()),'转场航点数':int((~mask).sum()),'照片点平均距离_m':float(d[mask].mean()),'平均GSD_mm每px':float(camera(d[mask].mean())['gsd']),'碰撞航段数':int((mins<=0).sum()),'不安全航段数':int((mins<SAFE-1e-7).sum()),'不安全航点数':int((clear<SAFE-1e-7).sum()),'有效参考距离_m':2.,'安全阈值_m':SAFE}
    return {'metrics':m,'distance':d,'clearance':clear,'segment_clearance':mins,'segment_length':lens,'counts':counts}
def save_state(name,value):
    with (W/name).open('wb') as f:pickle.dump(value,f)
def phase1():
    first=load_first();scenes=first[0];scenes={s:copy.deepcopy(scenes[s]) for s in NAMES};sc=scenes['S3'];truth=sc.piers[0]
    # Distance sanity check is performed before fitting the S3 data.
    g=copy.deepcopy(truth);g.update(bottom_center=[0,0,0],top_center=[0,8,0],center=[0,4,0],vertical_axis=[0,1,0],section_axis_vector=[1,0,0],section_cross_vector=[0,0,1],height=8.)
    simple=copy.deepcopy(sc);simple.piers=[g];simple.structure['pier_instances']=[g];simple.ground=None;simple.cap=None
    r=photo_route(simple);d=simple.target_distance(r['q']);assert abs(d.mean()-2)<1e-8;dump('竖直墩距离检查.json',{'名义距离':2.,'平均实际距离':d.mean(),'最小':d.min(),'最大':d.max(),'通过':True})
    est,diag=fit_axis_section(sc.cloud);s=sc.structure;s.update(pier_instances=[est],axis_vector=est['vertical_axis'],cross_vector=est['section_axis_vector'],underside_normal=est['section_cross_vector'],surface_origin=est['center'],route_center=est['center'],oriented_size=[est['height'],est['section_axis_size'],est['section_cross_size']])
    theta=lambda a:math.degrees(math.acos(np.clip(unit(a)[1],-1,1)))
    metrics={'真值倾角_度':theta(truth['vertical_axis']),'修正前倾角_度':theta(first[0]['S3'].structure['pier_instances'][0]['vertical_axis']),'修正后倾角_度':theta(est['vertical_axis']),'倾角误差_度':abs(theta(truth['vertical_axis'])-theta(est['vertical_axis'])),'轴向夹角_度':math.degrees(math.acos(np.clip(unit(truth['vertical_axis'])@unit(est['vertical_axis']),-1,1))),'估计长边_m':est['section_axis_size'],'估计短边_m':est['section_cross_size'],'长边相对误差':abs(est['section_axis_size']/truth['section_axis_size']-1),'短边相对误差':abs(est['section_cross_size']/truth['section_cross_size']-1)}
    fmt.write_book(W/'S3_axis_debug.xlsx',{'有效切片中心':pd.DataFrame(diag),'最终轴与截面':pd.DataFrame([{'参数':k,'值':json.dumps(v,ensure_ascii=False)} for k,v in est.items()]),'独立真值核验':pd.DataFrame([metrics])})
    r=photo_route(sc);e=evaluate(sc,r);metrics.update(e['metrics']);dump('S3修正验收.json',metrics)
    print('S3_CHECK',json.dumps(metrics,ensure_ascii=False),flush=True)
    assert metrics['倾角误差_度']<=2 and max(metrics['长边相对误差'],metrics['短边相对误差'])<=.1
    assert e['metrics'][METRICS[1]]<=.15 and e['metrics'][METRICS[2]]<=.15 and e['metrics'][METRICS[3]]>=SAFE
    save_state('修正场景.pkl',scenes)
    print('S2 ground/cap',scenes['S2'].ground,scenes['S2'].cap,flush=True)
    for g in scenes['S2'].piers:print('S2 GEOM',g,flush=True)
def edge_clear(sc,a,b,margin=0.):
    n=max(2,int(np.ceil(np.linalg.norm(b-a)/.05))+1);return float(sc.clearance(a+np.linspace(0,1,n)[:,None]*(b-a)).min())>=SAFE+margin
def author_connector(sc,a,b):
    """Structure-aware offset-contour visibility graph; not used by M1--M7."""
    if edge_clear(sc,a,b,.02):return np.array([a,b])
    nodes=[a,b]
    if sc.sid=='S1':
        low=min([min(a[1],b[1])]+[o['center'][1]-o['size'][1]/2-SAFE-.15 for o in sc.obstacles])
        for p in [a,b,(a+b)/2]:v=p.copy();v[1]=low;nodes.append(v)
        for ob in sc.obstacles:
            c=np.array(ob['center']);h=np.array(ob['size'])/2+SAFE+.15
            nodes.extend([np.array([c[0]+i*h[0],low,c[2]+j*h[2]]) for i,j in itertools.product([-1,1],repeat=2)])
    else:
        for g in sc.structure['pier_instances']:
            B=np.array(g['bottom_center']);axis=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector']);hs=np.unique(np.clip([(a-B)@axis,(b-B)@axis,((a+b)/2-B)@axis],0,g['height']))
            sec=orbit2d(g['section_axis_size']/2,g['section_cross_size']/2,2.,.7)
            for h in hs:nodes.extend(B+axis*h+sec[:,0,None]*e+sec[:,1,None]*f)
    nodes=np.array(nodes);ok=sc.clearance(nodes)>=SAFE+.015;ok[:2]=True;nodes=nodes[ok]
    import heapq
    D=ex.distance.cdist(nodes,nodes);heap=[(0.,0)];cost={0:0.};parent={};closed=set()
    while heap:
        dist,i=heapq.heappop(heap)
        if i in closed:continue
        if i==1:
            ids=[i]
            while i in parent:i=parent[i];ids.append(i)
            path=nodes[ids[::-1]];assert all(edge_clear(sc,a,b) for a,b in zip(path[:-1],path[1:]));return path
        closed.add(i)
        for j in np.argsort(D[i])[1:]:
            if j in closed or dist+D[i,j]>=cost.get(j,np.inf):continue
            if edge_clear(sc,nodes[i],nodes[j],.015):cost[j]=dist+D[i,j];parent[j]=i;heapq.heappush(heap,(cost[j],int(j)))
    raise RuntimeError(f'{sc.sid} author corridor has no safe connection')
def repair_points(sc,r,margin=0.):
    r=copy.deepcopy(r)
    for _ in range(40):
        d=sc.clearance(r['q']);bad=d<SAFE+margin
        if not bad.any():break
        q=r['q'];eps=.02;g=np.column_stack([(sc.clearance(q+np.eye(3)[k]*eps)-sc.clearance(q-np.eye(3)[k]*eps))/(2*eps) for k in range(3)]);g/=np.maximum(np.linalg.norm(g,axis=1,keepdims=True),1e-9);r['q'][bad]+=g[bad]*(SAFE+max(.04,margin+.005)-d[bad,None])
    assert sc.clearance(r['q']).min()>=SAFE+margin-1e-8, '航点安全投影未满足所请求的安全余量'
    return r
def connect_author(sc,r):
    q=[r['q'][0]];t=[r['t'][0]];roles=[r['roles'][0]];rights=[r.get('right',np.tile([0,1,0],(len(r['q']),1)))[0]]
    for i in range(1,len(r['q'])):
        pts=author_connector(sc,q[-1],r['q'][i])
        for p in pts[1:-1]:q.append(p);t.append(r['t'][i]);roles.append('transition');rights.append(rights[-1])
        q.append(r['q'][i]);t.append(r['t'][i]);roles.append(r['roles'][i]);rights.append(r.get('right',np.tile([0,1,0],(len(r['q']),1)))[i])
    rr=route(q,t,roles);rr['right']=np.array(rights) if 'right' in r else None
    if rr['right'] is None:rr.pop('right')
    return rr
def evaluator_sanity():
    first=load_first();checks=[]
    # Three distinct known simple geometries; no production planning evaluator involved.
    for sid in NAMES:
        sc=copy.deepcopy(first[0][sid]);sc.cap=None;sc.ground=None;sc.obstacles=[]
        if sid=='S1':
            from scipy.interpolate import RegularGridInterpolator
            sc.origin=np.zeros(3);sc.axis=np.array([1.,0,0]);sc.cross=np.array([0,0,1.]);sc.L=sc.W=4;sc.umin=sc.vmin=-2;sc.umax=sc.vmax=2;sc.ua=sc.va=np.array([-2,2]);sc.h=np.zeros((2,2));sc.interp=RegularGridInterpolator((sc.va,sc.ua),sc.h,bounds_error=False,fill_value=None);u,v=np.meshgrid(grid(-2,2,.02),grid(-2,2,.02));sc.surface_tree=cKDTree(sc.world(u.ravel(),v.ravel()));q=np.array([[0,-2,0],[.5,-2,0]]);expected=2.
        else:
            g=copy.deepcopy(sc.piers[0]);a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);B=np.array(g['bottom_center']);q=np.array([B+a*g['height']*.4+e*(g['section_axis_size']/2+2),B+a*g['height']*.6+e*(g['section_axis_size']/2+2)]);sc.piers=[g];expected=2.
        d=sc.target_distance(q);l,m=segments(sc,q);assert abs(d.mean()-expected)<.002 and abs(m.min()-expected)<.002
        checks.append({'场景':sid,'理论表面距离':expected,'计算点距':d.mean(),'计算航段最小距离':m.min(),'通过':True})
        if sid=='S1':
            sc.surf=np.array([[0.,0,0],[9.,0,0],[0.,-4,0]]);sc.normals=np.tile([0.,-1,0],(3,1));r=route([[0,-2,0]],[[0,0,0]]);counts=coverage(sc,r);assert counts.tolist()==[1,0,0];checks.append({'场景':'针孔视锥与背面','有效观测计数':counts.tolist(),'期望':[1,0,0],'通过':True})
    dump('独立评价器基本几何检查.json',checks)
def phase2():
    evaluator_sanity()
    with (W/'修正场景.pkl').open('rb') as f:scenes=pickle.load(f)
    first=load_first();routes={};results={};std=[]
    for sid,sc in scenes.items():
        r=copy.deepcopy(first[1][('S1','T1')]) if sid=='S1' else connect_author(sc,photo_route(sc))
        if sid=='S1':r['right']=np.tile(sc.cross,(len(r['q']),1))
        e=evaluate(sc,r);routes[(sid,'T1')]=r;results[(sid,'T1')]=e;std.append({'场景':sid+' '+NAMES[sid],**e['metrics']});print('STANDARD2',sid,e['metrics'],flush=True)
    safety=[];stress={}
    for sid,sc0 in scenes.items():
        sc=copy.deepcopy(sc0);r=copy.deepcopy(routes[(sid,'T1')]) if sid=='S1' else photo_route(sc)
        if sid=='S1':
            delta=np.diff(r['q'],axis=0);idx=np.argmax(abs(delta@sc.cross));mid=(r['q'][idx]+r['q'][idx+1])/2;uv=sc.local(mid[None])[0];roof=float(sc.interp(uv[[1,0]][None])[0]);bottom=mid[1]+.8
            sc.obstacles=[{'center':[float(mid[0]),(roof+bottom)/2,float(mid[2])],'size':[.12,max(.12,roof-bottom),.12],'说明':'可控局部下垂梁；所有安全策略共用；非原实桥实测障碍'}]
        else:
            # Controlled phase mismatch at component/layer changes, not altered geometry.
            ids=[]
            for group in r['groups']:
                ix=group['ids'];core=ix[:-1]
                if sid=='S2':start=int(np.argmin(r['q'][core,0]) if group['pier']==0 else np.argmax(r['q'][core,0]))
                else:start=0 if group['level']%2==0 else len(core)//2
                ix=np.roll(core,-start);ids.extend(ix);ids.append(ix[0])
            r={**r,'q':r['q'][ids],'t':r['t'][ids],'roles':r['roles'][ids],'right':r['right'][ids]}
        stress[sid]=sc
        for a in range(3):
            rr=copy.deepcopy(r) if a==0 else repair_points(sc,r,margin=.025 if a==2 else 0.)
            if a==2:rr=connect_author(sc,rr)
            ee=evaluate(sc,rr,cover=False);key=(sid,f'A{a}');routes[key]=rr;results[key]=ee;m=ee['metrics'];safety.append({'结构':sid+' '+NAMES[sid],'策略':f'A{a}',**m,'安全通过':'是' if m['不安全航段数']==0 else '否'});print('SAFETY2',sid,a,m[METRICS[3]],m['不安全航段数'],m['不安全航点数'],flush=True)
            if a==1:assert m['不安全航点数']==0 and m['不安全航段数']>0
            if a==2:assert m['不安全航段数']==0 and m[METRICS[3]]>=SAFE
    save_state('第二轮标准与安全.pkl',(scenes,stress,routes,results,std,safety))
class GenericCloudModel:
    """Independent point-cloud candidate and occupancy model, no M8 envelope/axis.
    Common ROI is supplied as points. Per-point PCA estimates normals; global voxels
    retain mandatory task-density cells. Shared ROI samples are input data; planning
    occupancy is common to all methods, and S3 truth remains evaluator-only.
    """
    def __init__(self,sc):
        self.sid=sc.sid;self.cross=np.array([1.,0,0]);self.components=[];self.full_surface=getattr(sc,'full_surface',False)
        # All methods receive the same fitted planning occupancy, never S3 truth.
        self.occupancy=sc.planning_scene();self.source_scene=sc;self.point_clearance_cache={};self.outer_bounds=None
        if self.full_surface:
            for face,(low,high) in enumerate(sc.surface_ranges):
                if getattr(sc,'measured_surface',False):self.components.append(sc.surf[sc.component==face].copy())
                else:
                    u,w=np.meshgrid(grid(sc.umin,sc.umax,.32),grid(0,high-low,.32));self.components.append(sc.surface_point(face,u.ravel(),w.ravel()))
        elif sc.sid=='S1':
            # Remove upper-deck and web samples from the underside task input.
            # Independent sensor-footprint neighborhood filter, never reads sc.h/profile.
            p=sc.cloud;keys=np.floor(p[:,[0,2]]/.22).astype(int);_,inv=np.unique(keys,axis=0,return_inverse=True);srt=np.argsort(inv);splits=np.split(srt,np.flatnonzero(np.diff(inv[srt]))+1);keep=[];tree=cKDTree(p[:,[0,2]])
            for ids in splits:
                center=np.median(p[ids][:,[0,2]],axis=0);near=tree.query_ball_point(center,camera()['width']/2)
                y=float(np.quantile(p[near,1],.05));keep.append([center[0],y,center[1]])
            target=np.array(keep);self.components=[target]
        elif sc.sid=='S2':
            # ROI masks are shared data selection, not a planning geometry or candidate module.
            for g in sc.piers:
                a=unit(g['vertical_axis']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector']);v=(sc.cloud-np.array(g['bottom_center']))@np.column_stack([e,a,f]);x,z=g['section_axis_size']/2,g['section_cross_size']/2
                mask=(v[:,1]>=0)&(v[:,1]<=g['height'])&(abs(v[:,0])<=x+.25)&(abs(v[:,2])<=z+.25)&((abs(abs(v[:,0])-x)<.25)|(abs(abs(v[:,2])-z)<.25));self.components.append(sc.cloud[mask])
        else:self.components=[sc.cloud.copy()]
        targets=[];normals=[];labels=[]
        for j,p in enumerate(self.components):
            tree=cKDTree(p);ix=tree.query(p,k=min(32,len(p)),workers=1)[1];neighbors=p[ix];dev=neighbors-neighbors.mean(axis=1,keepdims=True);cov=np.einsum('nki,nkj->nij',dev,dev);_,ev=np.linalg.eigh(cov);normal=ev[:,:,0]
            if self.full_surface:
                hint=np.array([0,1.,0]) if j==0 else (np.array([0,-1.,0]) if j==2 else sc.cross*(1 if j==1 else -1));normal[np.sum(normal*hint,axis=1)<0]*=-1
            elif sc.sid=='S1':normal[normal[:,1]>0]*=-1
            else:normal[np.sum(normal*(p-np.median(p,axis=0)),axis=1)<0]*=-1
            targets.extend(p);normals.extend(normal);labels.extend([j]*len(p))
        self.points=np.array(targets);self.normals=np.array(normals);self.labels=np.array(labels);self.tree=cKDTree(self.points);self.ground=sc.ground;self.cap=sc.cap
        # Sensor points and normals saved as the shared generic input contract.
        np.savez_compressed(W/'method_runs_raw'/f'{sc.sid}_通用点云采样输入.npz',points=self.points,normals=self.normals,labels=self.labels)
    def clearance(self,q):
        return self.occupancy.clearance(q)
    def candidates(self,method):
        """Shared task coordinates, camera-consistent cells, unchanged target ROI.

        M4/M5 use median cell representatives; M6 performs a bounded Lloyd
        update; M7 adds local viewpoint alternatives later. The independent
        evaluator is never used to rank candidates. S3 queries fitted geometry.
        """
        c=camera();step=np.array([c['sf'],c['ss']]);coordinates=[]
        for j,p in enumerate(self.components):
            if self.full_surface:
                uv=self.source_scene.face_uv[self.source_scene.component==j].copy()
            elif self.sid=='S1':
                uv=self.source_scene.local(p)
            else:
                g=self.occupancy.structure['pier_instances'][j]
                B=np.asarray(g['bottom_center']);e=unit(g['section_axis_vector']);f=unit(g['section_cross_vector'])
                x=g['section_axis_size']/2;z=g['section_cross_size']/2
                xx=(p-B)@e;zz=(p-B)@f
                dense=np.linspace(0,2*np.pi,8193)
                if g.get('shape')=='ellipse':
                    theta=np.mod(np.arctan2(zz/z,xx/x),2*np.pi)
                    section=np.column_stack([x*np.cos(dense),z*np.sin(dense)])
                else:
                    theta=np.mod(np.arctan2(zz,xx),2*np.pi)
                    rho=1/np.maximum(abs(np.cos(dense))/x,abs(np.sin(dense))/z)
                    section=rho[:,None]*np.column_stack([np.cos(dense),np.sin(dense)])
                arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(section,axis=0),axis=1))]
                uv=np.column_stack([np.interp(theta,dense,arc),p[:,1]])
            coordinates.append(uv-uv.min(axis=0))
        uv=np.vstack(coordinates)
        keys=np.column_stack([self.labels,np.floor(uv/step).astype(int)])
        _,inv=np.unique(keys,axis=0,return_inverse=True)
        sort=np.argsort(inv);splits=np.split(sort,np.flatnonzero(np.diff(inv[sort]))+1)
        t=[];norm=[];cell_faces=[];cell_uv=[]
        for ids in splits:
            p=self.points[ids];center=p.mean(axis=0) if method==6 else np.median(p,axis=0)
            k=ids[np.argmin(np.linalg.norm(p-center,axis=1))]
            t.append(self.points[k]);norm.append(unit(np.mean(self.normals[ids],axis=0)))
            cell_faces.append(self.labels[k]);cell_uv.append(uv[k])
        t=np.array(t);normal=np.array(norm);faces=np.asarray(cell_faces)
        if method==6:
            # Voronoi cells are restricted to the same task surface/component.
            for face in np.unique(faces):
                target_ids=np.flatnonzero(faces==face);point_ids=np.flatnonzero(self.labels==face)
                labels=cKDTree(t[target_ids]).query(self.points[point_ids])[1]
                for k,global_k in enumerate(target_ids):
                    ids=point_ids[labels==k]
                    if len(ids):
                        center=self.points[ids].mean(axis=0);move=center-t[global_k];length=np.linalg.norm(move)
                        t[global_k]+=move*min(1.,.10*c['sf']/max(length,1e-12))
                        normal[global_k]=unit(self.normals[ids].mean(axis=0))
        if self.full_surface:
            hints=np.array([np.array([0,1.,0]) if f==0 else np.array([0,-1.,0]) if f==2 else self.source_scene.cross*(1 if f==1 else -1) for f in faces])
            # Degenerate/tangential PCA normals are diagnosed and use the shared
            # declared outward surface orientation, not an evaluation outcome.
            bad=np.sum(normal*hints,axis=1)<.35
            normal[bad]=hints[bad]
            right=np.array([self.source_scene.cross if f in [0,2] else [0,1.,0] for f in faces])
        else:right=np.tile([0.,1.,0.] if self.sid!='S1' else self.source_scene.cross,(len(t),1))
        q=t+2*normal
        # M8 already solves its standoff against the common planning body.
        # Apply that input contract to all generic candidates as well.
        for _ in range(12):
            if self.full_surface:
                from 最终几何 import mesh_distance
                dist=np.empty(len(q))
                for face in range(4):
                    ii=np.flatnonzero(faces==face)
                    if len(ii):dist[ii]=mesh_distance(q[ii],*self.occupancy.face_bvhs[face])
            else:dist=self.occupancy.target_distance(q)
            error=2-dist
            if np.max(abs(error))<1e-6:break
            q+=np.clip(error,-.5,1.)[:,None]*normal
        r=route(q,t);r['right']=right;r['cell']=np.arange(len(q));r['normal']=normal;r['spacing']=step;r['cell_uv']=np.array(cell_uv)
        if self.full_surface:r['surface_id']=faces
        # Same deterministic clearance projection as proposed planning; it does
        # not remove targets, cells, seeds or change their observation labels.
        before=r['q'].copy()
        try:r=repair_points(self.occupancy,r,margin=.045)
        except AssertionError:r['native_infeasible_reason']='共享规划几何下候选视点安全投影未收敛'
        r['candidate_repair_count']=int(np.any(abs(r['q']-before)>1e-10,axis=1).sum())
        r['note']='共同ROI局部(sf,ss)单元；局部PCA法向；共同拟合几何离面查询与安全投影；每单元保留视点'
        return r

def basic_baseline(sc,method):
    if sc.sid=='S1':
        p=GenericCloudModel(sc).points;c=np.median(p,axis=0);xz=p[:,[0,2]]-c[[0,2]]
        _,vec=np.linalg.eigh(np.cov(xz.T));a2=np.array([1.,0]) if method==1 else vec[:,-1];b2=np.array([-a2[1],a2[0]]);a=np.array([a2[0],0,a2[1]]);b=np.array([b2[0],0,b2[1]]);uv=np.column_stack([(p-c)@a,(p-c)@b]);lo,hi=np.quantile(uv,[.01,.99],axis=0);cam=camera();u=grid(lo[0],hi[0],cam['sf']);v=grid(lo[1],hi[1],cam['ss']);q=[]
        h=float(np.mean(p[:,1]) if method==2 else np.median(p[:,1]))
        for i,vv in enumerate(v):
            uu=u if i%2==0 else u[::-1];pts=c+uu[:,None]*a+vv*b;pts[:,1]=h-2;q.extend(pts)
        r=route(q,np.array(q)+[0,2,0]);r['right']=np.tile(b,(len(q),1));return r
    # Independent global PCA/OBB input. No fitted slanted axis or local cross-section.
    model=GenericCloudModel(sc);q=[];t=[];groups=[];cam=camera()
    for points in model.components:
        c=np.median(points,axis=0);low,high=np.quantile(points[:,1],[.02,.98]);xz=points[:,[0,2]];_,v=np.linalg.eigh(np.cov(xz.T));e2=v[:,-1];f2=np.array([-e2[1],e2[0]]);e=np.array([e2[0],0,e2[1]]);f=np.array([f2[0],0,f2[1]]);uv=np.column_stack([(points-c)@e,(points-c)@f]);dims=np.ptp(np.quantile(uv,[.03,.97],axis=0),axis=0);x,z=dims/2
        if method==2:
            # A world-axis 2-D perimeter/height domain, swept vertically in alternating lanes.
            e=np.array([1.,0,0]);f=np.array([0.,0,1]);x,z=np.ptp(np.quantile(points[:,[0,2]],[.03,.97],axis=0),axis=0)/2
            corners=np.array([[x+2,z+2],[x+2,-z-2],[-x-2,-z-2],[-x-2,z+2],[x+2,z+2]])
            sec=np.vstack([aa+np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(bb-aa)/cam['sf']))+1))[:-1,None]*(bb-aa) for aa,bb in zip(corners[:-1],corners[1:])]);hs=grid(low,high,cam['ss'])
            for k,uvv in enumerate(sec):
                heights=hs if k%2==0 else hs[::-1];pts=c+uvv[0]*e+uvv[1]*f+np.zeros((len(heights),3));pts[:,1]=heights;tar=np.tile(c,(len(pts),1));tar[:,1]=heights;q.extend(pts);t.extend(tar)
            continue
        hs=grid(low,high,cam['ss']);radius=math.hypot(x,z)+2
        if method in [1,2]:
            n=int(np.ceil(2*np.pi*radius/cam['sf']));theta=np.linspace(0,2*np.pi,n+1);sec=radius*np.column_stack([np.cos(theta),np.sin(theta)])
        else:
            corners=np.array([[0,z+2],[x+2,z+2],[x+2,-z-2],[-x-2,-z-2],[-x-2,z+2],[0,z+2]]);sec=np.vstack([a+np.linspace(0,1,max(2,int(np.ceil(np.linalg.norm(b-a)/cam['sf']))+1))[:-1,None]*(b-a) for a,b in zip(corners[:-1],corners[1:])]);sec=np.vstack([sec,sec[0]])
        for h in hs:
            center=np.array([c[0],h,c[2]]);pts=center+sec[:,0,None]*e+sec[:,1,None]*f;groups.append(np.arange(len(q),len(q)+len(pts)));q.extend(pts);t.extend(np.tile(center,(len(pts),1)))
    r=route(q,t);r['right']=np.tile([0.,1,0],(len(q),1));r['groups']=groups;return r
def generic_run(model,cand,method,seed):
    r=copy.deepcopy(cand);rng=np.random.default_rng(seed)
    if method==7:
        normal=r['normal'];tangent=np.cross(normal,r['right']);tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-8)
        alternatives=np.stack([r['q'],r['q']+.12*tangent,r['q']-.12*tangent],axis=1)
        cl=model.clearance(alternatives.reshape(-1,3)).reshape(-1,3)
        # Refinement score uses the planning surface distance, not obstacle
        # clearance (ground/cap clearance is a feasibility constraint only).
        dd=model.occupancy.target_distance(alternatives.reshape(-1,3)).reshape(-1,3)
        score=abs(dd-2)+np.maximum(SAFE+.045-cl,0)*100+rng.random(cl.shape)*.002
        choice=score.argmin(axis=1);r['q']=alternatives[np.arange(len(r['q'])),choice]
    order=ex.nearest_order(r['q'])
    blocks=np.array_split(order,min(len(order),max(2,int(np.ceil(len(order)/24)))))
    centers=np.array([r['q'][b].mean(0) for b in blocks])
    kind='pso' if method in (4,6) else 'ga' if method==5 else 'sa'
    if len(centers)>1:o,hist=ex.opt_order(centers,kind,seed,turn=method in (6,7))
    else:o,hist=np.arange(len(centers)),[0.]
    order=np.concatenate([blocks[k] for k in o])
    for key in ['q','t','right','roles','normal','cell_uv','surface_id']:
        if key in r:r[key]=np.asarray(r[key])[order]
    r['history']=hist;r['cell']=cand['cell'][order];r['selected_count']=len(order)
    return r
_astar_cache={}
def _generic_edge(model,a,b,margin=.025):
    length=np.linalg.norm(b-a);cache=model.point_clearance_cache;values=[]
    for point in [a,b]:
        key=tuple(point)
        if key not in cache:cache[key]=float(model.clearance(point)[0])
        values.append(cache[key])
    ends=min(values)
    if ends<SAFE+margin:return False
    if ends-length/2>=SAFE+margin:return True
    # Adapt near the threshold; a fixed sampling penalty must not reject a
    # uniformly safe segment just because it starts at a low-clearance point.
    spacing=min(.05,max(.002,1.6*(ends-SAFE-margin)))
    n=max(1,int(np.ceil(length/spacing)))
    return float(np.min(model.clearance(a+np.linspace(0,1,n+1)[:,None]*(b-a))))-length/n/2>=SAFE+margin

def _generic_outer_astar(model,a,b):
    """Generic A* visibility graph on the model's world-axis outer box.

    Endpoints remain exact. No route/edge from the proposed method is read.
    The graph grows from shared occupied geometry, rather than a fixed 4 m
    endpoint neighborhood that could exclude every feasible detour.
    """
    import heapq
    occupancy=model.occupancy
    if model.outer_bounds is None:
        cloud=occupancy.mesh_triangles.reshape(-1,3) if model.full_surface else model.points
        model.outer_bounds=(cloud.min(0),cloud.max(0))
    for padding in [1.2,2.0,4.0]:
        lo=model.outer_bounds[0]-padding;hi=model.outer_bounds[1]+padding
        nodes=[a,b]
        axes=range(3) if model.full_surface else [0,2]
        for p in [a,b]:
            for j in axes:
                for bound in [lo[j],hi[j]]:
                    v=p.copy();v[j]=bound;nodes.append(v)
            for x,z in itertools.product([lo[0],hi[0]],[lo[2],hi[2]]):nodes.append(np.array([x,p[1],z]))
        if model.full_surface:nodes.extend(np.array(v) for v in itertools.product(*zip(lo,hi)))
        nodes=np.array(nodes);clearance=model.clearance(nodes)
        model.point_clearance_cache.update((tuple(p),float(d)) for p,d in zip(nodes,clearance))
        valid=clearance>=SAFE+.025;valid[:2]=True;nodes=nodes[valid]
        D=ex.distance.cdist(nodes,nodes);heuristic=D[:,1];queue=[(heuristic[0],0.,0)];cost={0:0.};parent={};closed=set()
        while queue:
            _,value,i=heapq.heappop(queue)
            if i in closed:continue
            if i==1:
                ids=[i]
                while i in parent:i=parent[i];ids.append(i)
                return nodes[ids[::-1]]
            closed.add(i)
            for j in np.argsort(D[i])[1:]:
                nd=value+D[i,j]
                if j not in closed and nd<cost.get(j,np.inf) and _generic_edge(model,nodes[i],nodes[j]):
                    cost[j]=nd;parent[j]=i;heapq.heappush(queue,(nd+heuristic[j],nd,int(j)))
    return None

def generic_connect(model,r):
    clearance=model.clearance(r['q']);model.point_clearance_cache.update((tuple(p),float(d)) for p,d in zip(r['q'],clearance));bad=clearance<SAFE
    if bad.any():
        ans=copy.deepcopy(r);ans['native_infeasible_reason']='共同几何下仍有不安全端点，连接器不移动原观测点';ans['unsafe_candidate_count']=int(bad.sum());return ans
    q=[r['q'][0]];t=[r['t'][0]];roles=[r['roles'][0]];right=[r['right'][0]]
    faces=[r.get('surface_id',np.full(len(r['q']),-1))[0]];failures=[]
    for i in range(1,len(r['q'])):
        a=q[-1];b=r['q'][i]
        key=(id(model),tuple(np.round(a,10)),tuple(np.round(b,10)))
        if key not in _astar_cache:
            if _generic_edge(model,a,b):path=np.array([a,b])
            else:path=_generic_outer_astar(model,a,b)
            _astar_cache[key]=path
        path=_astar_cache[key]
        if path is None:
            # Preserve the attempted route for independent failure evaluation;
            # never label a direct failed connection as a feasible A* result.
            failures.append(i-1);path=np.array([a,b])
        for p in path[1:-1]:q.append(p);t.append(r['t'][i]);roles.append('transition');right.append(r['right'][i]);faces.append(-1)
        q.append(b);t.append(r['t'][i]);roles.append(r['roles'][i]);right.append(r['right'][i]);faces.append(r.get('surface_id',np.full(len(r['q']),-1))[i])
    ans=route(q,t,roles);ans['right']=np.array(right);ans['ref']=r.get('ref',2.)
    if 'surface_id' in r:ans['surface_id']=np.array(faces)
    for key in ['history','candidate_repair_count','note','selected_count']:
        if key in r:ans[key]=r[key]
    if failures:ans.update(native_infeasible_reason='通用A*外侧可见图未找到满足净空的连接',failed_connection_indices=failures)
    return ans

def anchor_for(sc):
    lo,hi=np.quantile(sc.cloud,[.01,.99],axis=0);a=np.array([lo[0]-3,(lo[1]+hi[1])/2,hi[2]+3])
    if sc.sid=='S1':a[1]=float(np.min(sc.h)-2)
    if sc.ground is not None:a[1]=(sc.ground+sc.cap[0][1]-sc.cap[2][1])/2
    assert sc.clearance(a)[0]>=SAFE
    return a
def anchored(r,anchor):
    out=route(np.vstack([anchor,r['q'],anchor]),np.vstack([r['t'][0],r['t'],r['t'][-1]]),np.concatenate([['transition'],r['roles'],['transition']]));out['right']=np.vstack([r['right'][0],r['right'],r['right'][-1]])
    for key in ['surface_id','region_id','ring_id','component_id']:
        if key in r:out[key]=np.r_[-1,r[key],-1]
    if 'groups' in r:out['groups']=r['groups']
    return out
def comparisons():
    raw=W/'method_runs_raw';raw.mkdir(exist_ok=True)
    with (W/'第二轮标准与安全.pkl').open('rb') as f:scenes,stress,routes,results,std,safety=pickle.load(f)
    records=[];audit=[]
    # Required S3 barrier is checked again before any table7 result can be created.
    check=json.loads((W/'S3修正验收.json').read_text(encoding='utf-8'));assert check['倾角误差_度']<=2 and check[METRICS[1]]<=.15
    for sid,sc in scenes.items():
        start=time.perf_counter();model=GenericCloudModel(sc);candidates={m:model.candidates(m) for m in [4,5,6,7]};prep=time.perf_counter()-start;anchor=anchor_for(sc)
        dump(f'method_runs_raw/{sid}_任务约定.json',{'名义距离':2,'前向重叠率':70,'旁向重叠率':50,'安全净空':SAFE,'起终点':anchor,'通用候选数':{m:len(r['q']) for m,r in candidates.items()},'候选体素间距':candidates[4]['spacing'],'随机种子':list(range(202609130,202609140)),'共同目标范围':'S1/S2沿用第一轮ROI；S3沿用同一合成输入和独立真值'})
        for method in range(1,9):
            seeds=list(range(202609130,202609140)) if method in [4,5,6,7] else [202609130]
            for seed in seeds:
                path=raw/f'{sid}_M{method}_{seed}.pkl'
                if path.exists():
                    with path.open('rb') as f:r,e,record=pickle.load(f)
                    records.append(record);continue
                begin=time.perf_counter();history=[]
                if method<=3:r=basic_baseline(sc,method)
                elif method<=7:
                    r=generic_run(model,candidates[method],method,seed);history=r['history'];missing=len(set(candidates[method]['cell'])-set(r['cell']));assert missing==0;audit.append({'场景':sid,'方法':method,'种子':seed,'候选数':len(candidates[method]['q']),'选择数':r['selected_count'],'遗漏任务单元数':missing})
                else:r=copy.deepcopy(routes[(sid,'T1')])
                if 'right' not in r:r['right']=np.tile(sc.cross,(len(r['q']),1))
                r=anchored(r,anchor)
                if method==8:r=connect_author(sc,r)
                elif method in [5,6,7]:r=generic_connect(model,r)
                plan_seconds=time.perf_counter()-begin+(prep if method in [4,5,6,7] else 0)
                e=evaluate(sc,r);m=e['metrics'];record={'结构':sid+' '+NAMES[sid],'方法':METHODS[method-1],'随机种子':seed,'规划时间_s':plan_seconds,**m,'可行':bool(m[METRICS[0]]>=95 and m[METRICS[1]]<=.2 and m['不安全航段数']==0 and m[METRICS[3]]>=SAFE)}
                records.append(record)
                with path.open('wb') as f:pickle.dump((r,e,record),f)
                dump(f'method_runs_raw/{sid}_M{method}_{seed}_收敛.json',{'种子':seed,'目标函数历史':history,'说明':'单元不删减；目标值来自实际搜索；计时不含独立评价'})
                print('METHOD2',sid,method,seed,'N',m['拍照航点数'],'C',round(m[METRICS[0]],2),'Ed',round(m[METRICS[1]],3),'dmin',round(m[METRICS[3]],3),'L',round(m[METRICS[4]],2),'sec',round(time.perf_counter()-begin,2),flush=True)
            with (raw/f'{sid}_M{method}_{seeds[0]}.pkl').open('rb') as f:r,e,_=pickle.load(f)
            routes[(sid,f'M{method}')]=r;results[(sid,f'M{method}')]=e
    save_state('第二轮全部结果.pkl',(scenes,stress,routes,results,std,safety,records))
    pd.DataFrame(audit).to_csv(raw/'任务单元完整性.csv',index=False,encoding='utf-8-sig')
    dump('方法重复运行摘要.json',{'总运行数':len(records),'随机运行':120,'确定性运行':12,'每随机方法每场景重复':10,'未手工赋值指标':True})
if __name__=='__main__':
    raise SystemExit('This module is a library. Use run_all.py standard / geometry / methods; historical resume entries are disabled.')
