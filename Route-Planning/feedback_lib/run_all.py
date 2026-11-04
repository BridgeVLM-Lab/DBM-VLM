"""Fresh, auditable execution. Never reads historical routes, metrics or workbooks."""
from pathlib import Path
import os,sys,json,pickle,copy,time,hashlib,platform,argparse
ROOT=Path(__file__).resolve().parents[3]
FINAL=ROOT/'2.AstraUltra_Final'; REP=FINAL/'04_复现与核验'; DATA=FINAL/'02_最终实验数据'
os.environ.setdefault('MPLCONFIGDIR',str(REP/'work'/'matplotlib'))
os.environ.setdefault('NUMBA_CACHE_DIR',str(REP/'work'/'numba'))
os.environ.setdefault('PYTHONIOENCODING','utf-8')
sys.path.insert(0,str(ROOT/'work'/'astra_audit'/'python_packages'))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(1)
import 最终实验 as E
from 最终几何 import fit_ellipse,basis,unit
M=E.METRICS
RAW=REP/'运行记录'
for p in [RAW,REP/'核验',REP/'环境信息',REP/'seed记录']:
    p.mkdir(parents=True,exist_ok=True)
for section in E.SECTIONS:(DATA/section/'核心数据').mkdir(parents=True,exist_ok=True)

def dump(path,obj):E.dump(path,obj)
def csv(section,name,rows):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(DATA/E.SECTIONS[section]/'核心数据'/(name+'.csv'),index=False,encoding='utf-8-sig')
    return frame
def snapshot(name,obj):
    with (RAW/(name+'.pkl')).open('wb') as f:pickle.dump(obj,f,pickle.HIGHEST_PROTOCOL)
def continuous(sc,r,step=.02):
    # Batched fine sampling; independent of waypoint generation.
    lengths=np.linalg.norm(np.diff(r['q'],axis=0),axis=1)
    lower=[];mins=[];steps=[]
    for start in range(0,len(lengths),200):
        end=min(len(lengths),start+200);pts=[];sizes=[]
        for i in range(start,end):
            n=max(1,int(np.ceil(lengths[i]/step)));sizes.append(n+1)
            pts.append(r['q'][i]+np.linspace(0,1,n+1)[:,None]*(r['q'][i+1]-r['q'][i]))
        values=sc.clearance(np.vstack(pts));offset=0
        for k,size in enumerate(sizes):
            i=start+k;n=size-1;v=float(values[offset:offset+size].min());offset+=size
            bound=v-lengths[i]/(2*n)
            while v>=1-1e-7 and bound<1-1e-7 and lengths[i]/n>.0002:
                n*=4;sample=r['q'][i]+np.linspace(0,1,n+1)[:,None]*(r['q'][i+1]-r['q'][i])
                v=float(sc.clearance(sample).min());bound=v-lengths[i]/(2*n)
            mins.append(v);lower.append(bound);steps.append(lengths[i]/n)
    a=np.asarray(mins);lb=np.asarray(lower)
    return pd.DataFrame({'segment_id':np.arange(len(lengths)),'length_m':lengths,'sample_spacing_m':steps,
        'sample_min_m':a,'distance_lower_bound_m':lb,'status':np.where(lb>=1-1e-7,'pass',np.where(a<1-1e-7,'violation','uncertified'))})

def save_details(sc,key,r,ev,section,seed=None,certify=True):
    name=f'{sc.sid}_{key}'+(f'_{seed}' if seed is not None else '')
    check=continuous(sc,r) if certify else None
    if check is not None:
        ev['continuous']=check.to_dict('records')
        ev['metrics']['连续净空下界_m']=float(check.distance_lower_bound_m.min())
        ev['metrics']['连续核验通过']=bool((check.status=='pass').all())
        ev['metrics']['连续违规航段数']=int((check.status=='violation').sum())
        ev['metrics']['未认证航段数']=int((check.status=='uncertified').sum())
        csv(3,name+'_完整航段核验',check)
    cols={'point_id':np.arange(len(r['q'])),'X_m':r['q'][:,0],'Y_m':r['q'][:,1],'Z_m':r['q'][:,2],
          'target_X_m':r['t'][:,0],'target_Y_m':r['t'][:,1],'target_Z_m':r['t'][:,2],
          'role':r['roles'],'distance_m':ev['distance'],'clearance_m':ev['clearance']}
    for key2 in ['surface_id','region_id','ring_id','component_id']:
        if key2 in r:cols[key2]=r[key2]
    csv(section,name+'_航点',cols)
    csv(section,name+'_逐单元观测',{'unit_id':np.arange(len(sc.surf)),'observations':ev['counts'],'in_roi':ev['roi'].astype(int)})
    dump(RAW/(name+'_统计.json'),ev['metrics'])
    dump(RAW/(name+'_任务定义.json'),{k:v for k,v in r.items() if k in ['regions','target_xyz','target_faces','visit_order','groups','ref','evaluation_mode','task_name','native_infeasible_reason']})
    snapshot(name,(r,ev))
    return ev

def standard_phase():
    begin=time.time();scenes={'S1':E.FullSurfaceScene(),'S2':E.FinalScene('S2'),'S3':E.FinalScene('S3')}
    routes={};evals={};standard=[];tasks=[];local=[];safety=[];controls=[]
    for sid,sc in scenes.items():
        np.savez_compressed(RAW/(sid+'_scene.npz'),cloud=sc.cloud,surface=sc.surf,normals=sc.normals,weights=sc.weights,uv=sc.uv,component=sc.component)
        dump(RAW/(sid+'_geometry.json'),{'source':sc.source,'structure':sc.structure,'fit_report':sc.fit_report})
        for key,name,d,rf,rs in E.ex.TASKS:
            E.POINT_CLEARANCE.clear()
            r=E.proposed(sc,None,d,rf,rs);ev=E.evaluate(sc,r)
            save_details(sc,key,r,ev,1 if key=='T1' else 2)
            routes[sid,key]=r;evals[sid,key]=ev
            row={'场景':sid,'工况':key,'任务名称':name,'do_m':d,'rf_percent':rf,'rs_percent':rs,**E.ex.camera(d,rf,rs),**ev['metrics']}
            tasks.append(row)
            if key=='T1':standard.append(row)
            print('TASK',sid,key,ev['metrics'],flush=True)
        if sid=='S1':
            for key,(r,roi) in E.full_supplemental(sc).items():
                ev=E.evaluate(sc,r,roi);save_details(sc,key,r,ev,2)
                routes[sid,key]=r;evals[sid,key]=ev
                local.append({'场景':sid,'工况':key,'任务名称':r['task_name'],**ev['metrics']})
                print('LOCAL',key,ev['metrics'],flush=True)
        if sid=='S1':
            base=routes[sid,'T1'];ids=np.flatnonzero(base['roles']=='inspection');faces=base['surface_id'][ids]
            changes=np.flatnonzero(faces[:-1]!=faces[1:]);choices=[]
            for k in changes:
                pair=ids[k:k+2];_,mn=E.previous.segments(sc,base['q'][pair]);choices.append((float(mn.min()),pair))
            _,pair=min(choices,key=lambda x:x[0]);raw=E.route(base['q'][pair],base['t'][pair],ref=2.,right=base['right'][pair]);raw['surface_id']=base['surface_id'][pair]
        else:raw=E.pier_photos(sc.planning_scene(),stress=True)
        for mode in range(3):
            key=f'A{mode}';E.POINT_CLEARANCE.clear()
            r=copy.deepcopy(raw) if mode<2 else E.connect_proposed(sc.planning_scene(),raw)
            assert np.array_equal(r['q'][r['roles']=='inspection'],raw['q'][raw['roles']=='inspection'])
            assert np.array_equal(r['q'][[0,-1]],raw['q'][[0,-1]])
            ev=E.evaluate(sc,r);save_details(sc,key,r,ev,3);routes[sid,key]=r;evals[sid,key]=ev
            safety.append({'场景':sid,'策略':key,**ev['metrics'],'附加转场点数':int(len(r['q'])-len(raw['q'])),'原始长度_m':float(np.linalg.norm(np.diff(raw['q'],axis=0),axis=1).sum())})
            controls.append({'场景':sid,'策略':key,'相同拍照点':True,'相同端点':True,'相同目标':bool(np.array_equal(r['t'][r['roles']=='inspection'],raw['t'][raw['roles']=='inspection'])),'dsafe_m':1.})
            print('SAFETY',sid,key,ev['metrics'],flush=True)
    snapshot('fresh_standard',(scenes,routes,evals,standard,tasks,local,safety))
    csv(1,'标准任务',standard);csv(2,'全部九工况',tasks);csv(2,'局部复检',local);csv(3,'安全对照',safety);csv(3,'安全控制条件',controls)
    # Independent per-face summaries, retaining original area weights.
    sc=scenes['S1'];r=routes['S1','T1'];ev=evals['S1','T1'];rows=[]
    for face in range(4):
        mask=sc.component==face;photo=(r['roles']=='inspection')&(r['surface_id']==face);w=sc.weights[mask];c=ev['counts'][mask]
        mean=np.average(c,weights=w);sd=np.sqrt(np.average((c-mean)**2,weights=w))
        rows.append({'surface_id':face,'表面':sc.surface_names[face],'评价单元数':int(mask.sum()),'面积_m2':float(w.sum()),'C_percent':float(100*np.average(c>0,weights=w)),'Ed_m':float(np.mean(abs(ev['distance'][photo]-2))),'sigma_d_m':float(np.std(ev['distance'][photo])),'Nw':int(photo.sum()),'观测次数均值':float(mean),'观测次数CV':float(sd/mean)})
    csv(1,'S1分表面',rows)
    audit=[]
    for (sid,key),ev in evals.items():
        dd=pd.DataFrame(ev['continuous']);audit.append({'场景':sid,'任务':key,'航段数':len(dd),'采样最小净空_m':float(dd.sample_min_m.min()),'连续净空下界_m':float(dd.distance_lower_bound_m.min()),'违规段数':int((dd.status=='violation').sum()),'未认证段数':int((dd.status=='uncertified').sum()),'全部通过':bool((dd.status=='pass').all())})
    csv(3,'41任务完整净空审计',audit)
    dump(REP/'核验'/'standard_complete.json',{'fresh_run':True,'seconds':time.time()-begin,'task_count':len(tasks),'local_count':len(local),'safety_count':len(safety),'audited_routes':len(audit)})

def geometry_phase():
    with (RAW/'fresh_standard.pkl').open('rb') as f:scenes,routes,evals,*_=pickle.load(f)
    sc=scenes['S3'];g=sc.piers[0];est=sc.structure['pier_instances'][0];geometry=[]
    for label,truth,estimate,units in [('倾角',20,sc.fit_report['估计倾角_度'],'deg'),('完整长轴',2.4,est['section_axis_size'],'m'),('完整短轴',1.6,est['section_cross_size'],'m'),('有效轴长',8,est['height'],'m')]:
        geometry.append({'参数':label,'真值':truth,'估计':estimate,'绝对误差':abs(estimate-truth),'单位':units})
    for label,estimate,units in [('轴向夹角',sc.fit_report['轴向夹角_度'],'deg'),('中心位置偏差',float(np.linalg.norm(np.array(est['center'])-np.array(g['center']))),'m')]:
        geometry.append({'参数':label,'真值':0.,'估计':estimate,'绝对误差':estimate,'单位':units})
    csv(1,'S3几何真值',geometry);layer=[]
    for group in routes['S3','T1']['groups']:
        r=routes['S3','T1'];q=r['q'][(r['ring_id']==group['ring_id'])&(r['roles']=='inspection')];c=np.array(group['center'])
        layer.append({**group,'center':str(group['center']),'max_height_difference_m':float(np.ptp(q[:,1])),'center_axis_error_m':float(np.linalg.norm(c-E.center_y(g,c[1])))})
    csv(1,'S3水平环层',layer)
    base=routes['S3','T1'];ab=copy.deepcopy(base);centers=np.array([x['center'] for x in base['groups']]);fixed=centers.mean(0)
    for group in base['groups']:ab['q'][ab['ring_id']==group['ring_id']]+=(fixed-np.array(group['center']))*[1,0,1]
    assert np.array_equal(ab['t'],base['t']) and np.array_equal(ab['roles'],base['roles'])
    ae=E.evaluate(sc,ab);save_details(sc,'固定中心消融',ab,ae,1)
    csv(1,'S3中心消融',[{'机制':'随轴移心',**evals['S3','T1']['metrics']},{'机制':'固定中心',**ae['metrics']}])
    trials=[];axis=unit(g['vertical_axis']);e,f=basis(axis)
    for seed in range(202609270,202609280):
        rng=np.random.default_rng(seed);theta=rng.uniform(0,2*np.pi,32000);h=rng.uniform(0,8,32000)
        clean=h[:,None]*axis+1.2*np.cos(theta)[:,None]*e+.8*np.sin(theta)[:,None]*f;noise=rng.normal(size=clean.shape)
        for sd in [0.,.008,.020,.050]:
            fitted,report=fit_ellipse(clean+sd*noise);ax=unit(fitted['vertical_axis'])
            trials.append({'noise_sd_m':sd,'seed':seed,'n_points':32000,'axis_angle_error_deg':float(np.degrees(np.arccos(np.clip(ax@axis,-1,1)))),'inclination_error_deg':abs(float(np.degrees(np.arccos(ax[1])))-20),'major_error_m':abs(fitted['section_axis_size']-2.4),'minor_error_m':abs(fitted['section_cross_size']-1.6),'length_error_m':abs(fitted['height']-8),'fit_rmse_m':report['拟合残差均方根_m'],'success':report['优化成功']})
        print('NOISE',seed,flush=True)
    df=csv(1,'S3噪声40次',trials);summary=[]
    for sd,dd in df.groupby('noise_sd_m'):
        row={'noise_sd_m':sd,'trials':len(dd),'successful':int(dd.success.sum())}
        for col in ['axis_angle_error_deg','inclination_error_deg','major_error_m','minor_error_m','length_error_m','fit_rmse_m']:
            for stat in ['mean','std','max']:row[col+'_'+stat]=float(getattr(dd[col],stat)())
        summary.append(row)
    csv(1,'S3噪声汇总',summary)
    dump(REP/'核验'/'geometry_complete.json',{'trials':len(trials),'all_successful':bool(df.success.all())})

def method_phase():
    with (RAW/'fresh_standard.pkl').open('rb') as f:scenes,routes,evals,*_=pickle.load(f)
    records=[]
    for sid,sc in scenes.items():
        ps=sc.planning_scene();model=E.previous.GenericCloudModel(ps);candidates={m:model.candidates(m) for m in [4,5,6,7]};anchor=E.previous.anchor_for(ps)
        dump(REP/'seed记录'/(sid+'_共同任务.json'),{'camera':[5280,3956,84],'do_m':2.,'rf':70,'rs':50,'dsafe_m':1.,'coverage_min_percent':95,'Ed_max_m':.2,'anchor':anchor,'seeds':E.SEEDS,'candidate_counts':{str(m):len(r['q']) for m,r in candidates.items()},'S3_truth_used_by_planner':False})
        for method in range(1,9):
            for seed in E.SEEDS if method in [4,5,6,7] else E.SEEDS[:1]:
                E.POINT_CLEARANCE.clear();start=time.perf_counter()
                if method<4:r=E.full_surface_route(ps,None,method=method) if sid=='S1' else E.previous.basic_baseline(ps,method)
                elif method<8:r=E.previous.generic_run(model,candidates[method],method,seed)
                else:r=E.proposed(sc,None)
                history=r.get('history',[]);r=E.previous.anchored(r,anchor);r['ref']=2.
                if method==8:r=E.connect_proposed(ps,r)
                elif method in [5,6,7]:r=E.previous.generic_connect(model,r)
                seconds=time.perf_counter()-start;ev=E.evaluate(sc,r);save_details(sc,f'M{method}',r,ev,4,seed)
                m=ev['metrics'];reasons=[]
                if m[M[0]]<95:reasons.append('C<95%')
                if m[M[1]]>.2:reasons.append('Ed>0.20m')
                if m[M[3]]<1 or m['不安全航段数']>0:reasons.append('clearance violation')
                if not m['连续核验通过']:reasons.append('full-segment check failed')
                row={'场景':sid,'方法':f'M{method}','方法名称':E.METHODS[method-1],'随机种子':seed,'规划时间_s':seconds,**m,'可行':not reasons,'不可行原因':'; '.join(reasons),'route_sha256':hashlib.sha256(r['q'].tobytes()).hexdigest(),'原生连接诊断':r.get('native_infeasible_reason','')}
                records.append(row);dump(REP/'seed记录'/(f'{sid}_M{method}_{seed}_收敛.json'),history)
                if seed==E.SEEDS[0]:routes[sid,f'M{method}']=r;evals[sid,f'M{method}']=ev
                csv(4,'方法逐种子',records)
                print('METHOD',sid,method,seed,'feasible',not reasons,m,flush=True)
    df=pd.DataFrame(records);summary=[];uncertainty=[]
    for (sid,method),dd in df.groupby(['场景','方法'],sort=False):
        row={'场景':sid,'方法':method,'重复次数':len(dd),'可行次数':int(dd['可行'].sum()),'不同路线数':dd.route_sha256.nunique()}
        for col in M+['拍照航点数','连续净空下界_m']:
            row[col]=float(dd[col].mean())
            uncertainty.append({'场景':sid,'方法':method,'指标':col,'n':len(dd),'mean':float(dd[col].mean()),'std':float(dd[col].std()) if len(dd)>1 else None,'min':float(dd[col].min()),'max':float(dd[col].max())})
        summary.append(row)
    csv(4,'方法汇总',summary);csv(4,'方法不确定性',uncertainty)
    snapshot('fresh_all',(scenes,routes,evals,records))
    dump(REP/'核验'/'methods_complete.json',{'runs':len(records),'combinations':len(summary),'random_seed_count':10,'new_routes_only':True})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['standard','geometry','methods','all']);args=parser.parse_args()
    if args.phase in ['geometry','methods']:
        assert (REP/'核验'/'standard_complete.json').exists(), 'Run a complete standard phase first.'
    # A replay must not let downstream builders accept completion markers from
    # an earlier run. This changes bookkeeping only, never scientific outputs.
    invalidate={'standard':['standard_complete','geometry_complete','methods_complete','visibility_revalidated'],
                'geometry':['geometry_complete'],
                'methods':['methods_complete','visibility_revalidated'],
                'all':['standard_complete','geometry_complete','methods_complete','visibility_revalidated']}
    for marker in invalidate[args.phase]+['results_reconciliation','交付完整性']:
        (REP/'核验'/(marker+'.json')).unlink(missing_ok=True)
    dump(REP/'环境信息'/'runtime.json',{'python':sys.version,'executable':sys.executable,'platform':platform.platform(),'numpy':np.__version__,'pandas':pd.__version__,'started':time.strftime('%Y-%m-%d %H:%M:%S'),'phase':args.phase,'blas_threads':1})
    if args.phase in ['standard','all']:standard_phase()
    if args.phase in ['geometry','all']:geometry_phase()
    if args.phase in ['methods','all']:method_phase()
