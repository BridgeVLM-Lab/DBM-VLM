"""S1-only feedback experiment. Frozen T1/T3 routes and the original evaluator.

Development: work/feedback. Delivery: 04_复现与核验. Never runs other scenes,
methods or noise experiments. A completed run exports only feedback_* products.
"""
from pathlib import Path
import argparse,copy,hashlib,inspect,json,os,pickle,sys,time,shutil
HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'2.AstraUltra_Final').is_dir())
WORK=ROOT/'work/feedback';WORK.mkdir(parents=True,exist_ok=True)
os.environ['NUMBA_CACHE_DIR']=str(WORK/'numba')
os.environ['MPLCONFIGDIR']=str(WORK/'matplotlib')
sys.path.insert(0,str(HERE/'feedback_lib'))
import run_all as R
E=R.E
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from 最终几何 import mesh_distance

FINAL=ROOT/'2.AstraUltra_Final';REP=FINAL/'04_复现与核验'
OUT=WORK/'outputs';OUT.mkdir(exist_ok=True)
DATA=FINAL/'02_最终实验数据'/E.SECTIONS[2]/'核心数据'
GRID=.25;D=2.;AREA_TOL=1e-9;LENGTH_TOL=1e-8
PHASES=[(0.,0.),(.5,0.),(0.,.5),(.5,.5)]
CASES={'F1':[2],'F2':[0],'F3':[1,3],'F4':[0,1,2,3]}
PROTOCOL={'scene':'S1','initial':'saved_full_T1','trigger':'k==0','cell_grid_m':GRID,
    'adjacency':8,'filter_small_components':False,'d_m':D,'rf':70,'rs':50,'safety_m':1.,'projection_margin_m':.045,
    'phases':PHASES,'layout':'original cell-box padded half nominal step then clipped to existing parameter domain',
    'order':'surface_id then original grid bbox; single greedy pass','score':'remaining original task gap area; closed incremental safe length; photo count; phase',
    'area_tolerance_m2':AREA_TOL,'length_tolerance_m':LENGTH_TOL,'anchor':'T1 final point, closed return','cases':CASES}
CONNECTION_CACHE={};CERT_CACHE={}
ROUTE_ARRAYS={};CANDIDATE_ROWS=[];CANDIDATE_CELLS=[];SAFETY_ROWS=[];ROI_ROWS=[];ROI_CELLS=[]

def log(*x):print(*x,flush=True)
def dump(name,obj):R.dump(OUT/name,obj)
def csv(name,rows):pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def array_digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def length(r):return float(np.linalg.norm(np.diff(r['q'],axis=0),axis=1).sum())
def nphotos(r):return int(np.sum(r['roles']=='inspection'))

def adapt(r):
    r=copy.deepcopy(r);n=len(r['q'])
    r.setdefault('region_id',np.zeros(n,dtype=int))
    r.setdefault('target_cell_id',np.full(n,-1,dtype=int))
    r.setdefault('target_uv',np.full((n,2),np.nan))
    r.setdefault('layout_uv',np.full((n,2),np.nan))
    return r

KEYS=['q','t','roles','right','surface_id','region_id','target_cell_id','target_uv','layout_uv']
def take(r,ix):
    r=adapt(r);out={k:np.asarray(r[k])[ix].copy() for k in KEYS};out['ref']=D;return out
def concat(parts):
    out={k:np.concatenate([p[k] for p in parts]) for k in KEYS};out['ref']=D;return out
def transit(p):
    r=E.route([p],[np.asarray(p)+[0,1,0]],['transition'],D,[[0,0,1]])
    r['surface_id']=np.array([-1]);return adapt(r)
def connection(sc,a,b):
    aa,bb=tuple(a),tuple(b);reverse=bb<aa
    key=(bb,aa) if reverse else (aa,bb)
    if key not in CONNECTION_CACHE:
        p,q=map(np.array,key)
        CONNECTION_CACHE[key]=np.array([p,q]) if np.linalg.norm(q-p)<1e-12 else E.proposed_connection(sc,p,q)
    path=CONNECTION_CACHE[key]
    return path[::-1].copy() if reverse else path.copy()
def connect_raw(sc,r):
    """Same proposed_connection; retain feedback metadata for inserted points."""
    r=adapt(r);parts=[take(r,slice(0,1))]
    for i in range(1,len(r['q'])):
        path=connection(sc,r['q'][i-1],r['q'][i])
        for p in path[1:-1]:parts.append(transit(p))
        parts.append(take(r,slice(i,i+1)))
    return concat(parts)
def anchored_candidate(sc,r,start,end):
    return connect_raw(sc,concat([transit(start),adapt(r),transit(end)]))
def adjust_endpoints_only(sc,r,start,end):
    r=adapt(r)
    entry=connect_raw(sc,concat([transit(start),transit(r['q'][0])]))
    leave=connect_raw(sc,concat([transit(r['q'][-1]),transit(end)]))
    return concat([take(entry,slice(None,-1)),r,take(leave,slice(1,None))])

def certify(sc,r,use_cache=True):
    if not use_cache:return R.continuous(sc,r)
    q=r['q'];missing={};keys=[]
    for a,b in zip(q[:-1],q[1:]):
        aa,bb=tuple(a),tuple(b);key=tuple(sorted((aa,bb)));keys.append(key)
        if key not in CERT_CACHE:missing[key]=None
    # Every distinct geometric edge is checked by the existing certification
    # function. Reverse edges reuse the same scalar certificate only.
    for key in missing:
        cc=R.continuous(sc,{'q':np.array(key)}).iloc[0].to_dict();CERT_CACHE[key]=cc
    rows=[{**CERT_CACHE[k],'segment_id':i} for i,k in enumerate(keys)]
    return pd.DataFrame(rows)
def safety_record(case,candidate_id,r,cert,kind):
    for row in cert.to_dict('records'):
        i=int(row['segment_id']);SAFETY_ROWS.append({'case':case,'candidate_id':candidate_id,'route_kind':kind,**row,
            'from_role':str(r['roles'][i]),'to_role':str(r['roles'][i+1]),
            'from_region_id':int(r['region_id'][i]),'to_region_id':int(r['region_id'][i+1])})
def store_route(name,r):
    for k in KEYS:ROUTE_ARRAYS[f'{name}_{k}']=np.asarray(r[k])

def original_grid(sc):
    """Invert the exact face_uv representation, then verify against source XYZ."""
    uv=sc.face_uv.copy()
    for f in range(4):
        ix=sc.component==f
        uv[ix,1]=uv[ix,1]+sc.surface_bounds[f,1,0] if f in [0,3] else sc.surface_bounds[f,1,1]-uv[ix,1]
    keys=np.floor(uv/GRID).astype(np.int64)
    raw=np.column_stack([(sc.surf-sc.origin)@sc.axis,(sc.surf-sc.origin)@sc.cross])
    sides=np.isin(sc.component,[1,3]);raw[sides,1]=sc.surf[sides,1]+.03513*raw[sides,0]
    assert np.array_equal(keys,np.floor(raw/GRID).astype(np.int64))
    assert len(np.unique(np.column_stack([sc.component,keys]),axis=0))==len(keys)
    return keys
def detect_rois(sc,counts,faces,keys):
    answer=[]
    for face in faces:
        ids=np.flatnonzero((sc.component==face)&(counts==0));lookup={tuple(keys[k]):j for j,k in enumerate(ids)}
        aa=[];bb=[]
        for i,k in enumerate(keys[ids]):
            for dx in [-1,0,1]:
                for dy in [-1,0,1]:
                    j=lookup.get((k[0]+dx,k[1]+dy))
                    if j is not None:aa.append(i);bb.append(j)
        if not len(ids):continue
        n,labels=connected_components(coo_matrix((np.ones(len(aa)),(aa,bb)),shape=(len(ids),len(ids))),directed=False)
        groups=[ids[labels==j] for j in range(n)]
        groups.sort(key=lambda v:(keys[v,0].min(),keys[v,1].min(),int(v.min())))
        for cell_ids in groups:
            kk=keys[cell_ids];u0,u1=kk[:,0].min()*GRID,(kk[:,0].max()+1)*GRID
            v0,v1=kk[:,1].min()*GRID,(kk[:,1].max()+1)*GRID
            if face in [0,3]:v0,v1=v0-sc.surface_bounds[face,1,0],v1-sc.surface_bounds[face,1,0]
            else:v0,v1=sc.surface_bounds[face,1,1]-v1,sc.surface_bounds[face,1,1]-v0
            answer.append({'roi_id':len(answer)+1,'surface_id':face,'cell_ids':cell_ids,
                'bounds':[float(u0),float(u1),float(v0),float(v1)],'area_m2':float(sc.weights[cell_ids].sum())})
    return answer

def phase_grid(lo,hi,step,phase,allowed):
    left=max(lo-step/2,allowed[0]);right=min(hi+step/2,allowed[1]);origin=lo+phase*step
    k0=int(np.ceil((left-origin)/step-1e-12));k1=int(np.floor((right-origin)/step+1e-12))
    pts=origin+np.arange(k0,k1+1)*step
    if not len(pts):pts=np.array([(left+right)/2])
    return pts,[float(left),float(right)]
def make_phase(sc,roi,phase):
    f=roi['surface_id'];b=roi['bounds'];cam=E.ex.camera(D,70,50)
    us,ub=phase_grid(b[0],b[1],cam['sf'],phase[0],[sc.umin,sc.umax])
    width=sc.surface_ranges[f][1]-sc.surface_ranges[f][0]
    vs,vb=phase_grid(b[2],b[3],cam['ss'],phase[1],[0,width])
    layout=np.vstack([np.column_stack([us if j%2==0 else us[::-1],np.full(len(us),v)]) for j,v in enumerate(vs)])
    cell_ids=sc.face_ids[f][sc.face_trees[f].query(layout)[1]]
    # Identical snapped targets are one photograph within each candidate.
    _,ix=np.unique(cell_ids,return_index=True);ix=np.sort(ix);cell_ids=cell_ids[ix];layout=layout[ix]
    t=sc.surf[cell_ids].copy()
    if f==0:normal=E.unit(np.array([0,1.,0])-sc.top_coef[0]*sc.axis-sc.top_coef[1]*sc.cross);right=sc.cross
    elif f==2:normal=np.array([0,-1.,0]);right=sc.cross
    else:normal=sc.cross*(1 if f==1 else -1);right=np.array([0,1.,0])
    q=t+D*normal
    for _ in range(8):q+=(D-mesh_distance(q,*sc.face_bvhs[f]))[:,None]*normal
    r=E.route(q,t,ref=D,right=np.tile(right,(len(q),1)))
    r.update(surface_id=np.full(len(q),f),region_id=np.full(len(q),roi['roi_id']),
        target_cell_id=cell_ids,target_uv=sc.face_uv[cell_ids].copy(),layout_uv=layout)
    return adapt(r),[ub[0],ub[1],vb[0],vb[1]]

def observation_stages(sc,r,ids):
    """Diagnostic only: exactly the same predicates as uniform_counts."""
    stages=np.zeros((len(ids),4),np.int32);pts=sc.surf[ids];norm=sc.normals[ids];faces=sc.component[ids]
    for i in np.flatnonzero(r['roles']=='inspection'):
        eye=r['q'][i];view,right,up=E.previous.independent_frame(r,i);delta=pts-eye;depth=delta@view
        forward=(faces==r['surface_id'][i])&(depth>.05)
        fov=forward&(abs(delta@right)<=depth*E.ex.TH)&(abs(delta@up)<=depth*E.ex.TV)
        facing=fov&(np.sum((eye-pts)*norm,axis=1)>0);visible=facing.copy();j=np.flatnonzero(visible)
        if len(j):visible[j[sc.blocked_rays(eye,pts[j])]]=False
        stages+=np.column_stack([forward,fov,facing,visible])
    return stages

def run_case(sc,base,base_counts,case,faces,keys):
    log('FEEDBACK_START',case)
    initial=(base_counts==0)&np.isin(sc.component,faces);gap_ids=np.flatnonzero(initial);remaining=initial.copy()
    rois=detect_rois(sc,base_counts,faces,keys) # Always independently from full T1.
    anchor=base['q'][-1].copy();current=anchor.copy();prefix=transit(anchor)
    candidate_stage=np.zeros((len(gap_ids),4),np.int64);safe_visible=np.zeros(len(gap_ids),np.int64)
    total_counts=np.zeros(len(sc.surf),np.int32);executed=0;case_roi_ids=np.zeros(len(sc.surf),np.int32)
    for roi in rois:
        rid=roi['roi_id'];case_roi_ids[roi['cell_ids']]=rid;options=[]
        return_length=float(np.linalg.norm(np.diff(connection(sc,current,anchor),axis=0),axis=1).sum())
        roi_rec=[]
        for phase_id,phase in enumerate(PHASES):
            cid=f'{case}_R{rid:03d}_H{phase_id}';photo,bounds=make_phase(sc,roi,phase)
            failure='';failure_stage='';candidate=None;cert=None;feasible=False
            try:
                photo=E.previous.repair_points(sc,photo,margin=.045)
            except AssertionError as err:
                # A failed projection leaves the unprojected proposal available
                # for visibility diagnostics; unevaluated is never called no-FOV.
                failure=f'projection_failed: {err}';failure_stage='waypoint_projection'
            counts,_=E.uniform_counts(sc,photo)
            stages=observation_stages(sc,photo,gap_ids)
            if not np.array_equal(stages[:,3],counts[gap_ids]):
                raise ValueError('Fatal evaluator diagnostic mismatch: observation_stages != uniform_counts')
            candidate_stage+=stages
            if not failure:
                try:
                    candidate=anchored_candidate(sc,photo,current,anchor)
                    cert=certify(sc,candidate);feasible=bool((cert.status=='pass').all() and sc.clearance(candidate['q']).min()>=1-1e-7)
                    if not feasible:failure='full_segment_safety_not_certified';failure_stage='segment_certification'
                except RuntimeError as err:
                    failure=f'{type(err).__name__}: {err}';failure_stage='safe_connection'
            if candidate is None:candidate=adapt(photo)
            if feasible:safe_visible+=counts[gap_ids]
            area=float(sc.weights[remaining&(counts>0)].sum())
            delta=length(candidate)-return_length if feasible else None
            row={'case':case,'roi_id':rid,'surface_id':roi['surface_id'],'candidate_id':cid,'phase_id':phase_id,
                'phase_sf_fraction':phase[0],'phase_ss_fraction':phase[1],
                'layout_u_min':bounds[0],'layout_u_max':bounds[1],'layout_v_min':bounds[2],'layout_v_max':bounds[3],
                'recover_area_m2':area,'increment_length_m':delta,'candidate_full_length_m':length(candidate),
                'Nw':nphotos(photo),'feasible':feasible,'selected':False,'failure_reason':failure,'failure_stage':failure_stage,
                'observation_evaluated':True,'point_min_clearance_m':float(sc.clearance(photo['q']).min()),
                'd_lower_m':float(cert.distance_lower_bound_m.min()) if cert is not None else None,
                'd_sample_min_m':float(cert.sample_min_m.min()) if cert is not None else None,
                'current_x':current[0],'current_y':current[1],'current_z':current[2],
                'return_without_candidate_m':return_length,'score_domain_remaining_cells':int(remaining.sum())}
            CANDIDATE_ROWS.append(row);roi_rec.append(row)
            store_route(cid,candidate)
            if cert is not None:safety_record(case,cid,candidate,cert,'candidate_with_entry_and_return')
            for j,k in enumerate(gap_ids):
                CANDIDATE_CELLS.append({'case':case,'candidate_id':cid,'cell_id':int(k),'count':int(counts[k]),'safe_candidate':feasible})
            if feasible:options.append((area,delta,nphotos(photo),phase_id,row,candidate,counts))
        best=None
        if options:
            max_area=max(p[0] for p in options);options=[p for p in options if p[0]>=max_area-AREA_TOL]
            if max_area>AREA_TOL:
                min_l=min(p[1] for p in options);options=[p for p in options if p[1]<=min_l+LENGTH_TOL]
                best=min(options,key=lambda p:(p[2],p[3]))
        if best:
            _,_,_,_,row,path,counts=best;row['selected']=True;executed+=1
            end=int(np.flatnonzero(path['roles']=='inspection')[-1]);prefix=concat([prefix,take(path,slice(1,end+1))])
            current=prefix['q'][-1].copy();total_counts+=counts;remaining&=counts==0
        ROI_ROWS.append({'case':case,'roi_id':rid,'surface_id':roi['surface_id'],'surface':sc.surface_names[roi['surface_id']],
            'cell_count':len(roi['cell_ids']),'area_m2':roi['area_m2'],
            'u_min':roi['bounds'][0],'u_max':roi['bounds'][1],'v_min':roi['bounds'][2],'v_max':roi['bounds'][3],
            'trigger':'T1_count == 0','executed':best is not None,'selected_candidate':best[4]['candidate_id'] if best else '',
            'status':'executed' if best else 'no_positive_safe_recovery',
            'max_candidate_recovery_before_safety_m2':max([p['recover_area_m2'] for p in roi_rec],default=0),
            'max_feasible_candidate_recovery_m2':max([p['recover_area_m2'] for p in roi_rec if p['feasible']],default=0)})
        for k in roi['cell_ids']:ROI_CELLS.append({'case':case,'roi_id':rid,'cell_id':int(k),'area_m2':float(sc.weights[k]),'surface_id':roi['surface_id']})
        log('ROI',case,rid,'/',len(rois),'selected',best[4]['candidate_id'] if best else 'none','remaining_m2',float(sc.weights[remaining].sum()))
    back=connect_raw(sc,concat([transit(current),transit(anchor)]));route=concat([prefix,take(back,slice(1,None))])
    final_cert=certify(sc,route,use_cache=False);assert (final_cert.status=='pass').all()
    safety_record(case,case,route,final_cert,'executed_feedback_independent_check');store_route(case,route)
    E.COUNTS.clear();E.VIEW_COUNTS.clear();actual,_=E.uniform_counts(sc,route)
    assert np.array_equal(actual,total_counts)
    final_ev=E.evaluate(sc,route);photo_dist=final_ev['distance'][route['roles']=='inspection']
    residual=initial&(actual==0);reason=np.full(len(sc.surf),'',dtype='U48')
    for j,k in enumerate(gap_ids):
        if not residual[k]:continue
        x=candidate_stage[j]
        reason[k]=('no_same_surface_forward_candidate' if x[0]==0 else 'outside_all_candidate_FOV' if x[1]==0 else
            'surface_orientation_rejected' if x[2]==0 else 'all_candidate_sight_lines_occluded' if x[3]==0 else
            'no_safe_feasible_candidate' if safe_visible[j]==0 else 'greedy_phase_selection_residual')
    row={'case':case,'surface_ids':','.join(map(str,faces)),'surface':'+'.join(sc.surface_names[f] for f in faces),
        'A_insuf0_m2':float(sc.weights[initial].sum()),'N_R':len(rois),'executed_ROI_count':executed,
        'A_insuf1_m2':float(sc.weights[residual].sum()),'A_recover_m2':float(sc.weights[initial&~residual].sum()),
        'delta_Nw':nphotos(route),'delta_Lr_m':length(route),'d_sample_min_m':float(final_cert.sample_min_m.min()),
        'd_lower_m':float(final_cert.distance_lower_bound_m.min()),'unsafe_segments':int((final_cert.status=='violation').sum()),
        'uncertified_segments':int((final_cert.status=='uncertified').sum()),
        'feedback_Ed_m':final_ev['metrics'][E.METRICS[1]],'feedback_sigma_d_m':final_ev['metrics'][E.METRICS[2]],
        'feedback_photo_distance_min_m':float(photo_dist.min()) if len(photo_dist) else None,
        'feedback_photo_distance_max_m':float(photo_dist.max()) if len(photo_dist) else None}
    row['R_rec_percent']=100*row['A_recover_m2']/row['A_insuf0_m2'] if row['A_insuf0_m2'] else None
    row['eta_N_m2_per_photo']=row['A_recover_m2']/row['delta_Nw'] if row['delta_Nw'] else None
    row['eta_L_m2_per_m']=row['A_recover_m2']/row['delta_Lr_m'] if row['delta_Lr_m'] else None
    return {'route':route,'counts':actual,'summary':row,'roi_ids':case_roi_ids,'reasons':reason,'candidate_stage':candidate_stage,'gap_ids':gap_ids,'safe_visible':safe_visible}

def independent_evaluate(sc,r):
    E.COUNTS.clear();E.VIEW_COUNTS.clear()
    ev=E.evaluate(sc,r);cert=certify(sc,r,use_cache=False)
    ev['continuous']=cert.to_dict('records');ev['metrics']['连续净空下界_m']=float(cert.distance_lower_bound_m.min())
    ev['metrics']['连续核验通过']=bool((cert.status=='pass').all());assert ev['metrics']['连续核验通过']
    return ev,cert

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true')
    mode=parser.add_mutually_exclusive_group();mode.add_argument('--case',choices=list(CASES));mode.add_argument('--assemble',action='store_true');args=parser.parse_args()
    if args.case:
        OUT=WORK/'case_outputs'/args.case;OUT.mkdir(parents=True,exist_ok=True)
    source_hash=digest(Path(__file__))
    library_hashes={str(p.relative_to(HERE/'feedback_lib')):digest(p) for p in (HERE/'feedback_lib').rglob('*.py')}
    protocol_hash=hashlib.sha256(json.dumps({'protocol':PROTOCOL,'libraries':library_hashes},sort_keys=True).encode()).hexdigest()
    start=time.time();sc=E.FullSurfaceScene();keys=original_grid(sc)
    geometry_hashes={k:array_digest(v) for k,v in {'xyz':sc.surf,'normal':sc.normals,'area':sc.weights,'surface_id':sc.component,'face_uv':sc.face_uv,'raw_las_index':sc.raw_las_indices}.items()}
    z=np.load(REP/'运行记录/S1_scene.npz')
    for name,a in [('surface',sc.surf),('weights',sc.weights),('component',sc.component),('normals',sc.normals),('uv',sc.uv)]:assert np.array_equal(z[name],a)
    saved={}
    for task in ['T1','T3']:
        with (REP/f'运行记录/S1_{task}.pkl').open('rb') as f:saved[task]=pickle.load(f)
    base=adapt(saved['T1'][0]);t3=adapt(saved['T3'][0]);anchor=base['q'][-1].copy()
    # Both comparison routes retain the T1 start and end; only transitions are added.
    t3_original_length=length(t3);t3=adjust_endpoints_only(sc,t3,base['q'][0],anchor)
    t1_ev,t1_cert=independent_evaluate(sc,base);t3_ev,t3_cert=independent_evaluate(sc,t3)
    assert np.array_equal(t1_ev['counts'],saved['T1'][1]['counts'])
    assert np.array_equal(t3_ev['counts'],saved['T3'][1]['counts'])
    assert np.array_equal(t3['q'][t3['roles']=='inspection'],saved['T3'][0]['q'][saved['T3'][0]['roles']=='inspection'])
    log('BASELINES_REVALIDATED',t1_ev['metrics'],t3_ev['metrics'])
    store_route('T1',base);store_route('T3',t3)
    safety_record('T1','T1',base,t1_cert,'common_endpoint_comparison')
    safety_record('T3','T3',t3,t3_cert,'common_endpoint_comparison')
    cells={'cell_id':np.arange(len(sc.surf)),'raw_las_index':sc.raw_las_indices,'surface_id':sc.component,
        'X_m':sc.surf[:,0],'Y_m':sc.surf[:,1],'Z_m':sc.surf[:,2],
        'u':sc.face_uv[:,0],'v':sc.face_uv[:,1],'unfold_u':sc.uv[:,0],'unfold_v':sc.uv[:,1],
        'grid_i':keys[:,0],'grid_j':keys[:,1],'area_m2':sc.weights,'T1_count':t1_ev['counts'],'T3_count':t3_ev['counts']}
    results={}
    if args.assemble:
        for case in CASES:
            folder=WORK/'case_outputs'/case;done=json.loads((folder/'feedback_case_done.json').read_text(encoding='utf-8'))
            if done['source_sha256']!=source_hash or done['protocol_sha256']!=protocol_hash or done['packet_sha256']!=digest(folder/'feedback_case_packet.pkl'):
                raise ValueError('Incomplete or mismatched source/protocol case packet')
            if done['geometry_hashes']!=geometry_hashes:raise ValueError('Independent case geometry or evaluation cells differ')
            with (folder/'feedback_case_packet.pkl').open('rb') as f:packet=pickle.load(f)
            if packet['case']!=case or packet['initial_counts_hash']!=array_digest(t1_ev['counts']):raise ValueError('Mismatched independent case packet')
            results[case]=packet['result'];ROUTE_ARRAYS.update(packet['route_arrays'])
            CANDIDATE_ROWS.extend(packet['candidate_rows']);CANDIDATE_CELLS.extend(packet['candidate_cells'])
            ROI_ROWS.extend(packet['roi_rows']);ROI_CELLS.extend(packet['roi_cells'])
            SAFETY_ROWS.extend(packet['safety_rows'])
    else:
        selected_cases={args.case:CASES[args.case]} if args.case else CASES
        for case,faces in selected_cases.items():
            # Each independent worker always loads and evaluates full T1 above.
            results[case]=run_case(sc,base,t1_ev['counts'],case,faces,keys)
            with (OUT/f'feedback_work_{case}.pkl').open('wb') as f:pickle.dump(results[case],f,pickle.HIGHEST_PROTOCOL)
            csv('feedback_candidates.csv',CANDIDATE_ROWS);csv('feedback_ROI.csv',ROI_ROWS)
            dump('feedback_partial_status.json',{'completed_cases':list(results),'not_final':True,'current_summaries':[v['summary'] for v in results.values()]})
        if args.case:
            packet={'case':args.case,'initial_counts_hash':array_digest(t1_ev['counts']),'result':results[args.case],
                'route_arrays':{k:v for k,v in ROUTE_ARRAYS.items() if not k.startswith(('T1_','T3_'))},
                'candidate_rows':CANDIDATE_ROWS,'candidate_cells':CANDIDATE_CELLS,'roi_rows':ROI_ROWS,'roi_cells':ROI_CELLS,
                'safety_rows':[row for row in SAFETY_ROWS if row['case']==args.case]}
            with (OUT/'feedback_case_packet.pkl').open('wb') as f:pickle.dump(packet,f,pickle.HIGHEST_PROTOCOL)
            dump('feedback_case_done.json',{'status':'complete','case':args.case,'source_sha256':source_hash,'protocol_sha256':protocol_hash,
                'packet_sha256':digest(OUT/'feedback_case_packet.pkl'),'initial_counts_hash':array_digest(t1_ev['counts']),'geometry_hashes':geometry_hashes})
            log('CASE_COMPLETE',args.case,results[args.case]['summary']);return
    # No F4 input reads F1/F2/F3 outputs. The loop always calls detect_rois anew.
    for case,res in results.items():
        combo=concat([base,take(res['route'],slice(1,None))])
        ev,cert=independent_evaluate(sc,combo)
        assert np.array_equal(ev['counts'],t1_ev['counts']+res['counts'])
        assert np.array_equal(combo['q'][:len(base['q'])],base['q'])
        res['combined_ev']=ev;res['combined_route']=combo;store_route('T1_'+case,combo)
        safety_record(case,'T1_'+case,combo,cert,'combined_independent_check')
        cells[case+'_count']=res['counts'];cells['T1_'+case+'_count']=ev['counts'];cells[case+'_roi_id']=res['roi_ids'];cells[case+'_residual_reason']=res['reasons']
        for j,name in enumerate(['candidate_forward_count','candidate_FOV_count','candidate_facing_count','candidate_visible_count']):
            v=np.zeros(len(sc.surf),np.int64);v[res['gap_ids']]=res['candidate_stage'][:,j];cells[case+'_'+name]=v
        v=np.zeros(len(sc.surf),np.int64);v[res['gap_ids']]=res['safe_visible'];cells[case+'_safe_candidate_visible_count']=v
        m=res['summary'];domain=np.isin(sc.component,CASES[case]);m['C_A_before_percent']=float(np.average(t1_ev['counts'][domain]>0,weights=sc.weights[domain])*100)
        m['C_A_after_percent']=float(np.average(ev['counts'][domain]>0,weights=sc.weights[domain])*100)
        m['evaluation_area_m2']=float(sc.weights[domain].sum());m['combined_total_Lr_m']=length(combo);m['combined_total_Nw']=nphotos(combo)
        m['d_min_m']=float(E.previous.segments(sc,res['route']['q'])[1].min())
        pdist=ev['distance'][combo['roles']=='inspection']
        m.update(combined_Ed_m=ev['metrics'][E.METRICS[1]],combined_sigma_d_m=ev['metrics'][E.METRICS[2]],
            combined_photo_distance_min_m=float(pdist.min()),combined_photo_distance_max_m=float(pdist.max()))
        log('FEEDBACK_FINAL',case,m)
    comparison=[];initial=t1_ev['counts']==0;A0=float(sc.weights[initial].sum())
    for label,r,ev in [('T1',base,t1_ev),('T3',t3,t3_ev),('T1+F4',results['F4']['combined_route'],results['F4']['combined_ev'])]:
        c=ev['counts'];lost=(~initial)&(c==0);recovered=initial&(c>0);A1=float(sc.weights[c==0].sum());rec=float(sc.weights[recovered].sum());newloss=float(sc.weights[lost].sum())
        dn=nphotos(r)-nphotos(base);dl=length(r)-length(base)
        comparison.append({'case':label,'C_A_percent':ev['metrics'][E.METRICS[0]],'A_insuf0_m2':A0,'A_insuf1_m2':A1,
            'A_recover_original_gap_m2':rec,'newly_lost_area_m2':newloss,'net_gap_reduction_m2':A0-A1,
            'R_rec_net_percent':100*(A0-A1)/A0,'R_rec_original_gap_percent':100*rec/A0,
            'N_R':results['F4']['summary']['N_R'] if label=='T1+F4' else 0,'total_Nw':nphotos(r),'delta_Nw':dn,'total_Lr_m':length(r),'delta_Lr_m':dl,
            'original_task_Lr_m':t3_original_length if label=='T3' else length(base) if label=='T1' else None,
            'endpoint_connection_overhead_m':length(r)-t3_original_length if label=='T3' else 0,
            'd_min_m':ev['metrics'][E.METRICS[3]],'d_lower_m':ev['metrics']['连续净空下界_m'],
            'unsafe_segments':ev['metrics']['不安全航段数'],'eta_N_m2_per_photo':rec/dn if dn>0 else None,
            'eta_L_m2_per_m':rec/dl if dl>0 else None,
            'eta_N_original_gap_m2_per_photo':rec/dn if dn>0 else None,'eta_L_original_gap_m2_per_m':rec/dl if dl>0 else None,
            'eta_N_net_m2_per_photo':(A0-A1)/dn if dn>0 else None,'eta_L_net_m2_per_m':(A0-A1)/dl if dl>0 else None,
            'eta_definition':'unqualified eta fields use gross recovery of original T1 gap; net fields subtract newly lost area',
            'comparison_type':'alternative_full_task' if label=='T3' else 'T1_plus_feedback' if label=='T1+F4' else 'baseline'})
    # Every T1/T3/P1-P5 record is read for traceability; their bytes are untouched.
    old_data_reads=[]
    for p in (FINAL/'02_最终实验数据').rglob('S1_*_逐单元观测.csv'):
        if any(f'S1_{k}_' in p.name for k in [f'T{i}' for i in range(1,10)]+[f'P{i}' for i in range(1,6)]):
            df=pd.read_csv(p);assert len(df)==len(sc.surf);old_data_reads.append({'path':str(p),'rows':len(df),'sha256':digest(p)})
    csv('feedback_cells.csv',cells);np.savez_compressed(OUT/'feedback_cells.npz',**cells)
    csv('feedback_F1_F4.csv',[v['summary'] for v in results.values()]);csv('feedback_T1_T3_compare.csv',comparison)
    csv('feedback_ROI.csv',ROI_ROWS);csv('feedback_ROI_cells.csv',ROI_CELLS);csv('feedback_candidates.csv',CANDIDATE_ROWS)
    csv('feedback_candidate_cells.csv',CANDIDATE_CELLS);csv('feedback_safety.csv',SAFETY_ROWS)
    np.savez_compressed(OUT/'feedback_routes.npz',**ROUTE_ARRAYS)
    for name in ['T1','T3','F1','F2','F3','F4','T1_F1','T1_F2','T1_F3','T1_F4']:
        q=ROUTE_ARRAYS[name+'_q'];t=ROUTE_ARRAYS[name+'_t'];rr=ROUTE_ARRAYS[name+'_right']
        csv(f'feedback_{name}_waypoints.csv',{'point_id':np.arange(len(q)),'X_m':q[:,0],'Y_m':q[:,1],'Z_m':q[:,2],
            'target_X_m':t[:,0],'target_Y_m':t[:,1],'target_Z_m':t[:,2],'right_X':rr[:,0],'right_Y':rr[:,1],'right_Z':rr[:,2],
            'role':ROUTE_ARRAYS[name+'_roles'],'surface_id':ROUTE_ARRAYS[name+'_surface_id'],'region_id':ROUTE_ARRAYS[name+'_region_id'],
            'target_cell_id':ROUTE_ARRAYS[name+'_target_cell_id'],'target_u':ROUTE_ARRAYS[name+'_target_uv'][:,0],'target_v':ROUTE_ARRAYS[name+'_target_uv'][:,1]})
    csv('feedback_P_mapping.csv',[{'display_id':f'P{i}','legacy_id':f'P{old}','internal_id':f'legacy_P{old}','task':task,'evaluation':kind} for i,old,task,kind in [(1,3,'Five discrete targets','discrete_targets_no_area'),(2,4,'Three separated ROIs on one surface','area_coverage'),(3,5,'Three ROIs across surfaces','area_coverage')]])
    summary={'status':'complete','scene':'S1','source_sha256':source_hash,'protocol_sha256':protocol_hash,'protocol':PROTOCOL,
        'cell_count':len(sc.surf),'grid_m':GRID,'grid_origin':[0,0],
        'grid_rule':'floor(original preprocessed local coordinate / 0.25); exact inverse verified against original XYZ; side vertical coordinate is detrended Y + 0.03513*u',
        'adjacency':'8-neighbour within the same original surface grid','small_component_filter':False,
        'camera':E.ex.camera(D,70,50),'phase_fractions':PHASES,'phase_rule':'ROI original cell-box bounds padded by half nominal step, clipped only to existing surface parameter domain; regular phase lattice; duplicate snapped targets removed within candidate',
        'roi_denominator':'exact initial insufficient cell set, never padded layout box','trigger':'T1 effective observation count == 0',
        'selection':'single sequential greedy pass in fixed surface/grid order; max newly recovered task-original insufficient area, min full closed incremental safe length, min photo count, then phase index',
        'area_tolerance_m2':AREA_TOL,'length_tolerance_m':LENGTH_TOL,'zero_recovery_rule':'retain all four candidates and detected ROI but do not execute a zero-benefit sortie',
        'start_xyz':base['q'][0],'feedback_anchor_xyz':anchor,'feedback_return_to_anchor':True,
        'cost_definition':'F starts/ends at T1 final point; delta includes all entry, inter-ROI and return edges. T3 is a replacement global task with original photographs and pure transition adjustment to T1 endpoints; delta is adjusted T3 minus T1, not T1+T3.',
        'T3_recovery_definition':'Gross restoration of original T1 gap, newly lost T1-covered area, and net total gap reduction reported separately.',
        'geometry_for_plot':{'origin':sc.origin,'axis':sc.axis,'cross':sc.cross,'surface_ranges':sc.surface_ranges,'surface_bounds':sc.surface_bounds,'surface_names':sc.surface_names,'side_detrend_slope':.03513},
        'F1_F4':[v['summary'] for v in results.values()],'T1_T3_compare':comparison,
        'cell_hashes':{k:array_digest(a) for k,a in [('xyz',sc.surf),('weights',sc.weights),('surface_id',sc.component),('face_uv',sc.face_uv)]},
        'T1_original_counts_verified':True,'T3_original_counts_verified':True,'T3_original_photographs_preserved':True,
        'combined_counts_independently_recomputed':True,'F4_independent_of_F1_F3_output':True,'all_candidates_certified_or_rejected':True,
        'safety_limit':'Static S1 mesh plus approximate occupancy sign; distance lower-bound assurance is conditional on model/distance validity, not flight certification.',
        'legacy_data_read':old_data_reads,'runtime_seconds':time.time()-start}
    dump('feedback_summary.json',summary)
    with (OUT/'feedback_results.pkl').open('wb') as f:pickle.dump({'results':results,'comparison':comparison},f,pickle.HIGHEST_PROTOCOL)
    log('FEEDBACK_COMPLETE',json.dumps(summary['F1_F4'],ensure_ascii=False))
    if args.publish:
        from feedback_publish import publish_outputs
        publish_outputs()

if __name__=='__main__':main()
