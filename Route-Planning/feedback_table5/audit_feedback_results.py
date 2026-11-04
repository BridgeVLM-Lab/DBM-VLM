"""Independent numerical audit of saved feedback products; no route generation."""
from pathlib import Path
import argparse,ast,csv,hashlib,json,math,pickle
import numpy as np
import pandas as pd

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
FINAL=ROOT/'2.AstraUltra_Final'; REP=FINAL/'04_复现与核验'; WORK=ROOT/'work/feedback_table5'
CORE=FINAL/'02_最终实验数据/4.3_观测任务驱动的航线自适应/核心数据'
CASES={'F1':[2],'F2':[0],'F3':[1,3],'F4':[0,1,2,3]}
checks=0; failures=[]
def check(value,label,detail=None):
    global checks
    checks+=1
    if not bool(value):failures.append({'check':label,'detail':detail})
def close(a,b,label):check(math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-9),label,{'actual':float(a),'expected':float(b)})
def dist(q):return float(np.linalg.norm(np.diff(q,axis=0),axis=1).sum())
def read_csv(path):return pd.read_csv(path,float_precision='round_trip',low_memory=False)
def ast_functions(path,names):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    found={}
    for node in ast.walk(tree):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names:
            found[node.name]=ast.dump(node,include_attributes=False)
    return found

def main(source):
    cells=np.load(source/'feedback_cells.npz');routes=np.load(source/'feedback_routes.npz')
    counts=cells['T1_count'];weights=cells['area_m2'];faces=cells['surface_id'];N=len(counts)
    src=np.load(REP/'输入重建/S1实测四表面输入.npz');snapshot=np.load(REP/'运行记录/S1_scene.npz')
    cell_csv=read_csv(source/'feedback_cells.csv')
    check(list(cell_csv.columns)==cells.files,'CSV and NPZ cell schema')
    for key in cells.files:
        saved=cell_csv[key].fillna('').astype(str).to_numpy() if cells[key].dtype.kind in 'US' else cell_csv[key].to_numpy()
        check(np.array_equal(saved,cells[key]),'CSV and NPZ exact cell field '+key)
    check(np.array_equal(cells['cell_id'],np.arange(33720)),'original sequential cell IDs')
    for key,expected in [('area_m2',snapshot['weights']),('surface_id',snapshot['component']),('raw_las_index',src['raw_las_indices']),('u',src['face_uv'][:,0]),('v',src['face_uv'][:,1])]:
        check(np.array_equal(cells[key],expected),'unchanged '+key)
    xyz=np.column_stack([cells[k] for k in ['X_m','Y_m','Z_m']]);check(np.array_equal(xyz,snapshot['surface']),'unchanged cell XYZ')
    for task,folder in [('T1',FINAL/'02_最终实验数据/4.2_典型结构下的航线规划结果/核心数据'),('T3',CORE)]:
        saved=read_csv(folder/f'S1_{task}_逐单元观测.csv');check(np.array_equal(cells[task+'_count'],saved.observations.to_numpy()),'unchanged '+task+' counts')
        old_waypoints=read_csv(folder/f'S1_{task}_航点.csv');original_photo=old_waypoints[old_waypoints.role=='inspection']
        mask=routes[task+'_roles']=='inspection'
        check(np.allclose(routes[task+'_q'][mask],original_photo[['X_m','Y_m','Z_m']],rtol=1e-13,atol=1e-13),'unchanged '+task+' photo positions and order')
        check(np.allclose(routes[task+'_t'][mask],original_photo[['target_X_m','target_Y_m','target_Z_m']],rtol=1e-13,atol=1e-13),'unchanged '+task+' target positions and order')
        check(np.array_equal(routes[task+'_surface_id'][mask],original_photo.surface_id),'unchanged '+task+' assigned surfaces')
    summary=read_csv(source/'feedback_F1_F4.csv').set_index('case');comp=read_csv(source/'feedback_T1_T3_compare.csv').set_index('case')
    rois=read_csv(source/'feedback_ROI.csv');members=read_csv(source/'feedback_ROI_cells.csv')
    candidates=read_csv(source/'feedback_candidates.csv');candidate_cells=read_csv(source/'feedback_candidate_cells.csv')
    safety=read_csv(source/'feedback_safety.csv');settings=json.loads((source/'feedback_summary.json').read_text(encoding='utf-8'))
    baseline=json.loads((WORK/'baseline_audit.json').read_text(encoding='utf-8'))
    area_tol=settings['area_tolerance_m2'];length_tol=settings['length_tolerance_m'];initial=counts==0
    run_source=ROOT/'work/feedback/feedback_run.py';library=ROOT/'work/feedback/feedback_lib'
    source_hash=hashlib.sha256(run_source.read_bytes()).hexdigest()
    libraries={str(p.relative_to(library)):hashlib.sha256(p.read_bytes()).hexdigest() for p in library.rglob('*.py')}
    protocol_hash=hashlib.sha256(json.dumps({'protocol':settings['protocol'],'libraries':libraries},sort_keys=True).encode()).hexdigest()
    check(settings['source_sha256']==source_hash,'frozen run source hash')
    check(settings['protocol_sha256']==protocol_hash,'frozen protocol plus library hash')
    geometries={key:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for key,value in {'xyz':snapshot['surface'],'normal':snapshot['normals'],'area':snapshot['weights'],'surface_id':snapshot['component'],'face_uv':src['face_uv'],'raw_las_index':src['raw_las_indices']}.items()}
    gates=[]
    for case in CASES:
        folder=ROOT/'work/feedback/case_outputs'/case
        gate=json.loads((folder/'feedback_case_done.json').read_text(encoding='utf-8'))
        check(gate['case']==case and gate['status']=='complete',case+' independent case completed')
        check(gate['source_sha256']==source_hash and gate['protocol_sha256']==protocol_hash,case+' exact frozen protocol')
        check(gate['geometry_hashes']==geometries,case+' identical geometry and evaluation cells')
        check(gate['initial_counts_hash']==hashlib.sha256(np.ascontiguousarray(counts).tobytes()).hexdigest(),case+' identical initial observations')
        check(gate['packet_sha256']==hashlib.sha256((folder/'feedback_case_packet.pkl').read_bytes()).hexdigest(),case+' complete packet hash')
        gates.append(gate)
    check(N==33720 and int(initial.sum())==606,'same original S1 domain and initial gaps')
    close(weights.sum(),2290.6562783675017,'evaluation area');close(weights[initial].sum(),45.234875138239595,'initial gap area')
    baseline_q=routes['T1_q'];anchor=baseline_q[-1];base_photos=int(np.sum(routes['T1_roles']=='inspection'));base_length=dist(baseline_q)
    safety_groups={k:v for k,v in safety.groupby('candidate_id',sort=False)}
    count_groups={k:v for k,v in candidate_cells.groupby('candidate_id',sort=False)}
    candidate_metrics={}
    for row in candidates.to_dict('records'):
        cid=row['candidate_id'];q=routes[cid+'_q'];roles=routes[cid+'_roles'];rec=count_groups[cid]
        domain=initial&np.isin(faces,CASES[row['case']]);ids=rec.cell_id.to_numpy(int)
        check(np.array_equal(np.sort(ids),np.flatnonzero(domain)),cid+' count domain')
        array=np.zeros(N,int);array[ids]=rec['count'].to_numpy(int);candidate_metrics[cid]=array
        close(row['candidate_full_length_m'],dist(q),cid+' actual candidate length')
        check(int(row['Nw'])==int(np.sum(roles=='inspection')),cid+' actual photo count')
        check(bool(row['observation_evaluated']),cid+' observation actually evaluated')
        if bool(row['feasible']):
            check(np.array_equal(q[-1],anchor),cid+' same return anchor')
            check(np.array_equal(q[0],[row['current_x'],row['current_y'],row['current_z']]),cid+' candidate initial context')
            close(row['increment_length_m'],dist(q)-row['return_without_candidate_m'],cid+' closed marginal cost')
            cert=safety_groups[cid]
            check(len(cert)==len(q)-1,cid+' all segments certified')
            check((cert.status=='pass').all(),cid+' safety pass')
            close(row['d_lower_m'],cert.distance_lower_bound_m.min(),cid+' minimum lower bound')
        if cid in safety_groups:
            cert=safety_groups[cid].sort_values('segment_id')
            check(np.array_equal(cert.segment_id.to_numpy(),np.arange(len(q)-1)),cid+' segment IDs')
            check(np.allclose(cert.length_m,np.linalg.norm(np.diff(q,axis=0),axis=1),rtol=1e-12,atol=1e-9),cid+' segment lengths')
            check(np.allclose(cert.distance_lower_bound_m,cert.sample_min_m-cert.sample_spacing_m/2,rtol=1e-12,atol=1e-9),cid+' Lipschitz lower-bound arithmetic')
    records=[]
    for case,domain_faces in CASES.items():
        row=summary.loc[case];domain=np.isin(faces,domain_faces);gap=domain&initial;residual=gap&(cells[case+'_count']==0)
        close(row.A_insuf0_m2,weights[gap].sum(),case+' initial gap area')
        close(row.A_insuf1_m2,weights[residual].sum(),case+' residual area')
        close(row.A_recover_m2,weights[gap&~residual].sum(),case+' recovered area')
        close(row.R_rec_percent,100*weights[gap&~residual].sum()/weights[gap].sum(),case+' recovery percent')
        close(row.evaluation_area_m2,weights[domain].sum(),case+' full domain area')
        close(row.C_A_before_percent,100*weights[domain&(counts>0)].sum()/weights[domain].sum(),case+' before coverage')
        close(row.C_A_after_percent,100*weights[domain&(cells['T1_'+case+'_count']>0)].sum()/weights[domain].sum(),case+' after coverage')
        check(np.array_equal(cells['T1_'+case+'_count'],counts+cells[case+'_count']),case+' independently saved combined counts equal additive reference')
        case_rois=rois[rois['case']==case];case_members=members[members['case']==case]
        wanted=[]
        for face in domain_faces:wanted.extend(baseline['independent_8_neighbor_components'][face]['unit_memberships'])
        actual=[sorted(v.cell_id.tolist()) for _,v in case_members.groupby('roi_id',sort=True)]
        check(sorted(map(tuple,actual))==sorted(map(tuple,wanted)),case+' independent exact ROI memberships')
        check(int(row.N_R)==len(wanted)==len(case_rois),case+' all initial ROIs retained')
        check(np.array_equal(np.sort(case_members.cell_id),np.flatnonzero(gap)),case+' every gap belongs to one ROI')
        remaining=gap.copy();selected_counts=np.zeros(N,int);selected_count=0
        for rr in case_rois.to_dict('records'):
            rid=rr['roi_id'];m=case_members[case_members.roi_id==rid]
            close(rr['area_m2'],weights[m.cell_id].sum(),case+f' ROI{rid} area')
            check(np.all(cells[case+'_roi_id'][m.cell_id]==rid),case+f' ROI{rid} cell mapping')
            options=candidates[(candidates['case']==case)&(candidates.roi_id==rid)]
            check(sorted(options.phase_id)==[0,1,2,3],case+f' ROI{rid} four phases')
            for candidate in options.to_dict('records'):
                c=candidate_metrics[candidate['candidate_id']]
                close(candidate['recover_area_m2'],weights[remaining&(c>0)].sum(),candidate['candidate_id']+' score from saved cell counts')
                check(int(candidate['score_domain_remaining_cells'])==int(remaining.sum()),candidate['candidate_id']+' sequential remaining domain')
            feasible=options[options.feasible];expected=None
            if len(feasible):
                amax=feasible.recover_area_m2.max()
                if amax>area_tol:
                    eq=feasible[feasible.recover_area_m2>=amax-area_tol]
                    eq=eq[eq.increment_length_m<=eq.increment_length_m.min()+length_tol]
                    expected=eq.sort_values(['Nw','phase_id']).iloc[0].candidate_id
            selected=options[options.selected]
            actual_id=selected.iloc[0].candidate_id if len(selected)==1 else None
            check(len(selected)<=1 and actual_id==expected,case+f' ROI{rid} exact lexicographic selection',{'expected':expected,'actual':actual_id})
            check(bool(rr['executed'])==(expected is not None),case+f' ROI{rid} execution status')
            if expected:
                c=candidate_metrics[expected];selected_counts+=c;remaining&=c==0;selected_count+=1
        check(np.array_equal(selected_counts[gap],cells[case+'_count'][gap]),case+' executed candidate observations')
        check(int(row.executed_ROI_count)==selected_count,case+' executed ROI count')
        check(np.array_equal(remaining,residual),case+' retained residual set')
        reason=cells[case+'_residual_reason'];check(np.all(reason[residual]!='') and np.all(reason[~residual]==''),case+' residual reasons exact scope')
        stages=np.column_stack([cells[case+'_'+k] for k in ['candidate_forward_count','candidate_FOV_count','candidate_facing_count','candidate_visible_count']])
        check(np.all(np.diff(stages,axis=1)<=0),case+' diagnostic predicate nesting')
        all_counts=np.zeros(N,int);safe_counts=np.zeros(N,int)
        for candidate in candidates[candidates['case']==case].to_dict('records'):
            all_counts+=candidate_metrics[candidate['candidate_id']]
            if candidate['feasible']:safe_counts+=candidate_metrics[candidate['candidate_id']]
        check(np.array_equal(all_counts[gap],stages[gap,3]),case+' all-candidate visible diagnostic')
        check(np.array_equal(safe_counts[gap],cells[case+'_safe_candidate_visible_count'][gap]),case+' safe-candidate diagnostic')
        for k in np.flatnonzero(residual):
            s=stages[k];expected=('no_same_surface_forward_candidate' if s[0]==0 else 'outside_all_candidate_FOV' if s[1]==0 else 'surface_orientation_rejected' if s[2]==0 else 'all_candidate_sight_lines_occluded' if s[3]==0 else 'no_safe_feasible_candidate' if safe_counts[k]==0 else 'greedy_phase_selection_residual')
            check(reason[k]==expected,case+f' cell{k} residual reason')
        q=routes[case+'_q'];roles=routes[case+'_roles'];combined_q=routes['T1_'+case+'_q']
        check(np.array_equal(q[0],anchor) and np.array_equal(q[-1],anchor),case+' feedback closed at T1 endpoint')
        check(np.array_equal(combined_q,np.vstack([baseline_q,q[1:]])),case+' exact T1 plus feedback route')
        close(row.delta_Lr_m,dist(q),case+' added full route length');close(row.combined_total_Lr_m,dist(combined_q),case+' combined full route length')
        check(int(row.delta_Nw)==np.sum(roles=='inspection'),case+' added photos')
        check(int(row.combined_total_Nw)==base_photos+int(row.delta_Nw),case+' combined photos')
        cert=safety_groups[case]
        check(len(cert)==len(q)-1 and (cert.status=='pass').all(),case+' all executed route segments pass')
        close(row.d_lower_m,cert.distance_lower_bound_m.min(),case+' final minimum lower bound')
        check(int(row.unsafe_segments)==int((cert.status=='violation').sum()),case+' violation count')
        check(int(row.uncertified_segments)==int((cert.status=='uncertified').sum()),case+' uncertified count')
        records.append({'case':case,'roi_count':int(row.N_R),'executed':selected_count,'initial_area_m2':float(row.A_insuf0_m2),'residual_area_m2':float(row.A_insuf1_m2),'recovery_percent':float(row.R_rec_percent),'reasons':dict(zip(*[a.tolist() for a in np.unique(reason[residual],return_counts=True)]))})
    for label,key in [('T1','T1'),('T3','T3'),('T1+F4','T1_F4')]:
        row=comp.loc[label];c=cells['T1_F4_count'] if label=='T1+F4' else cells[label+'_count'];q=routes[key+'_q'];roles=routes[key+'_roles']
        recovered=weights[initial&(c>0)].sum();lost=weights[(~initial)&(c==0)].sum();after=weights[c==0].sum()
        close(row.A_recover_original_gap_m2,recovered,label+' original gap recovery');close(row.newly_lost_area_m2,lost,label+' newly lost area')
        close(row.net_gap_reduction_m2,recovered-lost,label+' net gap decrease');close(row.A_insuf1_m2,after,label+' final gap area')
        close(row.total_Lr_m,dist(q),label+' same endpoint total length');close(row.delta_Lr_m,dist(q)-base_length,label+' incremental length')
        check(int(row.total_Nw)==np.sum(roles=='inspection') and int(row.delta_Nw)==int(row.total_Nw)-base_photos,label+' photo counts')
        check(np.array_equal(q[0],baseline_q[0]) and np.array_equal(q[-1],anchor),label+' common endpoints')
        if label=='T3':
            original=read_csv(CORE/'S1_T3_航点.csv')[['X_m','Y_m','Z_m']].to_numpy()
            close(row.original_task_Lr_m,dist(original),'T3 original internal length retained')
            close(row.endpoint_connection_overhead_m,dist(q)-dist(original),'T3 endpoint-only extra length')
        for suffix,numerator in [('original_gap',recovered),('net',recovered-lost)]:
            for name,denominator in [('N',int(row.delta_Nw)),('L',float(row.delta_Lr_m))]:
                column=f'eta_{name}_{suffix}_m2_per_'+('photo' if name=='N' else 'm')
                if denominator>0:close(row[column],numerator/denominator,label+' '+column)
                else:check(pd.isna(row[column]),label+' undefined zero-cost efficiency stays blank')
    # Verify evaluator and safety kernels were reused unchanged, independent of run flags.
    for filename,names in [('最终实验.py',{'uniform_counts','evaluate','safe_edge','proposed_connection'}),('最终几何.py',{'blocked_rays','metric_distance','mesh_rays'}),('run_all.py',{'continuous'})]:
        old=ROOT/'1.做实验/code/astra_ultra'/filename;new=ROOT/'work/feedback/feedback_lib'/filename
        check(ast_functions(old,names)==ast_functions(new,names),'unchanged original evaluator functions '+filename)
    # Recompute distance summaries from saved per-point evaluated distances,
    # without rerunning geometry, photography, or planning.
    saved_results=pickle.loads((REP/'运行记录/feedback_results.pkl').read_bytes())['results']
    for case,result in saved_results.items():
        cr=result['combined_route'];ev=result['combined_ev'];combined_dist=ev['distance'][cr['roles']=='inspection']
        feedback_dist=ev['distance'][len(baseline_q):][result['route']['roles'][1:]=='inspection']
        for prefix,d in [('feedback',feedback_dist),('combined',combined_dist)]:
            for suffix,value in [('Ed_m',np.mean(abs(d-2))),('sigma_d_m',np.std(d)),('photo_distance_min_m',d.min()),('photo_distance_max_m',d.max())]:
                close(summary.loc[case,prefix+'_'+suffix],value,case+' saved-distance '+prefix+'_'+suffix)
    diagnostic_file=source/'feedback_distance_diagnostics.csv'
    if diagnostic_file.exists():
        for row in read_csv(diagnostic_file).to_dict('records'):
            case=row['case']
            if case=='T1+F4':r=saved_results['F4']['combined_route'];ev=saved_results['F4']['combined_ev']
            else:r,ev=pickle.loads((REP/'运行记录'/('S1_'+case+'.pkl')).read_bytes())
            d=ev['distance'][r['roles']=='inspection']
            check(len(d)==row['photo_count'],case+' distance diagnostic photo count')
            for key,value in [('reference_distance_m',r['ref']),('Ed_m',np.mean(abs(d-r['ref']))),('sigma_d_m',np.std(d)),('photo_distance_min_m',d.min()),('photo_distance_max_m',d.max())]:
                close(row[key],value,case+' distance diagnostic '+key)
    combination={'F1_F3_length_sum_m':float(summary.loc[['F1','F2','F3'],'delta_Lr_m'].sum()),
        'F4_length_m':float(summary.loc['F4','delta_Lr_m']),
        'F4_minus_F1_F3_length_m':float(summary.loc['F4','delta_Lr_m']-summary.loc[['F1','F2','F3'],'delta_Lr_m'].sum()),
        'F1_F3_recovery_sum_m2':float(summary.loc[['F1','F2','F3'],'A_recover_m2'].sum()),'F4_recovery_m2':float(summary.loc['F4','A_recover_m2']),
        'F1_F3_photo_sum':int(summary.loc[['F1','F2','F3'],'delta_Nw'].sum()),'F4_photo_count':int(summary.loc['F4','delta_Nw'])}
    report={'status':'pass' if not failures else 'failed','failure_count':len(failures),'independent_checks':checks,'failures':failures,'cases':records,'F4_versus_independent_sum':combination,'independent_case_completion_gates':gates,'candidate_rows':len(candidates),'candidate_cell_rows':len(candidate_cells),'safety_rows':len(safety),'audit_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'csv_sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('feedback_*.csv')}}
    WORK.mkdir(parents=True,exist_ok=True);(WORK/'feedback_independent_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ['csv_sources','cases','independent_case_completion_gates']},ensure_ascii=False))
    if failures:raise SystemExit(1)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',default=str(ROOT/'work/feedback/outputs'));args=parser.parse_args();main(Path(args.source))
