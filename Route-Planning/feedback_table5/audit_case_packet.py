"""Inspect a completed independent feedback packet before final assembly."""
from pathlib import Path
import hashlib,json,pickle,sys
import numpy as np
import pandas as pd
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
WORK=ROOT/'work/feedback_table5';REP=ROOT/'2.AstraUltra_Final/04_复现与核验'
z=np.load(REP/'运行记录/S1_scene.npz');w=z['weights'];faces=z['component']
t1=pd.read_csv(ROOT/'2.AstraUltra_Final/02_最终实验数据/4.2_典型结构下的航线规划结果/核心数据/S1_T1_逐单元观测.csv').observations.to_numpy()
baseline=json.loads((WORK/'baseline_audit.json').read_text(encoding='utf-8'));reports=[]
for case in sys.argv[1:]:
    folder=ROOT/'work/feedback/case_outputs'/case;gate=json.loads((folder/'feedback_case_done.json').read_text(encoding='utf-8'))
    assert gate['status']=='complete' and gate['case']==case
    assert gate['packet_sha256']==hashlib.sha256((folder/'feedback_case_packet.pkl').read_bytes()).hexdigest()
    assert gate['source_sha256']==hashlib.sha256((ROOT/'work/feedback/feedback_run.py').read_bytes()).hexdigest()
    with (folder/'feedback_case_packet.pkl').open('rb') as f:p=pickle.load(f)
    s=p['result']['summary'];r=p['result']['route'];weights=w;fs={'F1':[2],'F2':[0],'F3':[1,3],'F4':[0,1,2,3]}[case]
    initial=(t1==0)&np.isin(faces,fs);remaining=initial.copy()
    cand=pd.DataFrame(p['candidate_rows']);raw=pd.DataFrame(p['candidate_cells']);roi=pd.DataFrame(p['roi_rows']);members=pd.DataFrame(p['roi_cells'])
    actual=[tuple(sorted(v.cell_id.tolist())) for _,v in members.groupby('roi_id')]
    expected=[tuple(ids) for face in fs for ids in baseline['independent_8_neighbor_components'][face]['unit_memberships']]
    assert sorted(actual)==sorted(expected)
    counts={}
    for cid,frame in raw.groupby('candidate_id'):
        assert np.array_equal(np.sort(frame.cell_id),np.flatnonzero(initial))
        a=np.zeros(len(w),int);a[frame.cell_id]=frame['count'];counts[cid]=a
    selected=[];score_checks=0
    for item in roi.to_dict('records'):
        options=cand[cand.roi_id==item['roi_id']]
        assert sorted(options.phase_id)==[0,1,2,3]
        for c in options.to_dict('records'):
            cid=c['candidate_id'];a=counts[cid];score=float(w[remaining&(a>0)].sum())
            assert abs(score-c['recover_area_m2'])<1e-9
            assert remaining.sum()==c['score_domain_remaining_cells']
            q=p['route_arrays'][cid+'_q'];L=np.linalg.norm(np.diff(q,axis=0),axis=1).sum()
            assert abs(L-c['candidate_full_length_m'])<1e-8
            if c['feasible']:assert abs(L-c['return_without_candidate_m']-c['increment_length_m'])<1e-8
            score_checks+=1
        safe=options[options.feasible];expect=None
        if len(safe) and safe.recover_area_m2.max()>1e-9:
            safe=safe[safe.recover_area_m2>=safe.recover_area_m2.max()-1e-9]
            safe=safe[safe.increment_length_m<=safe.increment_length_m.min()+1e-8]
            expect=safe.sort_values(['Nw','phase_id']).iloc[0].candidate_id
        chosen=options[options.selected]
        actual_id=chosen.iloc[0].candidate_id if len(chosen) else None
        assert len(chosen)<=1 and actual_id==expect
        if expect:remaining&=counts[expect]==0;selected.append(expect)
    assert np.array_equal(remaining,initial&(p['result']['counts']==0))
    assert abs(s['A_insuf0_m2']-w[initial].sum())<1e-9
    assert abs(s['A_insuf1_m2']-w[remaining].sum())<1e-9
    assert s['delta_Nw']==np.sum(r['roles']=='inspection')
    assert abs(s['delta_Lr_m']-np.linalg.norm(np.diff(r['q'],axis=0),axis=1).sum())<1e-8
    assert np.array_equal(r['q'][0],r['q'][-1])
    cert=pd.DataFrame(p['safety_rows']);cert=cert[cert.candidate_id==case].sort_values('segment_id')
    assert len(cert)==len(r['q'])-1 and (cert.status=='pass').all()
    assert np.allclose(cert.length_m,np.linalg.norm(np.diff(r['q'],axis=0),axis=1),rtol=1e-12,atol=1e-9)
    assert np.allclose(cert.distance_lower_bound_m,cert.sample_min_m-cert.sample_spacing_m/2,rtol=1e-12,atol=1e-9)
    record={'case':case,'status':'pass','roi_memberships_checked':len(roi),'candidate_scores_lengths_checked':score_checks,'selected_candidates_checked':selected,'all_executed_segments_checked':len(cert),'summary':s}
    (WORK/(case+'_packet_audit.json')).write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8');reports.append(record)
print(json.dumps(reports,ensure_ascii=False))
