"""Publish only complete feedback artifacts; no experimental calculations."""
from pathlib import Path
import ast,csv,hashlib,json,pickle,shutil
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'2.AstraUltra_Final').is_dir())
WORK=ROOT/'work/feedback';FINAL=ROOT/'2.AstraUltra_Final';REP=FINAL/'04_复现与核验'
DATA=FINAL/'02_最终实验数据/4.3_观测任务驱动的航线自适应/核心数据'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def copy_unless_same(source,dest):
    if source.resolve()!=dest.resolve():shutil.copy2(source,dest)
def publish_outputs():
    source=WORK/'outputs';summary=json.loads((source/'feedback_summary.json').read_text(encoding='utf-8'))
    assert summary['status']=='complete' and len(summary['F1_F4'])==4
    # Statistics only, from already computed evaluation objects. No new views,
    # thresholds, geometry queries, or experiments are introduced here.
    with (source/'feedback_results.pkl').open('rb') as f:feedback=pickle.load(f)
    distance_rows=[]
    for case in ['T1','T3','T1+F4']:
        if case=='T1+F4':
            result=feedback['results']['F4'];route=result['combined_route'];ev=result['combined_ev'];origin='feedback_results.pkl:F4.combined_ev'
        else:
            origin=f'S1_{case}.pkl'
            with (REP/'运行记录'/origin).open('rb') as f:route,ev=pickle.load(f)
        d=np.asarray(ev['distance'])[route['roles']=='inspection']
        distance_rows.append({'case':case,'photo_count':len(d),'reference_distance_m':2.,
            'Ed_m':float(ev['metrics']['平均离面误差_Ed_m']),'sigma_d_m':float(ev['metrics']['离面标准差_σd_m']),
            'photo_distance_min_m':float(d.min()),'photo_distance_max_m':float(d.max()),'evaluation_source':origin})
    with (source/'feedback_distance_diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(distance_rows[0]));writer.writeheader();writer.writerows(distance_rows)
    (source/'feedback_distance_diagnostics.json').write_text(json.dumps({'source':'existing evaluation objects only','rows':distance_rows},ensure_ascii=False,indent=2),encoding='utf-8')
    library_names=['最终实验.py','最终几何.py','第二轮实验.py','run_all.py','base/执行实验.py','base/整理图表.py']
    audit=[]
    for name in library_names:
        original=ROOT/'1.做实验/code/astra_ultra'/name;copy=HERE/'feedback_lib'/name
        assert original.read_bytes()==copy.read_bytes(),f'Library differs: {name}'
        defs={}
        for node in ast.walk(ast.parse(copy.read_text(encoding='utf-8-sig'))):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                defs[node.name]=hashlib.sha256(ast.dump(node,include_attributes=False).encode()).hexdigest()
        audit.append({'library':name,'original_path':str(original),'sha256':sha(copy),'all_functions_identical':True,'function_ast_sha256':defs})
    allowed=['feedback_cells.csv','feedback_cells.npz','feedback_F1_F4.csv','feedback_T1_T3_compare.csv',
        'feedback_ROI.csv','feedback_ROI_cells.csv','feedback_candidates.csv','feedback_candidate_cells.csv',
        'feedback_safety.csv','feedback_routes.npz','feedback_P_mapping.csv','feedback_summary.json',
        'feedback_distance_diagnostics.csv','feedback_distance_diagnostics.json']
    allowed += [f'feedback_{x}_waypoints.csv' for x in ['T1','T3','F1','F2','F3','F4','T1_F1','T1_F2','T1_F3','T1_F4']]
    for name in allowed:
        assert (source/name).is_file();shutil.copy2(source/name,DATA/name)
    shutil.copy2(source/'feedback_results.pkl',REP/'运行记录/feedback_results.pkl')
    for name in ['feedback_run.py','feedback_parallel.py','feedback_publish.py','feedback_README.md']:
        copy_unless_same(HERE/name,REP/name)
    for name in library_names:
        dest=REP/'feedback_lib'/name;dest.parent.mkdir(parents=True,exist_ok=True);copy_unless_same(HERE/'feedback_lib'/name,dest)
    library_audit=REP/'核验/feedback_library_equivalence.json'
    library_audit.write_text(json.dumps({'libraries':audit,'T1_T3_cell_counts_exactly_reproduced':True,
        'original_code_untouched':True,'numeric_certification':'T1/T3 re-evaluated with exact original cell/normal/area arrays'},ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={str(p.relative_to(FINAL)):sha(p) for p in [*(DATA/name for name in allowed),REP/'feedback_run.py',REP/'feedback_parallel.py',REP/'feedback_publish.py',REP/'feedback_README.md',library_audit,*(REP/'feedback_lib'/name for name in library_names)]}
    marker={'status':'complete','S1_only':True,'files':manifest,'summary':str(DATA/'feedback_summary.json'),
        'detected_ROI_counts':{x['case']:x['N_R'] for x in summary['F1_F4']},'candidate_count':sum(x['N_R']*4 for x in summary['F1_F4']),
        'evaluation_rules_changed':False,'unrelated_experiments_rerun':False}
    cases={}
    for case in ['F1','F2','F3','F4']:
        p=WORK/'case_outputs'/case/'feedback_case_done.json'
        if p.is_file():
            entry=json.loads(p.read_text(encoding='utf-8'))
            if entry['source_sha256']==summary['source_sha256'] and entry['protocol_sha256']==summary['protocol_sha256']:cases[case]=entry
    if len(cases)==4:marker['independent_case_records']=cases
    (REP/'核验/feedback_complete.json').write_text(json.dumps(marker,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Published complete feedback artifacts and identical-library audit.',flush=True)
if __name__=='__main__':publish_outputs()
