"""Read-only audit of the saved evaluation cells and original T/P results."""
from pathlib import Path
import csv,hashlib,json,shutil
import numpy as np
from openpyxl import load_workbook

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
WORK=ROOT/'work/feedback_table5'
FINAL=ROOT/'2.AstraUltra_Final'
REP=FINAL/'04_复现与核验'
DATA=FINAL/'02_最终实验数据'
S42=DATA/'4.2_典型结构下的航线规划结果/核心数据'
S43=DATA/'4.3_观测任务驱动的航线自适应/核心数据'

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

z=np.load(REP/'运行记录/S1_scene.npz'); arrays={k:z[k] for k in z.files}
print('SCENE',[(k,list(a.shape),str(a.dtype)) for k,a in arrays.items()])
weights=arrays['weights']; faces=arrays['component']
metadata={'scene_sha256':sha(REP/'运行记录/S1_scene.npz'),'unit_count':len(weights),'area_m2':float(weights.sum()),'array_schema':{k:{'shape':list(a.shape),'dtype':str(a.dtype)} for k,a in arrays.items()},'tasks':[],'surfaces':[]}
summary={r['工况']:r for r in read(S43/'全部九工况.csv') if r['场景']=='S1'}
for key in [f'T{i}' for i in range(1,10)]+[f'P{i}' for i in range(1,6)]:
    folder=S42 if key=='T1' else S43
    rows=read(folder/f'S1_{key}_逐单元观测.csv')
    ids=np.array([int(r['unit_id']) for r in rows]); counts=np.array([int(r['observations']) for r in rows]);roi=np.array([int(r['in_roi']) for r in rows],bool)
    # The discrete target task has its own target-index row set, not S1 area cells.
    item={'task':key,'rows':len(rows),'ids_unique':len(np.unique(ids))==len(ids),'ids_sequential':bool(np.array_equal(ids,np.arange(len(ids)))),'row_hash':sha(folder/f'S1_{key}_逐单元观测.csv')}
    if key=='P3':
        item.update(roi_target_units=int(roi.sum()),interpretation='Five discrete targets represented by existing surface IDs; ROI area and area coverage remain undefined in formal results.')
    elif len(ids)==len(weights):
        item.update(roi_units=int(roi.sum()),roi_area_m2=float(weights[roi].sum()),zero_units=int(np.sum(roi&(counts==0))),zero_area_m2=float(weights[roi&(counts==0)].sum()),C_percent=float(100*np.sum(weights[roi&(counts>0)])/np.sum(weights[roi])))
        if key in summary:item['coverage_delta_from_saved']=item['C_percent']-float(summary[key]['覆盖率_C_%'])
        if key in ['T1','T3']:
            globals()[key]=counts
    else:item['interpretation']='discrete targets; never join to S1 surface weights'
    metadata['tasks'].append(item)
for face in sorted(np.unique(faces)):
    mask=faces==face
    metadata['surfaces'].append({'surface_id':int(face),'units':int(mask.sum()),'area_m2':float(weights[mask].sum()),'T1_zero_units':int(np.sum(mask&(T1==0))),'T1_zero_area_m2':float(weights[mask&(T1==0)].sum()),'T3_zero_area_m2':float(weights[mask&(T3==0)].sum()),'T3_recovers_initial_gap_m2':float(weights[mask&(T1==0)&(T3>0)].sum()),'T3_newly_lost_m2':float(weights[mask&(T1>0)&(T3==0)].sum())})
with np.load(REP/'输入重建/S1实测四表面输入.npz') as source:
    face_uv=source['face_uv'];bounds=source['bounds']
    assert np.array_equal(source['surface'],arrays['surface'])
    assert np.array_equal(source['component'],faces)
    assert np.array_equal(source['weights'],weights)
clustered=[]
for face in range(4):
    ids=np.flatnonzero((faces==face)&(T1==0))
    coordinates=face_uv[ids].copy()
    coordinates[:,1]=coordinates[:,1]+bounds[face,1,0] if face in (0,3) else bounds[face,1,1]-coordinates[:,1]
    keys=np.floor(coordinates/.25).astype(int)
    remaining={tuple(key):int(unit) for key,unit in zip(keys,ids)}
    assert len(remaining)==len(ids)
    regions=[]
    while remaining:
        key=min(remaining);todo=[key];region=[]
        while todo:
            here=todo.pop()
            if here not in remaining:continue
            region.append(remaining.pop(here))
            todo.extend((here[0]+dx,here[1]+dy) for dx in [-1,0,1] for dy in [-1,0,1] if dx or dy)
        regions.append(sorted(region))
    clustered.append({'surface_id':face,'roi_count':len(regions),'unit_memberships':regions,'roi_areas_m2':[float(weights[region].sum()) for region in regions]})
metadata['independent_8_neighbor_components']=clustered
metadata['independent_total_roi_count']=sum(x['roi_count'] for x in clustered)
book=DATA/'4.3_观测任务驱动的航线自适应/表5_任务自适应实验结果.xlsx'
backup=WORK/'table5_before.xlsx'
if not backup.exists():shutil.copy2(book,backup)
wb=load_workbook(book,read_only=False,data_only=False)
metadata['table5_before']={'sha256':sha(book),'sheets':{s.title:{'dimensions':s.calculate_dimension(),'rows':s.max_row,'columns':s.max_column,'freeze':s.freeze_panes,'tables':list(s.tables),'merged':[str(r) for r in s.merged_cells.ranges],'formulas':sum(c.data_type=='f' for row in s for c in row)} for s in wb}}
wb.close()
(WORK/'baseline_audit.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(metadata,ensure_ascii=False,indent=2))
