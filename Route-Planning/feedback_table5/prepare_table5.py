"""Prepare a source-derived table 5 only; keep unrelated workbooks untouched."""
from pathlib import Path
import csv,hashlib,json,math,re,shutil
from openpyxl import load_workbook

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
FINAL=ROOT/'2.AstraUltra_Final'; WORK=ROOT/'work/feedback_table5'
REP=FINAL/'04_复现与核验'; DATA=FINAL/'02_最终实验数据/4.3_观测任务驱动的航线自适应'
CORE=DATA/'核心数据'; WORK.mkdir(parents=True,exist_ok=True)
TARGET=DATA/'表5_任务自适应实验结果.xlsx'
MAPPING={'P3':'P1','P4':'P2','P5':'P3'}

def typed(v):
    if v in ('',None,'nan','NaN'):return None
    if v in ('True','False'):return v=='True'
    if re.fullmatch(r'-?\d+',v):return int(v)
    try:
        n=float(v)
        return n if math.isfinite(n) else None
    except ValueError:return v
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);rows=[{k:typed(v) for k,v in r.items()} for r in reader]
        return rows,reader.fieldnames
def sheet(name,rows,columns=None,source=None,preserved=False):
    columns=columns or list(rows[0])
    return {'name':name,'values':[columns]+[[r.get(k) for k in columns] for r in rows],'source':source,'preserved':preserved}
def raw(name,file):
    rows,headers=read(CORE/file)
    if name=='feedback_T1_T3_compare':
        headers=[h for h in headers if h not in ['eta_N_m2_per_photo','eta_L_m2_per_m']]
    return sheet(name,rows,headers,file)
def sha(file):return hashlib.sha256(file.read_bytes()).hexdigest()

def main():
    marker=REP/'核验/feedback_complete.json'
    if not marker.exists():raise RuntimeError('Feedback run has not passed its final completion gate.')
    gate=json.loads(marker.read_text(encoding='utf-8'))
    assert gate['status']=='complete' and len(gate['independent_case_records'])==4
    for relative,digest in gate['files'].items():
        assert sha(FINAL/relative)==digest,f'Published source differs: {relative}'
    audit=json.loads((WORK/'feedback_independent_audit.json').read_text(encoding='utf-8'))
    assert audit['status']=='pass' and audit['failure_count']==0
    for filename,digest in audit['csv_sources'].items():
        assert sha(CORE/filename)==digest,f'Independent audit source differs: {filename}'
    original=WORK/'table5_before.xlsx'
    if not original.exists():shutil.copy2(TARGET,original)
    previous_csv=WORK/'locals_before.csv'
    if not previous_csv.exists():shutil.copy2(CORE/'局部复检.csv',previous_csv)
    old_rows,columns=read(previous_csv)
    if any(r.get('legacy_case') for r in old_rows):
        kept=old_rows
        assert [(r['工况'],r['legacy_case']) for r in kept]==[('P1','legacy_P3'),('P2','legacy_P4'),('P3','legacy_P5')]
    else:
        kept=[{**r,'工况':MAPPING[r['工况']],'legacy_case':'legacy_'+r['工况']} for r in old_rows if r['工况'] in MAPPING]
    assert [r['工况'] for r in kept]==['P1','P2','P3']
    columns=columns if 'legacy_case' in columns else columns+['legacy_case']
    with (CORE/'局部复检.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,columns);writer.writeheader();writer.writerows(kept)
    wb=load_workbook(original,read_only=True,data_only=False)
    specs=[]
    for name in ['整体检查','全部九工况','S2与S3响应']:
        specs.append({'name':name,'values':[list(r) for r in wb[name].values],'source':'本轮前既有表5及全部九工况.csv','preserved':True})
    wb.close()
    specs.append(sheet('外部指定局部复检',kept,columns,'局部复检.csv'))
    definitions=[]
    for old,new in MAPPING.items():
        file=REP/'运行记录'/f'S1_{old}_任务定义.json'
        for key,value in json.loads(file.read_text(encoding='utf-8')).items():
            definitions.append({'任务':new,'legacy_case':'legacy_'+old,'字段':key,'定义':json.dumps(value,ensure_ascii=False),'来源':file.name})
    specs.append(sheet('ROI与目标定义',definitions))
    feedback_rows,_=read(CORE/'feedback_F1_F4.csv')
    faces={'F1':'梁底','F2':'桥面','F3':'左右桥侧','F4':'四表面联合'}
    formal=[]
    for row in feedback_rows:
        formal.append({'工况':row['case'],'表面':faces[row['case']],
            '初始不足面积 A_insuf^0 / m²':row['A_insuf0_m2'],'初始 ROI 数 N_R':row['N_R'],
            '残余不足面积 A_insuf^1 / m²':row['A_insuf1_m2'],'恢复率 R_rec / %':row['R_rec_percent'],
            '新增拍照点数 ΔN_w':row['delta_Nw'],'新增航程 ΔL_r / m':row['delta_Lr_m'],
            '最小净空 d_min / m':row['d_min_m'],'违规段数':row['unsafe_segments']})
    specs.append(sheet('自动反馈复检',formal,source='feedback_F1_F4.csv'))
    for name,file in [('feedback_F1_F4','feedback_F1_F4.csv'),('feedback_cell_raw','feedback_cells.csv'),('feedback_ROI','feedback_ROI.csv'),('feedback_candidates','feedback_candidates.csv'),('feedback_T1_T3_compare','feedback_T1_T3_compare.csv'),('feedback_safety','feedback_safety.csv'),('feedback_P_mapping','feedback_P_mapping.csv')]:
        specs.append(raw(name,file))
    settings=json.loads((CORE/'feedback_summary.json').read_text(encoding='utf-8'))
    notes=[
        ('整体任务','整体检查、全部九工况、S2与S3响应的既有数值和显示样式保留。表5(a)的T3长度仍为原任务内部长度。'),
        ('外部局部任务','正式P1/P2/P3分别对应legacy_P3/P4/P5。原S1_P*航点与逐单元文件名保留历史标识，需按映射读取。'),
        ('离散与面域','P1为五个离散目标，面积与面域覆盖率为空；P2/P3的分母为指定ROI并集面积。'),
        ('反馈触发','反馈复用S1既有33720个表面评价单元、面积权重及统一有效观测评价器，以T1观测次数k=0触发。'),
        ('自动ROI','按原0.25 m分面格网的8邻接提取连通分量，不过滤孤立单元。ROI数量包括未形成有效补拍的区域。'),
        ('候选选择','四种局部采样相位按恢复初始不足面积、完整安全新增航程、新增拍照点数的字典序比较；候选结果保留。'),
        ('数值等价容差',f"面积容差{settings['area_tolerance_m2']} m²；长度容差{settings['length_tolerance_m']} m。该顺序贪心选择不保证全局最优。"),
        ('反馈成本','F1–F4从T1终点出发并回到同点，新增航程包括入口、出口及所有ROI间安全连接。'),
        ('全局对照','对照中的T3保留全部原拍照航点，仅以纯转场对齐T1起终点；其调整后长度与原表5(a)口径不同。'),
        ('恢复与新丢失','T3为替代整体任务，原缺口恢复面积、新丢失面积和不足面积净减少分别报告，不能互相替代。'),
        ('效率诊断','gross效率按原T1缺口恢复面积计算；net效率按不足面积净减少计算。F1–F4保留T1观测，二者相同；T3可能不同。'),
        ('恢复率','反馈任务R_rec=(A_insuf^0-A_insuf^1)/A_insuf^0×100%；零初始不足或零新增成本不以零代替未定义效率。'),
        ('复核范围','组合T1+反馈路线重新评价全部拍照点，所有新增航段进入连续净空复核，未恢复单元保留。'),
        ('残余原因','视场、朝向、遮挡、可安全连接及选择残余等诊断仅针对本轮四相位候选集，未证明不存在其他可恢复视点。'),
        ('证据边界','本表评价规划几何的有效观测缺口，不表示实飞图像质量、实际GSD或病害识别率改善。'),
        ('数据来源','全部九工况.csv、局部复检.csv、feedback_cells.csv、feedback_ROI.csv、feedback_candidates.csv、feedback_F1_F4.csv、feedback_T1_T3_compare.csv、feedback_safety.csv、feedback_P_mapping.csv。')]
    specs.append(sheet('说明与来源',[{'项目':k,'内容':v} for k,v in notes]))
    manifest={'target':str(TARGET),'sheets':specs,'unchanged_sheets':['整体检查','全部九工况','S2与S3响应'],'baseline_workbook_sha256':sha(original)}
    (WORK/'table5_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    sources=list(CORE.glob('feedback_*'))+[CORE/'局部复检.csv',CORE/'全部九工况.csv',REP/'运行记录/S1_scene.npz',REP/'输入重建/S1实测四表面输入.npz',marker]
    hashes={str(f.relative_to(FINAL)):sha(f) for f in sources if f.is_file()}
    (WORK/'table5_sources.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'sheets':[(s['name'],len(s['values'])-1,len(s['values'][0])) for s in specs]},ensure_ascii=False))

if __name__=='__main__':main()
