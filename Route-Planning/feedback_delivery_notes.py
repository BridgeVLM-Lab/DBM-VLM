"""Update delivery-level notes from completed, reviewed feedback artifacts."""
from pathlib import Path
import hashlib,json,shutil
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
FINAL=ROOT/'2.AstraUltra_Final';REP=FINAL/'04_复现与核验';QA=REP/'核验';WORK=ROOT/'work/feedback'
CORE=FINAL/'02_最终实验数据/4.3_观测任务驱动的航线自适应/核心数据'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    summary=load(CORE/'feedback_summary.json');assert summary['status']=='complete'
    manuscript=load(QA/'feedback_manuscript_consistency.json');assert manuscript['all_passed']
    figure=load(QA/'figure_10.json');assert figure['visual_review']=='passed'
    data=load(QA/'feedback_data_audit.json');assert data['status']=='pass' and data['failure_count']==0
    table=load(REP/'表格显示核验/观测反馈表5/表5全值与范围保持核验.json');assert table['status']=='pass' and table['failure_count']==0
    F={x['case']:x for x in summary['F1_F4']};C={x['case']:x for x in summary['T1_T3_compare']};f4=F['F4'];t3=C['T3']
    lines=['# 最终一致性检查：S1观测反馈增量',
        '', '唯一正式成果为现有 `2.AstraUltra_Final` 四个目录。当前增量从完整S1 T1出发，完成F1–F4和T1/T3/T1+F4统一评价；M1–M8、S2/S3、几何噪声等原实验未重复执行。它们的原始数据及结果指纹保留，不能将历史完成记录描述为本次新运行。',
        '', '## 当前真实结果', '',
        '|任务|检测/执行ROI|初始不足/m²|残余不足/m²|恢复率/%|新增照片|完整新增航程/m|违规段|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k in ['F1','F2','F3','F4']:
        r=F[k];lines.append(f"|{k}|{r['N_R']}/{r['executed_ROI_count']}|{r['A_insuf0_m2']:.6f}|{r['A_insuf1_m2']:.6f}|{r['R_rec_percent']:.6f}|{r['delta_Nw']}|{r['delta_Lr_m']:.6f}|{r['unsafe_segments']}|")
    lines+=['', '|同端点对照|有效观测覆盖率/%|剩余不足/m²|总照片|总航程/m|净不足减少/m²|',
        '|---|---:|---:|---:|---:|---:|']
    for k in ['T1','T3','T1+F4']:
        r=C[k];lines.append(f"|{k}|{r['C_A_percent']:.6f}|{r['A_insuf1_m2']:.6f}|{r['total_Nw']}|{r['total_Lr_m']:.6f}|{r['net_gap_reduction_m2']:.6f}|")
    lines+=['', f"T3恢复原缺口{t3['A_recover_original_gap_m2']:.6f} m²，同时新丢失{t3['newly_lost_area_m2']:.6f} m²；净减少与原缺口恢复分别报告。表5(a)保留其原任务内航程{t3['original_task_Lr_m']:.6f} m；同端点比较额外计入{t3['endpoint_connection_overhead_m']:.6f} m连接。F4保留全部T1观测，恢复的原缺口即净减少，没有新丢失。",
        '', '## 机制与公平口径', '',
        '- 33,720个原评价单元、原面积/法向/表面标签、原相机和评价器保持一致。以有效观测次数k=0触发；C_A在至少一次有效观测要求下与既有规划覆盖率C数值相同。没有把它表述为真实影像质量指标。',
        '- 在原0.25 m表面网格按8邻接自动提取ROI，保留孤立单元、原ID与面积；无人工ROI。F4独立检测完整T1四面，不拼接F1–F3输出。',
        '- 每ROI四个固定相位，按剩余原缺口恢复面积、完整安全增量航程、照片数、相位编号确定性选择。只执行一轮顺序贪心，未求解全局最优。零收益ROI不执行，但候选与残余完整保留。',
        '- 每个F从T1终点出发并返回同点，新增航程包含全部进出与转场。T3保留原拍照点，只增加纯转场使起终点与T1相同。组合观测由T1+F全部拍照点独立重算，完整航段再次核验。',
        '', '## 正文、表格及图件', '',
        f"- 原有唯一Word原位更新，共{manuscript['page_count']}页；原28条编号公式保留，新增原生公式(25a)–(25c)。摘要、关键词、引言末段、3.2.2、4.3/4.3.2、结论、图题及Nomenclature同步。新增候选χ与既有航点q分开，中间步骤[r]与补拍前后(0)/(1)分开。",
        '- 表5(a)九任务与原三个整体任务工作表保持；5(b)仅三类代表任务，新P1/P2/P3映射legacy_P3/P4/P5；5(c)为四类反馈。离散目标P1不使用面积覆盖率。历史五类路线记录不改名，映射随附。',
        '- 表2与表6仅修改三处必要的编号说明，数值及原样式单独核对。表1、3、4、7和其余未受影响实验保持。表格新签核位于表格显示核验/观测反馈表5；原签核只证明当时的历史版本。',
        '- 图10从本次CSV/NPZ重绘为600 dpi，前后用同一二值色标、原单元面积；图8、9、11、12保持原文件。图1题注及数据流已同步，但未找到匹配当前规划框架的可编辑源，规范图位保留。现有图.pptx是另一病害识别框架，未据其编造当前图1。',
        '', '## 优势、非最优项与边界', '',
        f"- 反馈将整体任务的可追溯观测缺口自动转成连续、安全模型约束下的局部复检，并显式计入增量代价。本场景F4仅恢复{f4['R_rec_percent']:.3f}%的初始不足面积，仍残留{f4['A_insuf1_m2']:.6f} m²，不能描述为补全全部区域。",
        f"- F1–F3独立闭合任务航程之和为{sum(F[k]['delta_Lr_m'] for k in ['F1','F2','F3']):.6f} m，F4多{f4['delta_Lr_m']-sum(F[k]['delta_Lr_m'] for k in ['F1','F2','F3']):.6f} m，恢复面积和照片总数相同。固定表面顺序及一次贪心未保证联合航程最优。T3原缺口恢复面积仍比F4大，其距离误差和标准差也略低；F4的优势限于保留T1观测后的净收益与当前增量代价。",
        '- 原全量比较的非最优项继续保留：S1拍照点更多且覆盖率非最高；S2航程和照片数不占优；S3距离误差、标准差、航程和照片数均存在更优的可行基线。不将单一航程排名概括为全面优越。',
        '- 残余诊断只解释当前四相位、固定朝向和距离候选中的模型射线/FOV/朝向/安全/选择状态，不能证明任意视点空间不可恢复，也不能将模型遮挡判定直接等同于实桥物理遮挡。',
        '- S1距离及连续下界基于同源网格与近似占据符号，保证以模型及距离函数成立为前提。没有新增独立实飞、影像质量、真实GSD、病害识别、动态障碍、风扰或跟踪误差证据。反馈只验证一个实测上部结构场景，不作跨桥梁统计推断。',
        '- 仍需作者提供或绘制匹配当前框架的图1，并核对/填写CRediT、利益冲突与致谢的事实信息；这些事项未虚构补全。',
        '', '## 核验入口', '',
        '`feedback_complete.json`约束正式数值与代码哈希；`feedback_data_audit.json`核验ROI、候选、统一评价和全段数据；`feedback_manuscript_consistency.json`关联Word哈希及逐页签核；`figure_10.json`关联图10与来源。`交付完整性.json`汇总本次状态，`交付文件SHA256.csv`为当前正式清单。完整命令见本目录复现流程.md及各增量模块README。', '']
    (REP/'最终一致性检查.md').write_text('\n'.join(lines),encoding='utf-8')
    for old in ['正文一致性检查.json','正文逐页QA.json']:
        backup=WORK/('prior_'+old)
        if not backup.exists():shutil.copy2(QA/old,backup)
    save(QA/'正文一致性检查.json',{'status':'complete','current_audit':'feedback_manuscript_consistency.json',
        'source_docx':'01_最终论文/最终完善稿.docx','output_sha256':manuscript['output_sha256'],
        'page_count':manuscript['page_count'],'all_passed':manuscript['all_passed'],
        'scope':'Current feedback manuscript; supersedes the preceding 25-page manuscript audit.'})
    save(QA/'正文逐页QA.json',manuscript['visual_QA'])
    aggregate=load(QA/'figures_08_12_qa.json')
    aggregate['figures']=[figure if r['figure']==10 else r for r in aggregate['figures']]
    aggregate['feedback_increment']='Only Fig10 replaced and newly visually reviewed; hashes of Fig8/9/11/12 unchanged.'
    aggregate['visual_qa']='Current Fig10 reviewed at full-figure and detailed panel scales; other four figures retain prior reviewed bytes.'
    save(QA/'figures_08_12_qa.json',aggregate)
    for src,name in [(WORK/'before_file_hashes.json','feedback_baseline_file_hashes.json'),(WORK/'protected_source_hashes.json','feedback_protected_source_hashes.json')]:
        if src.exists():shutil.copy2(src,QA/name)
    for name in ['feedback_plot.py','feedback_delivery_check.py','feedback_delivery_notes.py']:
        src=WORK/name;dest=REP/name
        if src.exists() and src.resolve()!=dest.resolve():shutil.copy2(src,dest)
    print('Current delivery notes and audit links updated from complete artifacts.')
if __name__=='__main__':main()
