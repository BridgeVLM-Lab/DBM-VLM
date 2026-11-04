"""Validate the S1 feedback increment and preserve the unaffected study evidence."""
from pathlib import Path
import argparse, csv, hashlib, json
from PIL import Image

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
FINAL = ROOT/'2.AstraUltra_Final'
QA = FINAL/'04_复现与核验/核验'
WORK = ROOT/'work/feedback'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--finalize',action='store_true');args=parser.parse_args()
    baseline=QA/'feedback_baseline_file_hashes.json'
    protected=QA/'feedback_protected_source_hashes.json'
    if not baseline.exists():baseline=WORK/'before_file_hashes.json'
    if not protected.exists():protected=WORK/'protected_source_hashes.json'
    allowed={
        '01_最终论文/最终完善稿.docx',
        '02_最终实验数据/4.1_实验设置与评价方法/表2_航线评价指标定义.xlsx',
        '02_最终实验数据/4.3_观测任务驱动的航线自适应/表5_任务自适应实验结果.xlsx',
        '02_最终实验数据/4.3_观测任务驱动的航线自适应/核心数据/局部复检.csv',
        '02_最终实验数据/4.4_安全约束下的航线可执行性/表6_三类结构安全压力实验.xlsx',
        '03_最终图片/正文正式图/Fig10_Local_reinspection.png',
        '04_复现与核验/核验/交付完整性.json',
        '04_复现与核验/核验/交付文件SHA256.csv',
        '04_复现与核验/核验/正文一致性检查.json',
        '04_复现与核验/核验/正文逐页QA.json',
        '04_复现与核验/核验/figure_10.json',
        '04_复现与核验/核验/figures_08_12_qa.json',
    }
    differences=[];unchanged=0
    for name,old in read(baseline).items():
        key=name.replace('\\','/');p=FINAL/key
        actual=sha(p) if p.is_file() else None
        if old==actual:unchanged+=1
        else:differences.append({'file':key,'before':old,'after':actual,'allowed':key in allowed})
    protected_checks=[]
    for name,old in read(protected).items():
        p=ROOT/name
        protected_checks.append({'file':name,'unchanged':p.is_file() and sha(p)==old})
    checks={'unrelated_final_files_unchanged':all(x['allowed'] and x['after'] for x in differences),
        'original_code_documents_S2_S3_unchanged':all(x['unchanged'] for x in protected_checks)}
    raw_fingerprints=read(FINAL/'04_复现与核验/输入重建/原始点云文件指纹.json')
    raw_checks=[{'file':r['path'],'unchanged':(ROOT/r['path']).is_file() and sha(ROOT/r['path'])==r['sha256']} for r in raw_fingerprints]
    checks['seven_original_pointcloud_mesh_files_unchanged']=all(x['unchanged'] for x in raw_checks)
    docx=list((FINAL/'01_最终论文').glob('*.docx'))
    xlsx=list((FINAL/'02_最终实验数据').rglob('*.xlsx'))
    images=list((FINAL/'03_最终图片/正文正式图').glob('*.png'))
    checks.update({'one_final_docx':len(docx)==1,'seven_formal_workbooks':len(xlsx)==7,'five_formal_figures':len(images)==5})
    figures=[]
    for p in images:
        with Image.open(p) as im:dpi=im.info.get('dpi');size=im.size
        figures.append({'file':str(p.relative_to(FINAL)),'pixels':size,'dpi':dpi,'sha256':sha(p)})
    checks['figures_600_dpi']=all(x['dpi'] and all(abs(v-600)<.05 for v in x['dpi']) for x in figures)
    report={'scope':'S1 observation-feedback increment; prior unrelated experiments retained, not rerun',
        'checks':checks,'baseline_unchanged_file_count':unchanged,'changed_existing_files':differences,
        'protected_file_count':len(protected_checks),'protected_checks':protected_checks,
        'original_pointcloud_mesh_checks':raw_checks,
        'figures':figures,'docx_count':len(docx),'xlsx_count':len(xlsx),'formal_png_count':len(images)}
    if args.finalize:
        marker=read(QA/'feedback_complete.json')
        checks['complete_feedback_data_and_code_hashes']=marker['status']=='complete' and all(
            (FINAL/p).is_file() and sha(FINAL/p)==h for p,h in marker['files'].items())
        manuscript=read(QA/'feedback_manuscript_consistency.json')
        checks['manuscript_consistency']=manuscript['all_passed'] and manuscript['output_sha256']==sha(docx[0])
        visual=manuscript['visual_QA']
        checks['all_manuscript_pages_reviewed']=visual['docx_sha256']==sha(docx[0]) and len(visual['pages'])==manuscript['page_count'] and all(p['status']=='pass' for p in visual['pages'])
        figure=read(QA/'figure_10.json')
        checks['feedback_figure_reviewed']=figure['sha256']==sha(Path(figure['path'])) and figure['visual_review']=='passed'
        data_audit=read(QA/'feedback_data_audit.json')
        checks['independent_feedback_audit']=data_audit['status']=='pass' and data_audit['failure_count']==0
        table_dir=FINAL/'04_复现与核验/表格显示核验/观测反馈表5'
        table_audit=read(table_dir/'表5全值与范围保持核验.json')
        table_visual=read(table_dir/'视觉核验.json')
        checks['workbook_value_and_style_audit']=table_audit['status']=='pass' and table_audit['failure_count']==0 and sha(Path(table_audit['workbook']))==table_audit['xlsx_sha256']
        checks['workbook_display_audit']=table_visual['status']=='pass' and all(sha(Path(r['path']))==r['sha256'] for r in table_visual['workbooks']) and sha(table_dir/'表5全值与范围保持核验.json')==table_visual['full_value_check_sha256']
        report['page_count']=manuscript['page_count']
        report['feedback_marker']=marker
        report['audit_sources']=[str(p.relative_to(FINAL)) for p in [QA/'feedback_manuscript_consistency.json',QA/'feedback_data_audit.json',table_dir/'表5全值与范围保持核验.json',table_dir/'视觉核验.json']]
    report['passed']=all(checks.values())
    output=QA/'交付完整性.json' if args.finalize else WORK/'delivery_precheck.json'
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':report['passed'],'checks':checks,'changed_files':[x['file'] for x in differences]},ensure_ascii=False,indent=2))
    if args.finalize:
        assert report['passed'],'Do not publish a complete delivery: one or more audits failed'
        manifest=QA/'交付文件SHA256.csv'
        with manifest.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['relative_path','bytes','sha256'])
            for p in sorted(FINAL.rglob('*')):
                if not p.is_file() or p==manifest or any(x in {'work','__pycache__','.pytest_cache'} for x in p.relative_to(FINAL).parts):continue
                w.writerow([str(p.relative_to(FINAL)),p.stat().st_size,sha(p)])
    if not report['passed']:raise SystemExit(1)

if __name__=='__main__':main()
