"""Read-only exhaustive value checks plus unchanged-tab/workbook checks."""
from pathlib import Path
from itertools import zip_longest
from zipfile import ZipFile
import hashlib,json,math
from lxml import etree
from openpyxl import load_workbook

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
WORK=ROOT/'work/feedback_table5'; FINAL=ROOT/'2.AstraUltra_Final'
QA=FINAL/'04_复现与核验/表格显示核验/观测反馈表5'
manifest=json.loads((WORK/'table5_manifest.json').read_text(encoding='utf-8'))
file=Path(manifest['target']);book=load_workbook(file,read_only=True,data_only=False)
original=load_workbook(WORK/'table5_before.xlsx',read_only=True,data_only=False)
failures=[];failure_count=0;checked_cells=0;style_checks=0;records=[]
def fail(data):
    global failure_count
    failure_count+=1
    if len(failures)<30:failures.append(data)
def equal(a,b):
    if isinstance(a,(float,int)) and not isinstance(a,bool) and isinstance(b,(float,int)) and not isinstance(b,bool):
        return a==b if isinstance(b,int) else math.isclose(a,b,rel_tol=1e-13,abs_tol=1e-15)
    return a==b or (a is None and b=='')
if book.sheetnames!=[s['name'] for s in manifest['sheets']]:fail({'sheet_names':book.sheetnames})
for spec in manifest['sheets']:
    name=spec['name'];sheet=book[name];count=0;max_difference=0.
    old_values=iter(original[name].iter_rows()) if spec.get('preserved') else None
    for row_id,(actual,wanted) in enumerate(zip_longest(sheet.iter_rows(),spec['values']),1):
        if actual is None or wanted is None:fail({'sheet':name,'row':row_id,'error':'row count mismatch'});continue
        old=next(old_values) if old_values else None
        for col_id,(cell,target) in enumerate(zip_longest(actual,wanted),1):
            checked_cells+=1;count+=1;value=cell.value if cell is not None else None
            if not equal(value,target):fail({'sheet':name,'row':row_id,'column':col_id,'actual':value,'expected':target})
            if isinstance(value,(int,float)) and not isinstance(value,bool) and isinstance(target,(int,float)) and not isinstance(target,bool):max_difference=max(max_difference,abs(value-target))
            if old:
                prior=old[col_id-1]
                if not equal(value,prior.value):fail({'sheet':name,'row':row_id,'column':col_id,'error':'unrelated value changed'})
                for attr in ['font','fill','border','alignment','number_format','protection']:
                    style_checks+=1
                    if getattr(cell,attr)!=getattr(prior,attr):fail({'sheet':name,'row':row_id,'column':col_id,'error':'unrelated style changed','attribute':attr})
    records.append({'sheet':name,'data_rows':len(spec['values'])-1,'columns':len(spec['values'][0]),'cells_checked':count,'maximum_numeric_difference':max_difference})
book.close();original.close()
ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with ZipFile(file) as current,ZipFile(WORK/'table5_before.xlsx') as old:
    for number,name in enumerate(manifest['unchanged_sheets'],1):
        pair=[etree.fromstring(z.read(f'xl/worksheets/sheet{number}.xml')) for z in [old,current]]
        for xpath in ['./s:sheetViews/s:sheetView','./s:sheetViews/s:sheetView/s:pane','./s:cols/s:col','./s:sheetData/s:row']:
            attrs=[]
            for xml in pair:
                attrs.append([{k:v for k,v in n.attrib.items() if k not in ['s','style','spans']} for n in xml.xpath(xpath,namespaces=ns)])
            if attrs[0]!=attrs[1]:fail({'sheet':name,'error':'unrelated row/column/view layout changed','xpath':xpath})
sources=json.loads((WORK/'table5_sources.json').read_text(encoding='utf-8'))
for relative,digest in sources.items():
    if hashlib.sha256((FINAL/relative).read_bytes()).hexdigest()!=digest:fail({'source_changed_since_manifest':relative})
baseline=json.loads((ROOT/'work/feedback/before_file_hashes.json').read_text(encoding='utf-8'))
untouched=0;other_books=0
cross_changes=json.loads((QA/'编号交叉文字修订.json').read_text(encoding='utf-8'))
cross_books={x['workbook'] for x in cross_changes}
cross_checked_cells=0;cross_style_checks=0
for number in [2,6]:
    target=next(FINAL.glob(f'02_最终实验数据/**/表{number}_*.xlsx'))
    before=WORK/f'table{number}_before.xlsx'
    old=load_workbook(before,read_only=True,data_only=False);current=load_workbook(target,read_only=True,data_only=False)
    wanted={(r['sheet'],r['cell']):r for r in cross_changes if r['workbook']==target.name}
    if old.sheetnames!=current.sheetnames:fail({'workbook':target.name,'error':'unexpected sheet change'})
    for name in old.sheetnames:
        for a,b in zip_longest(old[name].iter_rows(),current[name].iter_rows()):
            if a is None or b is None:fail({'workbook':target.name,'sheet':name,'error':'unexpected row count change'});continue
            for prior,new in zip_longest(a,b):
                cross_checked_cells+=1
                if prior is None or new is None:fail({'workbook':target.name,'sheet':name,'error':'unexpected column count change'});continue
                change=wanted.get((name,prior.coordinate));expected=change['value'] if change else prior.value
                if change and prior.value!=change['old']:fail({'workbook':target.name,'sheet':name,'cell':prior.coordinate,'error':'before text mismatch'})
                if not equal(new.value,expected):fail({'workbook':target.name,'sheet':name,'cell':prior.coordinate,'old':prior.value,'new':new.value,'expected':expected})
                for attr in ['font','fill','border','alignment','number_format','protection']:
                    cross_style_checks+=1
                    if getattr(prior,attr)!=getattr(new,attr):fail({'workbook':target.name,'sheet':name,'cell':prior.coordinate,'error':'unexpected cell style change','attribute':attr})
    old.close();current.close()
    with ZipFile(before) as prior,ZipFile(target) as current:
        for i in range(1,4 if number==2 else 7):
            pair=[etree.fromstring(z.read(f'xl/worksheets/sheet{i}.xml')) for z in [prior,current]]
            for xpath in ['./s:sheetViews/s:sheetView','./s:sheetViews/s:sheetView/s:pane','./s:cols/s:col','./s:sheetData/s:row']:
                attrs=[]
                for xml in pair:
                    attrs.append([{k:v for k,v in node.attrib.items() if k not in ['s','style','spans'] and not(number==6 and i==6 and xpath.endswith('s:row') and node.get('r')=='5' and k in ['ht','customHeight'])} for node in xml.xpath(xpath,namespaces=ns)])
                if attrs[0]!=attrs[1]:fail({'workbook':target.name,'sheet_index':i,'error':'unexpected row/column/view layout change','xpath':xpath})
for relative,digest in baseline.items():
    if not relative.startswith('02_最终实验数据'):continue
    path=FINAL/relative
    if path==file or path.name in cross_books or (path.name=='局部复检.csv' and '4.3_' in relative):continue
    untouched+=1
    if path.suffix=='.xlsx':other_books+=1
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:fail({'unrelated_formal_data_changed':relative})
result={'status':'pass' if failure_count==0 else 'failed','workbook':str(file),'checked_cells':checked_cells,'failure_count':failure_count,'failures':failures,
    'unchanged_cell_style_checks':style_checks,'cross_reference_text_changes':cross_changes,'cross_reference_cells_checked':cross_checked_cells,'cross_reference_cell_style_checks':cross_style_checks,'unchanged_formal_data_files':untouched,'unchanged_other_workbooks':other_books,'source_files_verified':len(sources),'worksheets':records,'xlsx_sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
QA.mkdir(parents=True,exist_ok=True);(QA/'表5全值与范围保持核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
(QA/'表5来源指纹.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['worksheets','workbook','xlsx_sha256']},ensure_ascii=False))
if failure_count:raise SystemExit(1)
