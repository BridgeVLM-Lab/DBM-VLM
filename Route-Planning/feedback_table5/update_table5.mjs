import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
process.on('uncaughtException',error=>{console.error(error.name+': '+error.message);process.exit(1);});
const bundledRequire=createRequire('C:/Users/24399/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/package.json');
const {SpreadsheetFile,FileBlob,Workbook}=bundledRequire('@oai/artifact-tool');
const here=path.dirname(fileURLToPath(import.meta.url));
let project=here;
while(true){try{await fs.access(path.join(project,'2.AstraUltra_Final'));break;}catch{const next=path.dirname(project);if(next===project)throw Error('Project root not found');project=next;}}
const source=path.join(project,'work/feedback_table5/table5_before.xlsx');
const imported=await SpreadsheetFile.importXlsx(await FileBlob.load(source));
if(process.argv.includes('--export-help')){console.log(JSON.stringify(imported.help('SpreadsheetFile.exportXlsx',{include:'index,examples,notes'})));process.exit(0);}
const crossrefs=[
  {number:2,folder:'4.1_实验设置与评价方法',file:'表2_航线评价指标定义.xlsx',edits:[
    {sheet:'指标定义',cell:'D2',old:'指定表面和ROI内有效观测单元的面积加权比例；P3不使用面域覆盖率。',value:'指定表面和ROI内有效观测单元的面积加权比例；P1不使用面域覆盖率。'},
    {sheet:'补充诊断量',cell:'C5',old:'P3有效观测目标数/目标总数×100。',value:'P1有效观测目标数/目标总数×100。'}]},
  {number:6,folder:'4.4_安全约束下的航线可执行性',file:'表6_三类结构安全压力实验.xlsx',edits:[
    {sheet:'说明与来源',cell:'B5',append:'\n41条历史全路线审计中的P1–P5为legacy编号；\n现正文P1/P2/P3对应legacy_P3/P4/P5。'}]}
];
async function crossrefWork(previewOnly=false){
  const qaDir=path.join(project,'2.AstraUltra_Final/04_复现与核验/表格显示核验/观测反馈表5');
  await fs.mkdir(qaDir,{recursive:true});const changes=[];
  for(const spec of crossrefs){
    const book=await SpreadsheetFile.importXlsx(await FileBlob.load(path.join(project,`work/feedback_table5/table${spec.number}_before.xlsx`)));
    for(const edit of spec.edits){
      const sheet=book.worksheets.getItem(edit.sheet),range=sheet.getRange(edit.cell),old=range.values[0][0];
      if(edit.old&&old!==edit.old)throw Error('Cross-reference source differs '+spec.file+' '+edit.cell);
      const value=edit.append?old+edit.append:edit.value;
      if(!previewOnly){
        range.values=[[value]];
        if(edit.append){
          const lines=value.split('\n').reduce((n,line)=>n+Math.ceil([...line].reduce((a,ch)=>a+(ch.codePointAt(0)>255?1.9:1),0)/61),0);
          sheet.getRange('A5:B5').format.rowHeight=lines*17+9;
        }
        changes.push({workbook:spec.file,sheet:edit.sheet,cell:edit.cell,old,value,rowHeightAdjusted:edit.append?5:null});
      }
      const last=spec.number===6?'B6':edit.sheet==='指标定义'?'D7':'C8';
      const png=await book.render({sheetName:edit.sheet,range:`A1:${last}`,format:'png',scale:1.3});
      await fs.writeFile(path.join(previewOnly?path.join(project,'work/feedback_table5'):qaDir,`${previewOnly?'before_':''}表${spec.number}_${edit.sheet}.png`),new Uint8Array(await png.arrayBuffer()));
    }
    if(!previewOnly){
      const target=path.join(project,'2.AstraUltra_Final/02_最终实验数据',spec.folder,spec.file);
      const out=await SpreadsheetFile.exportXlsx(book);await out.save(target);
      try{await fs.rename(target+'.inspect.ndjson',path.join(qaDir,spec.file+'.inspect.ndjson'));}catch(e){if(e.code!=='ENOENT')throw e;}
      console.log('CROSSREF',spec.file,spec.edits.length);
    }
  }
  if(!previewOnly)await fs.writeFile(path.join(qaDir,'编号交叉文字修订.json'),JSON.stringify(changes,null,2));
}
if(process.argv.includes('--inspect-crossrefs')){await crossrefWork(true);process.exit(0);}
if(process.argv.includes('--crossrefs-only')){await crossrefWork();process.exit(0);}
if(process.argv.includes('--inspect')){
  console.log((await imported.inspect({kind:'sheet',include:'id,name',maxChars:3000})).ndjson);
  for(const sheetName of ['整体检查','五类局部复检','说明与来源']){
    const png=await imported.render({sheetName,range:'A1:H7',format:'png',scale:1.3});
    await fs.writeFile(path.join(here,'before_'+sheetName+'.png'),new Uint8Array(await png.arrayBuffer()));
  }
  process.exit(0);
}
const work=path.join(project,'work/feedback_table5');
const manifest=JSON.parse(await fs.readFile(path.join(work,'table5_manifest.json'),'utf8'));
const qa=path.join(project,'2.AstraUltra_Final/04_复现与核验/表格显示核验/观测反馈表5');
await fs.mkdir(qa,{recursive:true});
if(process.argv.includes('--extra-previews')){
  const current=await SpreadsheetFile.importXlsx(await FileBlob.load(manifest.target));
  const raw=manifest.sheets.find(s=>s.name==='feedback_cell_raw').values;
  const ranges=[['ROI与目标定义','A9:E16','ROI与目标定义_末行.png']];
  for(const [key,left,right] of [['F1_residual_reason','O','X'],['F4_residual_reason','AQ','AY']]){
    const index=raw[0].indexOf(key),row=raw.findIndex((r,i)=>i>0&&r[index]);
    if(row<1)throw Error('Expected residual sample not found: '+key);
    ranges.push(['feedback_cell_raw',`${left}${row+1}:${right}${row+3}`,key+'_非空示例.png']);
  }
  for(const [sheetName,range,name] of ranges){
    const png=await current.render({sheetName,range,format:'png',scale:1.3});
    await fs.writeFile(path.join(qa,name),new Uint8Array(await png.arrayBuffer()));
  }
  console.log('EXTRA_PREVIEWS',ranges.length);process.exit(0);
}
const wb=Workbook.create();
function col(z){let s='',v=z+1;while(v){s=String.fromCharCode(65+(v-1)%26)+s;v=Math.floor((v-1)/26);}return s;}
const review=[];
for(const spec of manifest.sheets){
  const values=spec.values,rows=values.length,cols=values[0].length;
  if(!rows||!cols||values.some(r=>r.length!==cols))throw Error('Ragged table '+spec.name);
  const sheet=wb.worksheets.add(spec.name);sheet.showGridLines=false;
  const full=sheet.getRangeByIndexes(0,0,rows,cols);full.values=values;
  full.format.font={name:'Microsoft YaHei',size:10,color:'#202124'};
  full.format.verticalAlignment='center';full.format.columnWidth=17;full.format.rowHeight=25;full.format.wrapText=true;
  const widths=[];
  for(let c=0;c<cols;c++){
    const header=String(values[0][c]),data=values.slice(1).map(r=>r[c]);
    const numeric=data.filter(v=>v!==null).every(v=>typeof v==='number');
    let width=numeric?19:22;
    if(/SHA|sha256/i.test(header))width=64;
    else if(/定义|内容|来源说明|模型范围|失败原因|不可行原因|原生连接诊断/.test(header))width=64;
    else if(/任务名称|来源|坐标约定|尺寸|目标结构|参数/.test(header))width=31;
    else if(/^场景$|^方法$|^工况$|^策略$|^任务$|^单位$|^符号$/.test(header))width=12;
    if(header==='center')width=45;
    if(!spec.preserved){
      if(/reason|members|cell_ids|message|definition|source|selection|说明|原因/.test(header))width=66;
      else if(header.length>24)width=28;
      else if(/^(case|surface|roi_id|legacy_case|surface_name)$/.test(header))width=19;
    }
    widths.push(width);sheet.getRangeByIndexes(0,c,rows,1).format.columnWidth=width;
    if(rows<=1)continue;
    const range=sheet.getRangeByIndexes(1,c,rows-1,1);
    if(numeric){
      const integer=data.filter(v=>v!==null).every(Number.isInteger)&&(/点数|航点|Nw|单元数|段数|转场点|目标数|次数$|计数原始|^n$|^seed$|种子|^point_id$|^segment_id$|不同路线数|^trials$|^successful$|^n_points$|^photos$|^component$/.test(header)||(!spec.preserved&&/count|cells|^N_|Nw|photos|points|segments|_id$|raw_las_index|seed|phase_index|rank/.test(header)));
      const parameter=/^(rf_percent|rs_percent|surface_id|region_id|ring_id|component_id)$/.test(header);
      range.setNumberFormat(integer||parameter?'0':(/_%$|percent$/.test(header)?'0.000':'0.000000'));
      range.format.horizontalAlignment='right';
      for(let r=1;r<rows;r++)if(typeof values[r][c]==='number'&&Math.abs(values[r][c])>0&&Math.abs(values[r][c])<1e-6)sheet.getRangeByIndexes(r,c,1,1).setNumberFormat('0.000E+00');
    }else range.format.horizontalAlignment='left';
    if(spec.name==='自动反馈复检'&&c>=2)range.setNumberFormat([3,6,9].includes(c)?'0':'0.000');
  }
  const head=sheet.getRangeByIndexes(0,0,1,cols);head.format.font.bold=true;head.format.font.color='#172B4D';head.format.fill='#EAF0F6';head.format.horizontalAlignment='center';head.format.rowHeight=65;
  head.format.borders={top:{style:'thin',color:'#52657A'},bottom:{style:'thin',color:'#52657A'}};
  sheet.getRangeByIndexes(rows-1,0,1,cols).format.borders={bottom:{style:'thin',color:'#52657A'}};
  for(let r=1;r<rows;r++){
    let lines=1;
    for(let c=0;c<cols;c++)if(typeof values[r][c]==='string')lines=Math.max(lines,values[r][c].split('\n').reduce((sum,line)=>sum+Math.max(1,Math.ceil([...line].reduce((n,ch)=>n+(ch.codePointAt(0)>255?1.9:1),0)/(widths[c]-3))),0));
    if(lines>1)sheet.getRangeByIndexes(r,0,1,cols).format.rowHeight=Math.min(390,lines*17+9);
  }
  if(rows>15)sheet.freezePanes.freezeRows(1);
  if(cols>9)sheet.freezePanes.freezeColumns(values[0][0]==='场景'?2:1);
  const check=await wb.inspect({kind:'table',range:`'${spec.name}'!A1:${col(Math.min(cols,7)-1)}${Math.min(rows,7)}`,include:'values,formulas',tableMaxRows:7,tableMaxCols:7,maxChars:1500});
  review.push({sheet:spec.name,rows:rows-1,columns:cols,inspection:check.ndjson});
  // Unchanged tabs were rendered and inspected at baseline. Avoid redundant QA renders.
  if(!spec.preserved&&!process.argv.includes('--reuse-previews'))for(let start=0;start<cols;start+=7){
    const end=Math.min(cols-1,start+6),height=spec.name==='说明与来源'?rows:Math.min(rows,9);
    const png=await wb.render({sheetName:spec.name,range:`${col(start)}1:${col(end)}${height}`,format:'png',scale:1.3});
    await fs.writeFile(path.join(qa,`${spec.name}_${col(start)}-${col(end)}.png`),new Uint8Array(await png.arrayBuffer()));
  }
  console.log('PREPARED',spec.name,rows-1,cols);
}
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:30},maxChars:1600,summary:'formula error scan'});
review.push({errors:errors.ndjson});
// Export's optional inspect sidecar otherwise tries to stringify over two
// million styled cells and exceeds V8's string limit. Bound only that sidecar
// through the public inspect method; above inspections and the independent
// post-export full-cell verifier retain the complete validation scope.
const inspectOriginal=wb.inspect;
wb.inspect=async()=>inspectOriginal.call(wb,{kind:'table',range:"'自动反馈复检'!A1:J5",include:'values,formulas',tableMaxRows:5,tableMaxCols:10,maxChars:8000});
let out;
try{out=await SpreadsheetFile.exportXlsx(wb);}finally{wb.inspect=inspectOriginal;}
await out.save(manifest.target);
try{await fs.rename(manifest.target+'.inspect.ndjson',path.join(qa,path.basename(manifest.target)+'.inspect.ndjson'));}catch(e){if(e.code!=='ENOENT')throw e;}
await fs.writeFile(path.join(qa,'artifact_inspection.json'),JSON.stringify(review,null,2));
console.log('EXPORTED',manifest.target);
await crossrefWork();
