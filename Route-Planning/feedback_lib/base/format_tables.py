from pathlib import Path
import json,pickle,sys,math,hashlib
import numpy as np,pandas as pd
import 执行实验 as ex
from 执行实验 import *
# Allow checkpoints from direct execution to be opened without executing experiments again.
sys.modules['__main__'].Scene=ex.Scene

NOTES=[
('实验类型','两份实桥重建点云上的离线几何规划测试，以及一份可控合成倾斜墩柱测试；不是实飞验证。'),
('覆盖率边界','C为统一针孔视场、可见面法向和离散遮挡检测下的面积加权规划覆盖估计；不是实际影像覆盖率，不证明三维重建精度。'),
('距离边界','梁底采用点云下包络双线性表面，距离网格间隔0.08 m；S2墩柱采用拟合轴线和定向矩形截面，非独立测量真值。S3使用已知解析真值评价，规划输入只使用含噪点云估计几何。'),
('墩柱有效范围','S2只评价自动识别的有效墩身片段；上下根部与盖梁接缝未纳入覆盖分母。完整点云保留在绘图数据中，不得将片段覆盖率写成整墩覆盖率。'),
('安全口径','d_safe=0.25 m，沿全部相邻航段以不大于0.08 m步长采样；另以0.04 m加密复核。采样检查不等于连续碰撞的数学证明，也不包括定位误差与动力学。'),
('成像口径','相机对角视场84°，分辨率5280×3956；以camera_target给定的期望视线评价，未使用程序中截断后的云台俯仰角。需另行验证真实机型向上拍摄的云台范围。'),
('参考离面距离','用户do=2 m；本文墩柱规划器固定增加0.45 m外扩，因此本文墩柱Ed参考2.45 m，其余方法参考2 m。表中数值不能解释为实测控制误差。'),
('程序边界','使用已有几何规划逻辑独立运行，取消研究副本的2000航点界面限制；未改写原软件。墩柱保留原有高度≤4.5 m为3层、否则4层规则。'),
('重复性','文档要求24个方法-场景组合，此处每组固定随机种子单次运行。未以单次运行构造置信区间、显著性或算法普遍最优结论。'),
('图中颜色','灰色为输入点云；橙色为巡检航线；青色为转场；红色为碰撞/不足净空段。所有航线和统计图均由保存的数据绘制。'),
('基线适配','M4–M7为基于核心机制的研究适配，保留简化边界；不声称复现原作者系统，也不使用原论文报告数值。'),
('软件图像','本材料无软件按钮、天空背景、调试面板、软件名称或软件界面截图。'),
('倾斜轴识别局限','当前识别代码将分层拟合轴与竖直先验加权。设计约20°的S3估计为约5.2°；图8同时保存设计真值与估计输入，不能据此宣称真实墩轴已准确识别。'),
('三因素任务与基线边界','所有方法的初始固定/候选采样间距取T1等效值。M6/M7的贪婪选择优化单次表面覆盖，会降低观测冗余；未证明最终影像前向70%/旁向50%逐对达标。不能把这些路线当成已完全满足相同多视任务的公平最优性证据。'),
]
METHOD_NOTES=[
['M1','工程固定模板','世界坐标主平面蛇形；竖直圆柱固定半径环绕，3/4固定层；采样间距等效T1','工程规则','无文献复现声明'],
['M2','Boustrophedon往复覆盖','梁底二维主参数域蛇形；墩柱周向×竖直高度域扫描；T1等效步距','经典覆盖规划','三维参数域适配，非原二维分解代码'],
['M3','OBB/PCA几何自适应','PCA方向单参考平面；竖直定向矩形外框逐层环绕','几何规则','不使用局部高度包络或真实倾斜轴'],
['M4','DPSO表面巡检适配','通用法向候选视点；24点顺序分块；离散交换序列粒子群优化块序，保留所有候选','10.1016/j.autcon.2017.04.013','20粒子，60迭代，固定种子；分块降低维数，非原系统完全复现'],
['M5','GA+A*桥梁巡检适配','相同通用候选；顺序交叉和逆序变异优化分块次序；0.4 m体素A*连接','10.1016/j.autcon.2020.103250','原LiDAR/BIM/缺陷先验改为点云与统一相机，不提供原文缺陷模型'],
['M6','Voronoi-FOV桥梁覆盖适配','参数面Voronoi分区与一次质心更新；可见面积贪婪选择；含转向代价的DPSO排序及通用A*','10.1016/j.engappai.2025.111253','简化CGN/GS-IPSO机制，不等同于原文全部自适应更新和约束'],
['M7','三维重建精细化规划适配','法向候选空间与双侧扩展；净空势场修正、可见面积贪婪选择、模拟退火排序与A*','10.1016/j.autcon.2025.106360','点云替代BIM；1200步模拟退火，温度3降至0.005；未实现原多角度云台扫描'],
['M8','本文完整几何规划','结构识别、梁底下包络、真实墩轴定向截面、随形覆盖、成像步距和外侧转场','作者已有规划实现','取消2000点界面上限；保留固定3/4环绕层数；安全判定以统一评价器为准'],
]

def dataframe(rows):return rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
def write_book(path,tabs,notes=None):
    wb=Workbook();wb.remove(wb.active)
    for name,data in tabs.items():
        df=dataframe(data);ws=wb.create_sheet(name[:31]);ws.sheet_view.showGridLines=False
        ws.append([str(c) for c in df.columns])
        for row in df.itertuples(index=False,name=None):
            clean=[]
            for v in row:
                if isinstance(v,np.generic):v=v.item()
                if isinstance(v,(list,tuple,dict,np.ndarray)):v=json.dumps(v,ensure_ascii=False)
                if isinstance(v,float) and not np.isfinite(v):v='缺失'
                clean.append(v)
            ws.append(clean)
        for c in ws[1]:c.font=Font(name='等线',size=10,bold=True,color='000000');c.fill=PatternFill('solid',fgColor='E9EEF2');c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True);c.border=Border(top=Side(style='thin',color='333333'),bottom=Side(style='thin',color='333333'))
        ws.row_dimensions[1].height=36
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.font=Font(name='等线' if isinstance(c.value,str) else 'Times New Roman',size=10,color='000000');c.alignment=Alignment(horizontal='right' if isinstance(c.value,(float,int)) else 'left',vertical='center',wrap_text=isinstance(c.value,str) and len(c.value)>32)
                if isinstance(c.value,float):c.number_format='0.000'
            maxlen=max((len(str(c.value)) for c in row if isinstance(c.value,str)),default=0)
            ws.row_dimensions[row[0].row].height=min(90,max(18,18*math.ceil(maxlen/48)))
        for j,col in enumerate(df.columns,1):
            texts=[str(col)]+[str(v) for v in df.iloc[:80,j-1] if isinstance(v,str)]
            n=max(len(s.encode('gb18030',errors='replace')) for s in texts)
            ws.column_dimensions[get_column_letter(j)].width=min(68,max(14,n+3))
        if len(df)>20:ws.freeze_panes='C2' if len(df.columns)>10 else 'A2';ws.auto_filter.ref=ws.dimensions
        ws.print_options.horizontalCentered=True;ws.sheet_properties.pageSetUpPr.fitToPage=True;ws.page_setup.orientation='landscape';ws.page_setup.paperSize=ws.PAPERSIZE_A4;ws.page_setup.fitToWidth=1;ws.page_setup.fitToHeight=0;ws.print_title_rows='1:1'
    if notes:
        ws=wb.create_sheet('说明与适用边界');ws.append(['项目','说明'])
        for key,value in notes:ws.append([key,value])
        ws.column_dimensions['A'].width=22;ws.column_dimensions['B'].width=110;ws.sheet_view.showGridLines=False
        for row in ws:
            for c in row:c.font=Font(name='等线',size=10,bold=c.row==1);c.alignment=Alignment(wrap_text=True,vertical='center')
            ws.row_dimensions[row[0].row].height=42 if row[0].row>1 else 22
    wb.save(path)
    return path

def route_frame(r,sid,label):
    q=r['q'];t=r['t'];roles=np.where(r['roles']=='inspection','巡检拍照','转场飞行')
    return pd.DataFrame({'场景':sid,'工况或方法':label,'航点序号':np.arange(len(q))+1,'X_m':q[:,0],'Y向上_m':q[:,1],'Z_m':q[:,2],'航点类型':roles,'目标X_m':t[:,0],'目标Y_m':t[:,1],'目标Z_m':t[:,2],'有效参考距离_m':r['ref']})
def surface_frame(sc,ev=None):
    p=sc.surf;df=pd.DataFrame({'X_m':p[:,0],'Y向上_m':p[:,1],'Z_m':p[:,2],'法向X':sc.normals[:,0],'法向Y':sc.normals[:,1],'法向Z':sc.normals[:,2],'单元面积_m2':sc.weights,'参数u_m':sc.uv[:,0],'参数v_m':sc.uv[:,1],'构件实例':sc.component+1})
    if ev is not None:df['覆盖次数']=ev['counts'];df['是否覆盖']=ev['counts']>0
    return df
def cloud_frame(sc):
    ix=np.linspace(0,len(sc.cloud)-1,min(18000,len(sc.cloud)),dtype=int);p=sc.cloud[ix]
    return pd.DataFrame({'样本行号':ix,'X_m':p[:,0],'Y向上_m':p[:,1],'Z_m':p[:,2]})
def geometry_frame(scenes):
    rows=[]
    for sid in NAMES:
        for i,p in enumerate(scenes[sid].piers):
            for k,v in p.items():rows.append({'场景':sid,'构件':i+1,'类别':'解析评价真值' if sid=='S3' else '点云拟合参考','参数':k,'数值':json.dumps(v,ensure_ascii=False)})
        if sid=='S3':
            for i,p in enumerate(scenes[sid].structure['pier_instances']):
                for k,v in p.items():rows.append({'场景':sid,'构件':i+1,'类别':'含噪点云估计输入','参数':k,'数值':json.dumps(v,ensure_ascii=False)})
    return pd.DataFrame(rows)
def waypoint_diagnostics(sc,r,e,label):
    df=route_frame(r,sc.sid,label);df['实际结构距离_m']=e['distance'];df['全场景净空_m']=e['clearance'];return df
def segment_frame(sc,r,e,label):
    q=r['q'];return pd.DataFrame({'场景':sc.sid,'工况或方法':label,'航段序号':np.arange(len(q)-1)+1,'起点X_m':q[:-1,0],'起点Y_m':q[:-1,1],'起点Z_m':q[:-1,2],'终点X_m':q[1:,0],'终点Y_m':q[1:,1],'终点Z_m':q[1:,2],'长度_m':e['segment_length'],'最小净空_m':e['segment_clearance'],'碰撞':e['segment_clearance']<=0,'净空不足':e['segment_clearance']<SAFE})

def configure3d(ax,sc,q=None):
    cloud=sc.cloud;plot=swapxyz(cloud)
    ids=np.linspace(0,len(plot)-1,min(13000,len(plot)),dtype=int);p=plot[ids]
    ax.scatter(p[:,0],p[:,1],p[:,2],s=.32,c='#75828B',alpha=.42,linewidths=0,rasterized=True)
    if q is not None:plot=np.vstack([plot,swapxyz(q)])
    lo,hi=np.percentile(plot,[.2,99.8],axis=0);extent=hi-lo;pad=np.maximum(extent*.04,.3);ax.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]),zlim=(lo[2]-pad[2],hi[2]+pad[2]));ax.set_box_aspect(np.maximum(extent,.8))
    ax.view_init(elev=-22 if sc.sid=='S1' else 15,azim=-54 if sc.sid=='S1' else -66)
    ax.set_axis_off()
def draw_route(ax,r,e=None):
    q=swapxyz(r['q']);segments=np.stack([q[:-1],q[1:]],axis=1);transition=(r['roles'][:-1]!='inspection')|(r['roles'][1:]!='inspection');colors=np.array(['#DC7B17']*len(segments));colors[transition]='#168B99'
    if e is not None:colors[e['segment_clearance']<SAFE]='#BE3647'
    ax.add_collection3d(Line3DCollection(segments,colors=colors,linewidths=.85));step=max(1,len(q)//70);ax.scatter(*q[::step].T,s=2.2,c='#DC7B17',depthshade=False)
def savefig(fig,path):
    fig.savefig(path,dpi=450,bbox_inches='tight',facecolor='white');plt.close(fig)
def draw_box(ax,ob):
    c=np.array(ob['center']);h=np.array(ob['size'])/2;v=np.array([c+np.array(s)*h for s in itertools.product((-1,1),repeat=3)]);edges=[]
    for i in range(8):
        for j in range(i+1,8):
            if sum(v[i]!=v[j])==1:edges.append(swapxyz(v[[i,j]]))
    ax.add_collection3d(Line3DCollection(edges,colors='#8C5990',linewidths=1.2))
def figure8(scenes,routes,results):
    fig=plt.figure(figsize=(8,7.6));gs=fig.add_gridspec(3,2,hspace=.02,wspace=.02)
    for i,sid in enumerate(NAMES):
        sc=scenes[sid];r=routes[(sid,'T1')]
        for j in range(2):
            ax=fig.add_subplot(gs[i,j],projection='3d');configure3d(ax,sc,r['q']);ax.text2D(.01,.97,f'({chr(97+i*2+j)}) '+NAMES[sid]+('：点云与几何' if j==0 else '：规划航线'),transform=ax.transAxes,fontsize=9,fontweight='bold')
            if j:draw_route(ax,r);ax.text2D(.02,.05,f"C={results[(sid,'T1')]['metrics'][METRICS[0]]:.2f}%  N={sum(r['roles']=='inspection')}",transform=ax.transAxes)
            if sid=='S3':
                g=sc.piers[0];a=swapxyz([g['bottom_center'],g['top_center']]);ax.plot(*a.T,'--',color='#46677A',lw=1.1)
                if j==0:
                    c=np.array(g['center']);basis=np.array([g['section_axis_vector'],g['section_cross_vector']]);half=np.array([g['section_axis_size'],g['section_cross_size']])/2;corners=np.array([[1,1],[1,-1],[-1,-1],[-1,1],[1,1]])*half;pts=swapxyz(c+corners@basis);ax.plot(*pts.T,color='#168B99',lw=1)
    fig.text(.5,.015,'灰色：点云   橙色：巡检航线   青色：转场   虚线：真实轴线；S3为可控测试场景',ha='center',fontsize=8)
    savefig(fig,OUT/SECTIONS[1]/'图8_三类典型结构航线规划结果.png')
def localroute(ax,sc,r,label,shared=True):
    uv=sc.local(sc.cloud);ix=np.linspace(0,len(uv)-1,min(6000,len(uv)),dtype=int);ax.scatter(*uv[ix].T,s=.15,color='#B2BCC3',alpha=.4,linewidths=0);p=sc.local(r['q']);ax.plot(*p.T,color='#DC7B17',lw=.45);ax.scatter(*p.T,s=.65,c='#B35F17',linewidths=0);ax.set_aspect('equal');ax.set(xlim=(-sc.L/2-1,sc.L/2+1),ylim=(-sc.W/2-1,sc.W/2+1));ax.set_xticks([]);ax.set_yticks([]);ax.set_title(label,fontsize=8,loc='left',pad=2)
def figure9(scenes,routes,taskdf):
    fig=plt.figure(figsize=(8.8,10));gs=fig.add_gridspec(4,3,height_ratios=[1,1,1,.82],hspace=.4,wspace=.6)
    for i,row in taskdf.iterrows():
        ax=fig.add_subplot(gs[i//3,i%3]);localroute(ax,scenes['S1'],routes[('S1',row['工况'])],f"{row['工况']}  d={row['离面距离_do_m']:.1f} m  前/旁={row['前向重叠率_rf_%']}/{row['旁向重叠率_rs_%']}%\nN={row['拍照航点数']}，C={row['覆盖率_C_%']:.1f}%")
    for j,(factor,response,xlab,ylab) in enumerate([('离面距离_do_m','GSD_mm每px','离面距离 / m','GSD / (mm/px)'),('前向重叠率_rf_%','拍照间距_sf_m','前向重叠率 / %','拍照间距 / m'),('旁向重叠率_rs_%','航带间距_ss_m','旁向重叠率 / %','航带间距 / m')]):
        ax=fig.add_subplot(gs[3,j]);g=taskdf.groupby(factor)[[response,'拍照航点数']].mean();ax.plot(g.index,g[response],'o-',color='#25728E',ms=3,lw=1);ax.set_xlabel(xlab);ax.set_ylabel('');ax2=ax.twinx();ax2.plot(g.index,g['拍照航点数'],'s--',color='#DC7B17',ms=3,lw=1);ax2.set_ylabel('');ax.set_title(f'({chr(98+j)}) 主效应\n'+ylab,fontsize=8,loc='left',color='#25728E');ax.tick_params(labelsize=7);ax2.tick_params(labelsize=7,labelcolor='#B86217');ax.set_xticks(g.index)
    fig.text(.5,.035,'(a) 同一梁底、同一比例的九组航线；下排蓝线为对应任务量，橙线为平均拍照航点数。',ha='center',fontsize=7.5)
    fig.text(.5,.012,'主效应为每水平三组响应的算术均值，未分离交互作用。',ha='center',fontsize=7.5)
    savefig(fig,OUT/SECTIONS[2]/'图9_九种任务工况航线自适应结果.png')
def figure10(scenes,routes,results):
    fig=plt.figure(figsize=(9,8.1));gs=fig.add_gridspec(3,3,hspace=.04,wspace=.01)
    for i,sid in enumerate(NAMES):
        sc=scenes['S1安全'] if sid=='S1' else scenes[sid]
        for j in range(3):
            key=(sid,f'A{j}');r=routes[key];e=results[key];ax=fig.add_subplot(gs[i,j],projection='3d');configure3d(ax,sc,r['q']);draw_route(ax,r,e)
            for ob in sc.obstacles:draw_box(ax,ob)
            if sid=='S1':
                c=swapxyz([sc.obstacles[0]['center']])[0]
                ax.set(xlim=(c[0]-3,c[0]+3),ylim=(c[1]-3,c[1]+3),zlim=(c[2]-3,c[2]+2.5));ax.set_box_aspect((6,6,5.5));ax.view_init(elev=12,azim=-58)
            ax.text2D(.01,.99,f'({chr(97+i*3+j)}) {sid} · A{j}',transform=ax.transAxes,fontweight='bold',fontsize=9)
            m=e['metrics'];ax.text2D(.01,.06,f"dmin={m[METRICS[3]]:.3f} m\n碰撞段={m['碰撞航段数']}，不足净空段={m['不安全航段数']}",transform=ax.transAxes,fontsize=7.5,bbox=dict(facecolor='white',alpha=.95,edgecolor='none',pad=2))
    fig.text(.5,.035,'列：无安全约束 / 仅航点安全 / 完整安全；红线：不足净空航段，青线：转场。',ha='center',fontsize=8)
    fig.text(.5,.013,'S1为可控障碍局部放大，S3为合成倾斜墩柱。安全阈值0.25 m。',ha='center',fontsize=8)
    savefig(fig,OUT/SECTIONS[3]/'图10_三类结构安全约束效果.png')
def normalize(df):
    n=df.copy();r=df.copy()
    for sid in NAMES:
        mask=df['结构'].str.startswith(sid)
        for j,col in enumerate(METRICS):
            v=df.loc[mask,col];large=j in (0,3);span=v.max()-v.min();n.loc[mask,col]=(.5 if span<1e-9 else (v-v.min())/span if large else (v.max()-v)/span);r.loc[mask,col]=v.round(6).rank(ascending=not large,method='min')
    return n,r
def figure11(df,norm):
    fig,axs=plt.subplots(1,3,figsize=(10,4.9));fig.subplots_adjust(left=.16,right=.94,bottom=.22,wspace=.22,top=.89)
    for ax,sid in zip(axs,NAMES):
        sub=df[df['结构'].str.startswith(sid)];ns=norm[norm['结构'].str.startswith(sid)];arr=ns[METRICS].to_numpy(float);im=ax.imshow(arr,aspect='auto',cmap='Blues',vmin=0,vmax=1)
        for i in range(8):
            for j in range(5):
                v=sub.iloc[i][METRICS[j]];ax.text(j,i,f'{v:.1f}' if j in(0,4) else f'{v:.3f}',ha='center',va='center',fontsize=6.5,color='white' if arr[i,j]>.64 else '#22333C')
        ax.set_yticks(range(8),METHODS if sid=='S1' else ['']*8,fontsize=7.5);ax.set_xticks(range(5),['C\n(%)','Ed\n(m)','σd\n(m)','dmin\n(m)','Lr\n(m)'],fontsize=7.5);ax.set_title(NAMES[sid],fontsize=9)
    cax=fig.add_axes([.955,.26,.012,.6]);fig.colorbar(im,cax=cax,label='逐指标归一化值（越深越优）');fig.text(.52,.06,'格内为原始值；每场景、每指标独立归一化；无综合总分。\nLr仅为辅助效率指标；M4–M7为文献机制适配，S3为可控测试。',ha='center',fontsize=8)
    savefig(fig,OUT/SECTIONS[4]/'图11_八种方法三类结构综合对比.png')
def coverage_extra(scenes,routes,results):
    fig,axs=plt.subplots(2,3,figsize=(9,5.8),gridspec_kw={'height_ratios':[1,1]},subplot_kw={});fig.subplots_adjust(wspace=.3,hspace=.3,bottom=.15)
    for i,sid in enumerate(NAMES):
        sc=scenes[sid];e=results[(sid,'T1')];uv=sc.uv
        for j in range(2):
            ax=axs[j,i];v=(e['counts']>0).astype(int) if j==0 else np.minimum(e['counts'],5)
            im=ax.scatter(*uv.T,c=v,cmap=ListedColormap(['#C96F68','#287C99']) if j==0 else 'Blues',s=3,marker='s',linewidths=0,vmin=0,vmax=1 if j==0 else 5);ax.set_xlabel('顺桥向 / m' if sid=='S1' else '周向展开 / m');ax.set_ylabel('横桥向 / m' if sid=='S1' else '沿墩轴 / m');ax.set_title(f'{NAMES[sid]} · '+('覆盖分布' if j==0 else '观测冗余'),fontsize=8)
    fig.text(.5,.045,'上：蓝色已覆盖 / 红色未覆盖；下：颜色由浅至深表示0至≥5次观测。\n观测次数反映规划冗余，不能直接作为实际前向或旁向影像重叠率。',ha='center',fontsize=8)
    savefig(fig,OUT/SECTIONS[1]/'补图_三类结构规划覆盖与观测冗余.png')

def export():
    with (ARCH/'完整结果.pkl').open('rb') as f:scenes,routes,results,std,tasks,safety,comparison=pickle.load(f)
    st=pd.DataFrame(std);ta=pd.DataFrame(tasks);sa=pd.DataFrame(safety).drop(columns=[METRICS[0]]);co=pd.DataFrame(comparison);norm,ranks=normalize(co)
    rows=[]
    for sid in NAMES:
        sc=scenes[sid];s=sc.structure;raw=sc.source
        dims=' × '.join(f'{v:.3f}' for v in s['oriented_size'])
        if sid=='S3':dims='设计轴长8.000；截面2.400×1.600；含噪估计几何另见图8绘图数据'
        if sid=='S2':dims='；'.join(f"墩{i+1}：{p['section_axis_size']:.3f}×{p['section_cross_size']:.3f}，有效轴长{p['height']:.3f}" for i,p in enumerate(sc.piers))
        rows.append({'场景':sid,'结构类别':NAMES[sid],'原始点数':raw['raw_count'],'结构分析抽样点数':raw['sample_count'],'主要尺寸_m':dims,'姿态或数量':f"桥轴方向{math.degrees(math.atan2(sc.axis[2],sc.axis[0])):.2f}°" if sid=='S1' else f"{len(sc.piers)}根；有效墩身片段" if sid=='S2' else f"倾角{math.degrees(math.acos(sc.piers[0]['vertical_axis'][1])):.2f}°",'标准离面距离_m':2.,'前向重叠率_%':70,'旁向重叠率_%':50,'数据性质':'实桥重建点云' if sid!='S3' else '可控合成点云'})
    write_book(OUT/SECTIONS[0]/'表1_实验场景与数据设置.xlsx',{'实验场景':rows,'统一参数':pd.DataFrame([['相机分辨率','5280×3956','px'],['对角视场角',84,'°'],['净空阈值',SAFE,'m'],['航段评价最大步长',STEP,'m'],['梁底距离参考网格',.08,'m'],['合成点云噪声标准差',.008,'m'],['随机种子',SEED,'—']],columns=['参数','值','单位'])},NOTES)
    metricrows=[['C','覆盖率','%','Σ已覆盖表面单元面积/Σ目标表面单元面积×100','越高越好','规划覆盖估计，含视场、法向、离散遮挡检验'],['Ed','平均离面误差','m','mean(|d_i−d_ref|)，仅巡检拍照航点','越低越好','墩柱按真实轴线—定向矩形边界；不按中心距离'],['σd','离面距离标准差','m','sqrt(mean((d_i−mean(d_i))²))','越低越好','总体标准差，非重复实验标准误'],['dmin','最小安全净空','m','min(全部航点及各航段离散采样到场景的有符号距离)','至少0.25 m','负数表示几何内部；S2含拟合盖梁和地面'],['Lr','总航线长度','m','Σ||p_(i+1)−p_i||','辅助效率指标','包括转场，不人为附加起飞、返航或安全入口点']]
    write_book(OUT/SECTIONS[0]/'表2_评价指标.xlsx',{'评价指标':pd.DataFrame(metricrows,columns=['符号','指标','单位','定义','优劣方向','统计边界'])},NOTES)
    write_book(OUT/SECTIONS[1]/'表3_三类结构标准工况规划性能.xlsx',{'标准工况':st[['场景']+METRICS],'辅助数据':st},NOTES)
    tabs={sid+'点云XYZ':cloud_frame(scenes[sid]) for sid in NAMES}
    tabs.update({sid+'表面覆盖':surface_frame(scenes[sid],results[(sid,'T1')]) for sid in NAMES})
    tabs['全部航点']=pd.concat([route_frame(routes[(sid,'T1')],sid,'T1') for sid in NAMES],ignore_index=True);tabs['航点距离诊断']=pd.concat([waypoint_diagnostics(scenes[sid],routes[(sid,'T1')],results[(sid,'T1')],'T1') for sid in NAMES],ignore_index=True);tabs['墩轴与截面']=geometry_frame(scenes)
    h=scenes['S1'];tabs['梁底包络']=pd.DataFrame(h.h,index=h.va,columns=h.ua).reset_index().rename(columns={'index':'横桥坐标_m'});tabs['原始来源']=pd.DataFrame([{'场景':sid,**scenes[sid].source} for sid in NAMES]);tabs['表3原始结果']=st
    write_book(OUT/SECTIONS[1]/'图8_绘图数据.xlsx',tabs,NOTES)
    write_book(OUT/SECTIONS[2]/'表4_九种观测任务工况设计.xlsx',{'九工况输入':ta.iloc[:,:5]},[('设计','L9(3³)正交表；三个因素每个水平出现三次，任意两因素九个水平组合各一次。')])
    write_book(OUT/SECTIONS[2]/'表5_九种任务工况定量结果.xlsx',{'任务响应':ta[['工况','任务名称','GSD_mm每px','拍照间距_sf_m','航带间距_ss_m','拍照航点数','覆盖率_C_%']]},NOTES+[('间距定义','sf/ss为相机模型给出的目标最大间距。端点对齐使实际间距可能更小；全部实际坐标在图9绘图数据中。')])
    effects=[]
    for factor in ['离面距离_do_m','前向重叠率_rf_%','旁向重叠率_rs_%']:
        g=ta.groupby(factor)[['GSD_mm每px','拍照间距_sf_m','航带间距_ss_m','拍照航点数','覆盖率_C_%']].mean().reset_index();g.insert(0,'因素',factor);g=g.rename(columns={factor:'水平'});effects.append(g)
    write_book(OUT/SECTIONS[2]/'图9_绘图数据.xlsx',{'九工况原始数据':ta,'主效应':pd.concat(effects,ignore_index=True),'航线XYZ':pd.concat([route_frame(routes[('S1',tid)],'S1',tid) for tid,*_ in TASKS],ignore_index=True),'梁底点云XYZ':cloud_frame(scenes['S1'])},NOTES)
    safetycols=['编号','结构','安全策略',METRICS[3],'碰撞航段数','不安全航点数',METRICS[4],'安全判定']
    write_book(OUT/SECTIONS[3]/'表6_九组安全约束定量结果.xlsx',{'九组安全结果':sa[safetycols],'完整诊断统计':sa},NOTES+[('压力测试','S1复制实桥点云参考场景，在标准航段中点添加0.45×1.30×0.45 m已知障碍。A0/A1/A2共用同一障碍；图中及数据中明确标记。'),('A2边界','梁底压力测试对副本采用局部下包络调整；墩柱A2直接使用已有完整规划。并非所有场景都必然出现安全差异。')])
    diag=[];segments=[]
    for sid in NAMES:
        sc=scenes['S1安全'] if sid=='S1' else scenes[sid]
        for a in range(3):
            key=(sid,f'A{a}');diag.append(waypoint_diagnostics(sc,routes[key],results[key],key[1]));segments.append(segment_frame(sc,routes[key],results[key],key[1]))
    tabs={'九组结果':sa,'九组航点净空':pd.concat(diag,ignore_index=True),'每航段净空':pd.concat(segments,ignore_index=True),'可控障碍':pd.DataFrame(scenes['S1安全'].obstacles),'墩轴与截面':geometry_frame(scenes)};tabs.update({sid+'点云XYZ':cloud_frame(scenes[sid]) for sid in NAMES})
    tabs['加密复核']=pd.DataFrame([{'场景':sid,'策略':f'A{a}','步长_m':.04,'加密最小净空_m':float(segment_diag(scenes['S1安全'] if sid=='S1' else scenes[sid],routes[(sid,f'A{a}')]['q'],.04)[1].min())} for sid in NAMES for a in range(3)])
    write_book(OUT/SECTIONS[3]/'图10_绘图数据.xlsx',tabs,NOTES)
    methodtable=pd.DataFrame(METHOD_NOTES,columns=['编号','名称','本次实现机制','文献DOI或来源','适配边界'])
    write_book(OUT/SECTIONS[4]/'表7_八种方法综合性能对比.xlsx',{'综合性能':co[['结构','方法']+METRICS],'方法实现与文献':methodtable,'辅助计数与参考距离':co},NOTES)
    tabs={'原始指标':co[['结构','方法']+METRICS],'归一化指标':norm[['结构','方法']+METRICS],'指标排名':ranks[['结构','方法']+METRICS],'全部方法航点XYZ':pd.concat([route_frame(routes[(sid,f'M{m}')],sid,f'M{m}') for sid in NAMES for m in range(1,9)],ignore_index=True),'全部方法航段净空':pd.concat([segment_frame(scenes[sid],routes[(sid,f'M{m}')],results[(sid,f'M{m}')],f'M{m}') for sid in NAMES for m in range(1,9)],ignore_index=True)}
    write_book(OUT/SECTIONS[4]/'图11_绘图数据.xlsx',tabs,NOTES+[('归一化','各场景各指标独立min-max。C、dmin向上；Ed、σd、Lr向下。全相同时记0.5。只用于颜色，不构建综合总分。'),('排名','对计算值取六位小数后排名，并列取最小名次，避免浮点尾差制造优劣。')])
    figure8(scenes,routes,results);figure9(scenes,routes,ta);figure10(scenes,routes,results);figure11(co,norm);coverage_extra(scenes,routes,results)
    # Machine-verifiable readback and representative worksheet previews outside final materials.
    qa=[]
    for p in OUT.rglob('*.xlsx'):
        wb=load_workbook(p,read_only=True,data_only=True);count=0
        for ws in wb:
            values=list(ws.iter_rows(min_row=1,max_row=min(9,ws.max_row),values_only=True));count+=ws.max_row-1
            fig,ax=plt.subplots(figsize=(min(22,max(7,ws.max_column*1.5)),max(2.5,len(values)*.40)));ax.axis('off')
            shown=[[str(x)[:65] if x is not None else '' for x in row[:12]] for row in values]
            table=ax.table(cellText=shown[1:],colLabels=shown[0],loc='center',cellLoc='left');table.auto_set_font_size(False);table.set_fontsize(7);table.scale(1,1.8);ax.set_title(p.stem+' / '+ws.title,fontsize=9)
            fig.savefig(ARCH/(p.stem+'_'+ws.title+'_预览.png'),dpi=110,bbox_inches='tight');plt.close(fig)
        qa.append({'文件':str(p.relative_to(OUT)),'工作表数':len(wb.sheetnames),'数据行数':count,'可读取':True});wb.close()
    assert len(co)==24 and len(sa)==9 and len(ta)==9 and len(st)==3
    for f1,f2 in itertools.combinations(ta.columns[2:5],2):assert len(ta.groupby([f1,f2]))==9
    for sid in NAMES:
        a=st[st['场景'].str.startswith(sid)][METRICS].to_numpy();b=co[(co['结构'].str.startswith(sid))&(co['方法'].str.startswith('M8'))][METRICS].to_numpy();assert np.allclose(a,b)
    dump(ARCH/'图表与数据核验.json',{'文件':qa,'标准任务安全方法数量':[3,9,9,24],'核心图数':4,'补图数':1,'表数':7,'绘图数据工作簿数':4,'正交性':True,'标准工况跨表一致':True,'安全阈值':SAFE})
    dump(ARCH/'最终数值摘要.json',{'标准':std,'任务':tasks,'安全':safety,'对比':comparison})
    print('EXPORTED',len(list(OUT.rglob('*.*'))),'FILES',flush=True)

if __name__=='__main__':export()
