"""Figure 10: S1 feedback experiment, plotted only from saved numerical data."""
from pathlib import Path
import os, json, hashlib
ROOT = next(p for p in Path(__file__).resolve().parents if (p/'2.AstraUltra_Final').is_dir())
FINAL = ROOT / '2.AstraUltra_Final'
DATA = FINAL / '02_最终实验数据/4.3_观测任务驱动的航线自适应/核心数据'
WORK = ROOT / 'work/feedback'
os.environ.setdefault('MPLCONFIGDIR', str(WORK/'matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

BLUE='#276B9A'; OBSERVED='#BFD7E8'; RED='#BF334C'; ORANGE='#D97D1B'
CYAN='#148D9B'; PURPLE='#8657A4'; GRAY='#A9B1B8'; GREEN='#438765'
SURFACES=['Deck','Right side','Soffit','Left side']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.4,
    'axes.titlesize':8.3,'axes.labelsize':7.1,'xtick.labelsize':6.5,
    'ytick.labelsize':6.5,'axes.linewidth':.65,'axes.spines.top':False,
    'axes.spines.right':False,'legend.frameon':False,'legend.fontsize':6.5,
    'figure.facecolor':'white','savefig.facecolor':'white',
    'mathtext.fontset':'dejavusans','pdf.fonttype':42})

def project(q):
    q=np.asarray(q)[...,[0,2,1]]; el,az=np.deg2rad([22,-52])
    return np.stack([q@[-np.sin(az),np.cos(az),0],
        q@[-np.sin(el)*np.cos(az),-np.sin(el)*np.sin(az),np.cos(el)]],-1)

def title(ax,s):
    ax.set_title(s,loc='left',fontweight='bold',pad=6)

def binary_map(ax,cells,count,title_text):
    x=cells['unfold_u'].to_numpy(); y=cells['unfold_v'].to_numpy()
    good=np.asarray(count)>0
    ax.scatter(x[good],y[good],s=1.3,c=OBSERVED,marker='s',linewidths=0,rasterized=True)
    ax.scatter(x[~good],y[~good],s=5.0,c=RED,marker='s',linewidths=0,rasterized=True,zorder=3)
    for face in range(4):
        yy=y[cells['surface_id']==face];lo,hi=yy.min(),yy.max()
        if face:ax.axhline(lo-.25,color=GRAY,lw=.4,ls=':')
        ax.text(.99,(lo+hi)/2,SURFACES[face],transform=ax.get_yaxis_transform(),
            ha='right',va='center',fontsize=6.4,
            bbox={'facecolor':'white','edgecolor':'none','alpha':.9,'pad':.5})
    ax.set_xlim(x.min()-.5,x.max()+.5);ax.set_ylim(y.min()-.8,y.max()+.8)
    ax.set_xlabel('Bridge-axis coordinate (m)');ax.set_ylabel('Unfolded surface coordinate (m)')
    ax.xaxis.set_major_locator(MaxNLocator(5));ax.yaxis.set_major_locator(MaxNLocator(5))
    title(ax,title_text)

def roi_panel(ax,cells,rois,route,faces,title_text,geom):
    # The plotted ROI is the original gap-cell set; boxes only show its bounds.
    selected=cells['surface_id'].isin(faces)
    c=cells[selected].copy();shift={};offset=0
    for face in faces:
        vals=c.loc[c.surface_id==face,'v'];shift[face]=offset-vals.min()
        offset+=vals.max()-vals.min()+1.0
    yy=c.v.to_numpy()+np.array([shift[int(f)] for f in c.surface_id])
    ax.scatter(c.u,yy,s=.48,color=OBSERVED,marker='s',linewidths=0,rasterized=True)
    gap=c.T1_count.to_numpy()==0
    ax.scatter(c.u.to_numpy()[gap],yy[gap],s=5,color=RED,marker='s',linewidths=0,zorder=4)
    for _,r in rois.iterrows():
        f=int(r.surface_id)
        if f not in faces:continue
        ax.add_patch(Rectangle((r.u_min,r.v_min+shift[f]),
            max(r.u_max-r.u_min,.25),max(r.v_max-r.v_min,.25),
            fill=False,edgecolor=PURPLE,lw=.55,zorder=5))
    q=np.asarray(route['q']);t=np.asarray(route['t']);roles=np.asarray(route['roles'])
    sf=np.asarray(route['surface_id']);rid=np.asarray(route['region_id'])
    axis=np.asarray(geom['axis']);cross=np.asarray(geom['cross']);origin=np.asarray(geom['origin'])
    bounds=np.asarray(geom['surface_bounds'])
    # Exact projection of camera XYZ into the same per-face parameter coordinates.
    uu=(q-origin)@axis; vv=np.zeros(len(q))
    vv[sf==0]=((q-origin)@cross)[sf==0]-bounds[0,1,0]
    vv[sf==2]=bounds[2,1,1]-((q-origin)@cross)[sf==2]
    yy_level=q[:,1]+geom.get('side_detrend_slope',.03513)*uu
    vv[sf==1]=bounds[1,1,1]-yy_level[sf==1]
    vv[sf==3]=yy_level[sf==3]-bounds[3,1,0]
    for f in faces:
        p=(roles=='inspection')&(sf==f)
        ax.scatter(uu[p],vv[p]+shift[f],s=3.0,color=ORANGE,linewidths=0,zorder=6)
        edges=p[:-1]&p[1:]&(rid[:-1]==rid[1:])
        xy=np.column_stack([uu,vv+shift[f]])
        if edges.any():ax.add_collection(LineCollection(np.stack([xy[:-1],xy[1:]],1)[edges],colors=ORANGE,linewidths=.55,zorder=5))
    ax.set_xlabel('Bridge-axis coordinate (m)')
    ax.set_ylabel('Surface coordinate (m)')
    ax.xaxis.set_major_locator(MaxNLocator(4));ax.yaxis.set_major_locator(MaxNLocator(4))
    title(ax,title_text)
    if len(faces)>1:
        for f in faces:
            vals=c.loc[c.surface_id==f,'v']+shift[f]
            ax.text(.985,float(vals.mean()),SURFACES[f],transform=ax.get_yaxis_transform(),
                ha='right',va='center',fontsize=6.2,bbox={'fc':'white','ec':'none','alpha':.85,'pad':.3})

def route_panel(ax,scene,cells,route):
    cloud=scene['cloud'];cloud=cloud[np.linspace(0,len(cloud)-1,16000,dtype=int)]
    xy=project(cloud);ax.scatter(xy[:,0],xy[:,1],s=.35,color=GRAY,alpha=.4,linewidths=0,rasterized=True)
    gaps=cells.T1_count.to_numpy()==0
    xy=project(scene['surface'][gaps]);ax.scatter(xy[:,0],xy[:,1],s=2.8,color=RED,linewidths=0,zorder=3)
    q=np.asarray(route['q']);roles=np.asarray(route['roles']);sf=np.asarray(route['surface_id']);rid=np.asarray(route['region_id'])
    xy=project(q);trans=(roles[:-1]!='inspection')|(roles[1:]!='inspection')|(sf[:-1]!=sf[1:])|(rid[:-1]!=rid[1:])
    if 'segment_role' in route:trans|=np.asarray(route['segment_role'])=='transition'
    ax.add_collection(LineCollection(np.stack([xy[:-1],xy[1:]],1),
        colors=np.where(trans,CYAN,ORANGE),linewidths=.6,zorder=4))
    ax.scatter(*xy[0],s=18,marker='*',color=BLUE,zorder=6)
    extent=project(np.vstack([cloud,q]));lo=extent.min(0);hi=extent.max(0);span=hi-lo
    ax.set_xlim(lo[0]-.06*span[0],hi[0]+.06*span[0]);ax.set_ylim(lo[1]-.06*span[1],hi[1]+.06*span[1])
    ax.set_aspect('equal');ax.set_axis_off();title(ax,'(e) F4: continuous reinspection task')

def cost_chart(ax,values,label,fmt,colors):
    x=np.arange(3);ax.bar(x,values,color=colors,width=.61)
    ax.set_xticks(x,['T1','T3','T1+F4']);ax.set_ylabel(label);ax.yaxis.set_major_locator(MaxNLocator(4))
    top=max(values);ax.set_ylim(0,top*1.25)
    for i,v in enumerate(values):ax.text(i,v+top*.025,fmt.format(v),ha='center',va='bottom',fontsize=6.5)

def build(cells,rois,routes,records,comparison,geom,preview=False):
    scene=np.load(FINAL/'04_复现与核验/运行记录/S1_scene.npz')
    fig=plt.figure(figsize=(8.1,10.1))
    gs=fig.add_gridspec(3,6,left=.075,right=.975,top=.965,bottom=.105,
        hspace=.50,wspace=1.15,height_ratios=[1.22,1.02,1.07])
    a=fig.add_subplot(gs[0,:3]);f=fig.add_subplot(gs[0,3:])
    cc=comparison['T1']; cf=comparison['T1+F4']
    binary_map(a,cells,cells.T1_count,f"(a) T1: initial observation gaps\n$C_A$ = {cc['C_A_percent']:.3f}%; gap = {cc['A_insuf1_m2']:.3f} m²")
    binary_map(f,cells,cells.T1_F4_count,f"(f) T1 + F4: re-evaluated observations\n$C_A$ = {cf['C_A_percent']:.3f}%; gap = {cf['A_insuf1_m2']:.3f} m²")
    maps=[('F1',[2],'(b) F1: soffit feedback'),('F2',[0],'(c) F2: deck feedback'),('F3',[1,3],'(d) F3: side-surface feedback')]
    for i,(case,faces,tt) in enumerate(maps):
        ax=fig.add_subplot(gs[1,i*2:(i+1)*2]);rr=records[case]
        roi_panel(ax,cells,rois[rois['case']==case],routes[case],faces,tt,geom)
        ax.text(.5,-.27,f"{rr['N_R']} ROIs; recovery {rr['R_rec_pct']:.2f}%\n"
            f"$\\Delta N_w$ = {rr['delta_N_w']}; $\\Delta L_r$ = {rr['delta_L_r_m']:.1f} m",
            transform=ax.transAxes,ha='center',va='top',fontsize=6.8)
    ax=fig.add_subplot(gs[2,:3]);route_panel(ax,scene,cells,routes['F4'])
    rr=records['F4'];ax.text(.5,-.11,
        f"{rr['N_R']} detected ROIs; {rr['A_insuf1_m2']:.3f} m² residual\n"
        f"$d_{{lower}}$ = {rr['d_lower_m']:.3f} m; unsafe segments = {rr['unsafe_segments']}",
        transform=ax.transAxes,ha='center',va='top',fontsize=7)
    sg=gs[2,3:].subgridspec(3,1,hspace=.88)
    colors=[BLUE,GRAY,ORANGE]
    specs=[('A_insuf1_m2','Gap (m²)','{:.2f}'),('N_w','Photo points','{:.0f}'),('L_r_m','Length (m)','{:.0f}')]
    for k,(key,label,fmt) in enumerate(specs):
        aa=fig.add_subplot(sg[k]);vals=[comparison[t][key] for t in ['T1','T3','T1+F4']]
        cost_chart(aa,vals,label,fmt,colors)
        if k==0:title(aa,'(g) Common endpoints and evaluation cells')
    handles=[Line2D([0],[0],marker='s',ls='',color=OBSERVED,label='At least one valid observation'),
        Line2D([0],[0],marker='s',ls='',color=RED,label='No valid observation'),
        Line2D([0],[0],color=PURPLE,label='Automatic ROI bounds'),
        Line2D([0],[0],color=ORANGE,label='Reinspection'),
        Line2D([0],[0],color=CYAN,label='Safe transfer')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.035),ncol=3,columnspacing=1.6)
    fig.text(.52,.013,'Identical binary observation rule in (a) and (f). ROI cells and residuals retain their original area weights.',
        ha='center',fontsize=6.7)
    target=WORK/'Fig10_feedback_preview.png' if preview else FINAL/'03_最终图片/正文正式图/Fig10_Local_reinspection.png'
    fig.savefig(target,dpi=170 if preview else 600,facecolor='white');plt.close(fig)
    print(target)
    return target

def main():
    import argparse
    from PIL import Image
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,default=DATA)
    p.add_argument('--preview',action='store_true')
    args=p.parse_args();src=args.data_dir
    inputs=[src/n for n in ['feedback_cells.csv','feedback_ROI.csv','feedback_routes.npz','feedback_summary.json']]
    cells=pd.read_csv(inputs[0],low_memory=False);rois=pd.read_csv(inputs[1]);z=np.load(inputs[2]);summary=json.loads(inputs[3].read_text(encoding='utf-8'))
    assert summary['status']=='complete' and len(cells)==33720
    assert cells.cell_id.tolist()==list(range(33720))
    scene=np.load(FINAL/'04_复现与核验/运行记录/S1_scene.npz')
    assert np.allclose(cells.area_m2,scene['weights'],rtol=0,atol=1e-14)
    assert np.array_equal(cells.surface_id.to_numpy(),scene['component'])
    routes={case:{k:z[case+'_'+k] for k in ['q','t','roles','right','surface_id','region_id']} for case in ['F1','F2','F3','F4']}
    records={r['case']:{**r,'R_rec_pct':r['R_rec_percent'],
        'delta_N_w':r['delta_Nw'],'delta_L_r_m':r['delta_Lr_m']} for r in summary['F1_F4']}
    comparison={r['case']:{**r,'N_w':r['total_Nw'],'L_r_m':r['total_Lr_m']} for r in summary['T1_T3_compare']}
    target=build(cells,rois,routes,records,comparison,summary['geometry_for_plot'],args.preview)
    if not args.preview:
        with Image.open(target) as im:size=im.size;dpi=im.info.get('dpi')
        qa={'figure':10,'path':str(target),'pixels':size,'dpi':dpi,
            'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
            'sources':[{ 'path':str(q),'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in inputs],
            'rule':'same binary threshold count > 0, identical cells and area weights before/after',
            'ROI_display':'all detected ROI cell bounds shown, including zero-benefit ROIs',
            'comparison':'same S1 cells, evaluator and T1 endpoints; original task data kept separately',
            'visual_review':'pending'}
        (FINAL/'04_复现与核验/核验/figure_10.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
