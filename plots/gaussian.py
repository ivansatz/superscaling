"""Redraw all six original Gaussian risk panels from the included observed risks."""
from pathlib import Path
import numpy as np
from matplotlib.colors import to_rgba
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,LogFormatterMathtext,NullLocator
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[1];F=R/'figures';F.mkdir(exist_ok=True)
panels=[
  ('A_gaussian_01_standalone_mixing_full_risk','Standalone and Mixing Risk',['Standalone = 0° pair','5° pair','90° pair'],['black','orange','blue']),
  ('A_gaussian_02_random_mixing_full_risk','Fixed and Random Mixing Risk',['Standalone','Fixed 90° pair','Random pair','Random trio'],['black','blue','orange','green']),
  ('A_gaussian_03_weak_complementarity_full_risk','Averaged Bayes Risk Characterization',[r'$\alpha=0.1<g$',r'$\alpha=0.75=g$',r'$\alpha=1.5>g$'],['orange','purple','blue']),
  ('B_gaussian_01_mild',r'Mild Gaps with $\delta=0.75$',['Standalone',r'$\beta=0.1<\delta$',r'$\beta=0.85>\delta$'],['black','orange','purple']),
  ('B_gaussian_02_critical','Critical Gaps',['Standalone',r'$\gamma=0.5$',r'$\gamma=3$'],['black','purple','orange']),
  ('B_gaussian_03_severe','Severe Gaps',['No gaps','Finite gaps','Dyadic gaps','Sparser gaps'],['blue','green','orange','purple'])]
colors={'black':'#252525','orange':'#D4542E','blue':'#2377B4','green':'#138D80','purple':'#9466B1'}
# Lines connect every observed value. Single-size markers identify curves at staggered selections
# on the original grid, never shifted budgets or risks.
shape={'black':'o','orange':'s','blue':'^','green':'D','purple':'v'}
line_alpha=.46
marker_size=10.5
def featured_indices(n,series,num_series,allmin,allmax):
    t=np.log10(n)
    start,end=np.log10(allmin),np.log10(allmax)
    period=(end-start)/11
    phase=(series+.5)/num_series
    targets=start+period*(np.arange(11)+phase)
    return np.unique([np.abs(t-x).argmin() for x in targets if t[0]<=x<=t[-1]])
from matplotlib.patches import Rectangle, ConnectionPatch

def add_risk_zoom(fig, ax, panel, table, keys):
    # Bounds and box corners use the very same positive data coordinates.
    if panel == 2:
        xr=(1e9,1e10); yr=(1e-7,2e-6); box=(.112,.15,.348,.32)
        used=(1,3); yticks=(1e-7,1e-6)
        legend_side=(1,.5); target=(xr[0],np.sqrt(yr[0]*yr[1]))
    elif panel == 5:
        xr=(1e10,1e11); yr=(1.45e-5,1.58e-4); box=(.59,.656,.375,.333)
        used=(0,2); yticks=(3e-5,1e-4)
        legend_side=(.50,0); target=(np.sqrt(xr[0]*xr[1]),yr[1])
    else:
        return
    gray='#545a62'
    zoom=ax.inset_axes(box,transform=ax.transAxes,zorder=7)
    zoom.set(xscale='log',yscale='log',xlim=xr,ylim=yr)
    zoom.set_facecolor('white')
    for spine in zoom.spines.values():
        spine.set_visible(True);spine.set_color(gray);spine.set_linewidth(1.1)
    for axis,ticks in ((zoom.xaxis,xr),(zoom.yaxis,yticks)):
        axis.set_major_locator(FixedLocator(ticks));axis.set_major_formatter(LogFormatterMathtext())
        axis.set_minor_locator(NullLocator())
    if panel == 5:
        zoom.set_yticks(yticks,labels=[r'$3{\,}{\times}{\,}10^{-5}$',r'$10^{-4}$'])
        # Check the plotted purple polyline also at interpolated window edges.
        other=table[table.series==1]
        lx,ly=np.log10(other.n.to_numpy()),np.log10(other.mean_risk.to_numpy())
        edge=np.log10(xr)
        assert np.max(np.r_[np.interp(edge,lx,ly),ly[(lx>=edge[0])&(lx<=edge[1])]])<np.log10(yr[0])
    zoom.tick_params(which='major',length=3,width=.85,pad=2,labelsize=13.5,color=gray)
    zoom.grid(visible=True,which='major',linewidth=.55,color='#ebebeb')
    for count,j in enumerate(used):
        z=table[table.series==j]
        c=colors[keys[j]];sym=shape[keys[j]]
        # The same measured polyline spans the window, including both edges.
        zoom.plot(z.n,z.mean_risk,color=c,alpha=line_alpha,lw=3.8,marker='None',zorder=2)
        local=z[z.n.between(*xr)]
        assert len(local)>=4 and local.mean_risk.between(*yr).all()
        if panel == 5:
            slope=np.polyfit(np.log10(local.n),np.log10(local.mean_risk),1)[0]
            tx,ty,ha,va=(.965,.95,'right','top') if j==0 else (.036,.065,'left','bottom')
            zoom.text(tx,ty,'slope '+f'{slope:.3f}'.replace('-','−'),transform=zoom.transAxes,
                      ha=ha,va=va,fontsize=13.5,fontweight='medium',color=c,zorder=5)
        ex=np.log10(local.n.to_numpy())
        tx=np.linspace(np.log10(xr[0]),np.log10(xr[1]),3,endpoint=False)
        tx+= (count+.7)/(len(used)+.4)*(np.log10(xr[1])-np.log10(xr[0]))/3
        observed=local.iloc[np.unique([np.argmin(abs(ex-u)) for u in tx])]
        zoom.plot(observed.n,observed.mean_risk,ls='none',marker=sym,ms=6.5,mfc=c,mec=c,mew=.3,zorder=3)
    ax.add_patch(Rectangle((xr[0],yr[0]),xr[1]-xr[0],yr[1]-yr[0],
                           fill=False,edgecolor=gray,linewidth=1.3,zorder=5))
    ax.add_artist(ConnectionPatch(legend_side,target,'axes fraction','data',
                                  axesA=zoom,axesB=ax,color=gray,lw=1.0,
                                  clip_on=False,zorder=4.9))

plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.6,
                     'xtick.labelsize':20,'ytick.labelsize':20,'axes.labelsize':25,'axes.axisbelow':True,
                     'lines.solid_capstyle':'round','path.simplify':False,'savefig.facecolor':'white','legend.frameon':False})
d=pd.read_csv(R/'results/risk.csv',float_precision='round_trip')

for i,(stem,title,labels,keys) in enumerate(panels,1):
    fig=plt.figure(figsize=(9,5.4),dpi=180)
    ax=fig.add_axes([.167,.202,.773,.638],xscale='log',yscale='log')
    ax.set_xlim(10,1e12);low=1e-10 if i<4 else 1e-7;ax.set_ylim(low,10)
    panel_data=d[d.panel==i]
    for j,key in enumerate(keys):
        z=d.loc[(d.panel==i)&(d.series==j)]
        assert z.n.is_monotonic_increasing and len(z)>100 and z.mean_risk.between(low,10).all()
        c=colors[key]; sym=shape[key]
        curve,=ax.plot(z.n,z.mean_risk,color=c,lw=6.3,alpha=line_alpha,zorder=2,marker='None')
        assert len(curve.get_xdata())==len(z)
        where=featured_indices(z.n.to_numpy(),j,len(keys),panel_data.n.min(),panel_data.n.max())
        featured=z.iloc[where]
        ax.plot(featured.n,featured.mean_risk,ls='none',marker=sym,ms=marker_size,
                mfc=c,mec=c,mew=.35,zorder=4)
    for aa,ticks in [(ax.xaxis,[10,1e5,1e9,1e12]),(ax.yaxis,[1e-10,1e-7,1e-4,1e-2,10] if i<4 else [1e-7,1e-5,1e-3,.1,10])]:
        aa.set_major_locator(FixedLocator(ticks));aa.set_major_formatter(LogFormatterMathtext());aa.set_minor_locator(NullLocator())
    ax.grid(which='major',color='#e5e5e5',linewidth=.8);ax.tick_params(which='major',length=5.5,width=1.6,pad=6)
    ax.set_xlabel('Sample budget',labelpad=6);ax.set_ylabel('Risk',labelpad=5)
    add_risk_zoom(fig,ax,i,panel_data,keys)
    handles=[Line2D([],[],color=to_rgba(colors[k],line_alpha),lw=5.0,solid_capstyle='round',
                    marker=shape[k],ms=marker_size,mfc=colors[k],mec=colors[k],mew=.35) for k in keys]
    leg=fig.legend(handles,labels,loc='center',bbox_to_anchor=(.5,.940),ncol=len(keys),fontsize=18.5,
                   handlelength=1.03,handletextpad=.46,columnspacing=.93,borderpad=0,borderaxespad=0)
    fig.canvas.draw();ren=fig.canvas.get_renderer()
    lb=leg.get_window_extent(ren)
    for ob in [leg,ax.yaxis.label,ax.xaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]:
        bb=ob.get_window_extent(ren);assert 0<=bb.x0<=bb.x1<=fig.bbox.width and 0<=bb.y0<=bb.y1<=fig.bbox.height,(i,ob,bb)
    assert not fig.texts and not ax.get_title()
    assert lb.y0>max(t.get_window_extent(ren).y1 for t in ax.get_yticklabels())
    assert len({round(t.get_window_extent(ren).y0,0) for t in leg.texts})<=2
    print(i,stem,round(lb.width/fig.bbox.width,3),flush=True)
    fig.savefig(F/(stem+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)
