"""Draw all three panels at the same measured budgets and on the same log axes."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator, NullFormatter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figures'
OUT.mkdir(exist_ok=True)
RESULT=ROOT/'results'
STYLES={
    'standalone':('Standalone','#282828','o'),
    'fixed5':('5° pair','#d55631','s'),
    'fixed90':('90° pair','#2279b4','^'),
    'random_pair':('Random pair','#d55631','s'),
    'random_trio':('Random trio','#0c8c7d','D'),
    'tail_low':(r'$\alpha=0.1$','#d55631','s'),
    'tail_critical':(r'$\alpha=0.75$','#9465a9','v'),
    'tail_high':(r'$\alpha=1.5$','#2279b4','^'),
}
PANELS=[('standalone','fixed5','fixed90'),
        ('standalone','fixed90','random_pair','random_trio'),
        ('tail_low','tail_critical','tail_high')]

def matched(data, model):
    ridge = model == "ridge"
    data = data[data.model == model]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8})
    fig=plt.figure(figsize=(7.5, 2.7 if ridge else 2.653125))
    grid=np.sort(data.n.unique())
    assert len(grid)==42 and (grid[0],grid[-1])==(60,63360)
    for i,cases in enumerate(PANELS):
        left=i/3+.077
        right=(i+1)/3-.025
        bottom, height = (.176,.635) if ridge else (33.75/191.025,125.1/191.025)
        ax=fig.add_axes([left,bottom,right-left,height])
        fig.text(i/3+.016,.9 if ridge else .915,f'({"abc"[i]})',ha='left',va='center',fontsize=9.6,fontweight='semibold')
        handles=[]
        for k,case in enumerate(cases):
            sub=data[(data.condition==case)].sort_values('n')
            x,y,low,high=sub[['n','mean','low','high']].to_numpy().T
            assert np.array_equal(x,grid)
            assert np.all((low>0)&(low<=y)&(y<=high))
            label,color,marker=STYLES[case]
            ax.fill_between(x,low,high,color=color,alpha=.135,lw=0,zorder=1)
            ax.plot(x,y,color=color,lw=1.32 if ridge else 1.15,zorder=3)
            logx=np.log10(x)
            targets=np.linspace(logx[0],logx[-1],11)
            targets[1:-1]+=(k-1)*.15*(targets[1]-targets[0])
            idx=np.unique(abs(logx[:,None]-targets[None,:]).argmin(axis=0))
            ax.plot(x[idx],y[idx],ls='',marker=marker,color=color,ms=3.25,mew=0,zorder=4)
            handles.append(Line2D([],[],color=color,lw=1.1,marker=marker,ms=3.65,mew=0,label=label))
        if len(handles)==3: handles=[handles[0],handles[2],handles[1]]
        ax.legend(handles=handles,loc='center',bbox_to_anchor=(.5,1.139 if ridge else 1.136),fontsize=7.75,ncol=2,
                  frameon=False,columnspacing=.82,handlelength=1.25,handletextpad=.38,labelspacing=.45)
        ax.set(xscale='log',yscale='log',xlim=(34.5 if ridge else 48,110000),ylim=(.0005,.36) if ridge else (.053,1.055))
        assert data.low.min()>ax.get_ylim()[0] and data.high.max()<ax.get_ylim()[1]
        for axis, ticks in [(ax.xaxis,[1e2,1e3,1e4,1e5]),(ax.yaxis,[1e-3,1e-2,1e-1] if ridge else [1e-1,1.])]:
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_major_formatter(LogFormatterMathtext(base=10))
            axis.set_minor_locator(LogLocator(base=10,subs=[2,5]))
            axis.set_minor_formatter(NullFormatter())
        ax.set_axisbelow(True)
        ax.grid(which='major',lw=.55,color='#d9d9d9')
        ax.grid(axis='y',which='minor',lw=.45,color='#efefef')
        ax.tick_params(which='major',labelsize=8.2,length=3,width=.7,pad=3)
        ax.tick_params(which='minor',length=1.8,width=.45,color='#777')
        ax.set_xlabel('Sample budget',fontsize=10,labelpad=3.5 if ridge else 4.5)
        ax.set_ylabel('Test MSE',fontsize=10,labelpad=2 if ridge else 2.8)
    name = "linear_source_mixing_prior_ridge" if ridge else "transformer_source_mixing"
    save(fig, name)


def save(fig, name):
    fig.savefig(OUT / (name+".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def transition(curves, risk, exponents):
    fig = plt.figure(figsize=(7.5, 2.7))
    ax = fig.add_axes([.089, .2, .445, .616])
    side = fig.add_axes([.666, .2, .303, .616])
    colors = ["#2279b4", "#0c8c7d", "#d55631"]
    for i, model in enumerate(["ridge", "wide"]):
        df = curves[(curves.model == model) & (curves.condition == "fixed5")]
        ax.fill_between(df.n, df.low, df.high, color=colors[i], alpha=.135, lw=0)
        ax.plot(df.n, df["mean"], color=colors[i], marker=["^","D"][i], ms=3.3,
                markevery=[4, 2][i], lw=1.28, label=["Ridge, 64 blocks","Ridge, growing blocks"][i])
    df = risk.query("panel == 1 and series == 1")
    ax.plot(df.n, df.mean_risk, color=colors[2], marker="s", markevery=(5, 12),
            ms=3.2, lw=.9, mfc="white", label="Numerical Bayes")
    ax.set(xscale="log", yscale="log", xlim=(8, 1.6e12), ylim=(8e-8, .45))
    ax.set_xticks(10.**np.arange(2, 13, 2))
    ax.set_yticks(10.**np.arange(-7, 0, 2))
    ax.set_xlabel("Sample budget", fontsize=10)
    ax.set_ylabel("Test MSE", fontsize=10, labelpad=2)
    for k, model in enumerate(["ridge", "wide"]):
        df = exponents[(exponents.condition == "fixed5") & (exponents.start == [6336, 10**9][k])]
        row = df[df.model == model].iloc[0]
        side.errorbar(k-.075, -row.exponent,
                      yerr=[[row.high-row.exponent],[row.exponent-row.low]],
                      fmt="D", ms=4, color=colors[k], capsize=3)
        side.plot(k+.075, -df[df.model == "bayes"].iloc[0].exponent, marker="s",
                  ms=4, mfc="white", color=colors[2])
    side.axhline(-.75, ls="--", lw=.9, color="#555555")
    side.text(.5, -.785, "Theory  −0.750", ha="center", va="top", fontsize=7.3)
    side.set(xticks=[0,1], xticklabels=["6,336–63,360",r"$10^9$–$10^{12}$"],
             xlim=(-.46,1.46), ylim=(-.85,-.22), ylabel="Log–log slope", xlabel="Budget window")
    for i, axis in enumerate([ax, side]):
        axis.set_axisbelow(True)
        axis.grid(lw=.55, color="#d9d9d9")
        axis.tick_params(labelsize=8.2, length=3, width=.7, pad=3)
        fig.text([.018,.598][i], .85, ["(a)", "(b)"][i], fontsize=9.6, fontweight="semibold")
    fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="upper center", fontsize=7.75,
               frameon=False, borderaxespad=.1, handlelength=1.5, columnspacing=1.35)
    save(fig, "linear_prior_ridge_five_degree")


def precision(risk):
    fig = plt.figure(figsize=(7.38, 4.46))
    labels = [[STYLES[c][0] for c in panel] for panel in PANELS] + [
        ["Standalone", r"$\beta=0.1$", r"$\beta=0.85$"],
        ["Standalone", r"$\gamma=0.5$", r"$\gamma=3$"],
        ["No gaps", "Finite gaps", "Dyadic gaps", "Sparser gaps"]]
    palette = ["#252525", "#d4542e", "#2377b4", "#138d80", "#9466b1"]
    orders = [[0,1,2],[0,2,1,3],[1,4,2],[0,1,4],[0,4,1],[2,3,1,4]]
    for i, cases in enumerate(labels):
        row, col = divmod(i, 3)
        bottom = (183.6-row*145.44)/321.12
        ax = fig.add_axes([col/3+.077, bottom, 1/3-.102, 91.008/321.12])
        fig.text(col/3+.016, .902-row*145.44/321.12, f"({'abcdef'[i]})",
                 fontsize=9.6, fontweight="semibold")
        handles = []
        for j, label in enumerate(cases):
            d = risk[(risk.panel == i+1) & (risk.series == j)]
            k = orders[i][j]
            logn = np.log10(d.n.to_numpy())
            targets = np.linspace(logn.min(), logn.max(), 10)
            mark = np.unique(abs(logn[:, None]-targets).argmin(axis=0)).tolist()
            line, = ax.plot(d.n, d.ci95_relative_halfwidth_pct, lw=.85, color=palette[k],
                            marker="os^Dv"[k], ms=2.6, mew=0, markevery=mark, label=label)
            handles.append(line)
        if len(handles)==3:
            handles[1], handles[2] = handles[2], handles[1]
        ax.legend(handles=handles, loc="center", bbox_to_anchor=(.5,1.19), fontsize=7.75,
                  ncol=2, frameon=False, columnspacing=.82, handlelength=1.25,
                  handletextpad=.38, labelspacing=.45)
        ax.set(xscale="log", xlim=(10, 1e12), ylim=(0, 26), yticks=range(0, 26, 5))
        ax.set_xticks([10,1e5,1e9,1e12])
        ax.tick_params(labelsize=7.5, length=2.5, width=.6, pad=3)
        ax.set_axisbelow(True)
        ax.grid(lw=.5,color="#dedede")
        if col == 0:
            ax.set_ylabel("Relative 95% CI\nhalf-width (%)", fontsize=8.8, labelpad=1.2)
    fig.text(.5, .017, "Total sample budget", ha="center", fontsize=10)
    save(fig, "gaussian_mc_precision_six_panels")


if __name__ == "__main__":
    curves = pd.read_csv(RESULT/"curves.csv", float_precision="round_trip")
    risk = pd.read_csv(RESULT/"risk.csv", float_precision="round_trip")
    for model in ["ridge", "transformer"]:
        matched(curves, model)
    transition(curves, risk, pd.read_csv(RESULT/"exponents.csv"))
    precision(risk)
