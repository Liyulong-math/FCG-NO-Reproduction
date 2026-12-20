"""从论文绘图脚本提取绘图函数。复绘不覆盖原图。"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from 复核表格 import first

def export(fig, name):
    out = Path(__file__).resolve().parents[1]/"复绘"
    out.mkdir(exist_ok=True)
    fig.savefig(out/(name+".pdf"), dpi=600, bbox_inches="tight", pad_inches=.04)

mpl.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix",
    "font.size":9,"pdf.fonttype":42,"svg.fonttype":"none","axes.linewidth":.65,
    "lines.linewidth":1.28,"legend.frameon":False,"legend.fontsize":8.4,
    "xtick.direction":"in","ytick.direction":"in","xtick.top":True,"ytick.right":True,
    "axes.axisbelow":True,"axes.labelpad":2.5})
blue,red,green,ink="#19598D","#C14A25","#008279","#263d50"
METHODS=("SNO","J1","WJ4")
NAMES=("FCG-SNO","FCG-SNO/Diag","FCG-SNO/WJ")

def convergence(traces):
    ns=[n for n in traces if "SNO" in traces[n]]
    f,axes=plt.subplots(1,len(ns),figsize=(6.85,2.16),sharey=True,squeeze=False)
    f.subplots_adjust(left=.083,right=.975,top=.87,bottom=.19,wspace=.12)
    for i,n in enumerate(ns):
        ax=axes[0,i]
        d=traces[n]
        ax.set(yscale="log",ylim=(1e-7,2.5),xlim=(-1,{32:87,64:174,128:345}[n]))
        ax.set_title(r"($\mathit{"+chr(i+97)+r"}$)   $N="+str(n)+"$",fontsize=10,pad=5)
        ax.grid(axis="both",color="#dde4ea",lw=.42)
        ax.axhline(1e-6,color="#657a88",lw=.95,ls=":")
        ax.set_yticks(10.**np.arange(-6,1,2))
        for k,c,label,mark in [("Id",ink,"CG","o"),("Jacobi4","#AC7932","Jacobi(4)","P"),
                                ("GS4",green,"SGS(4)","D"),("SNO",red,"FCG-SNO","*")]:
            a=d[k]
            stop=int(first(a,1e-6))
            length=stop+1 if stop>0 else len(a)
            ax.plot(np.arange(length),a[:length],color=c,label=label,lw=1.45 if k=="SNO" else 1.1,
                    marker=mark if stop>0 else None,markevery=[stop] if stop>0 else None,ms=6 if k=="SNO" else 4.4,mec="white",mew=.45)
        ax.set_xlabel("Iteration")
        ax.legend(loc="upper right",borderaxespad=.4,borderpad=.18,handlelength=1.9,
                  handletextpad=.48,labelspacing=.19,fontsize=8.3)
        if not i:
            ax.set_ylabel(r"Mean relative residual")
    export(f,"双精度_残差收敛")
    return f

def figure(data):
    complete=[n for n in data if data[n]]
    f,axes=plt.subplots(1,len(complete),figsize=(6.85,2.28),sharey=True,squeeze=False)
    f.subplots_adjust(left=.083,right=.975,top=.87,bottom=.19,wspace=.12)
    for idx,n in enumerate(complete):
        ax=axes[0,idx]
        ax.set_title(r"($\mathit{"+chr(97+idx)+r"}$)   $N="+str(n)+"$",fontsize=10,pad=5)
        ax.grid(color="#dde4ea",lw=.42)
        ax.axhline(1e-6,color="#657a88",lw=.9,ls=":")
        end=max(r["calls"] for r in data[n].values())
        ax.set(yscale="log",ylim=(1e-8,2.5),xlim=(-.2,end+.55),xlabel="Network evaluations")
        ax.set_yticks(10.**np.arange(-8,1,2))
        if end>64:
            # 保留原始横坐标，近原点放大两种交替方法的早期下降段。
            ax.set_xscale("symlog",linthresh=8,linscale=.68,base=2)
            ax.set_xlim(-.4,end*1.13)
            ax.set_xticks([0,4,8,16,32,64,128,256],labels=["0","4","8","16","32","64","128","256"])
        else:
            ax.set_xticks(np.arange(0,end+1,2 if end<14 else 4 if end<24 else 8))
        if not idx:
            ax.set_ylabel("Mean relative residual")
        for name,color,label,marker in zip(METHODS,(ink,green,red),NAMES,("o","D","*")):
            row=data[n][name]
            q=row["interval"]
            calls=(np.arange(len(row["residual"]))+q-1)//q
            marks=[int(q*j+1) for j in range(row["calls"]) if j<8 or j%max(1,2**(j.bit_length()-3))==0]
            ax.plot(calls,row["residual"],color=color,label=label,lw=1.25,
                    marker=marker,markevery=marks if end>64 else (1,q),mec="white",mew=.38,ms=5.4 if name=="WJ4" else 3.7)
        ax.legend(loc="upper right",borderaxespad=.4,borderpad=.18,handlelength=1.9,
                  handletextpad=.48,labelspacing=.19,fontsize=8.3)
    export(f,"交替预条件_网络调用")
    plt.close(f)
