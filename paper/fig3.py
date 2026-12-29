import json, numpy as np, matplotlib; matplotlib.use("pdf"); import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.lines import Line2D
C=json.load(open("results/phaseS/round12c.json"))
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],"font.size":9,"axes.labelsize":9,"xtick.labelsize":8.5,"ytick.labelsize":8.5,"axes.linewidth":.6,"xtick.major.width":.6,"ytick.major.width":.6,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
INK="#222222"; STY=dict(qdrant=("#009E73","s","-."),weaviate=("#7A3E9D","^",":"),chroma=("#B8860B","D","--"),pgvector=("#D55E00","o","-"),milvus=("#0072B2","v","-")); NAME=dict(qdrant="Qdrant",weaviate="Weaviate",chroma="Chroma",pgvector="pgvector",milvus="Milvus"); O=["pgvector","milvus","chroma","weaviate","qdrant"]
fig,ax=plt.subplots(1,4,figsize=(6.4,2.35),sharey=True)
for a,(q,l) in zip(ax,(("nq","NQ"),("marco","MS MARCO"),("triviaqa","TriviaQA"),("popqa","PopQA"))):
    a.axhline(1,color=INK,lw=.8)
    for e in O: r=C[f"{q} {e}"]; x=[100*float(k) for k in r]; c,m,ls=STY[e]; a.plot(x,[v["ratio"] for v in r.values()],color=c,marker=m,ls=ls,lw=1.2,ms=4.2,mec="white",mew=.4)
    a.set_yscale("log",base=2); a.set_ylim(.3,4.6); a.set_yticks([.5,1,2,4]); a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v,_:f"{v:g}")); a.minorticks_off(); a.set_xlim(0,32); a.set_xticks([2,10,20,30]); a.set_title(l,fontsize=9,loc="left"); a.yaxis.grid(True,color="#dddddd",lw=.5); a.set_axisbelow(True)
ax[0].set_ylabel("Blind spots left,\nguard / uniform effort"); fig.supxlabel("Share of searches that the guard repeats (%)",fontsize=9,y=.115)
ax[0].text(31,3.2,"uniform effort better",fontsize=8,ha="right",style="italic",color=INK); ax[1].text(31,.33,"guard better",fontsize=8,ha="right",style="italic",color=INK)
fig.legend([Line2D([],[],color=STY[e][0],marker=STY[e][1],ls=STY[e][2],lw=1.2,ms=3.8) for e in O],[NAME[e] for e in O],frameon=False,loc="lower center",ncol=5,fontsize=8.5,handlelength=2.2,columnspacing=1.6,borderaxespad=0)
fig.tight_layout(pad=.3,w_pad=.8,rect=(0,.12,1,1)); fig.savefig("figs/fig3.pdf"); print("fig3 ok")
