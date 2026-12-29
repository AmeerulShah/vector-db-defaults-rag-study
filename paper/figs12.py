"""Figures 1 and 2 from gen/numbers3.json (code/paper_numbers3.py) and payoff.json (maketex6.py)."""
import json, sys, os
import numpy as np, matplotlib
matplotlib.use("pdf"); import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.lines import Line2D
D=sys.argv[1] if len(sys.argv)>1 else "paper_ijseke/gen"; N=json.load(open(f"{D}/numbers3.json"))
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif","Times New Roman","DejaVu Serif"],"mathtext.fontset":"stix","font.size":8,"axes.labelsize":8,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7.5,"axes.linewidth":.6,"xtick.major.width":.6,"ytick.major.width":.6,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"axes.axisbelow":True})
INK="#222222"; GRID=dict(color="#dddddd",lw=.5); BLUE,ORANGE,GREEN,PURPLE="#0072B2","#D55E00","#009E73","#7A3E9D"; E=["qdrant","weaviate","chroma","milvus","pgvector"]; O=E[::-1]; NAME=dict(qdrant="Qdrant",weaviate="Weaviate",chroma="Chroma",pgvector="pgvector",milvus="Milvus"); W=4.95; os.makedirs("figs",exist_ok=True)
STY=dict(qdrant=(GREEN,"s","-."),weaviate=(PURPLE,"^",":"),chroma=("#B8860B","D","--"),pgvector=(ORANGE,"o","-"),milvus=(BLUE,"v","-")); R=N["rq1"]
# ---------------- Fig 1   (measures in ink and grey; colours are reserved for the products)
GREY="#8a939b"; Z=N["measures"]; BN=Z["by number lost"]
fig,ax=plt.subplots(1,2,figsize=(W,1.6),gridspec_kw={"width_ratios":[1,1.12]}); a=ax[0]
for col,c,m,mf,ls,dx,l in ((1,INK,"o",INK,"-",.09,"Closest passage missing"),(0,GREY,"s","white","--",-.09,"Closest passage returned")):
    p=[(int(k),v[col]) for k,v in BN.items() if v[col] and int(k)>0]; x=[k+dx for k,_ in p]; y=[v[2] for _,v in p]; a.errorbar(x,y,yerr=[[v[2]-v[3][0] for _,v in p],[v[3][1]-v[2] for _,v in p]],color=c,marker=m,ms=4.4,mfc=mf,mec=c,lw=1.3,ls=ls,capsize=2,elinewidth=.8,label=l)
a.axhline(0,color=INK,lw=.6); a.set_xlim(.6,5.4); a.set_ylim(-25,86); a.set_yticks([0,20,40,60,80]); a.set_xticks([1,2,3,4,5]); a.set_xlabel("Missing among the first five passages"); a.set_ylabel("Answer loss (points)"); a.yaxis.grid(True,**GRID); a.text(.95,57,"Closest passage\nmissing",fontsize=7.5,color=INK,ha="left",va="center",linespacing=1.0); a.text(.95,-16.5,"Closest passage returned",fontsize=7.5,color=INK,ha="left",va="center"); a.set_title("(a) Loss per question",fontsize=8,loc="left")
a=ax[1]; y=np.array([v for _,v in Z["configurations"]]); nm=[k for k,_ in Z["configurations"]]; xs=[np.array(Z["measures"][k]["values"]) for k in ("1 - average recall (ten)","closest lost")]
for x,c,m,ls,kw,l in ((xs[0],GREY,"x","--",{"mew":1.0},"All passages (1 \u2212 average recall)"),(xs[1],INK,"o","-",{"mfc":INK,"mec":"white","mew":.5},"Closest passages (blind spots)")):
    k=float((x*y).sum()/(x*x).sum()); a.plot([0,12],[0,12*k],color=c,lw=1,ls=ls,zorder=1); a.plot(x,y,ls="none",marker=m,ms=3.6,color=c,zorder=3,label=l,**kw)
for t,lab in (("white-box graph","graph index"),("cluster index","cluster index")): i=nm.index(t); a.plot([xs[1][i],xs[0][i]],[y[i]]*2,color=INK,lw=.7,ls=":",zorder=2); a.text(xs[0][i]+.55,y[i],lab,fontsize=7,color=INK,ha="left",va="center")
a.set_xlim(0,18.2); a.set_xticks([0,5,10,15]); a.set_ylim(0,7.9); a.set_yticks([0,2,4,6]); a.set_xlabel("Share lost (%)"); a.set_ylabel("Answer loss (points)"); a.yaxis.grid(True,**GRID); a.legend(frameon=False,loc="upper left",handlelength=1,borderaxespad=0,labelspacing=.25); a.set_title(f"(b) {len(y)} configurations",fontsize=8,loc="left")
fig.tight_layout(pad=.3,w_pad=1.2); fig.savefig("figs/fig1.pdf"); plt.close(fig)
# ---------------- Fig 2
fig,ax=plt.subplots(1,2,figsize=(W,1.66),gridspec_kw={"width_ratios":[1,1.16]}); a=ax[0]; g=N["growth"]["white-box"]; xs=sorted(map(int,g)); s=lambda i:[[r[i] for r in g[str(k)]] for k in xs]
for i,c,m,ls in ((0,INK,"o","-"),(1,GREY,"s","--")):
    v=s(i); mu=[np.mean(q) for q in v]; a.errorbar(xs,mu,yerr=[[u-min(q) for u,q in zip(mu,v)],[max(q)-u for u,q in zip(mu,v)]],color=c,marker=m,ms=3.8,lw=1.4,ls=ls,capsize=2,elinewidth=.8)
for k,q in zip(xs,s(2)): a.text(k,14.6,f"{np.mean(q):.2f}",ha="center",fontsize=7,color=INK)
a.text(7000,17.0,"Average recall:",fontsize=7,color=INK,ha="left"); a.set_xscale("log"); a.set_xticks([10_000,100_000,1_000_000],["10,000","100,000","1 million"]); a.minorticks_off(); a.set_xlim(5600,4.4e6); a.set_ylim(0,18.4); a.set_yticks([0,4,8,12]); a.set_xlabel("Passages in the collection"); a.set_ylabel("Questions (%)"); a.yaxis.grid(True,**GRID); a.text(5.2e4,9.2,"Blind spots",fontsize=7.5,color=INK,ha="right"); a.text(6.2e5,2.6,"Complete misses",fontsize=7.5,color=INK,ha="right"); a.set_title("(a) Growth of the collection",fontsize=8,loc="left")
a=ax[1]; P=json.load(open("payoff.json")); L2=[]; f=lambda p:(100*(1-p[5]/p[3]),100*(1-p[4]/p[3])); a.plot([0,100],[0,100],color=INK,lw=.8,zorder=1)
for q,l in (("nq","NQ"),("marco","MS MARCO"),("triviaqa","TriviaQA"),("popqa","PopQA")):
    r=sorted(f(p) for p in P if p[1]==q); a.plot(*zip(*r),color="#c4c9ce",lw=1.1,zorder=2); a.text(r[-1][0]+3.2,r[-1][1],l,fontsize=7,color=INK,va="center",ha="left")
for L,fill in ((L2,False),(P,True)):
    for p in L: c,m,_=STY[p[2]]; x,y=f(p); a.plot(x,y,marker=m,ms=4.3,ls="none",mec="white" if fill else c,mew=.5 if fill else .9,mfc=c if fill else "white",zorder=4 if fill else 3)
a.set_xlim(0,113); a.set_ylim(0,142); a.set_xticks([0,25,50,75,100]); a.set_yticks([0,25,50,75,100]); a.set_xlabel("By the uniform effort (%)"); a.set_ylabel("By the guard (%)"); a.set_title("(b) Blind spots removed at the same cost",fontsize=8,loc="left"); a.text(3,96,"guard better",fontsize=7,color=INK,ha="left",va="center",style="italic"); a.text(100,3,"uniform effort better",fontsize=7,color=INK,ha="right",va="bottom",style="italic")
a.legend([Line2D([],[],color=STY[e][0],marker=STY[e][1],ls="none",ms=4) for e in O],[NAME[e] for e in O],frameon=False,loc="upper left",ncol=3,columnspacing=.9,handlelength=.7,handletextpad=.35,borderaxespad=0,labelspacing=.2,fontsize=7,bbox_to_anchor=(.01,1.01))
fig.tight_layout(pad=.3,w_pad=1.2); fig.savefig("figs/fig2.pdf"); plt.close(fig); print("figs ok",len(P),len(L2),"points")
