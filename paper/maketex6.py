"""numbers.tex, tables and the sentences whose wording depends on results, from gen/numbers3.json (code/paper_numbers3.py). No number is typed by hand; assertions stop the build when a sentence no longer fits the data."""
import json, math, os, re, sys
D=sys.argv[1] if len(sys.argv)>1 else "paper/gen"
N=json.load(open(f"{D}/numbers3.json")); E=["qdrant","weaviate","chroma","milvus","pgvector"]; NM=dict(qdrant="Qdrant",weaviate="Weaviate",chroma="Chroma",milvus="Milvus",pgvector="pgvector"); M={}; miss=[]
f0=lambda x:f"{x:.0f}"; f1=lambda x:f"{x:.1f}"; f2=lambda x:f"{x:.2f}"; W=lambda k:{1:"one",2:"two",3:"three",4:"four",5:"five",6:"six",7:"seven",8:"eight",9:"nine",10:"ten"}.get(k,str(k)); mean=lambda L:sum(L)/len(L); join=lambda L:(L[0] if len(L)==1 else ", ".join(L[:-1])+" and "+L[-1])
def neg(v,d=1): r=f"{abs(v):.{d}f}"; return ("$-$" if v<0 and float(r)!=0 else "")+r
ci=lambda v:f"{neg(v[0])} [{neg(v[1])}, {neg(v[2])}]"
def write(fn,t): open(fn,"w").write(t.strip()+"\n")
R=N["rq1"]; pg=R["pgvector"]; col=lambda k:[R[e][k] for e in E]; two=lambda a,b,k,v,f=f0:M.update({a:f(min(v)),b:f(max(v))})
two("RecMin","RecMax",0,col("recall"),f2); two("BlMin","BlMax",0,col("blind%")); X_=N["extra"]; Z_=N["measures"]; Z2=N["measures, other sets"]; MT=N["metamorphic test"]; dep=[R[e]["passages lost per blind spot"] for e in E]; two("PerfMin","PerfMax",0,col("perfect%")); V6=N["rev6"]; two("MidMin","MidMax",0,col("kept, some lost %")); M["PgMid"]=f0(pg["kept, some lost %"]); assert all(v["of them at most two lost %"]>80 for v in V6["third group"].values()); pm=[V6["per model: loss, share in blind spots %"][m_]["pgvector"][0] for m_ in V6["per model: loss, share in blind spots %"]]; two("PmMin","PmMax",0,pm,f1); ra=[v["blind spots / lost passages"] for v in V6["third group"].values()]+[v[0] for v in V6["blind spots / lost passages"].values()]; two("RaMin","RaMax",0,ra,f1); sw_=V6["shared wrong passages"]; M["SwN"]=str(sw_["questions"]); M["SwLo"],M["SwHi"]=f1(sw_["ratio"][1]),f1(sw_["ratio"][2]); cl_=V6["cluster index"]; iv_=[v for k_,v in cl_["blind spots of the other index that are also blind in the cluster index"].items() if k_ in E]; two("IvShMin","IvShMax",0,iv_); M["IvTiMin"],M["IvTiMax"]=W(round(min(iv_)/cl_["blind %"])),W(round(max(iv_)/cl_["blind %"])); M["DepMin"],M["DepMax"]=W(round(min(dep))),W(round(max(dep))); M["PgDepth"]=f1(R["pgvector"]["passages lost per blind spot"]); two("BlShMin","BlShMax",0,[x[0] for x in col("share of the loss in blind spots")]); two("LossMin","LossMax",0,[x[0] for x in col("loss")],f1)
M["PgRec"]=f2(pg["recall"]); M["PgPerfect"]=f0(pg["perfect%"]); M["PgBl"]=f0(pg["blind%"]); M["PgBlOne"]=f1(pg["blind%"]); M["PgZeroOne"]=f1(pg["zero%"]); M["ExAcc"]=f0(N["acc_exact"]); M["PgBlEx"]=f0(pg["blind"]["exact%"]); M["PgBlDf"]=f0(pg["blind"]["default%"]); M["OthMax"]=f1(max(x[0] for x in col("loss of the other questions"))); M["LabEx"],M["LabDf"]=map(f0,N["labels: blind spots, exact, product %"]["pgvector"])
q_=Z_["closest kept, other of the first five lost: n, loss, 95%"]; M["KeAll"]=f1(q_[1]); M["KeLo"],M["KeHi"]=neg(q_[2][0]),neg(q_[2][1]); b_=Z_["by number lost"]; M["LoOne"]=f0(b_["1"][1][2]); M["LoFive"]=f0(b_["5"][1][2]); M["KeOne"]=f1(b_["1"][0][2]); M["NConf"]=str(len(Z_["configurations"])); er=lambda k:f2(Z_["measures"][k]["all"]["error (rms)"]); e2=lambda q,k,f=f2:f(Z2[q][k]["error (rms)"]); K3=("1 - average recall (ten)","1 - recall of the first five","closest lost"); M["EvRec"],M["EvFive"],M["EvBl"]=[er(k) for k in K3]; M["EtRec"],M["EtFive"],M["EtBl"]=[e2("triviaqa",k) for k in K3]; M["EpRec"],M["EpFive"],M["EpBl"]=[e2("popqa",k) for k in K3]; assert float(M["EvBl"])<float(M["EvRec"]) and float(M["EtBl"])<float(M["EtRec"]) and float(M["EpBl"])>float(M["EpRec"])
assert abs(pg["closest returned, others lost"]["exact%"]-pg["closest returned, others lost"]["default%"])<1 and max(x[0] for x in col("loss of the other questions"))<.5
c=N["cause"]; M["CaEx"]=f0(c["exact"]["correct%"]); M["CaCf"]=f0(c["pgvector_CF"]["correct%"]); M["CaDf"]=f0(c["pgvector_D"]["correct%"]); M["CaN"]=str(c["n"])
if "nc" in c and len(c["nc"]["models"])==4: M["CaNc"]=f0(c["nc"]["correct%"])
M["AlTwo"],M["AlFive"]=map(f0,N["alone"]["pgvector"]); x=N["index"]; g,i=x["graph"],x["cluster"]; k="blind spots that also lose the second, all of the first five %"
M["GrRec"]=f2(g["recall"]); M["IvRec"]=f2(i["recall"]); M["GrBl"]=f1(g["blind%"]); M["IvBl"]=f1(i["blind%"]); M["GrFive"]=f0(g[k][1]); M["IvFive"]=f0(i[k][1]); M["GrLoss"]=f1(g["loss"][0]); M["IvLoss"]=f1(i["loss"][0]); M["GcLo"]=f1(x["graph minus cluster"][1]); M["GcHi"]=f1(x["graph minus cluster"][2]); M["IvDep"]=f1(i["passages lost per blind spot"]); M["GrDep"]=f1(g["passages lost per blind spot"]); M["IvZe"]=f1(i["zero%"]); M["GrZe"]=f1(g["zero%"]); M["IdxModels"]=W(len(x["models"])); assert M["IdxModels"]=="four"; assert .42<i["loss"][0]/g["loss"][0]<.58 and x["graph minus cluster"][1]>0
s=N["silence"]["pgvector"]["blind"]["correct, abstained, wrong %"]; M["SiAb"]=f0(s[1]); M["SiWr"]=f0(s[2])
q=N["rq2"]; m=q["matrix"]; two("RepMin","RepMax",0,[m[e][e] for e in E]); M["RepPg"]=f0(m["pgvector"]["pgvector"]); M["RepQd"]=f0(m["qdrant"]["qdrant"]); M["RepMv"]=f0(m["milvus"]["milvus"]); M["BasePg"]=f1(q["base"]["pgvector"]); two("TimesMin","TimesMax",0,[q["times"][e] for e in E if e!="pgvector"]); M["TimesMin"]=f1(min(q["times"][e] for e in E if e!="pgvector")); M["ShufPg"]=f0(q["random order: blind spots that return %"]["pgvector"]); M["ShufWb"]=f0(q["random order: blind spots that return %"]["white-box"]); two("ToPgMin","ToPgMax",0,[m[e]["pgvector"] for e in ("qdrant","weaviate","chroma")]); two("FromPgMin","FromPgMax",0,[m["pgvector"][e] for e in E if e!="pgvector"]); ov=[X_["shared"][k][e]["pgvector"] for k in X_["shared"] for e in ("qdrant","weaviate","chroma") if e in X_["shared"][k]]; two("OvMin","OvMax",0,ov); g=q["merge"]; M["MeOne"]=str(g["pgvector alone"]); M["MeTwo"]=str(g["two pgvector builds"]); M["MeMv"]=str(g["pgvector + milvus"]); M["MeInd"]=f0(g["independent pgvector + milvus"]); assert sorted(E,key=lambda e:m[e][e])[:2]==["qdrant","milvus"] and m["weaviate"]["weaviate"]>60
M["StopRank"]=f0(N["stop rank"]); assert N["stop rank"]==23; ln_=X_["incoming links of the closest passage"]; M["LinkLow"]=f0(ln_["blind spots"]["share with at most 3 incoming links %"]); M["LinkOth"]=f1(ln_["other questions"]["share with at most 3 incoming links %"]); p=N["pocket"]["bge-small_nq"]; M["PkAgree"]=f0(p["same build"]["40"]["agreement %"]); M["WbRec"]=f2(p["white-box"]["recall"]); two("PkMin","PkMax",0,[p["transfer"][e]["auc pocket"] for e in E]); two("TsMin","TsMax",0,[p["transfer"][e]["auc tenth score"] for e in E])
w=N["same_wrong"]; ob=[w["complete miss"][a][b] for a in E for b in E if a!=b]; ch=[w["chance"][a][b] for a in E for b in E if a!=b]; M["SwObs"]=f0(mean(ob)); M["SwChance"]=f0(mean(ch)); assert 1.8<mean(ob)/mean(ch)<2.2 and all(a>b for a,b in zip(ob,ch))
g=N["growth"]; M["GsRecA"]=f2(g["rand300k"][2]); M["GsRecB"]=f2(g["pages300k"][2]); M["GsBlA"]=f0(g["rand300k"][0]); M["GsBlB"]=f0(g["pages300k"][0]); M["GsZeA"]=f1(g["rand300k"][1]); M["GsZeB"]=f1(g["pages300k"][1]); r=g["complete misses, full / samples"]; M["GrRatio"]=W(round(r[0])); M["GrLo"]=f1(r[1]); M["GrHi"]=f1(r[2]); wb={int(k):[mean([r[i] for r in v]) for i in range(3)] for k,v in g["white-box"].items()}; assert abs(wb[300000][0]-wb[2681468][0])<1.2 and abs(wb[300000][2]-wb[2681468][2])<.01 and wb[2681468][1]>3*wb[300000][1]
s=N["signal"]; M["ScBl"],M["ScEx"],M["ScOt"]=map(f2,s["pgvector"]["median score: blind returned, blind exact, others"]); two("AucMin","AucMax",0,[s[e]["auc"] for e in E]); SG=N["score as a sign"]; au=lambda k:[next(SG[k][e][t_] for t_ in ("v6","v5","v1") if t_ in SG[k][e])["auc best score"] for e in E if e in SG[k]]; two("AuMMin","AuMMax",0,au("marco|marco")); two("AuTMin","AuTMax",0,au("bge-small|triviaqa")); two("AuPMin","AuPMax",0,au("bge-small|popqa"))
G=N["guard"]; q=G["pgvector"]; M["GdBlA"],M["GdBlB"]=map(f1,q["fourth: blind D, G"]); M["GdZeA"],M["GdZeB"]=map(f1,q["fourth: complete miss D, G"]); two("RcvMin","RcvMax",0,[G[e]["recovered, two builds %"] for e in E]); kw=N["keyword search"]; two("KwMin","KwMax",0,[kw[e]["blind spots whose closest passage the keyword search returns %"] for e in E]); M["KwAll"]=f0(kw["all questions: closest passage in the keyword result %"]); z=N["guard answers: pairs, significant, largest corrected p"]; assert z[0]==z[1]==20; M["GdPairs"]="20"; M["GdOnline"]=f1(N["online: blind D, G, repeated, yield %"]["pgvector"][1]); assert M["GdOnline"]==M["GdBlB"]; M["GdYieldQd"]=f0(G["qdrant"]["repeated searches that were blind %"]); M["GdYieldPg"]=f0(q["repeated searches that were blind %"]); M["AlRand"],M["AlGap"],_=map(f1,q["choice of the 10%: blind left with random, gap, best score"]); assert _==M["GdBlB"]; M["AbPg"]=f1(N["abstain"]["pgvector"]["answer loss after repeating when the model abstains"]); M["AbSh"]=f0(N["abstain"]["pgvector"]["repeated %"]); M["GdFive"]=f1(-dict((r[0],r[1]) for r in q["curve"])[5]); M["GdLoB"]=f1(q["fourth: loss D, G"][1])
rd=lambda x:round(x,-1); T4={e:{k:rd(G[e]["per_second"][k]) for k in ("D","G","EQ","U512")} for e in E}; two("CoUMin","CoUMax",0,[100-100*T4[e]["U512"]/T4[e]["D"] for e in E]); two("CoGMin","CoGMax",0,[100-100*T4[e]["G"]/T4[e]["D"] for e in E])
sh={}; [sh.setdefault(G[e]["own share"]["share"],[]).append(NM[e]) for e in E]; ks=sorted(sh,reverse=True); M["OwShares"]=f"{ks[0]}\\% for {join(sh[ks[0]])} and {ks[1]}\\% for the others"; assert len(ks)==2; M["OwA"],M["OwB"]=map(f1,q["own share"]["test half: blind D, S"]); st=N["stream: added queries % of all, of the repeated; blind D, G; own share, blind; repeated"]; M["StAll"],M["StRep"]=f0(st[0]),f0(st[1]); M["StA"],M["StB"],M["StC"]=f1(st[2]),f1(st[3]),f1(st[5]); M["StOwn"]=f0(st[4]); assert abs(st[4]-25)<1; M["UMax"]=f1(max(G[e]["fifth: blind"]["U512"] for e in E)); M["UMs"]=f"{math.ceil(max(16/G[e]['per_second']['U512'] for e in E)*100)/100:.2f}"
mt=lambda qs,em="bge-small":[MT[f"{em}|{q_}"][e]["v1"]["U512"]["exposed %"] for q_ in qs for e in E if e in MT[f"{em}|{q_}"]]; every=lambda *k:[t_["U512"]["exposed %"] for k_ in k for r_ in MT[k_].values() for t_ in r_.values() if isinstance(t_,dict) and "U512" in t_]; mo=every("bge-small|triviaqa","bge-small|popqa","marco|marco"); two("MtMin","MtMax",0,mt(("nq",))); two("MtOMin","MtOMax",0,mo); two("MtAllMin","MtAllMax",0,every("bge-small|nq")+mo); assert all(r["false alarms"]==0 for a in MT.values() for b in a.values() for t in b.values() for r in t.values() if isinstance(r,dict)); se=X_["second effort"]["milvus"]; assert 23<se["U128"][0]<27; M["SeMvA"]=f1(se["U512"][1]); M["SeMvB"]=f1(se["U128"][1]); M["StEq"]=f1(G["pgvector"]["fifth: blind"]["EQ"]); assert abs(float(M["StEq"])-float(M["StB"]))<.35
# ---- equal cost
b5=lambda e,k:f1(G[e]["fifth: blind"][k]); df=lambda e:G[e]["guard better by, points"]; pv=lambda e:G[e]["blind only with the guard, only with uniform effort, p"]; DEF=dict(qdrant=100,weaviate=100,chroma=100,milvus=16,pgvector=40); buy={e:G[e]["effort"]/DEF[e] for e in E}; win=("qdrant","chroma","pgvector")
assert all(df(e)[1]>0 and pv(e)[2]<.001 and pv(e)[0]<pv(e)[1] for e in win) and all(df(e)[1]<0<df(e)[2] for e in ("weaviate","milvus")) and pv("weaviate")[2]>.05 and pv("milvus")[2]<.05 and pv("milvus")[0]>pv("milvus")[1]; assert all(1.7<G[e]["fifth: blind"]["EQ"]/G[e]["fifth: blind"]["G"]<3.2 for e in win); o_=sorted(E,key=lambda e:buy[e]); adv=[G[e]["fifth: blind"]["G"]/G[e]["fifth: blind"]["EQ"] for e in o_]; assert adv==sorted(adv) and round(buy["pgvector"])==round(buy["weaviate"])==3 and f1(buy["qdrant"])==f1(buy["chroma"]),(o_,adv)
def it(e): d=df(e); return f"{f1(d[0])} [{f1(d[1])}, {f1(d[2])}]"
rep_=lambda e:(1/G[e]["per_second"]["G"]-1/G[e]["per_second"]["D"])/(G[e]["repeated%"]/100)*G[e]["per_second"]["U512"]
wv=G["weaviate"].get("cost of a repeat"); xw=wv["repeat / uniform 512"] if wv else None; p_=G["weaviate"]["per_second"]; x2=(1/p_["G"]-1/p_["D"])/.10*p_["U512"]; print("WEAVIATE repeat / uniform 500, measured directly and from Table 4: %.2f %.2f"%(xw or 0,x2)); wt=" to ".join(dict.fromkeys(W(round(v)) for v in sorted((xw or x2,x2))))
Q=N["rq5"]; r5_=[(lambda c:c["uniform same cost %"]/c["guard%"])(next(Q[f"bge-small|nq|{e}"][t_] for t_ in ("v6","v5") if "mix %" in Q[f"bge-small|nq|{e}"].get(t_,{}))) for e in win]; assert all(1.7<x<2.5 for x in r5_),r5_
M["EcText"]=(f"The fair baseline is a uniform effort that costs as much as the guard. In Qdrant, Chroma and pgvector the uniform effort leaves about two to three times as many blind spots as the guard and loses more answers, by {it('qdrant')}, {it('chroma')} and {it('pgvector')} points. In Weaviate and Milvus the two differ little; in Weaviate a repeat has to ask for 64 results. In pgvector the slowest 1\\% take {f0(G['pgvector']['p99']['guard'])} ms or more with the guard (uniform effort: {f0(G['pgvector']['p99']['effort'])}).")
# ---- RQ5: the guard (10% repeated), a uniform effort of the same cost and the mix of both, four question sets
Q=N["rq5"]; WL=[("bge-small","nq","NQ"),("marco","marco","MS MARCO"),("bge-small","triviaqa","TriviaQA"),("bge-small","popqa","PopQA")]
def cell(em,qn,e):      # the newest build that has all lists at equal cost; otherwise an earlier one
    r=Q.get(f"{em}|{qn}|{e}",{}); return next((r[t] for k in ("mix %","uniform same cost %","guard%") for t in ("v6","v5","v1") if t in r and k in r[t]),None)
def holm(L):
    o=sorted(range(len(L)),key=lambda i:L[i]); q=[0]*len(L); run=0
    for r,i in enumerate(o): run=max(run,(len(L)-r)*L[i]); q[i]=min(1,run)
    return q
CMP={"gu":"blind only with the guard, only with uniform effort, p","mu":"blind only with the mix, only with uniform effort, p","mg":"blind only with the mix, only with the guard, p"}; HP={}
for c_,k_ in CMP.items():      # Holm correction over the 20 comparisons of each kind
    ks_=[(a,b,e) for a,b,_ in WL for e in E if (cell(a,b,e) or {}).get(k_)]; HP[c_]=dict(zip(ks_,holm([cell(*x)[k_][2] for x in ks_]))) if ks_ else {}
def res(c_,x):      # +1 the first is significantly better, -1 the second, 0 level, None not measured
    r=cell(*x)
    if x not in HP[c_]: return None
    a,b,_=r[CMP[c_]]; return 0 if HP[c_][x]>=.05 else (1 if a<b else -1)
SK=(("average recall","recall"),("default","blind%"),("guard, 10\\% repeated","guard%"),("uniform effort, same cost","uniform same cost %"),("uniform effort 512","U512%"))
def c5(x,k):      # bold: significantly fewer blind spots than the other repair at the same cost
    r=cell(*x)
    if not r or k not in r: return "--"
    if k=="recall": return f2(r[k])
    if k=="blind%": return f"{f1(r[k])} ({f1(r['zero%'])})"
    v=f1(r[k]); w=res("gu",x); return f"\\textbf{{{v}}}" if (k=="guard%" and w==1) or (k=="uniform same cost %" and w==-1) else v
body="\n".join(" \\\\\n".join(f"{t if i==0 else ''} & {lab} & "+" & ".join(c5((em,qn,e),k) for e in E) for i,(lab,k) in enumerate(SK))+(" \\\\[2pt]" if j_<len(WL)-1 else " \\\\") for j_,(em,qn,t) in enumerate(WL))
write("tab_rq5.tex",r"""\begin{table}[t]
\tbl{Average recall and blind spots (\%; in brackets: complete misses) by default, and blind spots after the repairs, on four question sets (new builds). \RtCap{}; bold: significantly fewer blind spots than the other.\label{tab:rq5}}
{\tabcolsep=4pt\begin{tabular}{@{}llccccc@{}}
\toprule
Question set & Setting & """+" & ".join(NM[e] for e in E)+r""" \\
\colrule
"""+body+r"""
\botrule
\end{tabular}}
\end{table}""")
XS={"real":[(a,b,e) for a,b,_ in WL[:2] for e in E],"other":[(a,b,e) for a,b,_ in WL[2:] for e in E]}; cnt=lambda c_,L:tuple(sum(res(c_,x)==v for x in L) for v in (1,0,-1))
print("GUARD vs UNIFORM (wins, level, losses): NQ+MARCO",cnt("gu",XS["real"]),"TriviaQA+PopQA",cnt("gu",XS["other"])); print("MIX vs UNIFORM",cnt("mu",XS["real"]),cnt("mu",XS["other"]),"MIX vs GUARD",cnt("mg",XS["real"]),cnt("mg",XS["other"]))
pts=[]
for a_,b_,t_ in WL:
    for e in E:
        r=cell(a_,b_,e)
        if r and "uniform same cost %" in r: pts.append([a_,b_,e,r["blind%"],r["guard%"],r["uniform same cost %"],res("gu",(a_,b_,e)),r.get("mix %"),res("mu",(a_,b_,e)),res("mg",(a_,b_,e)),r["own share"]]); print("PAYOFF",b_,e,[round(v,2) if isinstance(v,float) else v for v in pts[-1][3:]])
json.dump(pts,open("payoff.json","w"))
rm_=lambda L:[100*(1-(cell(*x)["guard%"]/cell(*x)["blind%"])) for x in L if cell(*x)]; two("RmNMin","RmNMax",0,rm_([x for x in XS["real"] if x[1]=="nq"])); two("RmMMin","RmMMax",0,rm_([x for x in XS["real"] if x[1]=="marco"])); two("RmTMin","RmTMax",0,rm_([x for x in XS["other"] if x[1]=="triviaqa"])); two("RmPMin","RmPMax",0,rm_([x for x in XS["other"] if x[1]=="popqa"]))
TR=[(x,cell(*x)["guard%"],cell(*x)["uniform same cost %"],cell(*x)["mix %"]) for a_ in XS.values() for x in a_ if (cell(*x) or {}).get("mix %") is not None]
if TR:
    rt=lambda i:[t[i]/min(t[1],t[2]) for t in TR]; ab=lambda i:[t[i]-min(t[1],t[2]) for t in TR]; md=lambda L:sorted(L)[len(L)//2] if len(L)%2 else (sorted(L)[len(L)//2-1]+sorted(L)[len(L)//2])/2
    print("MIX CELLS",len(TR),"ratio to the better one: guard max %.2f median %.2f, uniform max %.2f median %.2f, mix max %.2f median %.2f"%(max(rt(1)),md(rt(1)),max(rt(2)),md(rt(2)),max(rt(3)),md(rt(3))),"| points above the better one, mean: guard %.2f uniform %.2f mix %.2f; max %.2f %.2f %.2f"%(mean(ab(1)),mean(ab(2)),mean(ab(3)),max(ab(1)),max(ab(2)),max(ab(3)))); [print("   ",t[0],[round(v,2) for v in t[1:]],"%.2f"%(t[3]/min(t[1],t[2]))) for t in TR]
    wr=[t[0] for t in TR if res("mg" if t[1]<=t[2] else "mu",t[0])==-1]; print("MIX significantly worse than the better one:",wr); M["MxWorse"]=W(len(wr)) if wr else "none"; M["MxN"]=str(len(TR)); M["MxMax"]=f0(100*(max(rt(3))-1)); M["MxMed"]=f0(100*(md(rt(3))-1)); M["MxGuMax"]=f1(max(rt(1))); M["MxUnMax"]=f1(max(rt(2))); M["MxMean"],M["MxGuMean"],M["MxUnMean"]=f1(mean(ab(3))),f1(mean(ab(1))),f1(mean(ab(2)))
own_=lambda L:[cell(*x)["own share"] for x in L if cell(*x)]; print("OWN SHARE",own_(XS["real"]),own_(XS["other"]))
tq,pq=cell("bge-small","triviaqa","pgvector"),cell("bge-small","popqa","pgvector"); nq_=cell("bge-small","nq","pgvector"); M["TqBl"]=f1(tq["blind%"]); M["PqBl"]=f1(pq["blind%"]); M["TqAns"]=f0(tq["blind among answerable %"]); M["PqAns"]=f0(pq["blind among answerable %"]); M["NqBl"]=f1(nq_["blind%"])
L5=[Q[f"bge-small|{q_}|{e}"]["v1"] for q_ in ("triviaqa","popqa") for e in E]; M["RqShMin"]=f0(min(r["share of the loss in blind spots %"] for r in L5)); two("PqShMin","PqShMax",0,[Q[f"bge-small|popqa|{e}"]["v1"]["share of the loss in blind spots %"] for e in E]); po=[Q[f"bge-small|popqa|{e}"]["v1"]["loss of the others"] for e in E]; two("PqOthMin","PqOthMax",0,po,f1); to=[Q[f"bge-small|triviaqa|{e}"]["v1"]["loss of the others"] for e in E]; M["TqOthMax"]=f1(max(to)); two("TqLossMin","TqLossMax",0,[Q[f"bge-small|triviaqa|{e}"]["v1"]["loss D, G, S, U512"][0] for e in E],f1); two("PqLossMin","PqLossMax",0,[Q[f"bge-small|popqa|{e}"]["v1"]["loss D, G, S, U512"][0] for e in E],f1)
if os.path.exists("texts6.py"): exec(open("texts6.py").read())
# ---- tables 2 to 4
rows="\n".join(f"{NM[e]} & {R[e]['recall']:.3f} & {R[e]['perfect%']:.0f}\\% & {R[e]['blind%']:.1f}\\% & {R[e]['passages lost per blind spot']:.1f} & {R[e]['zero%']:.1f}\\% & {ci(R[e]['loss'])} & {AT[e]['turn wrong, part in blind spots %'][0]:.0f}\\% [{AT[e]['turn wrong, part in blind spots %'][1]:.0f}, {AT[e]['turn wrong, part in blind spots %'][2]:.0f}] \\\\" for e in E)
write("tab_rq1.tex",r"""\begin{table}[t]
\tbl{Search quality and answer loss at default settings (NQ, mean of three builds).\label{tab:rq1}}
{\tabcolsep=2.1pt\begin{tabular}{@{}lccccccc@{}}
\toprule
 & Average & Lose & Blind & Passages lost & Complete & Answer loss, & Wrong turns in \\
Product & recall & nothing & spots & per blind spot & misses & points [95\% CI] & blind spots [95\% CI] \\
\colrule
"""+rows+r"""
\botrule
\end{tabular}}
\begin{tabnote}
Search: 3,452 questions, ten passages each. Answers: 2,255 questions with a reference answer, four models; with exact search \ExAll\% are correct. Wrong turns: answers that are correct with exact search and wrong with the product. Blind spots include complete misses; single builds lie within """+f"{max(abs(x-R[e]['blind%']) for e in E for x in R[e]['blind by build'])+.05:.1f}"+r""" points of the mean. The differences reflect default parameters, not the quality of the products.
\end{tabnote}
\end{table}""")
q=N["rq2"]; rr="\n".join(f"{NM[a]} & "+" & ".join((f"\\textbf{{{m[a][b]:.0f}}}" if a==b else f"{m[a][b]:.0f}") for b in E)+f" & {m[a]['white-box']:.0f} \\\\" for a in E)+"\nWhite-box index & "+" & ".join(f"{m['white-box'][b]:.0f}" for b in E)+f" & \\textbf{{{m['white-box']['white-box']:.0f}}} \\\\"
write("tab_rq2.tex",r"""\begin{table}[t]
\tbl{If a question is a blind spot of the product on the left, how often is it also a blind spot of the product at the top (\%)? The diagonal is another build of the same product.\label{tab:rq2}}
{\begin{tabular}{@{}lcccccc@{}}
\toprule
Blind spot of & """+" & ".join(NM[e] for e in E)+r""" & White-box index \\
\colrule
"""+rr+r"""
\colrule
Any question & """+" & ".join(f"{q['base'][b]:.1f}" for b in E)+f" & {q['base']['white-box']:.1f} \\\\"+r"""
\botrule
\end{tabular}}
\begin{tabnote}
Mean over all pairs of builds (three per product, three of the white-box index). The 95\% intervals of the diagonal lie within """+str(math.ceil(max(max(abs(q["ci"][e][k]-(m[e][e] if e in E else m["white-box"]["white-box"])) for k in (0,1)) for e in E+["white-box"])))+r""" points of the value.
\end{tabnote}
\end{table}""")
dv={e:max(abs(x/mean(v)-1) for v in G[e]["by round"].values() for x in v) for e in E}; up=lambda x:str(math.ceil(100*x-1e-9))
DN=N["dense pgvector"]; b16,d32=DN["b16"],DN["d32"]; M["DnBuild"]=f1(d32["load s"][0]/b16["load s"][0]); assert d32["index, table bytes"][0][0]/b16["index, table bytes"][0][0]<1.05; pr=lambda o,k:f"{rd(o['per_second'][k]):,.0f}"; ia_=lambda r:(lambda a,b:b[1]+(a[1]-b[1])*(1/r-1/b[0])/(1/a[0]-1/b[0]))((d32["per_second"]["D"],d32["blind"]["D"]),(d32["per_second"]["EQ"],d32["blind"]["EQ"])); M["DnAt"]=f1(ia_(b16["per_second"]["G"])); print("DENSER graph at the guard's rate, interpolated in the time per search",round(ia_(b16["per_second"]["G"]),2)); assert d32["per_second"]["EQ"]<b16["per_second"]["G"]<d32["per_second"]["D"]; M["DnD"]=f1(d32["blind"]["D"]); M["DnDr"]=pr(d32,"D"); M["DnG"]=f1(d32["blind"]["G"]); M["DnGr"]=pr(d32,"G"); M["DnE"]=f1(d32["blind"]["EQ"]); M["BsG"]=f1(b16["blind"]["G"]); M["BsGr"]=pr(b16,"G"); M["BsE"]=f1(b16["blind"]["EQ"]); M["BsEr"]=pr(b16,"EQ"); M["BsMr"]=pr(b16,"M"); M["BsM"]=f1(b16["blind"]["M"]); M["BsU"]=f1(b16["blind"]["U512"]); M["BsUr"]=pr(b16,"U512"); print("DENSE",{k:M[k] for k in M if k.startswith(("Dn","Bs"))},"answers",[round(x[0],2) for x in b16["answers"]["loss D, G, EQ, U512"]],[round(x[0],2) for x in d32["answers"]["loss D, G, EQ, U512"]])
def r4(e,last):
    K=("D","G","EQ","U512"); ps=[f"{T4[e][k]:,.0f}" for k in K]; ps[2]+=f" ($ef={G[e]['effort']}$)"
    return f"{NM[e]} & answer loss & {' & '.join(ci(G[e]['fifth: loss'][k]) for k in K)} \\\\\n & searches/s & {' & '.join(ps)} \\\\"+("" if last else "[2pt]")
write("tab_rq4.tex",r"""\begin{table}[t]
\tbl{Cost and benefit of the repairs (NQ, fifth build). Same cost: the uniform effort that gives 16 clients as many searches per second as the guard. Answer loss in points [95\% CI].\label{tab:rq4}}
{\begin{tabular}{@{}llcccc@{}}
\toprule
 & & & & \multicolumn{2}{c}{Uniform effort} \\
Product & & Default & Guard & Same cost & $ef=512$ \\
\colrule
"""+"\n".join(r4(e,e==E[-1]) for e in E)+r"""
\botrule
\end{tabular}}
\begin{tabnote}
Rates are means of three runs; single runs lie within """+up(max(v for e,v in dv.items() if e!="weaviate"))+r"""\% of the mean, in Weaviate within """+up(dv["weaviate"])+r"""\%. In Weaviate the highest effort is 500, the limit of its dynamic setting.
\end{tabnote}
\end{table}""")
src=open("main8.tex").read(); used=set(re.findall(r"\\([A-Z][a-z]+(?:[A-Z][a-z]*)+)(?![A-Za-z])",src))
for u in sorted(used):
    if u not in M: M[u]="??"; miss.append(u)
print("MISSING:",miss); json.dump(M,open("macros.json","w"),indent=1); open("numbers.tex","w").write("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k,v in M.items())+"\n")
for k in M:
    if k not in used and k not in ("CaN","IdxModels","TqBl","PqBl","TqAns","PqAns","NqBl","PgBl"): print("unused",k)
print({k:v for k,v in M.items() if len(v)<30}); print("EcText:",M["EcText"])
