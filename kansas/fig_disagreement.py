"""Kansas strategy disagreement map (paper Figure 16), fine grid, using notebook cell 31 logic.
Only the 2006 incumbents, a=0.98, rho=0.95 and adoption decisions are computed.

Usage: python fig_disagreement.py [out_dir] [--jobs N]   (default: ../outputs/kansas_disagreement, 2 jobs)
"""
import sys
sys.stdout.reconfigure(encoding="utf-8")  # notebook code prints Greek letters (fails on Windows code pages)
from pathlib import Path
import json, time, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from joblib import Parallel, delayed
from scipy.optimize import minimize
import nbformat

HERE=Path(__file__).resolve().parent
NOTEBOOK=HERE/"kansas_analysis.ipynb"
args=[x for x in sys.argv[1:] if not x.startswith("--jobs")]
JOBS=int(next((x.split("=")[1] for x in sys.argv[1:] if x.startswith("--jobs=")),2))
OUT=Path(args[0]).resolve() if args else HERE.parent/"outputs"/"kansas_disagreement"
OUT.mkdir(parents=True,exist_ok=True)
nb=nbformat.read(NOTEBOOK,as_version=4)
# Run source data/solver definitions from notebook cell 1.
ns={"__name__":"__main__", "minimize":minimize}
os.chdir(OUT)
plt.show=lambda *args, **kwargs: None
cell1=nb.cells[1].source.split("# 5. EFFICIENT FRONTIER")[0]
plot_start=cell1.index("# PLOT 1: Mean-Std scatter")
plot_end=cell1.index("# 4. PORTFOLIO OPTIMIZATION",plot_start)
cell1=cell1[:plot_start]+cell1[plot_end:]
exec(compile(cell1,"kansas.ipynb cell 1 (data and solver definitions)","exec"),ns)
# Run cell 30's 2006 incumbent setup, excluding its coarse-grid solve loop.
source=nb.cells[30].source
setup=source[source.index("# Pick a reference year"):source.index("# ============================================================\n# 1. HEATMAP")]
setup=setup.replace("mu_grid = np.linspace(45, 70, 13)","mu_grid = np.linspace(45, 70, 26*30)")
setup=setup.replace("std_grid = np.linspace(10, 28, 10)","std_grid = np.linspace(10, 28, 19*30)")
exec(compile(setup,"kansas.ipynb cell 30 setup","exec"),ns)
# Match the finer grid in cell 31. Only rho=.95 is used by the paper figure.
exec("""mu_grid=np.linspace(45,70,26*30)
std_grid=np.linspace(10,28,19*30)
Sig_inv=np.linalg.inv(Sig_inc)
MU,STD=np.meshgrid(mu_grid,std_grid)
bb_adopted=(MU>mu_inc.max()).astype(float)
u_single=a_ref*MU-(1-a_ref)*STD**2
bbs_adopted=(u_single>u_bbs_inc).astype(float)
rho=0.95
""",ns)
cell31=nb.cells[31].source
func_start=cell31.index("def unconstrained_PoB_extended")
func_end=cell31.index("rho_values",func_start)
exec(compile(cell31[func_start:func_end],"kansas.ipynb cell 31 solver","exec"),ns)
# Keep source compute_point solver semantics, including SLSQP fallback.
compute=ns["compute_point"]
mu_grid,std_grid,mu_inc,Sig_inc,Sig_inv,std_inc,a_ref,u_PoB_inc,pm_inc,ps_inc,rho=(ns[k] for k in ["mu_grid","std_grid","mu_inc","Sig_inc","Sig_inv","std_inc","a_ref","u_PoB_inc","pm_inc","ps_inc","rho"])
jobs=((mi,si,mu_grid[mi],std_grid[si]) for si in range(len(std_grid)) for mi in range(len(mu_grid)))
t0=time.time()
results=Parallel(n_jobs=JOBS,backend="loky",verbose=5)(delayed(compute)(mi,si,m,s,rho,mu_inc,Sig_inc,Sig_inv,std_inc,a_ref,u_PoB_inc,pm_inc,ps_inc) for mi,si,m,s in jobs)
print(f"Solved {len(results):,} points in {(time.time()-t0)/60:.1f} min")
PoB_adopted=np.zeros((len(std_grid),len(mu_grid)),dtype=np.uint8)
for mi,si,w_new,*_ in results:
    PoB_adopted[si,mi]=int(w_new>0.01)
category=(ns["bb_adopted"].astype(np.uint8)*4+ns["bbs_adopted"].astype(np.uint8)*2+PoB_adopted)
# Same conversion and marker convention as notebook cell 35.
BU_TO_TON=0.02722
x=mu_grid*BU_TO_TON
y=std_grid*BU_TO_TON
colors=['#f5f5f5','#2196f3','#ff9800','#7c4dff','#ef5350','#e91e63','#ff6f00','#4caf50']
cmap=ListedColormap(colors); norm=BoundaryNorm(np.arange(-.5,8.5,1),8)
# drawn at the paper's text width (6.3 in) with 11 pt text, legend to the right of the map
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'stix',
                     'font.size':11,'axes.titlesize':11,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10})
fig,ax=plt.subplots(figsize=(6.3,3.7),layout='constrained')
ax.pcolormesh(x,y,category,cmap=cmap,norm=norm,shading='auto')
from collections import Counter
counts=Counter(category.ravel().astype(int)); total=category.size
labels=['None adopts','PoB only: diversifier','BBS only','PoB + BBS, not BB','BB only: replacement only','BB + PoB, not BBS','BB + BBS, not PoB','All three adopt']
handles=[Patch(facecolor=colors[i],edgecolor='grey',label=f'{labels[i]} ({counts.get(i,0)/total:.1%})') for i in range(8) if counts.get(i,0)]
fig.legend(handles=handles,loc='outside right center',fontsize=10,frameon=False,handlelength=1.2)
for j in range(len(mu_inc)):
    ax.scatter(mu_inc[j]*BU_TO_TON,std_inc[j]*BU_TO_TON,s=22,color='white',edgecolors='#666',lw=.7,zorder=6)
ax.set_xlabel('Mean yield (t/acre)'); ax.set_ylabel('Yield SD (t/acre)')
ax.set_title(rf'2006 incumbents, $a={a_ref}$, $\rho={rho}$')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.2f}'))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v,_:f'{v:.2f}'))
ax.grid(True,alpha=.15,linestyle=':',linewidth=.8,color='grey'); ax.set_axisbelow(True)
fig.savefig(OUT/"plot_grid_disagreement.png",dpi=600); plt.close(fig)
# Also export plot-ready adoption grid and a small provenance summary.
np.savez_compressed(OUT/"fine_grid_adoption.npz",mu_grid=mu_grid,std_grid=std_grid,bb_adopted=ns["bb_adopted"],bbs_adopted=ns["bbs_adopted"],PoB_adopted=PoB_adopted,category=category)
summary={"source_notebook":"kansas/kansas_analysis.ipynb cells 1, 30 setup, 31 solver, 35 unit conversion/marker convention","grid_shape":[len(std_grid),len(mu_grid)],"grid_points":int(category.size),"reference_year":2006,"risk_parameter_a":float(a_ref),"rho_values":[rho],"bu_to_tonnes_per_acre":BU_TO_TON,"adoption_cutoff_new_weight_gt":0.01,"category_shares":{str(k):float(v/total) for k,v in sorted(counts.items())},"solver":"cell 31 unconstrained inverse solution when nonnegative; SLSQP fallback otherwise","runtime_seconds":time.time()-t0}
(OUT/"run_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
print(json.dumps(summary,indent=2))
