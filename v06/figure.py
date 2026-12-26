import numpy as np,pandas as pd,matplotlib.pyplot as plt,matplotlib as mpl,sys
from matplotlib.font_manager import FontProperties
from matplotlib.colors import LinearSegmentedColormap
fp=FontProperties(fname=sys.argv[1] if len(sys.argv)>1 else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
d=pd.read_csv('main.csv').query("condition=='low'")
navy='#162c43';muted='#47627a'; teal='#007872';red='#bc4518'
fig=plt.figure(figsize=(12,8.6),facecolor='#f7f8f9')
def lab(x,y,s,size=12,col=navy,**kw):fig.text(x,y,s,fontsize=size,color=col,fontproperties=fp,va='center',**kw)
lab(.049,.943,'同じ硬質部 50% でも、しなる場所が変わる',25)
lab(.05,.882,'2次元 FEM   /   上下加振 0.1 mm   /   加振周波数は各モデルの第1固有振動数の 5/6   /   損失係数 0.10',12,muted)
lab(.054,.799,'内部の配置',15)
lab(.049,.123,'濃色 4 kPa ｜ 淡色 1 kPa',10,muted)
def make(pos,ylim,xticks):
 ax=fig.add_axes(pos,facecolor='#f7f8f9'); ax.set_ylim(ylim);ax.set_xticks(xticks)
 ax.spines[:].set_visible(False);ax.tick_params(length=0,colors=muted,labelsize=11,pad=6)
 ax.grid(axis='y',c='#d4dce1',linewidth=.8);ax.set_axisbelow(True)
 return ax
ax=make([.287,.246,.285,.471],[0,4.2],np.arange(0,101,20))
bx=make([.662,.246,.284,.471],[0,.30],np.arange(15,76,15))
lab(.278,.799,'下側に対する先端の位相遅れ（°）',14)
lab(.651,.799,'局所の曲率変化の振幅（1/m）',14)
lab(.423,.17,'内部の硬質部の割合（%）',12,muted,ha='center')
lab(.807,.17,'下端から先端に向かう角度（°）',12,muted,ha='center')
lab(.662,.75,'硬質部 50% での比較',11,muted)
ax.axvline(50,color='#a2b0b9',lw=1,ls='--')
for i,(key,title,color) in enumerate([('base','根元側に集中',teal),('tip','先端側に集中',red)]):
 z=np.load('snap_'+key+'_05_low.npz');p=z['p'];u=z['u']
 y=.488-i*.306
 lab(.05,y+.24,title,13,color)
 a=fig.add_axes([.05,y-.015,.131,.232],aspect='equal');a.axis('off')
 a.tripcolor(*p.T,z['t'],facecolors=z['E'],cmap=LinearSegmentedColormap.from_list('map',['#e3e8ed',color]))
 a.plot([0,0],[-.07,.07],c=navy,lw=2)
 a.scatter([.035,.07],[-.07*np.sqrt(.75),0],s=30,c=navy,zorder=5)
 a.text(.075,0,'先端',fontproperties=fp,va='center',color=navy);a.text(.041,-.061,'下側',fontproperties=fp,va='center',color=navy)
 a.set_xlim(-.006,.104)
 h=d.query("pattern==@key"); ax.plot(h.phi*100,h.lag_deg,'o-',c=color,lw=2.35,ms=5)
 val=h[h.phi==.5].lag_deg.iloc[0]
 ax.text(50,val+.21,('%.2f°'%val),color=color,fontsize=13,weight='bold',ha='center')
 ax.scatter(50,val,c=color,s=74)
 ids=np.where(np.linalg.norm(p,axis=1)>.069999)[0]
 t=np.arctan2(p[ids,1],p[ids,0]);J=t.argsort()
 ang=np.linspace(-np.pi/2,np.pi/2,13)
 H=np.array([np.interp(ang,t[J],col) for col in u[ids[J]].T]).T
 normal=np.sum(H*np.column_stack((np.cos(ang),np.sin(ang))),axis=1)
 c=np.cos(np.pi/12)
 curv=-(normal[:-2]-2*c*normal[1:-1]+normal[2:])*1e-4/(2*(1-c)*.07**2)
 bx.plot(np.arange(15,76,15),abs(curv[:5]),'o-',color=color,lw=2.4,ms=7)
lab(.05,.069,'下側の観測点は下端から 30°。外周層は全条件で固定。点は計算値、線は点を結んだもの。',11,muted)
lab(.05,.035,'弾性体の比較用モデル。人体の組成を推定した結果ではありません。',10,muted)
fig.savefig('FlexStudy06.png',dpi=165)
fig.savefig('small.png',dpi=78)
