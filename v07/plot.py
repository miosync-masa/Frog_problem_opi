import numpy as np,pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a6b4bf','text.color':'#12283f','ytick.color':'#375066','xtick.color':'#375066'})
d=pd.read_csv('main.csv').query('n==32')
fig,ax=plt.subplots(1,2,figsize=(12,6.4));fig.subplots_adjust(left=.07,right=.965,bottom=.25,top=.71,wspace=.21)
fig.text(.05,.91,'FlexStudy   /   0.7                                     2D   •   STATIC FEM',color='#007973',weight='bold')
fig.text(.05,.807,'皮膚を張ると、どこまで横に動く？',weight='bold',fontsize=24)
for a,k,name in zip(ax,['topX','spread'],['先端の横移動  (mm)','左右の目印の間隔の増加  (mm)']):
 a.set_title(name,loc='left',pad=12,weight='bold')
 for b,c,m,ls in [(0,'#007973','o','-'),(1,'#db6038','x','--')]:
  t=d[d.bag==b];a.plot(t['T'],t[k],color=c,marker=m,markersize=9,lw=2.4,ls=ls,markerfacecolor='white',markeredgewidth=2,label=['袋なし','袋あり'][b])
 a.grid(axis='y',color='#e2e9ed');a.set_ylim(bottom=0);a.set_xticks([0,5,10,20,30,40]);a.set_xlabel('皮膚の予張力  (N/m)')
ax[0].legend(frameon=False)
fig.text(.05,.088,'半径70 mmの横断面  /  胸壁を固定  /  外側へ20°傾いた重力  /  無重力の共通形状からの変化',fontsize=11)
fig.text(.05,.038,'袋は軟らかい固体を膜で囲んだ仮想領域。予張力と内圧を釣り合わせた模型で、人体の実測値ではありません。',fontsize=10,color='#50657b')
fig.savefig('FlexStudy07.png',dpi=175)
