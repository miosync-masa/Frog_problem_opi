import matplotlib.pyplot as plt,numpy as np,pandas as pd
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bac6cf','text.color':'#142e40','ytick.color':'#455c6a','xtick.color':'#455c6a','xtick.major.size':0,'ytick.major.size':0})
d=pd.read_csv('replay.csv').sort_values('T')
fig,ax=plt.subplots(1,2,figsize=(13,7.6));fig.subplots_adjust(left=.07,right=.96,wspace=.23,bottom=.26,top=.69)
fig.text(.053,.931,'FlexStudy    /    0.7  +  追試                         MIOSYNC     ×     るーさんの予測式',color='#007b75',weight='bold',fontsize=14)
fig.text(.053,.837,'横流れは 28 N/m で半分になる？',weight='bold',fontsize=26)
fig.text(.053,.763,'未計算だった28 N/mで照合。先端の横移動は、予測 6.74 mm に対して FEM 6.72 mm（差 0.27%）。',fontsize=14)
a,b=ax
for q in ax:
 q.set_xlabel('入力した予張力  (N/m)',labelpad=9);q.set_xlim(-1,81);q.set_xticks([0,10,20,30,40,50,60,70,80]);q.grid(axis='y',color='#e4ebef')
x=np.linspace(0,80,301)
a.set_title('先端の横移動  (mm)',loc='left',pad=10,weight='bold',fontsize=14)
a.set_ylim(0,15);a.plot(x,13.48/(1+x/28),color='#135d97',lw=2.3,label='予測   13.48 / (1 + T/28)')
a.scatter(d['T'],d.topX,s=46,facecolor='white',edgecolor='#007b75',linewidth=1.8,label='2次元 FEM',zorder=5)
a.plot([0,28,28],[6.72,6.72,0],ls='--',color='#ae5024',lw=1.4);a.scatter(28,6.7217,c='#ae5024',s=62,zorder=6);a.text(30,7.6,'28 N/m',color='#ae5024',weight='bold');a.legend(frameon=False,loc='upper right')
b.set_title('予張力ゼロを100%とした変化',loc='left',pad=10,weight='bold',fontsize=14)
b.set_ylim(0,105);b.set_yticks([0,25,50,75,100],['0','25','50','75','100%']);b.axhline(50,ls='--',color='#748590')
for col,c,t,f in [('cmX','#1166ae','全体重心',30.93),('topX','#007b75','先端',27.87),('spread','#c05525','横幅の増加量',20.57)]:
 b.plot(d['T'],100*d[col]/d[col].iloc[0],c=c,lw=2,marker='.',label=t+'   %.1f N/m'%f)
 b.scatter(f,50,c=c,edgecolor='white',s=65,zorder=4)
b.legend(title='各指標が半減する予張力',frameon=False,loc='upper right',fontsize=11)
fig.text(.053,.119,'0〜40 N/mの12点で予測の最大相対誤差は0.54%。80 N/mでは3.73%に拡大。',fontsize=13,weight='bold')
fig.text(.053,.055,'半径70 mm・胸壁固定・法線から20°傾けた1G。横幅は左右の表面目印の間隔。入力予張力と基準圧力を対にして変更。人体の実測ではありません。',fontsize=10,color='#455c6a')
fig.savefig('FlexStudy07_half.png',dpi=175)
