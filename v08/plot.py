import numpy as np,pandas as pd, matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bac6cf','text.color':'#142e40','ytick.color':'#455c6a','xtick.color':'#455c6a','xtick.major.size':0,'ytick.major.size':0})
d=pd.read_csv('main.csv').query('n==16 and g>0')
fig=plt.figure(figsize=(13,8.6))
fig.text(.056,.943,'FlexStudy    /    0.8      +      Miosync',color='#007b75',weight='bold',fontsize=14)
fig.text(.945,.943,'2D FEM     •     60–140%     /     1% STEP',ha='right',color='#516475',fontsize=11)
fig.text(.056,.852,'月と火星では、中身を増やすと下がりが減る区間がある',weight='bold',fontsize=24)
fig.text(.056,.795,'立位を想定した断面モデル。充填率ごとに、無重力の平衡位置から先端が下がった距離を比較。',fontsize=13)
a=fig.add_axes([.085,.222,.419,.45])
a.text(-.068,1.137,'全範囲の先端変位  (mm)',weight='bold',transform=a.transAxes,fontsize=15)
a.set(xlim=(60,157),ylim=(0,82),xticks=[60,80,100,120,140],yticks=range(0,81,20))
a.set_xlabel('充填率  (基準断面積に対する %)',labelpad=9)
a.grid(axis='y',color='#e4ebef')
a.axvline(100,color='#c3cad0',lw=1,ls='--')
colors=['#1166ae','#c05525','#00796c','#40306d']
for i,(g,t) in enumerate(d.groupby('g')):
 x=t['fill'].to_numpy()*100;y=t.top.to_numpy()
 c=colors[i]
 a.plot(x,y,color=c,lw=2.7)
 a.scatter(60,y[0],s=40,color=c,zorder=5,clip_on=False)
 a.text(143,y[-1],['月','火星','地球','2G'][i],color=c,va='center',weight='bold')
 if i>=2:continue
 b=fig.add_axes([.605,.511-i*.289,.338,.164])
 b.set_xlim(84,116); b.set_xticks(range(85,116,5))
 b.set_ylim([(5.35,7.0),(11.95,13.62)][i]);b.set_yticks([[5.5,6,6.5,7],[12,12.5,13,13.5]][i])
 b.set_title(['月   1/6 G      拡大  (mm)','火星   0.38 G      拡大  (mm)'][i],loc='left',fontsize=14,color=c,weight='bold',pad=10)
 b.grid(axis='y',color='#e4ebef')
 b.plot(x,y,color=c,lw=2.6)
 peak=np.argmax((x>=85)*(x<=100)*y);j=peak+np.argmin(y[peak:])
 b.axvspan(x[peak],x[j],color=c,alpha=.08)
 for k,offset in [(peak,(0,10)),(j,(30,-9) if i==0 else (10,-18))]:
  b.scatter(x[k],y[k],color=c,s=40,zorder=5)
  b.annotate('%d%%   %.2f'%(round(x[k]),y[k]),(x[k],y[k]),xytext=offset,textcoords='offset points',ha='center',color=c,weight='bold',fontsize=11)
 if i==1:b.set_xlabel('充填率  (%)',labelpad=9)
fig.text(.056,.088,'どの重力でも探索範囲の最小値は下限の60%。右図の谷は局所的で、位置はメッシュや皮膚の条件で変わる。',fontsize=12,weight='bold')
fig.text(.056,.037,'半径70 mmの半円を100%とし、固定幅と皮膚の自然長を保って奥行きを変更。812要素。仮定値による静的計算で、人体の実測値ではありません。',fontsize=10,color='#516475')
fig.savefig('FlexStudy08.png',dpi=175)
