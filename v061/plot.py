from calc import *
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
fp=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
assert len(d)==96
print(j.query("n==128")[['peak_b','peak_t','lowerRMS_b','lowerRMS_t','midRMS_b','midRMS_t']].round(4).to_string())
print((b.lowerRMS/a.lowerRMS).min(),(a.midRMS/b.midRMS).min())
fig=plt.figure(figsize=(12,6.4),facecolor='white')
navy='#162c43';muted='#47627a';teal='#007872';red='#bc4518'
def lab(x,y,s,size=12,col=navy):fig.text(x,y,s,fontsize=size,color=col,fontproperties=fp,va='center')
lab(.04,.926,'硬い部分を先端に寄せると、下端側の曲がりが強まる',23)
lab(.04,.845,'v0.6 再検証    /    硬質部 50%    /    周波数比 5/6    /    加振振幅 0.1 mm    /    2次元・平面応力',13,muted)
lab(.05,.742,'下端から 15° の曲率変化の比',15)
lab(.54,.742,'曲率変化の分布（1/m）',15)
lab(.05,.68,'先端側を硬くした場合 ÷ 根元側を硬くした場合',11,muted)
lab(.54,.68,'65,536 要素    /    ν = 0.45    /    角度刻み 15°',11,muted)
ax=fig.add_axes([.075,.245,.392,.385]);bx=fig.add_axes([.57,.245,.386,.385])
for x in (ax,bx):
 x.spines[:].set_visible(False); x.tick_params(length=0,pad=7,colors=muted,labelsize=11);x.grid(axis='y',color='#dce3e8')
for nu,color in zip([.45,.49,.499],[navy,'#4983be','#bd5e36']):
 q=(b.k15/a.k15).loc[:,nu,15]
 ax.plot(range(4),q,'o-',c=color,label=f'ν={nu}',lw=2)
ax.set_xticks(range(4),['4,096','16,384','36,864','65,536']);ax.set_ylim(10.6,17.15);ax.legend(frameon=False,ncol=3,fontsize=10,loc='upper right',columnspacing=.8,handlelength=1)
lab(.22,.145,'要素数',11,muted)
for pattern,title,color in [('base','根元側が硬い',teal),('tip','先端側が硬い',red)]:
 z=np.load('128_0.45_'+pattern+'.npz');p=z['p'];u=z['u'];t=np.arctan2(p[:,1],p[:,0])+np.pi/2
 ang=np.arange(15,90,15);bx.plot(ang,K(ang,15),'o-',lw=2,color=color,label=title)
bx.set_xticks(ang);bx.legend(prop=fp,frameon=False);bx.set_ylim(0,.3)
lab(.64,.145,'下端から先端へ向かう角度（°）',11,muted)
lab(.048,.055,'両図とも曲率は前後 15° の3点で推定。刻みを変えるとピーク位置や倍率が変わる。人体を実測した値ではない。',11,muted)
fig.savefig('FlexStudy061.png',dpi=165)
fig.savefig('small.png',dpi=72)
