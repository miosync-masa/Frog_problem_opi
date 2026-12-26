"""Optional animated scientific figure. python animate.py [path to Japanese font]"""
import sys,os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LinearSegmentedColormap,Normalize
font=FontProperties(fname=sys.argv[1] if len(sys.argv)>1 else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
fig=plt.figure(figsize=(12,8),dpi=120,facecolor='#f5f7fa')
navy='#122d46'; gray='#435e74'; teal='#087f82'; amber='#ba4a25'
def label(x,y,t,z=13,c=navy,**kw):
    return fig.text(x,y,t,va='center',fontproperties=font,fontsize=z,color=c,**kw)
def rect(x,y,w,h,col):
    fig.add_artist(Rectangle((x,y),w,h,facecolor=col,lw=0,transform=fig.transFigure,zorder=-3))
label(.04,.947,'同じ位相差 3° でも、内部の動きは違う',24)
label(.04,.89,'半円弾性体の左端を上下に加振　｜　3 Hz・振幅 0.1 mm　｜　2,145 節点・4,096 要素',12,gray)
label(.041,.824,'材料条件',13,gray)
label(.287,.824,'全体の動き',13,gray,ha='center')
label(.495,.824,'並進・回転を除いた変形',13,gray,ha='center')
label(.632,.824,'周期平均の運動エネルギー比',13,gray)
panels=[]
for name,y in zip('AB',[.476,.122]):
    o=np.load(name+'.npz')
    p=o['p']*1000; row=o['summary']
    idx=np.arange(len(p)).reshape(33,65)
    rect(.023,y,.954,.333,'#ffffff')
    label(.041,y+.245,'条件 '+name,19,navy)
    label(.041,y+.168,'E = %g kPa'%(row[4]/1e3),13)
    label(.041,y+.116,'損失係数 %.4f'%row[3],11,gray)
    label(.041,y+.063,'位相差 +3.00°',11,gray)
    for key,x,col in [('u',.287,teal),('v',.495,amber)]:
        ax=fig.add_axes([x-.092,y+.003,.184,.327],aspect='equal',xlim=(-30,100),ylim=(-96,96))
        ax.axis('off')
        F=o[key]*8.0
        edges=[*idx[::4],*idx[:,::4].T]
        outline=np.r_[idx[:,0],idx[-1,1:],idx[-2::-1,-1],idx[0,-2::-1]]
        ax.plot(*p[outline].T,color='#a9bac7',lw=1.25,ls='--')
        poly=ax.fill(*p[outline].T,color=col,alpha=.09)[0]
        lines=LineCollection([p[i] for i in edges],colors=col,linewidths=.75,alpha=.63)
        ax.add_collection(lines)
        trace=ax.plot([],[],color=col,lw=1.55)[0]
        dots=ax.scatter([],[],s=39,color=navy,edgecolors='white',lw=.8,zorder=6)
        panels.append((F,poly,lines,trace,dots))
    label(.632,y+.26,'変形',15,amber)
    label(.932,y+.26,'%.2f%%'%row[10],21,amber,ha='right')
    left=.632
    for pct,col in zip(row[8:11],[teal,'#92afca',amber]):
        rect(left,y+.173,.30*pct/100,.043,col);left+=.30*pct/100
    for x,tag,pct,col in zip([.632,.79],['並進','回転'],row[8:10],[teal,'#537594']):
        label(x,y+.124,'%s  %.2f%%'%(tag,pct),11,col)
    label(.632,y+.06,'変形分の運動エネルギー  %.4f μJ'%row[12],11,gray)
label(.04,.075,'● 内部と先端の観測点　　破線は静止形状　　変位は共通で80倍表示　　再生速度は実時間の1/9',11,gray)
label(.04,.035,'位相差は固定座標での上下変位から算出。損失係数を調整した比較用モデル。生体の実測値ではありません。',10,gray)
def update(i):
    for F,poly,lines,trace,dots in panels:
        P=p+(F*np.exp(2j*np.pi*i/72)).real
        poly.set_xy(P[outline]);lines.set_segments([P[ix] for ix in edges])
        trace.set_data(*P[outline].T)
        dots.set_offsets(P[[idx[16,32],idx[32,32]]])
update(0)
fig.savefig('preview.png',dpi=86)
if os.getenv('PREVIEW'): sys.exit()
writer=FFMpegWriter(fps=24,codec='libx264',extra_args=['-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-threads','3'])
with writer.saving(fig,'phase.mp4',dpi=120):
    for i in range(72):
        update(i)
        writer.grab_frame()
import subprocess
subprocess.run(['ffmpeg','-loglevel','error','-y','-stream_loop','2','-i','phase.mp4','-c','copy','-movflags','+faststart','InternalMotion.mp4'],check=True)
