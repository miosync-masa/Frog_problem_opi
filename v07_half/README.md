FlexStudy v0.7 予張力の追試（v0.8 / v0.8.1 の結果は別添資料）
python replay.py → python plot.py。Python 3, NumPy, SciPy, pandas, Matplotlib, Noto Sans CJK JP。
v07_notes.mdのモデルと同じ n=32, bag=0。予張力Tと基準圧力を対で変更。追加したcmXは全体の質量平均横変位、allfatXは腺域以外、nearGapは初期高さ52±5mmの周囲脂肪域と腺域の重心変位の差。いずれもmm。完全接着なので界面滑り量は算出しない。meanTは変形後の外周の膜張力を基準長で加重平均した値（N/m）。predはるーさんの予測式13.48/(1+T/28)、errpctは100×(予測−FEM)/FEM。各指標の半減点は0〜40 N/mで離散化モデルを解きながらBrent法で求めた。メッシュ依存性はv0.7の注意を参照。logに半減点、replay.csvに15点の結果。
