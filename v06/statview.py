import pandas as pd
d=pd.read_csv('main.csv')
for label in ['3Hz','low','high']:
 a=d[d.condition==label]
 for x in ['shape_pct','curvature_rms_inv_m','lag_deg','eta_pct']+(['f1'] if label=='low' else []):
  print(label,x);print(a.pivot(index='pattern',columns='phi',values=x).round(3 if x.startswith('curv') else 2).to_string())
