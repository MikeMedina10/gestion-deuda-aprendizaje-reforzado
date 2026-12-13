from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch import nn
from dataclasses import dataclass, replace
from bisect import bisect_right
# Cargar las funciones del notebook 05 sin entrenar.
import os, zipfile
os.chdir(Path(__file__).resolve().parent)
Path('figuras').mkdir(exist_ok=True)
Path('datos').mkdir(exist_ok=True)
with zipfile.ZipFile('resultados_ajuste_completo.zip') as z: z.extractall('datos')
nb=json.loads(Path('05_Ajuste_y_validacion_RL.ipynb').read_text())
for k in [3,4]: exec(''.join(nb['cells'][k]['source']))
s=''.join(nb['cells'][9]['source']); exec(s.split('# Verificación de equivalencia')[0]); DEVICE=torch.device('cpu')
s=''.join(nb['cells'][10]['source']); exec(s[s.index('def eval_paths'):s.index('VAL=eval_paths')]); exec(s[s.index('def greedy_batch'):s.index('def evaluate')]);
s=''.join(nb['cells'][12]['source']); exec(s[:s.index('def train_q_config')]);
root=Path('datos'); config=json.loads((root/'configuracion.json').read_text());
policies={'Pago mínimo':[lambda d,l,y,g,t:np.zeros(len(d),int)],'Pago intermedio':[lambda d,l,y,g,t:np.full(len(d),2,int)],'Pago agresivo':[lambda d,l,y,g,t:np.full(len(d),4,int)],'Reserva fija 5000':[reserve_batch],'Reserva ajustada':[lambda d,l,y,g,t:reserve_batch(d,l,y,g,t,config['reserva'])],'Q-Learning':[],'DQN':[]}
for seed in config['semillas_finales']:
 with np.load(root/f'q_{seed}.npz') as q:
  policies['Q-Learning'].append(make_q_policy(q['Q'],q['visits'],(q['debt_edges'],q['cash_edges'])))
 model=net(); model.load_state_dict(torch.load(root/f'dqn_{seed}.pt',map_location='cpu',weights_only=True)['state_dict']); model.eval()
 policies['DQN'].append(lambda d,l,y,g,t,model=model:greedy_batch(model,batch_features(d,l,y,g,t)))

def monthly(policy,paths):
 g,y,e,names,seeds=paths; n=len(g); d=np.full(n,cfg.debt0); l=np.full(n,cfg.cash0); cum=np.zeros(n); result=[]
 for t in range(cfg.horizon):
  a=policy(d,l,y[:,t],g,t); d,l,r=batch_step(d,l,y[:,t],g,e[:,t],a,t); cum+=r; result.append(cum.copy())
 return np.stack(result,axis=1)
val=eval_paths(config['validacion_inicio'],400); test=eval_paths(config['prueba_inicio'],2000)
styles={'Pago mínimo':('#747474','--'),'Pago intermedio':('#b07835','--'),'Pago agresivo':('#a84c4c','--'),'Reserva fija 5000':('#999999',':'),'Reserva ajustada':('#167d70','--'),'Q-Learning':('#8260a5','-'),'DQN':('#245d98','-')}
labels={'Reserva fija 5000':'Reserva $5,000','Reserva ajustada':'Reserva $6,000'}
curves=pd.read_csv(root/'curvas_validacion.csv'); records=[]
fig,ax=plt.subplots(figsize=(8.6,4.2));
for name,ps in policies.items():
 col,ls=styles[name]; label=labels.get(name,name)
 if name in config['seleccion']:
  c=curves[(curves.metodo==name)&(curves.configuracion==config['seleccion'][name])]; z=c.groupby('episodio').validacion.agg(['mean','min','max']); x=z.index.to_numpy()/1000
  ax.plot(x,z['mean'],label=label,color=col,lw=2.2,marker='o',ms=4); ax.fill_between(x,z['min'].to_numpy(),z['max'].to_numpy(),color=col,alpha=.12)
  records.extend(dict(politica=name,episodios=int(k),retorno=v) for k,v in z['mean'].items())
 else:
  score=monthly(ps[0],val)[:,-1].mean(); ax.axhline(score,label=label,color=col,ls=ls,lw=1.5); records.extend(dict(politica=name,episodios=k,retorno=score) for k in range(10000,60001,10000))
  if name=='Reserva ajustada': assert np.isclose(score,pd.read_csv(root/'reserva_validacion.csv').query('reserva==6000').validacion.iloc[0])
ax.set(xlabel='Episodios de entrenamiento (miles)',ylabel='Retorno medio de validación',xticks=range(10,61,10)); ax.grid(alpha=.2); ax.legend(ncol=3,fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.19),frameon=False); fig.subplots_adjust(bottom=.29,left=.12,right=.98,top=.98); fig.savefig('figuras/retorno_entrenamiento.png',dpi=200); plt.close(fig)
pd.DataFrame(records).to_csv('curvas_entrenamiento.csv',index=False)
# Calcular el retorno de cada mes con las trayectorias de prueba y las tres redes.
rows=[]
for name,ps in policies.items():
 r=np.mean([monthly(p,test) for p in ps],axis=0)
 for sc in SCENARIOS:
  v=r[test[3]==sc].mean(0)
  for t,m in enumerate(v,1): rows.append(dict(escenario=sc,politica=name,mes=t,retorno_acumulado=m))
monthly_df=pd.DataFrame(rows); monthly_df.to_csv('retorno_mensual.csv',index=False)
old=pd.read_csv(root/'resumen_prueba.csv'); end=monthly_df.query('mes==12').merge(old,on=['escenario','politica']); err=np.max(np.abs(end.retorno_acumulado-end.retorno)); print('Error máximo vs tabla original:',err); assert len(end)==28 and err<.02
fig,axs=plt.subplots(2,2,figsize=(8.7,6.0),sharex=True)
for sc,ax in zip(SCENARIOS,axs.flat):
 for name in policies:
  c=monthly_df[(monthly_df.escenario==sc)&(monthly_df.politica==name)]; col,ls=styles[name]; ax.plot(c.mes,c.retorno_acumulado,color=col,ls=ls,lw=2 if name in config['seleccion'] else 1.35,label=labels.get(name,name),marker='o' if name=='DQN' else None,ms=2.5)
 ax.set_title(sc,fontsize=11); ax.set_xticks([1,3,6,9,12]); ax.grid(alpha=.2)
for ax in axs[:,0]: ax.set_ylabel('Retorno acumulado medio')
for ax in axs[1]: ax.set_xlabel('Mes')
h,l=axs[0,0].get_legend_handles_labels(); fig.legend(h,l,ncol=4,loc='lower center',bbox_to_anchor=(.5,.015),fontsize=8,frameon=False); fig.tight_layout(rect=(0,.10,1,1)); fig.savefig('figuras/retorno_mensual.png',dpi=200); plt.close(fig)
print(pd.DataFrame(records).pivot(index='episodios',columns='politica',values='retorno').round(3).to_string()); print(monthly_df.query('mes in [1,6,11,12]').pivot(index=['escenario','mes'],columns='politica',values='retorno_acumulado').round(3).to_string())
