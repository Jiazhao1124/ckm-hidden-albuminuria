import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
import ckm_core as C
warnings.filterwarnings('ignore')
# usage: python 06_mortality_reanalysis.py <cleaned_dir> <results_dir>
ROOT=Path(sys.argv[1])
OUT=Path(sys.argv[2]); OUT.mkdir(exist_ok=True)
s=pd.read_csv(OUT/'nhanes_staged.csv',low_memory=False)
for c in ['female','asian','cvd','mort_elig','t2d','dm_dx','dm_med','htn_dx','htn_med','lipid_med','smoke','dialysis']:
 s[c]=s[c].astype('boolean')
A={}
for p,col in [('full','st_full'),('full_base','st_base'),('nouacr','st_free')]:
 new=C.stage_profile(s,p)
 A[p+'_stage_mismatches']=int((new.stage!=s[col]).sum())
 A[p+'_dm_mismatches']=int((new.t2d!=s.t2d).sum())
clean=pd.read_csv(ROOT/'nhanes_clean.csv',low_memory=False)
fix=pd.read_csv(ROOT/'nhanes_lmf_permth_fixed.csv')
j=clean.merge(fix,left_on='seqn',right_on='SEQN',how='left',validate='one_to_one')
fu=j.PERMTH_EXM_fix.fillna(j.PERMTH_INT_fix)
A['mortality_time_mismatches']=int((~np.isclose(j.fu_months,fu,equal_nan=True)).sum())
A['missing_prevent_cvdfree']=int(s.loc[s.cvd==False,'prev_base'].isna().sum())
A['kidney_failure_without_cvd_stages']=s.loc[(s.egfr_cr<15)&(s.cvd==False),'st_full'].value_counts().to_dict()
A['a300_count']=int((s.uacr==300).sum())
g=s[s.t2d&(s.st_free==2)]
A['hidden_n']=len(g);A['hidden_alb_n']=int((g.uacr>=30).sum())
A['hidden_prevalence']=C.svy_prop((g.uacr>=30).astype(float),g.w_mec,g.strata,g.psu)
A['diagnosis_missing']=int(g.dm_dx.isna().sum())
A['missing_diag_alb_pct']=float(np.average((g.uacr>=30)[g.dm_dx.isna()],weights=g.w_mec[g.dm_dx.isna()])*100)
m=s[(s.mort_elig==True)&s.death.notna()&s.fu_months.notna()&(s.cvd==False)].copy()
m['fu_y']=m.fu_months.clip(lower=.5)/12;m['fem']=m.female.astype(float)
for r in ['NH Black','Hispanic','NH Asian','Other']:m['r_'+r.replace(' ','_')]=(m.race==r).astype(float)
base=['age','fem','r_NH_Black','r_Hispanic','r_NH_Asian','r_Other']
m['smk']=m.smoke.astype(float);m['bpm']=m.htn_med.fillna(False).astype(float);m['lpm']=m.lipid_med.fillna(False).astype(float);m['tchdl']=m.tc/m.hdl
full=base+['smk','sbp','bpm','hba1c','egfr_cr','bmi','tchdl','lpm']
rows=[]
for scheme,col in [('reference','st_full'),('without_uacr','st_free')]:
 for pop in ['all','diabetes']:
  d=m[m.t2d].copy() if pop=='diabetes' else m.copy()
  d['g01']=(d[col]<=1).astype(float);d['galb']=((d[col]==2)&(d.uacr>=30)).astype(float);d['g3']=(d[col]==3).astype(float)
  groups=['galb','g3'] if pop=='diabetes' else ['g01','galb','g3']
  for model,cov in [('model1',base),('model2',full),('landmark2y',base)]:
   if pop=='all' and model!='model1':continue
   x=d.copy()
   if model=='landmark2y':x=x[x.fu_y>2].copy();x['fu_y']-=2
   for ev in ['death','death_cvd']:
    z=x[cov+groups+['fu_y',ev,'w_mec','sp']].dropna().copy();z['ww']=z.w_mec/z.w_mec.mean();z.drop(columns='w_mec',inplace=True)
    const=[c for c in cov if z[c].std()==0];z.drop(columns=const,inplace=True)
    fit=CoxPHFitter().fit(z,'fu_y',ev,weights_col='ww',cluster_col='sp',robust=True)
    for group in ['ref']+groups:
     mask=(x[col]==2)&(x.uacr<30) if group=='ref' else x[group]==1
     q=x.loc[mask & x.index.isin(z.index)]
     hr=[1.,1.,1.];p=None
     if group!='ref':
      r=fit.summary.loc[group];hr=[float(np.exp(r[k])) for k in ['coef','coef lower 95%','coef upper 95%']];p=float(r.p)
     rows.append(dict(scheme=scheme,population=pop,model=model,outcome=ev,group=group,n=len(q),events=int(q[ev].sum()),rate=1000*np.average(q[ev],weights=q.w_mec)/np.average(q.fu_y,weights=q.w_mec),HR=hr[0],lo=hr[1],hi=hr[2],p=p,model_n=len(z)))
    if pop=='diabetes' and model=='model1' and ev=='death_cvd':
     # Robust direct contrast uses the covariance returned by the same fitted model.
     # Lifelines variance_matrix_ is model-based; refit with stage 3 as reference instead.
     zz=z.copy();zz['gA1']=1-zz.galb-zz.g3;zz.drop(columns='g3',inplace=True)
     ff=CoxPHFitter().fit(zz,'fu_y',ev,weights_col='ww',cluster_col='sp',robust=True)
     r=ff.summary.loc['galb'];A[scheme+'_A23_vs_stage3']={k:float(r[k]) for k in ['exp(coef)','exp(coef) lower 95%','exp(coef) upper 95%','p']}
pd.DataFrame(rows).to_csv(OUT/'mortality_reanalysis.csv',index=False)
# Isolated profile correction: forbid variables absent from the intended analytic extract.
prs=[]
for profile in ['nouacr','hrs','share','clhls']:
 d=s.copy()
 if profile=='hrs':
  for c in ['bmi','waist','sbp','dbp','htn_med','dm_dx','dm_med','lipid_med','smoke']:d[c]=np.nan
 if profile=='share':d['fpg']=np.nan;d['tg']=np.nan
 sp=C.stage_profile(d,profile).stage
 valid=s.egfr_cys.notna()&s.bmi_self.notna()&s.w_card.notna() if profile=='share' else pd.Series(True,index=s.index)
 ww=s.w_card if profile=='share' else s.w_mec
 A[profile+'_profile_changed_by_masking']=int((sp!=C.stage_profile(s,profile).stage)[valid].sum())
 for population,mask in [('All',valid),('Diabetes',valid&s.t2d)]:
  r={'profile':profile,'population':population,'n':int(mask.sum())}
  for key,cond in [('agree',sp==s.st_full),('under',sp<s.st_full),('over',sp>s.st_full),('s34_ref',s.st_full>=3),('s34_prof',sp>=3),('s0_ref',s.st_full==0),('s0_prof',sp==0)]:
   p,se,_=C.svy_prop(cond[mask].astype(float),ww[mask],s.strata[mask],s.psu[mask]);r[key]=C.fmt_pct(p,se)
  r['kappa']=round(C.weighted_kappa(s.st_full[mask],sp[mask],ww[mask]),3);prs.append(r)
pd.DataFrame(prs).to_csv(OUT/'profile_emulation_corrected.csv',index=False)
# Fasting sensitivity restricted to 2003 onward; supplied extract lacks WTSAF4YR.
for pop in ['all','diabetes']:
 mm=(s.cycle>=2003)&s.w_fast.notna()&s.fpg.notna()&s.tg.notna()
 if pop=='diabetes':mm &= s.t2d
 A['fasting_2003_2018_'+pop]=C.svy_prop((s.st_full>s.st_free)[mm].astype(float),s.w_fast[mm],s.strata[mm],s.psu[mm])
json.dump(A,open(OUT/'audit_summary.json','w'),indent=2,default=lambda x:int(x) if isinstance(x,np.integer) else float(x))
print(json.dumps(A,indent=2))
print(pd.DataFrame(rows).query("population=='diabetes' and model=='model1' and outcome=='death_cvd'").to_string(index=False))
