"""Add optimized Proposed-6-K using the original matched simulation protocols.
Prior benchmark rows are retained from the archived, executed simulations."""
import os,sys
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
P=Path(__file__).resolve().parent; W=P.parent;sys.path.insert(0,str(W))
import numpy as np,pandas as pd
import reproduce as r,extend as e
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
B=P/'base';E=P/'extension';B.mkdir(exist_ok=True);E.mkdir(exist_ok=True)
c=pd.read_csv(W/'minimax/data/coordinates.csv'); K=c[c.design=='Proposed-6-K'][['a1','a2','a3']].to_numpy()
def base():
    # Rerun all base designs under original 10-trial protocol including K.
    r.DESIGNS['Proposed-6-K']=K
    audit,finite=r.subset_audit();trials,summary=r.run_nominal(audit)
    # Existing sensitivity design set plus K, using the same seeds and identical protocol.
    sens,ss=r.run_sensitivity(trials)
    out=[]
    for rms in r.PERTURBATIONS:
        for j in range(r.TRIALS):
            a=K if rms==0 else r.perturb(K,rms,r.rng_for(5,6,j))
            rr=r.estimate_trial(K,r.PHOTONS,2,j,actual=a)
            out.append(dict(design='Proposed-6-K',rms_degrees=rms,trial=j+1,min_actual_rank=min(np.linalg.matrix_rank(r.instrument(a)[list(kept)]) for _,kept in r.masks(6,2)),**{k:rr[k] for k in r.ERROR_METRICS}))
    sens=pd.concat([sens,pd.DataFrame(out)],ignore_index=True);ss=r.summarize(sens,['design','rms_degrees'])
    v,noise=r.validation_and_mask_noise()
    states,counts,g=r.generated_measurements(r.instrument(K),r.PHOTONS,2,100,r.STATES)
    extra=[]
    for erased,kept in r.masks(6,2):
        wk=r.instrument(K)[list(kept)];fit=r.project_stokes(r.solve_survivors(wk,counts[:,kept],g));extra.append(dict(design='Proposed-6-K',erased_channels=r.channel_label(erased),kappa_2=np.linalg.cond(wk),**r.errors(states,fit)))
    noise=pd.concat([noise,pd.DataFrame(extra)],ignore_index=True)
    ab=r.run_projection_ablation(trials);ab['design']='Proposed-6'
    a=[]
    for j in range(r.TRIALS):
        wo=r.estimate_trial(K,r.PHOTONS,2,j,project=False);wi=r.estimate_trial(K,r.PHOTONS,2,j)
        a.append(dict(design='Proposed-6-K',trial=j+1,quv_rmse_without=wo['quv_rmse'],quv_rmse_with=wi['quv_rmse'],s0_rmse_without=wo['relative_s0_rmse'],s0_rmse_with=wi['relative_s0_rmse'],preprojection_outside_fraction=wo['preprojection_outside_fraction']))
    ab=pd.concat([ab,pd.DataFrame(a)],ignore_index=True)
    st=[]
    for n,a in r.DESIGNS.items():
        for i,(x,y,z) in enumerate(a,1):
            st.append((n,i,x,y,z,np.degrees(np.arctan2(y,x))/2 if x or y else np.nan,np.degrees(np.arcsin(np.clip(z,-1,1)))/2))
    files={'analyzer_states':pd.DataFrame(st,columns='design channel a1 a2 a3 psi_deg chi_deg'.split()),'subset_audit':audit,'figure4_plot_values':finite,'monte_carlo_trials':trials,'nominal_summary':summary[summary.photons==r.PHOTONS],'photon_sweep':summary[summary.erasures==2],'misalignment_trials':sens,'misalignment_summary':ss,'projection_ablation':ab,'noiseless_validation':v,'subset_noise':noise}
    for n,f in files.items():f.to_csv(B/(n+'.csv'),index=False)
    print('Base simulations complete',flush=True)
def ci(x):return t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
def ext():
    tasks=[('Proposed-6-K',K,60000,0.,j,0) for j in range(30)]
    tasks.extend(('Proposed-6-K',K,ph,ang,j,1) for ph in r.BUDGETS for ang in r.PERTURBATIONS for j in range(30))
    with ProcessPoolExecutor(max_workers=8) as ex:
        rr=[]
        for i,ret in enumerate(ex.map(e.worker,tasks,chunksize=3)):
            rr.extend(ret)
            if (i+1)%150==0:print('Extension tasks',i+1,'/',len(tasks),flush=True)
    d=pd.DataFrame(rr,columns='design photons angle_deg trial mode mask draws usable mse mse_s0'.split());d['mask_pair']=['%d+%d'%tuple(e.MASKS[int(m)]+1) for m in d['mask']]
    old=pd.read_csv(W/'new_data/validation_raw.csv')
    d=pd.concat([old,d],ignore_index=True);d.to_csv(E/'validation_raw.csv',index=False)
    names=d.design.unique()
    v=pd.read_csv(W/'new_data/design_vectors.csv');v=pd.concat([v,pd.DataFrame([('Proposed-6-K',i+1,*z) for i,z in enumerate(K)],columns=v.columns)],ignore_index=True);v.to_csv(E/'design_vectors.csv',index=False)
    for f in ['opt_history.csv','opt_final.csv','opt_vectors.csv','failure_weights.csv']:
        (E/f).write_bytes((W/'new_data'/f).read_bytes())
    nom=d[d['mode']==0].copy();nom['rmse']=np.sqrt(nom.mse);nom['rmse_s0']=np.sqrt(nom.mse_s0)
    nom.groupby(['design','mask','mask_pair'],sort=False).agg(rmse=('rmse','mean'),ci=('rmse',ci),rmse_s0=('rmse_s0','mean'),ci_s0=('rmse_s0',ci),mse=('mse','mean'),draws=('draws','sum'),usable=('usable','sum')).reset_index().to_csv(E/'mask_summary.csv',index=False)
    d['sqsum']=d.mse*d.usable;d['sqsum0']=d.mse_s0*d.usable
    dt=d.groupby(['design','photons','angle_deg','trial','mode']).agg(sqsum=('sqsum','sum'),sqsum0=('sqsum0','sum'),usable=('usable','sum'),draws=('draws','sum')).reset_index()
    dt['rmse']=np.sqrt(dt.sqsum/dt.usable);dt['rmse_s0']=np.sqrt(dt.sqsum0/dt.usable);dt['availability']=dt.usable/dt.draws;dt.to_csv(E/'trial_summary.csv',index=False)
    dt.groupby(['design','photons','angle_deg','mode']).agg(rmse=('rmse','mean'),ci=('rmse',ci),rmse_s0=('rmse_s0','mean'),availability=('availability','mean')).reset_index().to_csv(E/'grid_summary.csv',index=False)
    for fn,tab in [('paired_nominal',dt[dt['mode']==0].pivot(index='trial',columns='design',values='rmse')),('paired_worst',nom.groupby(['design','trial']).rmse.max().unstack(0))]:
        a=[]
        for n in tab:
            x=tab[n]-tab['TriRing-6'];a.append((n,tab[n].mean(),x.mean(),x.mean()-ci(x),x.mean()+ci(x)))
        pd.DataFrame(a,columns='design worst_trial_mean_rmse difference_vs_ring ci_lo ci_hi'.split()).to_csv(E/(fn+'.csv'),index=False)
    g=dt[dt['mode']==1].pivot(index=['photons','angle_deg','trial'],columns='design',values='rmse');a=[]
    for n in g:
        for (ph,ang),x in (g[n]-g['TriRing-6']).groupby(level=[0,1]):
            a.append((n,ph,ang,x.mean(),x.mean()-ci(x),x.mean()+ci(x)))
    pd.DataFrame(a,columns='design photons angle_deg difference_vs_ring ci_lo ci_hi'.split()).to_csv(E/'paired_grid.csv',index=False)
    a=[]
    for n,z in v.groupby('design',sort=False):
        for j,wk in enumerate(e.rows(z[['a1','a2','a3']].to_numpy())[e.KEEP]):
            rank=np.linalg.matrix_rank(wk);a.append((n,j,rank,np.linalg.cond(wk) if rank==4 else np.nan))
    pd.DataFrame(a,columns='design mask rank kappa'.split()).to_csv(E/'mask_condition.csv',index=False)
    a=[];fw=pd.read_csv(E/'failure_weights.csv')
    for (sk,co),f in fw.groupby(['skew','pair_multiplier']):
        weights=f.sort_values('mask').probability.to_numpy()
        for n in names:
            z=nom[nom.design==n].pivot(index='trial',columns='mask',values='mse').to_numpy()
            avail=(np.isfinite(z)*weights).sum(axis=1);risk=np.sqrt(np.nansum(z*weights,axis=1)/avail)
            a.append((n,sk,co,risk.mean(),ci(pd.Series(risk)),avail.mean()))
    pd.DataFrame(a,columns='design skew pair_multiplier rmse ci availability'.split()).to_csv(E/'failure_risk.csv',index=False)
    print('Extension simulations complete',flush=True)
if __name__=='__main__':base();ext()
