#!/usr/bin/env python3
"""CPU-only retrospective audit/analysis; never loads a model or calls a GPU."""
import csv,gzip,hashlib,json,math,time,zipfile,collections
from pathlib import Path
import numpy as np
from post_e18_patch_reader import Reader
ROOT=Path(__file__).resolve().parents[1]; BASE=ROOT/'results/remote-runs'
OUT=BASE/'POST-E18-OPT-EVIDENCE-20261130'
E1=BASE/'RQ1-E01-OPT350M-20261126-42087'; E2=BASE/'RQ1-E02-OPT350M-20261126-42034/full'
E5=BASE/'RQ1-E05-OPT350M-20261126-42034'; E6=BASE/'RQ1-E06-OPT350M-20261126-42034'; E10=BASE/'RQ1-E10-SDCX-20261127-42143/opt'
TASKS=('hellaswag','piqa','arc_easy','winogrande'); FITS=(0,17,33); BUDGETS=(2,4,8,16,32,64,128)
METHODS=('ternrefine_cpsr','qgp_addition_only','qgp_removal_only','qgp_free_occupancy','random_addition','random_removal')
PRIMARY={t:('acc' if t=='winogrande' else 'acc_norm') for t in TASKS}; SOURCES={}
REPS=10000; SEED=20261130

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def record(p):
 p=p.resolve(); SOURCES[str(p.relative_to(ROOT))]=sha(p); return p
def read(p):return json.loads(record(p).read_text())
def save(name,data):
 (OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvsave(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def ids_sha(ids):return hashlib.sha256(('\n'.join(ids)+'\n').encode()).hexdigest()
def ekey(f,m,b):return f'fit{f}_{m}_b{b}'
def actions(p):
 out=set()
 for mod,a in p.items():
  l,proj=mod.split('/')
  for row in zip(*(a[k].tolist() for k in ('rows','cols','old_state','new_state'))):out.add((int(l),proj,*map(int,row)))
 return out
def fingerprint(a):return hashlib.sha256(json.dumps(sorted(a),separators=(',',':')).encode()).hexdigest()
def boot(v,rng):
 u,c=np.unique(v,return_counts=True)
 return rng.multinomial(len(v),c/len(v),size=REPS)@u/len(v)
def interval(x):return [float(v) for v in np.quantile(x,[.025,.975])]

def main():
 start=time.time();OUT.mkdir(parents=True,exist_ok=True)
 e1=read(E1/'result.json'); e5=read(E5/'manifest.json'); e2=read(E2/'manifest.json')
 heldpath=E1/'heldout/RQ1-E01-HELDOUT-OPT350M-20261126-42087-r2/result.json'; held=read(heldpath)
 historical=read(E6/'historical.json'); decisions=read(E10/'frozen_decisions.json'); lang=read(E10/'language.json')
 e3=read(BASE/'RQ1-E03-OPT350M-20261126/result.json')
 assert e1['status']==e5['status']==e2['status']=='complete'
 for k,p in [('e01_selection_sha256',E1/'result.json'),('e01_sparse_patches_sha256',E1/'sparse_patches.pt'),('e01_heldout_sha256',heldpath),('e02_manifest_sha256',E2/'manifest.json')]:assert e5[k]==sha(record(p)),k
 assert e1['q0_state_sha256']==e5['q0_state_sha256']==e2['q0_state_sha256']==decisions['q0']
 assert decisions['reload']['q0_deployed_weight_sha256']==e1['q0_deployed_weight_sha256']
 for f in FITS:assert decisions['data']['fit_windows'][str(f)]['token_ids_sha256']==e1['data']['fit_windows'][str(f)]['token_ids_sha256']
 assert decisions['data']['selection_token_ids_sha256']==e1['data']['selection_token_ids_sha256']
 hlookup={r['endpoint']:r for r in historical}; hr={(r['fit_sequence_offset'],r['method'],r['budget_per_layer']):r for r in held['endpoints']}
 selections={}; runlookup={}
 for run in e1['runs']:
  f=run['fit_sequence_offset'];runlookup[f]=run
  for r in run['endpoints']:
   key=f'fit{f}_baseline' if r['method']=='baseline' else ekey(f,r['method'],r['changed_coordinates_per_layer'])
   selections[key]=r
 with zipfile.ZipFile(E1/'sparse_patches.pt') as z: bundle=Reader(z).load()
 assert bundle['q0_state_sha256']==e1['q0_state_sha256']
 mappings={p.stem:read(p) for p in sorted((E5/'endpoints').glob('*.json'))}; assert len(mappings)==130
 caches={}; scores={}; registry=[]; patchsets={}; ordered=None; protocol_ref=None; validations=[]
 for i,(name,m) in enumerate(mappings.items()):
  assert m['complete']
  if m['source_type']=='e02_reuse':rp=E2/m['source_endpoint']/'lm_eval_result.json'
  else:rp=E5/'states'/m['source_endpoint'][:16]/'lm_eval_result.json'
  sp=rp.with_name('lm_eval_samples.jsonl.gz')
  if rp not in caches:
   d=read(rp); assert d['status']=='complete'; assert sha(record(sp))==d['samples_sha256']
   raw={t:[] for t in TASKS}
   with gzip.open(sp,'rt') as f:
    for line in f:
     r=json.loads(line);t=r['task'];assert r['endpoint']==d['endpoint'] and r['metric']==PRIMARY[t]
     assert r['score'] in (0,1);raw[t].append(r)
   ids={};arr={}
   for t in TASKS:
    rows=sorted(raw[t],key=lambda r:int(r['doc_id'])); ids[t]=[str(r['sample_id']) for r in rows]
    assert len(set(ids[t]))==len(ids[t]); assert [int(r['doc_id']) for r in rows]==list(range(len(rows)))
    arr[t]=np.array([r['score'] for r in rows],dtype=np.int8)
    assert len(rows)==d['sample_count_by_task'][t]
    assert abs(float(arr[t].mean())-d['results'][t][PRIMARY[t]+',none'])<1e-12
   if ordered is None:ordered=ids
   assert ids==ordered
   p=d['protocol'];proto={k:p.get(k) for k in ['evaluator','tasks','num_fewshot','full_split','batch_size','max_length','seed','limit']}
   proto['version']=p.get('evaluator_version',p.get('version'));proto['primary_metrics']=PRIMARY;proto['task_versions']=d['versions']
   if protocol_ref is None:protocol_ref=proto
   assert proto==protocol_ref,(name,proto,protocol_ref)
   caches[rp]=(d,arr,ids,proto)
  d,arr,ids,proto=caches[rp];scores[name]=arr
  if name=='bf16_reference':assert m['state_sha256'] is None and d['state_info']['state_sha256']=='original_weights'
  else:assert d['state_info']['state_sha256']==m['state_sha256'],name
  if m.get('source_result_sha256'):assert m['source_result_sha256']==sha(rp)
  if m.get('source_samples_sha256'):assert m['source_samples_sha256']==sha(sp)
  s=selections.get(name,{}); info=m.get('state_info',{});f=info.get('fit_offset');method=s.get('method','bf16_reference');budget=s.get('changed_coordinates_per_layer',0)
  h=hlookup.get(name);hh=hr.get((f,method,budget))
  if h:assert h['state_sha256']==m['state_sha256'] and abs(h['selection_delta']-s['delta_selection_nll_vs_q0'])<1e-7
  if hh:assert hh['state_sha256']==m['state_sha256']
  row={'endpoint':name,'source_run':'E01_E02_E05','model':'facebook/opt-350m','quantizer':'affine','modules':'Q/K','dtype':'BF16','tau':.75,'q0_sha256':e1['q0_state_sha256'],'qk_state_sha256':m['state_sha256'],'full_model_sha256':'not_recorded','tokenizer_revision_sha256':'not_recorded','identity_status':'shared_lineage_and_QK_verified_full_model_hash_missing','fit':f,'method':method,'budget_per_layer':budget,'actual_coordinates':s.get('changed_coordinates',0),'additions':s.get('additions',0),'removals':s.get('removals',0),'selected_by_original_NLL':m.get('selected_by_e01_validation',False),'original_selected_budget':m.get('e01_selected_budget_per_layer'),'fit_token_sha256':e1['data']['fit_windows'].get(str(f),{}).get('token_ids_sha256','not_applicable'),'selection_token_sha256':e1['data']['selection_token_ids_sha256'],'fit_nll':runlookup[f]['fit_nll_at_q0']+h['fit_delta'] if h else None,'fit_delta_nll':h['fit_delta'] if h else None,'selection_nll':s.get('selection_nll'),'predicted_delta_nll':-s.get('qgp_score_sum',0),'selection_delta_nll':s.get('delta_selection_nll_vs_q0'),'w2_nll':hh['heldout_nll']['wikitext2_test_nll'] if hh else None,'c4_nll':hh['heldout_nll']['c4_validation_nll'] if hh else None,'result_source':str(rp.relative_to(ROOT)),'sample_source':str(sp.relative_to(ROOT)),'samples_sha256':d['samples_sha256'],'historical_scoring_seconds':d.get('elapsed_sec'),'historical_fit_gradient_calls':1 if f is not None else 0,'cost_note':'source scoring time shared by aliases; do not sum logical rows','cache_complete':True}
  if method=='baseline':row.update(w2_nll=held['baseline_q0']['wikitext2_test_nll'],c4_nll=held['baseline_q0']['c4_validation_nll'])
  if name=='bf16_reference':row.update(quantizer='none',modules='full_model_reference',tau=None,q0_sha256=None,identity_status='BF16_reference_no_complete_checkpoint_hash')
  for t in TASKS:row[t+'_accuracy']=float(arr[t].mean());row[t+'_n']=len(arr[t]);row[t+'_ids_sha256']=ids_sha(ids[t])
  row['macro_accuracy']=sum(row[t+'_accuracy'] for t in TASKS)/4
  if method in METHODS:
   patch=bundle['fit_windows'][str(f)][f'{method}/b{budget}'];aset=actions(patch);assert len(aset)==row['actual_coordinates']
   assert collections.Counter(x[0] for x in aset)==dict.fromkeys(range(24),budget)
   assert sum(x[4]==0 for x in aset)==row['additions'];assert sum(x[5]==0 for x in aset)==row['removals']
   patchsets[name]=aset;row['action_fingerprint']=fingerprint(aset)
  registry.append(row)
  validations.append({'endpoint':name,'state_hash_match':None if name=='bf16_reference' else True,'identity_note':'original_weights sentinel, no hash' if name=='bf16_reference' else 'QK state hash matched','sample_sha_match':True,'ordered_ids_match':True,'metric_mean_match':True,'protocol_match':True})
  if i%25==0:print('cache',i+1,'/',len(mappings),flush=True)
 rows={r['endpoint']:r for r in registry}
 state_groups=collections.defaultdict(list)
 for r in registry:state_groups[r['qk_state_sha256'] or 'bf16_reference'].append(r['endpoint'])
 for aliases in state_groups.values():
  for n in aliases[1:]:
   for t in TASKS:assert np.array_equal(scores[n][t],scores[aliases[0]][t])
 save('state_registry.json',{'unique_quantized_QK_hashes':len(state_groups)-1,'BF16_reference_without_hash':1,'groups':[{'state_identity':k,'aliases':v,'scoring_seconds_once':rows[v[0]]['historical_scoring_seconds'],'sample_source':rows[v[0]]['sample_source']} for k,v in state_groups.items()]})
 # Reconcile E10 action-list hashes (different hash domain) to E01 state hashes by exact edits.
 fp_to_name={fingerprint(a):name for name,a in patchsets.items()};fp_to_name[fingerprint(set())]='fit0_baseline'
 e10registry=[]; e10equiv=[]
 for f in FITS:
  fit=decisions['fits'][str(f)]
  for policy,pol in fit['policies'].items():
   tag=pol['selected'];a={tuple(x[:6]) for x in decisions['states'][tag]['actions']};finger=fingerprint(a)
   matched=fp_to_name.get(finger); assert matched is not None,(f,policy)
   er={'fit':f,'policy':policy,'e10_action_hash':tag,'e01_endpoint':matched,'qk_state_sha256':rows[matched]['qk_state_sha256'],'actual_coordinates':len(a),'accepted_blocks':str(pol.get('accepted_blocks',[])),'validation_count':pol.get('validations'),'validation_seconds':pol.get('seconds')}
   e10registry.append(er)
   sr=E10/f'state_{tag}_samples.jsonl.gz';record(sr);got={'piqa':{},'arc_easy':{}}
   with gzip.open(sr,'rt') as z:
    for line in z:
     t,sid,val=json.loads(line);assert sid not in got[t];got[t][sid]=val
   for t in got:
    assert set(got[t])==set(ordered[t]);assert [got[t][sid] for sid in ordered[t]]==scores[matched][t].tolist()
   lr=lang['fits'][str(f)]['rows'][tag];assert abs(lr['selection_delta']-rows[matched]['selection_delta_nll'])<1e-6
   if lr.get('heldout_delta'):
    for short,field in [('w2','w2_nll'),('c4','c4_nll')]:
     v=lang['heldout_q0'][short]+lr['heldout_delta'][short]
     if rows[matched][field] is not None:assert abs(rows[matched][field]-v)<1e-6
     rows[matched][field]=v
   for r in registry:
    if r['endpoint']==matched:r['fit_nll']=lang['fits'][str(f)]['q0_fit']+lr['fit_delta']
  for space in ['addition','removal','free','cpsr']:
   pp=fit['policies'];tags=[pp[f'c_{space}_{suffix}']['selected'] for suffix in ['prefix','sdc','x']]
   e10equiv.append({'fit':f,'space':space,'same_selected_actions':len(set(tags))==1,'accepted_all_four':pp[f'c_{space}_sdc']['accepted_blocks']==[0,1,2,3]})
 assert all(x['same_selected_actions'] and x['accepted_all_four'] for x in e10equiv)
 # Prefix nesting is directly checked from saved patches; random draws may be non-nested.
 nesting=[]
 for f in FITS:
  for m in METHODS:
   for b0,b1 in zip(BUDGETS,BUDGETS[1:]):
    a=patchsets[ekey(f,m,b0)];b=patchsets[ekey(f,m,b1)]
    nesting.append({'fit':f,'method':m,'budget_from':b0,'budget_to':b1,'nested':a.issubset(b),'removed_actions':len(a-b),'added_actions':len(b-a)})
 # Candidate coverage describes saved score slots, never real-gain recall.
 candidate=[]
 for f in FITS:
  cp=record(E6/f'fit{f}_candidate_cache.npz');assert sha(cp)==decisions['sources'][str(f)]['candidate_cache_sha256']
  z=np.load(cp,allow_pickle=False);finite=positive=slots=groups=0
  for l in range(24):
   ss=z[f'L{l}_scores'];idx=z[f'L{l}_indices'];assert ss.shape==idx.shape and ss.shape[1]==4
   assert np.all((idx>=0)&(idx<128));assert np.all(np.diff(np.sort(idx,axis=1),axis=1)>0)
   valid=np.isfinite(ss)&(idx>=0);finite+=int(valid.sum());positive+=int(((ss>0)&valid).sum());slots+=ss.size;groups+=len(ss)
  candidate.append({'fit':f,'cache_sha256':sha(cp),'groups':groups,'score_slots':slots,'finite_legal_slots':finite,'positive_predicted_slots':positive,'fixed_sign_toggle_space':groups*128,'saved_fraction':finite/(groups*128),'coverage_definition':'two additions and two removals per group; truncated score pool','measured_pool_outside_single_edit_gain_count':0,'true_beneficial_recall':None,'full_gradient_tensor_saved_in_these_artifacts':False})
 # Freeze all exploratory contrasts before computing task differences.
 specs=[]
 for b in BUDGETS:
  for m in METHODS:
   if m!='qgp_addition_only':specs.append((f'matched_b{b}_{m}_minus_Addition',[ekey(f,m,b) for f in FITS],[ekey(f,'qgp_addition_only',b) for f in FITS],'matched_budget'))
 for m in METHODS:
  for b0,b1 in zip(BUDGETS,BUDGETS[1:]):specs.append((f'adjacent_{m}_{b1}_minus_{b0}',[ekey(f,m,b1) for f in FITS],[ekey(f,m,b0) for f in FITS],'adjacent_budget'))
 selected={m:[next(r['endpoint'] for r in registry if r['fit']==f and r['method']==m and r['selected_by_original_NLL']) for f in FITS] for m in METHODS}
 for m in METHODS:
  specs.append((f'original_selected_{m}_minus_Addition',selected[m],selected['qgp_addition_only'],'original_selection'))
 specs.append(('original_selected_Addition_minus_Q0',selected['qgp_addition_only'],[f'fit{f}_baseline' for f in FITS],'baseline'))
 save('contrast_registry.json',{'frozen_before_this_reanalysis_statistics':True,'historical_outcomes_already_exposed':True,'interpretation':'exploratory; no multiplicity-adjusted confirmatory claim','contrasts':[{'id':n,'candidate':a,'baseline':b,'family':family} for n,a,b,family in specs]})
 rng=np.random.default_rng(SEED); comparisons=[]
 for name,aa,bb,family in specs:
  tasks={};macroboot=np.zeros(REPS);fitmacro=np.zeros(3); perfitboots=np.zeros((3,REPS))
  for t in TASKS:
   diff=np.stack([scores[a][t].astype(float)-scores[b][t] for a,b in zip(aa,bb)])
   avg=diff.mean(axis=0);dist=100*boot(avg,rng);macroboot+=dist/4
   fitstats=[]
   for i,f in enumerate(FITS):
    ds=100*boot(diff[i],rng);perfitboots[i]+=ds/4;fitmacro[i]+=100*diff[i].mean()/4
    fitstats.append({'fit':f,'delta_pp':float(100*diff[i].mean()),'ci95_pp':interval(ds)})
   tasks[t]={'delta_pp':float(100*avg.mean()),'ci95_pp':interval(dist),'n':len(avg),'per_fit':fitstats}
  perfit=[{'fit':f,'delta_pp':float(fitmacro[i]),'ci95_pp':interval(perfitboots[i])} for i,f in enumerate(FITS)]
  nr=[rows[a]['selection_nll']-rows[b]['selection_nll'] for a,b in zip(aa,bb)]
  comparisons.append({'id':name,'family':family,'candidate':aa,'baseline':bb,'macro_delta_pp':sum(x['delta_pp'] for x in tasks.values())/4,'macro_ci95_pp':interval(macroboot),'tasks':tasks,'per_fit_macro':perfit,'selection_nll_delta_by_fit':nr,'selection_nll_delta_mean':sum(nr)/3})
 assert next(c for c in comparisons if c['id']=='original_selected_qgp_addition_only_minus_Addition')['macro_ci95_pp']==[0.,0.]
 for c in comparisons:
  assert abs(c['macro_delta_pp']-np.mean([x['delta_pp'] for x in c['per_fit_macro']]))<1e-10
 # Raw residuals, adjacent changes, and direct matched comparisons. No new candidate selection.
 residual=[]
 for r in registry:
  if r['method'] in METHODS:
   residual.append({k:r[k] for k in ['endpoint','fit','method','budget_per_layer','predicted_delta_nll','selection_delta_nll','fit_nll','fit_delta_nll','w2_nll','c4_nll','macro_accuracy']} | {'selection_prediction_residual':r['selection_delta_nll']-r['predicted_delta_nll'],'fit_prediction_residual':r['fit_delta_nll']-r['predicted_delta_nll']})
 cmpflat=[]
 for c in comparisons:
  x={k:c[k] for k in ['id','family','macro_delta_pp','selection_nll_delta_mean']};x['macro_ci_low_pp'],x['macro_ci_high_pp']=c['macro_ci95_pp']
  for t in TASKS:x[t+'_delta_pp']=c['tasks'][t]['delta_pp']
  for f,r in zip(FITS,c['per_fit_macro']):x[f'fit{f}_macro_delta_pp']=r['delta_pp']
  cmpflat.append(x)
 csvsave('endpoint_registry.csv',registry);csvsave('e10_policy_registry.csv',e10registry);csvsave('paired_contrasts.csv',cmpflat);csvsave('prediction_residuals.csv',residual);csvsave('prefix_nesting.csv',nesting)
 exposure=[{'dataset':t,'n':len(ordered[t]),'ordered_ids_sha256':ids_sha(ordered[t]),'role':'historically exposed development data; not new confirmation','source':'E02/E05 full evaluation'} for t in TASKS]
 exposure += [{'dataset':'Wikitext2 train','n':e1['data']['fit_windows'][str(f)]['target_tokens'],'ordered_ids_sha256':e1['data']['fit_windows'][str(f)]['token_ids_sha256'],'role':f'fit window {f}','source':'E01'} for f in FITS]
 exposure += [{'dataset':'Wikitext2 validation','n':e1['data']['selection_target_tokens'],'ordered_ids_sha256':e1['data']['selection_token_ids_sha256'],'role':'repeatedly exposed model selection','source':'E01'}]
 for k,v in held['data'].items():
  if isinstance(v,dict) and v.get('token_ids_sha256'):exposure.append({'dataset':k,'n':v.get('target_tokens'),'ordered_ids_sha256':v['token_ids_sha256'],'role':'historically exposed diagnostic data','source':'E01 heldout'})
 csvsave('data_exposure_ledger.csv',exposure)
 save('protocol_compatibility.json',{'status':'passed_with_identity_limit','logical_endpoints':130,'unique_result_files':len(caches),'sample_counts':{t:len(ordered[t]) for t in TASKS},'unique_quantized_QK_hashes':len(state_groups)-1,'BF16_reference_without_hash':1,'manifest_completed_states_count':len(e5['completed_states']),'count_note':'110 manifest entries omit 18 edited E02 reuse states; logical mappings resolve to 127 QK hashes plus one BF16 reference','protocol':protocol_ref,'validated':validations,'e10_policy_aliases':len(e10registry),'e10_samples_exactly_match_E05':True,'limitations':['Q/K state and deployment hashes verified against historical lineage; complete checkpoint and non-QK tensor hashes were not recorded.','Tokenizer ID and shared sample hashes verified; tokenizer revision fingerprint missing.','Retrospective comparison supported within frozen lineage; not sufficient to certify arbitrary future checkpoint cache reuse.']})
 save('candidate_coverage.json',{'windows':candidate,'E01_patch_count':len(patchsets),'unique_edits_by_fit':{str(f):len(set().union(*(a for n,a in patchsets.items() if n.startswith(f'fit{f}_')))) for f in FITS},'P2_A_triggered':False,'reason':'Truncated score coverage exists, but no eligible OPT pool-outside true-single-edit outcomes establish recoverable omission.'})
 save('composition_gap.json',{'e10_equivalence':e10equiv,'prefix_nesting':nesting,'full_subset_oracle_available':False,'selection_regret':None,'P2_B_triggered':False,'reason':'No observed same-pool OPT non-prefix advantage; prediction residuals alone do not establish recoverable combinatorial regret.'})
 save('analysis.json',{'status':'complete','scope':'P0/P1 offline OPT evidence reanalysis','bootstrap':{'reps':REPS,'seed':SEED,'unit':'within-task paired documents; average fixed-window differences before resampling','interpretation':'descriptive unadjusted percentile intervals, not random-seed uncertainty'},'original_selected_endpoints':selected,'paired_comparisons':comparisons,'new_model_evaluations':0,'new_gradients':0,'GPU_hours':0,'elapsed_seconds':time.time()-start})
 # Standard scientific plots, using existing evaluated curves only.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,2,figsize=(11,7))
 for mi,m in enumerate(METHODS[:4]):
  means=lambda k:[np.mean([rows[ekey(f,m,b)][k] for f in FITS]) for b in BUDGETS]
  axes[0,0].plot(BUDGETS,means('selection_delta_nll'),marker='o',label=m.replace('qgp_',''))
  axes[0,1].plot(BUDGETS,[100*(x-rows['fit0_baseline']['macro_accuracy']) for x in means('macro_accuracy')],marker='o')
  for f in FITS:
   rr=[rows[ekey(f,m,b)] for b in BUDGETS]
   axes[1,0].scatter([r['predicted_delta_nll'] for r in rr],[r['fit_delta_nll'] for r in rr],s=12,color=f'C{mi}',marker={0:'o',17:'s',33:'^'}[f])
   axes[1,1].plot([r['selection_delta_nll'] for r in rr],[100*(r['macro_accuracy']-rows['fit0_baseline']['macro_accuracy']) for r in rr],alpha=.55,marker={0:'o',17:'s',33:'^'}[f],markersize=3,linewidth=.8,color=f'C{mi}')
 for ax in axes[0]:ax.set_xscale('log',base=2);ax.set_xticks(BUDGETS,labels=BUDGETS);ax.set_xlabel('Changed coordinates per layer')
 axes[0,0].set_ylabel('Selection NLL delta vs Q0');axes[0,1].set_ylabel('Four-task Macro delta vs Q0 (pp)');axes[0,0].legend(fontsize=8)
 axes[1,0].set_xlabel('First-order predicted NLL delta');axes[1,0].set_ylabel('Observed fit NLL delta (same data)');axes[1,1].set_xlabel('Selection NLL delta vs Q0');axes[1,1].set_ylabel('Four-task Macro delta vs Q0 (pp)')
 for ax in axes.flat:ax.grid(alpha=.2)
 axes[1,0].set_title('Window markers: 0 = circle, 17 = square, 33 = triangle',fontsize=9)
 fig.suptitle('Existing OPT-350M endpoints: descriptive development evidence')
 fig.tight_layout();fig.savefig(OUT/'evidence_curves.pdf');fig.savefig(OUT/'evidence_curves.png',dpi=170);plt.close(fig)
 # All historical input files are read-only; verify they did not change.
 for rel,old in SOURCES.items():assert sha(ROOT/rel)==old,rel
 save('provenance.json',{'status':'complete','input_files':SOURCES,'runner_sha256':sha(Path(__file__)),'patch_reader_sha256':sha(ROOT/'remote-tools/post_e18_patch_reader.py'),'environment':{'numpy':np.__version__,'matplotlib':matplotlib.__version__},'source_files_unchanged':True,'new_gradients':0,'new_model_evaluations':0,'elapsed_seconds':time.time()-start})
 print('DONE',len(registry),'rows',len(caches),'unique sources',len(comparisons),'contrasts',flush=True)
 for c in comparisons:
  if c['family'] in ['original_selection','baseline']:print(c['id'],round(c['macro_delta_pp'],4),c['macro_ci95_pp'],flush=True)
if __name__=='__main__':main()
