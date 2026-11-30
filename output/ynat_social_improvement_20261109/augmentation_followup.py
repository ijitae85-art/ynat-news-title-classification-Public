"""One declared validation-only follow-up: combine selected C with the existing 695 views."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json,shutil,sys,time,warnings
import numpy as np
from scipy import sparse
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from ynat_modeling.train_text_experiment import read,read_jsonl,check_plan
from ynat_modeling.artifacts import write_json
from ynat_modeling.data import classification_metrics,sha256_file
from ynat_modeling.text_features import TextFeatures,save_text_model,SavedTextClassifier
out=ROOT/'output/ynat_social_improvement_20261109'
plan=check_plan(out);initial=read(out/'selection_before_dev.json')
assert not (out/'dev_evaluation.json').exists()
selected=read(out/'candidates'/initial['selected_candidate']/'validation.json')
spec=dict(selected['candidate'],id='hybrid_social15_c05_aug',augment=True)
assert spec['kind']=='hybrid' and spec['C']==.5 and spec['social_weight']==1.5
now=lambda:datetime.now(timezone(timedelta(hours=9))).isoformat()
write_json(out/'augmentation_followup_plan.json',{'created_at_kst':now(),'candidate':spec,
 'reason':'The initial grid selected C0.5. The C1 typography candidate modestly improved the matched C1 validation macro-F1 and social F1. Test this combination once before Dev.',
 'max_additional_candidates':1,'selection_rule':'Keep initial selected model unless follow-up has higher validation macro-F1 and still beats original B social F1.','uses_new_external_articles':False})
started=time.perf_counter()
train=read_jsonl(out/'prepared/train.jsonl');val=read_jsonl(out/'prepared/val.jsonl');aug=read_jsonl(out/'prepared/social_typography_augmentation.jsonl')
feature=TextFeatures('hybrid');x=feature.fit_transform([r['title'] for r in train]);xv=feature.transform([r['title'] for r in val]);xa=feature.transform([r['title'] for r in aug])
parents={r['parent_guid'] for r in aug};assert parents<={r['guid'] for r in train}
weights=np.asarray([.5 if r['guid'] in parents else 1. for r in train]+[.5]*len(aug));assert weights.sum()==len(train)
y=np.asarray([r['label'] for r in train]+[r['label'] for r in aug]);yv=np.asarray([r['label'] for r in val])
model=LinearSVC(C=.5,class_weight={c:1.5 if c==2 else 1. for c in range(7)},dual='auto',tol=1e-4,max_iter=5000,random_state=42)
with warnings.catch_warnings(record=True) as caught:
 warnings.simplefilter('always');model.fit(sparse.vstack([x,xa],format='csr'),y,sample_weight=weights)
assert not any(issubclass(w.category,ConvergenceWarning) for w in caught)
pred=model.predict(xv);metrics=classification_metrics(yv,pred)
dest=out/'candidates'/spec['id'];save_text_model(dest,feature,model,{'candidate':spec,'source_commit':plan['external_source_commit'],'trained_at_kst':now()})
loaded=SavedTextClassifier(dest);assert np.allclose(loaded.decision_function([r['title'] for r in val[:128]]),model.decision_function(xv[:128]),rtol=1e-5,atol=1e-6)
result={'candidate':spec,'validation':metrics,'training_rows':len(y),'unique_original_articles':len(train),'augmentation_rows_used':len(aug),'features':x.shape[1],'fit_iterations':int(model.n_iter_),'seconds':time.perf_counter()-started,'warnings':[str(w.message) for w in caught]}
write_json(dest/'validation.json',result)
with (dest/'validation_predictions.npz').open('xb') as f:np.savez_compressed(f,guid=np.array([r['guid'] for r in val]),label=yv,prediction=pred)
use_new=metrics['macro_f1']>initial['validation']['macro_f1'] and metrics['f1'][2]>plan['baseline_validation']['f1'][2]
chosen=spec['id'] if use_new else initial['selected_candidate'];chosen_metrics=metrics if use_new else initial['validation']
final=out/'final_model';final.mkdir(exist_ok=False)
for name in ['model.json','weights.npz']:shutil.copyfile(out/'candidates'/chosen/name,final/name)
final_selection={'selected_at_kst':now(),'selected_candidate':chosen,'model_directory':'final_model','validation':chosen_metrics,
 'rule':'Initial eight-candidate validation grid plus one predeclared augmentation combination; maximize validation macro-F1 subject to improving original B social F1.',
 'model_sha256':{name:sha256_file(final/name) for name in ['model.json','weights.npz']},'dev_metrics_read_for_selection':False,'augmentation_adopted':use_new}
write_json(out/'final_selection_before_dev.json',final_selection)
write_json(out/'augmentation_followup_result.json',{'result':result,'adopted':use_new,'initial_candidate':initial['selected_candidate']})
snapshot=out/'source_snapshot_followup';snapshot.mkdir(exist_ok=False)
shutil.copyfile(Path(__file__),snapshot/Path(__file__).name)
shutil.copyfile(ROOT/'ynat_modeling/train_text_experiment.py',snapshot/'train_text_experiment.py')
check_plan(out)
print('AUGMENTATION_FOLLOWUP_OK',json.dumps({'candidate':spec['id'],'val_macro_f1':metrics['macro_f1'],'social_f1':metrics['f1'][2],'social_recall':metrics['recall'][2],'adopted':use_new,'selection':final_selection},ensure_ascii=False),flush=True)
