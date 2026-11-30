"""Inspect the fixed baseline and saved Dev predictions; never fit or select a model."""
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import csv, hashlib, html, json, sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ynat_modeling.data import load_vocab, load_examples, batches, classification_metrics, sha256_file
from ynat_modeling.artifacts import load_vectors, load_checkpoint
from ynat_modeling.cbow import make_contexts
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

BASE = ROOT / 'output/ynat_train_20261108_000742_348028'
REVIEW = ROOT / 'output/ynat_prediction_review_20261108'
INPUT = ROOT / 'YNAT_전처리_확인자료/outputs'
OUT = REVIEW / 'social_diagnosis'
OUT.mkdir(exist_ok=False)
started = datetime.now(timezone(timedelta(hours=9))).isoformat()
manifest = json.loads((BASE/'input_transfer_manifest.json').read_text())
protected = [ROOT/f['path'] for f in manifest['files']] + [BASE/'models/B.npz', BASE/'cbow/cbow_vectors.npz', BASE/'final_metrics.json', REVIEW/'predictions.json']
before = {str(p.relative_to(ROOT)): sha256_file(p) for p in protected}
for item in manifest['files']:
    assert before[item['path']] == item['sha256']
vocab = load_vocab(INPUT/'vocab.tsv', 0, 1)
id_token = {v: k for k, v in vocab.token_to_id.items()}
LABELS = list(json.loads((INPUT/'label2id.json').read_text()))
arrays = {}
for split in ['train','val','dev']:
    with np.load(INPUT/f'ynat_inputs_{split}.npz', allow_pickle=False) as z:
        arrays[split] = {k:z[k].copy() for k in z.files}
    a=arrays[split]
    a['unknown'] = (a['input_ids']==1).sum(axis=1)
    a['unknown_ratio'] = a['unknown']/a['length']
rows = json.loads((REVIEW/'predictions.json').read_text())
dev = arrays['dev']
assert len(rows) == len(dev['label'])
assert [r['guid'] for r in rows] == dev['guid'].tolist()
assert [r['true_id'] for r in rows] == dev['label'].tolist()
assert [r['unk_count'] for r in rows] == dev['unknown'].tolist()
assert [r['token_count'] for r in rows] == dev['length'].tolist()
predictions = {'dev': np.asarray([r['pred_id'] for r in rows])}
probabilities = {'dev': np.asarray([r['probabilities'] for r in rows])}
saved = json.loads((BASE/'final_metrics.json').read_text())
expected = next(m for m in saved['results'] if m['model']=='B')
assert sha256_file(BASE/'models/B.npz') == expected['checkpoint_sha256']
vectors, vector_metadata, vector_sha = load_vectors(BASE/'cbow/cbow_vectors.npz', vocab)
model, metadata = load_checkpoint(BASE/'models/B.npz', vectors, vector_sha, 0)
assert not model.train_unk
assert metadata['train_sha256'] == before[str((INPUT/'ynat_inputs_train.npz').relative_to(ROOT))]
assert metadata['valid_sha256'] == before[str((INPUT/'ynat_inputs_val.npz').relative_to(ROOT))]
def param_digest():
    return hashlib.sha256(b''.join(p.tobytes() for p in model.params)).hexdigest()
parameters_before=param_digest()
examples={}
for split in ['train','val']:
    start=time.perf_counter()
    examples[split]=load_examples(INPUT/f'ynat_inputs_{split}.npz', vocab)
    probs=[]
    for _,(ids,lengths,_) in batches(examples[split],128,0):
        probs.append(model.predict_proba(ids,lengths))
    probabilities[split]=np.concatenate(probs)
    predictions[split]=probabilities[split].argmax(axis=1)
    print(f'{split}: fixed checkpoint inference {len(predictions[split])} rows, {time.perf_counter()-start:.3f}s',flush=True)
assert parameters_before == param_digest()
metrics={s:classification_metrics(a['label'],predictions[s]) for s,a in arrays.items()}
for s,a in arrays.items():
    assert metrics[s]['confusion_matrix'] == confusion_matrix(a['label'],predictions[s],labels=range(7)).tolist()
    assert abs(metrics[s]['accuracy']-accuracy_score(a['label'],predictions[s]))<1e-12
    assert abs(metrics[s]['macro_f1']-f1_score(a['label'],predictions[s],average='macro'))<1e-12
assert abs(metrics['val']['macro_f1']-metadata['best_valid_macro_f1'])<1e-12
assert metrics['dev']['confusion_matrix']==expected['confusion_matrix']
with (OUT/'train_val_diagnostic_predictions.npz').open('xb') as f:
    np.savez_compressed(f, **{f'{s}_{kind}':value for s in ['train','val'] for kind,value in [('guid',arrays[s]['guid']),('prediction',predictions[s]),('probabilities',probabilities[s])]})

def cohort(split,mask):
    a=arrays[split];n=int(mask.sum());k=int((predictions[split][mask]==a['label'][mask]).sum())
    if not n:return {'n':0,'correct':0,'accuracy':None,'wilson95':None}
    p=k/n;z=1.959963984540054;denom=1+z*z/n
    center=(p+z*z/(2*n))/denom;half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return {'n':n,'correct':k,'accuracy':p,'wilson95':[float(center-half),float(center+half)],
            'mean_length':float(a['length'][mask].mean()),'mean_known_tokens':float((a['length'][mask]-a['unknown'][mask]).mean()),
            'token_unk_rate':float(a['unknown'][mask].sum()/a['length'][mask].sum())}

split_stats={}
for s,a in arrays.items():
    split_stats[s]=[]
    for c,name in enumerate(LABELS):
        mask=a['label']==c
        split_stats[s].append(dict(label=name,**cohort(s,mask),true_share=float(mask.mean()),predicted_count=int((predictions[s]==c).sum()),
                                   precision=metrics[s]['precision'][c],max_length=int(a['length'][mask].max())))
unknown_groups=[]
for s,a in arrays.items():
    for group,mask in [('social',a['label']==2),('other',a['label']!=2)]:
        for title,low,high in [('0%',0,0),('(0,25%]',0,.25),('(25,50%]',.25,.5),('(50,75%]',.5,.75),('(75,100%]',.75,1)]:
            selection=(a['unknown_ratio']==0) if high==0 else ((a['unknown_ratio']>low)&(a['unknown_ratio']<=high))
            unknown_groups.append(dict(split=s,group=group,unk_bin=title,**cohort(s,mask&selection)))
length_controls=[]
for low,high in [(1,4),(5,6),(7,8),(9,16)]:
    for unknown_low in [True,False]:
        mask=(dev['label']==2)&(dev['length']>=low)&(dev['length']<=high)
        mask &= (dev['unknown_ratio']<=.5) if unknown_low else (dev['unknown_ratio']>.5)
        length_controls.append(dict(length_range=f'{low}-{high}',unk_bin='<=50%' if unknown_low else '>50%',**cohort('dev',mask)))
cm=np.array(metrics['dev']['confusion_matrix'])
social_n=int((dev['label']==2).sum());social_errors=int(social_n-cm[2,2])
confusions=[dict(predicted=LABELS[c],count=int(cm[2,c]),share_of_errors=float(cm[2,c]/social_errors)) for c in np.argsort(-cm[2]) if c!=2]

# Exact token document frequencies. These do not count unseen words or merge suffix variants.
doc_counts={}
for s,a in arrays.items():
    counts=np.zeros((7,vocab.size),dtype=np.int64)
    for ids,length,y in zip(a['input_ids'],a['length'],a['label']):
        counts[int(y),np.unique(ids[:int(length)])]+=1
    doc_counts[s]=counts
social_token_correct=np.zeros(vocab.size,dtype=np.int64)
social_token_pred=np.zeros((vocab.size,7),dtype=np.int64)
for ids,length,y,pred in zip(dev['input_ids'],dev['length'],dev['label'],predictions['dev']):
    if y==2:
        unique=np.unique(ids[:int(length)])
        social_token_pred[unique,pred]+=1
        if pred==2:social_token_correct[unique]+=1
token_rows=[]
for idx in np.flatnonzero(doc_counts['dev'][2]>=10):
    if idx in (0,1):continue
    n=int(doc_counts['dev'][2,idx]);tr=int(doc_counts['train'][2,idx]);va=int(doc_counts['val'][2,idx])
    token_rows.append({'token':id_token[int(idx)],'train_social_docs':tr,'train_other_docs':int(doc_counts['train'][:,idx].sum()-tr),
                       'val_social_docs':va,'dev_social_docs':n,'dev_social_correct':int(social_token_correct[idx]),'dev_social_accuracy':float(social_token_correct[idx]/n),
                       'train_social_per_1000':1000*tr/len(np.flatnonzero(arrays['train']['label']==2)),
                       'dev_social_per_1000':1000*n/social_n,
                       'train_by_label':doc_counts['train'][:,idx].tolist(),'dev_social_predictions':social_token_pred[idx].tolist()})
token_rows.sort(key=lambda x:(-x['dev_social_docs'],x['token']))
selected_terms=['수능','유은혜','최저임금','전교조','민주노총','학교','게시판','전국']
selected_tokens=[next(r for r in token_rows if r['token']==term) for term in selected_terms]

# Quantify the shared representation limitation, without updating any weights.
train=arrays['train'];train_mask=train['attention_mask'].astype(bool)
frequency=np.bincount(train['input_ids'][train_mask],minlength=vocab.size)
contexts,targets=make_contexts(examples['train'],vector_metadata['settings']['window'])
assert len(targets)==vector_metadata['context_examples']
context_seen=np.zeros(vocab.size,dtype=bool);context_seen[np.unique(contexts)]=True
rng=np.random.default_rng(vector_metadata['settings']['seed'])
initial=(.01*rng.standard_normal(vectors.shape)).astype(np.float32);initial[0]=0
unchanged=(vectors==initial).all(axis=1)
assert np.array_equal(vectors[1],initial[1])
representations={'embedding_dim':vectors.shape[1],'frozen_in_classifier':metadata['embedding_policy']=='frozen',
 'vocab_non_special':vocab.size-2,'train_tokens':int(train_mask.sum()),'singleton_vocabulary':int((frequency[2:]==1).sum()),
 'vocabulary_frequency_at_most_2':int((frequency[2:]<=2).sum()),'unknown_training_occurrences':int(frequency[1]),'unk_equals_initial':True,
 'known_vectors_without_cbow_input_context':int((~context_seen[2:]).sum()),'known_vectors_equal_initial':int(unchanged[2:].sum()),
 'social_train_titles_without_complete_cbow_window':int(((train['label']==2)&(train['length']<5)).sum()),
 'social_dev_known_tokens_equal_initial':int((unchanged[dev['input_ids']]&(dev['input_ids']>1)&(dev['label'][:,None]==2)).sum())}

# All observed lengths are below width16. This rules out reaching this cap in supplied arrays,
# but cannot certify what may have happened before the supplied preprocessing output.
keys=defaultdict(list)
for i,(ids,length) in enumerate(zip(dev['input_ids'],dev['length'])):
    keys[tuple(ids[:int(length)].tolist())].append(i)
ambiguous=[indices for indices in keys.values() if len(set(dev['label'][indices].tolist()))>1]
collisions={'different_label_identical_encoded_groups':len(ambiguous),
 'affected_dev_rows':sum(map(len,ambiguous)),
 'affected_social_rows':sum(int((dev['label'][indices]==2).sum()) for indices in ambiguous),
 'unavoidable_all_class_errors_for_identical_inputs':sum(len(indices)-int(np.bincount(dev['label'][indices],minlength=7).max()) for indices in ambiguous)}
example_rows=[]
for pred in [2,3,6,4,1]:
    cases=[r for r in rows if r['true_id']==2 and r['pred_id']==pred and r['unk_count']==0][:3]
    example_rows.extend(cases)
by_outcome={str(correct):cohort('dev',(dev['label']==2)&((predictions['dev']==2)==correct)) for correct in [True,False]}
report={'analysis_scope':'Post-hoc diagnosis of fixed B checkpoint; no fitting, model selection, data alteration or new holdout claim.',
 'started_kst':started,'completed_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),'labels':LABELS,'split_stats':split_stats,
 'metrics':metrics,'social_confusions':confusions,'social_correct_vs_incorrect':by_outcome,'unknown_groups':unknown_groups,
 'social_unknown_le25':cohort('dev',(dev['label']==2)&(dev['unknown_ratio']<=.25)),
 'social_unknown_gt50':cohort('dev',(dev['label']==2)&(dev['unknown_ratio']>.5)),
 'social_length_controlled_groups':length_controls,'selected_exact_token_counts':selected_tokens,
 'representation_stats':representations,'encoded_collisions':collisions,'no_unk_examples':example_rows,
 'other_saved_models_social_metrics':[{k:m[k] if k=='model' else m[k][2] for k in ['model','precision','recall','f1']} for m in saved['results']],
 'limits':['Descriptive associations are not isolated causal effects. Class proportions alone do not cause or explain a class recall change.',
 'Exact token cohorts are exploratory and overlap; they do not measure exhaustive topics or variants.',
 'Train accuracy is in-sample; validation selected this checkpoint; Dev has already been inspected.',
 'Original raw titles and preprocessing source are absent from the input bundle. UNK words cannot be reconstructed.',
 'No input reaches width16, but earlier preprocessing loss cannot be excluded from supplied arrays.'],
 'checks':{'manifest_7_hashes_match':True,'dev_saved_confusion_reproduced':True,'val_selection_metric_reproduced':True,
           'sklearn_crosscheck_all_splits':True,'model_parameters_unchanged':True,'protected_hashes_before':before}}
assert before == {str(p.relative_to(ROOT)):sha256_file(p) for p in protected}
report['checks']['protected_files_unchanged']=True
for name,obj in [('analysis.json',report),('exact_token_cohorts.json',token_rows)]:
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
with (OUT/'exact_token_cohorts.csv').open('x',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(token_rows[0]));writer.writeheader();writer.writerows(token_rows)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
splits=['train','val','dev'];names=['학습','내부 검증','공식 Dev']
x=np.arange(3);ax=axes[0]
shares=[100*split_stats[s][2]['true_share'] for s in splits]
recalls=[100*split_stats[s][2]['accuracy'] for s in splits]
ax.bar(x-.19,shares,.36,label='전체 자료 중 사회 비율',color='#9fb7c0')
ax.bar(x+.19,recalls,.36,label='사회 정답률 (재현율)',color='#167d82')
for xx,values in [(x-.19,shares),(x+.19,recalls)]:
    for i,value in zip(xx,values):ax.text(i,value+1,f'{value:.1f}%',ha='center',fontsize=10)
ax.set(xticks=x,xticklabels=names,ylim=(0,105),ylabel='비율 (%)',title='자료 분포와 사회 분류 성능')
ax.legend(loc='upper center',fontsize=9)
ax.text(.02,-.18,'학습 성능은 이미 본 자료에 대한 수치입니다.',transform=ax.transAxes,fontsize=9,color='#536974')
groups=[r for r in unknown_groups if r['split']=='dev' and r['group']=='social']
ax=axes[1];values=[100*r['accuracy'] for r in groups]
ax.bar(range(5),values,color=['#167d82']*3+['#c76e36']*2)
for i,(v,r) in enumerate(zip(values,groups)):
    ax.text(i,v+2,f'{v:.1f}%\n({r["correct"]}/{r["n"]})',ha='center',fontsize=9)
ax.set(xticks=range(5),xticklabels=['0%','0% 초과\n25% 이하','25% 초과\n50% 이하','50% 초과\n75% 이하','75% 초과'],ylim=(0,70),ylabel='사회 정답률 (%)',xlabel='제목에서 [UNK]가 차지하는 비율',title='모르는 단어가 많은 사회 제목에서 더 낮음')
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.savefig(OUT/'social_diagnosis.png',dpi=170);plt.close(fig)

def table(headers,items):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in items)+'</tbody></table>'
def pct(v):return f'{100*v:.2f}%'
content='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>사회 분야 오분류 진단</title><style>body{font:16px/1.75 system-ui,sans-serif;color:#203b46;background:#f3f6f7;margin:0}main{max-width:1120px;margin:32px auto;padding:24px;background:white}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{border-bottom:1px solid #ccd9df;text-align:left;padding:9px}th{background:#eaf1f3}img{max-width:100%}.note{padding:16px;background:#edf5f3;border-left:4px solid #167d82}.scroll{overflow:auto}code{background:#edf1f4}a{color:#08717b}</style><main><h1>사회 분야 오분류 진단</h1>'''
content+=f'<p>고정 B(LSTM) 모델 · 사회 {social_n:,}건 중 {cm[2,2]:,}건 정답 · 재현율 {pct(metrics["dev"]["recall"][2])} · 정밀도 {pct(metrics["dev"]["precision"][2])}</p>'
content+='<p class="note">자료 분포와 세부 주제의 차이, 모르는 단어로 인한 정보 손실, 분야 간 경계 혼동이 함께 관찰됩니다. 아래 수치는 관찰 결과이며 원인별 인과 효과를 분리한 실험은 아닙니다.</p><img src="social_diagnosis.png" alt="분할별 사회 비율과 정답률, UNK 비율별 사회 정답률">'
content+='<h2>1. 학습과 평가의 사회 내용이 다릅니다</h2>'
content+=table(['분할','사회 건수','전체 중 사회','사회 정답률','사회 토큰 UNK 비율'],[(name,split_stats[s][2]['n'],pct(split_stats[s][2]['true_share']),pct(split_stats[s][2]['accuracy']),pct(split_stats[s][2]['token_unk_rate'])) for s,name in zip(splits,names)])
content+='<p>사회 비율이 늘어난 사실만으로 재현율 하락을 설명할 수는 없습니다. 아래의 정확한 단어별 빈도는 사회 내부의 내용도 달라졌음을 보여주는 예시입니다. 같은 단어가 포함된 입력을 셌으며 조사·어미가 붙은 변형이나 UNK는 포함하지 않았습니다. 행은 서로 겹칠 수 있고 전체 주제의 빈도를 뜻하지 않습니다.</p>'
content+=table(['정확한 토큰','학습 사회 건수','내부 검증 사회 건수','Dev 사회 건수','Dev 사회 정답'],[(r['token'],r['train_social_docs'],r['val_social_docs'],r['dev_social_docs'],f'{r["dev_social_correct"]}/{r["dev_social_docs"]} ({pct(r["dev_social_accuracy"])})') for r in selected_tokens])
content+='<h2>2. UNK 정보 손실은 연관되지만 전부를 설명하지는 못합니다</h2>'
content+=table(['사회 Dev 입력의 UNK 비율','건수','정답','사회 정답률'],[(r['unk_bin'],r['n'],r['correct'],pct(r['accuracy'])) for r in groups])
content+='<p>사회 Dev에서 UNK가 0인 제목도 낮은 성능을 보입니다. 생활문화는 사회보다 UNK 비율이 더 높지만 재현율이 더 높으므로, UNK만으로 분야 간 차이를 설명할 수 없습니다. 같은 제목 길이 범위에서도 비교한 결과는 analysis.json에 보존했습니다.</p>'
content+='<h2>3. 사회를 다른 분야로 놓치는 문제가 큽니다</h2>'
content+=f'<p>사회 정답은 {social_n:,}건이지만 사회로 예측한 건수는 {int((predictions["dev"]==2).sum()):,}건입니다. 사회라고 판단한 경우의 정밀도는 {pct(metrics["dev"]["precision"][2])}로, 사회를 충분히 찾아내지 못하는 경향이 있습니다.</p>'
content+=table(['잘못 예측한 분야','건수','사회 오답 중 비율'],[(r['predicted'],r['count'],pct(r['share_of_errors'])) for r in confusions])
content+='<p>다음은 각 예측 분야별로 원래 Dev 순서에서 처음 나오는 UNK 없는 사회 입력을 최대3건 표시한 것입니다. 원문 인용이 아니라 기존 ID에서 복원한 토큰입니다. 예시의 비율을 전체 성능으로 해석하지 않습니다.</p>'
content+=table(['GUID','사회 입력 토큰 (원문 아님)','예측'],[(r['guid'],r['tokens'],LABELS[r['pred_id']]) for r in example_rows])
content+='<h2>4. 표현 방식의 제한과 확인하지 못한 부분</h2>'
content+=f'<p>공통 CBOW는 {representations["train_tokens"]:,}개 학습 토큰에서 만든 100차원 벡터이며 분류 학습에서는 고정했습니다. 특수 토큰을 뺀 {representations["vocab_non_special"]:,}개 어휘 중 {representations["singleton_vocabulary"]:,}개는 학습에서 한 번만 등장합니다. UNK는 학습에 한 번도 없었고 벡터가 초기값 그대로인 것을 확인했습니다. 이는 모든 분야에 적용되는 표현 제약이며 사회에 미친 단독 효과는 측정하지 않았습니다.</p>'
content+=f'<p>제공된 입력의 최대 길이는 train {int(arrays["train"]["length"].max())}, val {int(arrays["val"]["length"].max())}, Dev {int(dev["length"].max())}로 폭16에 도달한 입력은 없습니다. 이 저장 형상의 길이 제한이 주된 원인이라는 증거는 없지만, 이전 전처리에서의 정보 손실은 원문·전처리 소스 없이는 확인할 수 없습니다. 동일한 ID 배열에 서로 다른 정답이 붙은 Dev 사회 행은 {collisions["affected_social_rows"]}건입니다.</p>'
content+='<h2>다음에 확인할 순서</h2><ol><li>원문 제목과 전처리 코드에서 교육·노동 등 사회 세부 주제 및 단어 변형의 사전 누락을 조사합니다.</li><li>원문을 확보하면 사회 오답의 정답 라벨과 주제 경계를 사람이 표본 검토합니다.</li><li>추가 실험은 학습·내부 검증에서 세부 주제를 대표하도록 설계하고, 서브워드 표현이나 임베딩 미세조정 등을 비교합니다. 이미 분석한 Dev로 설정을 고르지 않습니다.</li></ol><p>이 분석에서는 재학습, 모델 선택, 입력 변경, GitHub 업로드를 하지 않았습니다. 기존 단어 가림·UNK 학습·학습률 6개 실험은 전체 검증 Macro-F1을 개선하지 못했으므로 단순히 UNK를 학습시키면 해결된다고 주장하지 않습니다.</p>'
content+='<p><a href="analysis.json">전체 통계·검사·해시 JSON</a> · <a href="exact_token_cohorts.csv">정확한 단어별 진단 CSV</a> · <a href="../report.html">전체 예측 보기</a></p></main></html>'
with (OUT/'report.html').open('x',encoding='utf-8') as f:f.write(content)
print(json.dumps({'status':'PASS','split_social':{s:split_stats[s][2] for s in splits},'unknown_le25':report['social_unknown_le25'],'unknown_gt50':report['social_unknown_gt50'],
 'length_controls':length_controls,'terms':selected_tokens,'representation':representations,'collisions':collisions,'output':str(OUT)},ensure_ascii=False,indent=2),flush=True)
