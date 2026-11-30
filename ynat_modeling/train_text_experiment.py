"""Audited raw-title experiments with fixed splits and one selected-model Dev comparison."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
from collections import Counter, defaultdict
import argparse, csv, hashlib, json, shutil, time, warnings
from urllib.parse import urlsplit, parse_qs
import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC
from .data import LABELS, classification_metrics, sha256_file
from .artifacts import write_json
from .text_features import TextFeatures, SavedTextClassifier, save_text_model, canonical_title, typography_view

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'output/ynat_train_20261108_000742_348028'
INPUT = ROOT/'YNAT_전처리_확인자료/outputs'
INPUT_NAMES = ['vocab.tsv','label2id.json','split_train_guids.txt','split_val_guids.txt',
               'ynat_inputs_train.npz','ynat_inputs_val.npz','ynat_inputs_dev.npz']
GRID = [
    dict(id='word_c1',kind='word',C=1.0,social_weight=1.0,augment=False),
    dict(id='char_c1',kind='char',C=1.0,social_weight=1.0,augment=False),
    dict(id='hybrid_c1',kind='hybrid',C=1.0,social_weight=1.0,augment=False),
    dict(id='hybrid_social15_c1',kind='hybrid',C=1.0,social_weight=1.5,augment=False),
    dict(id='hybrid_social2_c1',kind='hybrid',C=1.0,social_weight=2.0,augment=False),
    dict(id='hybrid_social15_c05',kind='hybrid',C=.5,social_weight=1.5,augment=False),
    dict(id='hybrid_social15_c2',kind='hybrid',C=2.0,social_weight=1.5,augment=False),
    dict(id='hybrid_social15_aug',kind='hybrid',C=1.0,social_weight=1.5,augment=True),
]


def now():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def write_jsonl(path, rows):
    path=Path(path)
    if path.exists():
        if read_jsonl(path)!=rows:raise FileExistsError('Existing prepared rows differ: '+str(path))
        return
    with path.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def article_key(row):
    q=parse_qs(urlsplit(row['url']).query)
    return (q.get('oid',[''])[0],q.get('aid',[''])[0]) if q.get('oid') and q.get('aid') else row['url']


def audit_join(raw, guids, labels, label2id):
    if len(set(guids)) != len(guids):raise ValueError('Duplicate GUID in local split.')
    result=[]
    for guid,label in zip(guids,labels,strict=True):
        if guid not in raw:raise ValueError('Missing official GUID: '+guid)
        row=raw[guid]
        if label2id.get(row['label']) != int(label):raise ValueError('Official/local label mismatch: '+guid)
        if not isinstance(row['title'],str) or not row['title'].strip():raise ValueError('Empty source title.')
        result.append(row)
    return result


def prepare(out):
    dest=out/'prepared';dest.mkdir(exist_ok=True)
    manifest=read(out/'sources/source_manifest.json')
    for item in manifest['files']:
        if sha256_file(out/'sources'/item['file']) != item['sha256']:raise ValueError('Official source hash changed.')
    raw={}
    for s in ['train','dev']:
        for row in read(out/f'sources/ynat-v1.1_{s}.json'):
            if row['guid'] in raw:raise ValueError('Duplicate official GUID.')
            raw[row['guid']]=row
    label2id=read(INPUT/'label2id.json')
    if tuple(label2id) != LABELS:raise ValueError('Label order mismatch.')
    splits={}
    for s in ['train','val','dev']:
        with np.load(INPUT/f'ynat_inputs_{s}.npz',allow_pickle=False) as z:
            splits[s]=audit_join(raw,z['guid'].tolist(),z['label'].tolist(),label2id)
    guid_sets={s:{r['guid'] for r in rows} for s,rows in splits.items()}
    if any(guid_sets[a]&guid_sets[b] for a,b in [('train','val'),('train','dev'),('val','dev')]):
        raise ValueError('Original GUID splits overlap.')
    held_keys={canonical_title(r['title']) for s in ['val','dev'] for r in splits[s]}
    held_articles={article_key(r) for s in ['val','dev'] for r in splits[s]}
    train_groups=defaultdict(list)
    for row in splits['train']:train_groups[canonical_title(row['title'])].append(row)
    conflict_keys={key for key,rows in train_groups.items() if len({r['label'] for r in rows})>1}
    removed=[];train=[];seen=set()
    for row in splits['train']:
        key=canonical_title(row['title']);reason=None
        if key in held_keys:reason='canonical_title_matches_val_or_dev'
        elif article_key(row) in held_articles:reason='source_article_matches_val_or_dev'
        elif key in conflict_keys:reason='conflicting_labels_for_same_train_title'
        elif key in seen:reason='duplicate_train_title'
        if reason:removed.append({'guid':row['guid'],'reason':reason});continue
        seen.add(key);train.append(row)
    output_rows={}
    for s,rows in [('train',train),('val',splits['val']),('dev',splits['dev'])]:
        output_rows[s]=[{'guid':r['guid'],'title':r['title'],'label':label2id[r['label']],
                         'first_scope_agreement':sum(x==r['label'] for x in r['annotations']['annotations']['first-scope'])} for r in rows]
        write_jsonl(dest/f'{s}.jsonl',output_rows[s])
    augmented=[]
    for row in output_rows['train']:
        if row['label'] != 2 or row['first_scope_agreement'] != 3:continue
        title=typography_view(row['title'])
        if title != ' '.join(row['title'].split()) and canonical_title(title) not in held_keys:
            augmented.append({'guid':row['guid']+'::typography','parent_guid':row['guid'],'title':title,'label':2,
                              'provenance':'Typography-only view of an existing unanimous training title; not a new real article.'})
    write_jsonl(dest/'social_typography_augmentation.jsonl',augmented)
    agreement={s:{name:dict(Counter(sum(x==r['label'] for x in r['annotations']['annotations']['first-scope'])
                                  for r in rows if r['label']==name)) for name in LABELS} for s,rows in splits.items()}
    original_train_guids=guid_sets['train']|guid_sets['val']
    extra=[r['guid'] for r in raw.values() if r['guid'].startswith('ynat-v1_train_') and r['guid'] not in original_train_guids]
    assert not extra
    audit={'source_manifest':manifest,'official_guid_and_label_matches':{s:len(r) for s,r in splits.items()},
           'official_extra_train_articles':len(extra),'new_external_real_articles_added':0,'training_rows_after_deduplication':len(train),
           'original_train_rows':len(splits['train']),'removed_training_rows':removed,'removal_counts':dict(Counter(r['reason'] for r in removed)),
           'augmentation_rows':len(augmented),'augmentation_unique_parent_guids':len({r['parent_guid'] for r in augmented}),
           'augmentation_policy':'Only original train, social, 3/3 first-scope agreement. Punctuation spacing keeps every alphanumeric character. Parent and view each weight0.5, preserving weight1 per original article.',
           'first_scope_agreement':agreement,'post_filter_canonical_title_overlap':{s:len(seen&{canonical_title(r['title']) for r in splits[s]}) for s in ['val','dev']},
           'limitations':['Canonical title and source-article duplicates are checked; semantic paraphrase near-duplicates are not exhaustively excluded.',
                          'All official train articles were already in the original train/val splits. New typography views are not independent real articles.',
                          'Publisher predefined_news_category and annotator fields are never classifier features. Official label is kept.']}
    write_json(dest/'data_audit.json',audit)
    protected=[INPUT/name for name in INPUT_NAMES]+[BASE/'models/B.npz',BASE/'cbow/cbow_vectors.npz',BASE/'final_metrics.json']
    baseline=read(ROOT/'output/ynat_prediction_review_20261108/social_diagnosis/analysis.json')['metrics']['val']
    plan={'created_at_kst':now(),'grid':GRID,'baseline_validation':baseline,'seed':42,
          'selection_rule':'Among candidates improving both original B validation macro-F1 and social F1, select maximal validation macro-F1, then social F1, then stable grid order. If none, keep original B.',
          'features':'Fit TF-IDF vocabulary/IDF on deduplicated original train titles only. word1-2 max150k and char2-5 max200k, min_df2, sublinear TF, L2 normalization.',
          'dev_policy':'Use Dev content only for GUID/label/source audit and duplicate exclusion until selection is saved. Evaluate selected new model once. Dev was inspected in earlier work and is not a fresh test.',
          'training_policy':'No pretrained or downloaded executable code. LinearSVC C grid, social class weights, and one typography augmentation experiment; no data/model replacement.',
          'original_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in protected},
          'prepared_sha256':{p.name:sha256_file(p) for p in dest.glob('*.jsonl')},'external_source_commit':manifest['commit']}
    write_json(out/'experiment_plan.json',plan)
    print('PREPARATION_OK',json.dumps({k:audit[k] for k in ['official_guid_and_label_matches','training_rows_after_deduplication','removal_counts','augmentation_rows','new_external_real_articles_added']},ensure_ascii=False),flush=True)


def check_plan(out):
    plan=read(out/'experiment_plan.json')
    for path,digest in plan['original_sha256'].items():
        if sha256_file(ROOT/path)!=digest:raise ValueError('Original artifact changed: '+path)
    for name,digest in plan['prepared_sha256'].items():
        if sha256_file(out/'prepared'/name)!=digest:raise ValueError('Prepared split changed: '+name)
    return plan


def train(out):
    plan=check_plan(out);candidates=out/'candidates';candidates.mkdir(exist_ok=False)
    snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=False)
    for name in ['text_features.py','train_text_experiment.py','test_text_features.py','data.py','artifacts.py']:
        shutil.copyfile(ROOT/'ynat_modeling'/name,snapshot/name)
    train_rows=read_jsonl(out/'prepared/train.jsonl');val=read_jsonl(out/'prepared/val.jsonl')
    aug=read_jsonl(out/'prepared/social_typography_augmentation.jsonl')
    train_titles=[r['title'] for r in train_rows];val_titles=[r['title'] for r in val]
    y=np.asarray([r['label'] for r in train_rows]);yv=np.asarray([r['label'] for r in val])
    results=[];cache={}
    parent_ids={r['parent_guid'] for r in aug}
    assert parent_ids<={r['guid'] for r in train_rows}
    for spec in plan['grid']:
        started=time.perf_counter();kind=spec['kind']
        print('TRAIN_START',spec['id'],now(),flush=True)
        if kind not in cache:
            feat=TextFeatures(kind);x=feat.fit_transform(train_titles);xv=feat.transform(val_titles)
            cache[kind]=(feat,x,xv)
        feat,x,xv=cache[kind];weights=np.ones(len(y));yt=y
        if spec['augment']:
            xa=feat.transform([r['title'] for r in aug]);x=sparse.vstack([x,xa],format='csr')
            yt=np.concatenate([y,np.asarray([r['label'] for r in aug])])
            weights=np.concatenate([np.asarray([.5 if r['guid'] in parent_ids else 1.0 for r in train_rows]),np.full(len(aug),.5)])
            assert np.isclose(weights.sum(),len(y))
        cw={c:(spec['social_weight'] if c==2 else 1.0) for c in range(7)}
        classifier=LinearSVC(C=spec['C'],class_weight=cw,dual='auto',tol=1e-4,max_iter=5000,random_state=42)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');classifier.fit(x,yt,sample_weight=weights)
        convergence=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
        if convergence:raise RuntimeError('LinearSVC did not converge: '+spec['id'])
        pred=classifier.predict(xv);metrics=classification_metrics(yv,pred)
        result={'candidate':spec,'validation':metrics,'training_rows':len(yt),'unique_original_articles':len(y),
                'augmentation_rows_used':len(aug) if spec['augment'] else 0,'features':int(x.shape[1]),
                'fit_iterations':np.asarray(classifier.n_iter_).tolist(),'seconds':time.perf_counter()-started,'warnings':[str(w.message) for w in caught]}
        dest=candidates/spec['id']
        save_text_model(dest,feat,classifier,{'candidate':spec,'training_guid_sha256':hashlib.sha256('\n'.join(r['guid'] for r in train_rows).encode()).hexdigest(),
                                          'source_commit':plan['external_source_commit'],'trained_at_kst':now()})
        loaded=SavedTextClassifier(dest)
        check=loaded.decision_function(val_titles[:128])
        assert np.allclose(check,classifier.decision_function(xv[:128]),rtol=1e-5,atol=1e-6)
        assert np.array_equal(check.argmax(axis=1),pred[:128])
        write_json(dest/'validation.json',result)
        with (dest/'validation_predictions.npz').open('xb') as f:np.savez_compressed(f,guid=np.array([r['guid'] for r in val]),label=yv,prediction=pred)
        results.append(result)
        print('TRAIN_RESULT',json.dumps({'id':spec['id'],'val_accuracy':metrics['accuracy'],'val_macro_f1':metrics['macro_f1'],
            'social_precision':metrics['precision'][2],'social_recall':metrics['recall'][2],'social_f1':metrics['f1'][2],'seconds':result['seconds'],'augmentation':result['augmentation_rows_used']}),flush=True)
    write_json(out/'validation_comparison.json',results)
    baseline=plan['baseline_validation']
    eligible=[r for r in results if r['validation']['macro_f1']>baseline['macro_f1'] and r['validation']['f1'][2]>baseline['f1'][2]]
    best=max(eligible,key=lambda r:(r['validation']['macro_f1'],r['validation']['f1'][2])) if eligible else None
    selection={'selected_at_kst':now(),'selected_candidate':best['candidate']['id'] if best else None,
               'validation':best['validation'] if best else baseline,'rule':plan['selection_rule'],'dev_metrics_read_for_selection':False}
    if best:
        source=candidates/best['candidate']['id'];dest=out/'selected_model';dest.mkdir(exist_ok=False)
        for name in ['model.json','weights.npz']:shutil.copyfile(source/name,dest/name)
        selection['model_sha256']={name:sha256_file(dest/name) for name in ['model.json','weights.npz']}
    write_json(out/'selection_before_dev.json',selection)
    check_plan(out)
    print('TEXT_TRAINING_OK',json.dumps(selection,ensure_ascii=False),flush=True)


def evaluate(out):
    plan=check_plan(out)
    selection_path=out/('final_selection_before_dev.json' if (out/'final_selection_before_dev.json').exists() else 'selection_before_dev.json')
    selection=read(selection_path);model_directory=out/selection.get('model_directory','selected_model')
    if not selection['selected_candidate']:raise ValueError('No improved model selected; keep original baseline.')
    for name,digest in selection['model_sha256'].items():
        assert sha256_file(model_directory/name)==digest
    if (out/'dev_evaluation.json').exists():raise FileExistsError('Dev comparison already exists.')
    rows=read_jsonl(out/'prepared/dev.jsonl');model=SavedTextClassifier(model_directory)
    titles=[r['title'] for r in rows];y=np.asarray([r['label'] for r in rows]);scores=model.decision_function(titles);pred=scores.argmax(axis=1)
    metrics=classification_metrics(y,pred)
    old=read(ROOT/'output/ynat_prediction_review_20261108/predictions.json')
    assert [r['guid'] for r in rows]==[r['guid'] for r in old]
    old_pred=np.asarray([r['pred_id'] for r in old]);social=y==2
    comparison={'baseline_wrong_new_correct':int(((old_pred!=y)&(pred==y)).sum()),'baseline_correct_new_wrong':int(((old_pred==y)&(pred!=y)).sum()),
                'social_baseline_wrong_new_correct':int((social&(old_pred!=y)&(pred==y)).sum()),'social_baseline_correct_new_wrong':int((social&(old_pred==y)&(pred!=y)).sum())}
    result={'evaluated_at_kst':now(),'selected_candidate':selection['selected_candidate'],'split':'previously_inspected_official_dev',
            'metrics':metrics,'paired_comparison':comparison,'selection_sha256':sha256_file(selection_path),
            'notice':'This Dev set informed earlier error analysis. This is a follow-up comparison, not an untouched new benchmark.'}
    write_json(out/'dev_evaluation.json',result)
    with (out/'dev_predictions.csv').open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['guid','official_title','true_label','baseline_B','new_prediction','correct'])
        for r,p,b in zip(rows,pred,old_pred,strict=True):writer.writerow([r['guid'],r['title'],LABELS[r['label']],LABELS[b],LABELS[p],bool(p==r['label'])])
    with (out/'dev_predictions.npz').open('xb') as f:np.savez_compressed(f,guid=np.array([r['guid'] for r in rows]),label=y,prediction=pred,decision_scores=scores)
    check_plan(out)
    print('TEXT_EVALUATION_OK',json.dumps(result,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--stage',choices=['prepare','train','evaluate'],required=True)
    args=parser.parse_args();out=args.run_dir.resolve()
    if not out.is_relative_to(ROOT):parser.error('Run directory must be inside this checkout.')
    {'prepare':prepare,'train':train,'evaluate':evaluate}[args.stage](out)


if __name__=='__main__':main()
