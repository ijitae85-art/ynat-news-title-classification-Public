"""A bounded train/validation-only UNK robustness experiment with one follow-up Dev evaluation."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import numpy as np
from .artifacts import write_json, load_vectors, load_checkpoint
from .data import load_vocab, load_examples, collate, sha256_file
from .models import evaluate_model

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def now():
    return datetime.now(timezone(timedelta(hours=9))).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-run', required=True, type=Path)
    parser.add_argument('--smoke-run', required=True, type=Path)
    parser.add_argument('--input-dir', required=True, type=Path)
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument("--grid", choices=("unk", "learning-rate"), default="unk")
    parser.add_argument("--smoke-evidence", type=Path, help="Reuse a successful smoke record for unchanged model/augmentation code.")
    args = parser.parse_args()
    base, smoke, inputs, out = [p.resolve() for p in (args.baseline_run,args.smoke_run,args.input_dir,args.out_dir)]
    if not all(p.is_relative_to(ROOT) for p in (base, smoke, inputs, out)):
        parser.error('All paths must be inside the current checkout.')
    assert read(base/'workflow_result.json')['status'] == 'OK'
    base_comparison = {r['model']:r for r in read(base/'models/validation_comparison.json')}
    candidates = [
        {'id':'drop10_frozen','word_dropout':0.10,'train_unk':False},
        {'id':'drop25_frozen','word_dropout':0.25,'train_unk':False},
        {'id':'drop10_learnunk','word_dropout':0.10,'train_unk':True},
        {'id':'drop25_learnunk','word_dropout':0.25,'train_unk':True},
    ]
    if args.grid == 'learning-rate':
        candidates = [
            {'id':'lr0005','lr':0.0005,'word_dropout':0.0,'train_unk':False},
            {'id':'lr002','lr':0.002,'word_dropout':0.0,'train_unk':False},
        ]
    input_files = ['vocab.tsv' ,'label2id.json','split_train_guids.txt','split_val_guids.txt',
                   'ynat_inputs_train.npz','ynat_inputs_val.npz','ynat_inputs_dev.npz']
    input_hashes = {name:sha256_file(inputs/name) for name in input_files}
    vector_sha = sha256_file(base/'cbow/cbow_vectors.npz')
    out.mkdir(parents=True,exist_ok=False)
    plan = {'started_at_kst':now(),'baseline_run':str(base),'input_dir':str(inputs),
            'baseline_B_validation':base_comparison['B'], 'candidates':candidates,
            'primary_model':'B','selection_metric':'internal_validation_macro_f1',
            'grid':args.grid,'epochs':20,'patience':3,'batch_size':64,'baseline_lr':0.001,'clip_norm':5.0,
            'initial_seed':42,'confirmation_seeds':[43,44],
            'confirmation_rule':'If any candidate beats baseline B at seed42, compare best recipe and baseline at seeds42/43/44 using mean internal-val macro-F1.',
            'final_recipe_rule':'Use improved recipe only if its three-seed mean exceeds the matched baseline mean. Fixed seed42 checkpoints represent the final comparison.',
            'final_models':'Apply confirmed recipe to A/C at seed42; select A/B/C by internal validation before Dev.',
            'dev_use':'No Dev metrics during tuning. The official Dev has already been evaluated in the baseline; one follow-up comparison is not a new untouched test set.',
            'original_input_sha256':input_hashes,'baseline_vectors_sha256':vector_sha,
            'source_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in sorted((ROOT/'ynat_modeling').glob('*.py'))}}
    write_json(out/'experiment_plan.json',plan)
    snapshot=out/'source_snapshot/ynat_modeling';snapshot.mkdir(parents=True)
    for p in sorted((ROOT/'ynat_modeling').glob('*.py')):shutil.copyfile(p,snapshot/p.name)
    shutil.copyfile(base/'cbow/cbow_vectors.npz',out/'cbow_vectors.npz')
    shutil.copyfile(base/'input_verification.json',out/'input_verification.json')
    commands=[]

    def execute(module, arguments):
        command=[sys.executable,'-B','-u','-m',module,*map(str,arguments)]
        started=time.perf_counter();at=now()
        print('RUN',module,' '.join(map(str,arguments)),flush=True)
        result=subprocess.run(command,cwd=ROOT)
        item={'command':command,'started_at_kst':at,'seconds':time.perf_counter()-started,'returncode':result.returncode}
        commands.append(item)
        write_json(out/f'step_{len(commands):02d}.json',item)
        if result.returncode:raise subprocess.CalledProcessError(result.returncode,command)

    vocab_args=['--vocab',inputs/'vocab.tsv','--pad-id','0','--unk-id','1']
    vocab=load_vocab(inputs/'vocab.tsv',0,1)
    vectors,_,loaded_sha=load_vectors(out/'cbow_vectors.npz',vocab)
    assert loaded_sha==vector_sha
    valid=load_examples(inputs/'ynat_inputs_val.npz',vocab)
    baseline_model,_=load_checkpoint(base/'models/B.npz',vectors,vector_sha,0)
    baseline_check=evaluate_model(baseline_model,valid,64,0)
    assert abs(baseline_check['macro_f1']-base_comparison['B']['valid_macro_f1'])<1e-12
    write_json(out/'baseline_compatibility.json',{'status':'OK','validation_macro_f1':baseline_check['macro_f1']})
    if args.smoke_evidence is None:
        execute('ynat_modeling.train_models',[
            *vocab_args,'--train',smoke/'train.npz','--valid',smoke/'val.npz',
            '--vectors',smoke/'cbow/cbow_vectors.npz','--out-dir',out/'smoke',
            '--epochs',1,'--batch-size',32,'--word-dropout',0.25,'--train-unk'])
        smoke_vectors,_,smoke_sha=load_vectors(smoke/'cbow/cbow_vectors.npz',vocab)
        ids,lengths,_=collate(load_examples(smoke/'val.npz',vocab)[:32],0)
        for kind in 'ABC':
            model,_=load_checkpoint(out/'smoke'/(kind+'.npz'),smoke_vectors,smoke_sha,0)
            probs=model.predict_proba(ids,lengths)
            assert probs.shape==(32,7) and np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
        write_json(out/'smoke_reload.json',{'status':'OK','models':['A','B','C'],'examples_each':32})
        print('AUGMENTATION_SMOKE_OK',flush=True)
    else:
        evidence = args.smoke_evidence.resolve()
        assert evidence.is_relative_to(ROOT) and read(evidence)['status'] == 'OK'
        prior_plan = read(evidence.parent/'experiment_plan.json')
        for name in ('models.py','augmentation.py','artifacts.py','train_models.py'):
            key='ynat_modeling/'+name
            assert sha256_file(ROOT/key)==prior_plan['source_sha256'][key]
        write_json(out/'smoke_reload.json',{'status':'OK','reused_evidence':str(evidence),
                   'evidence_sha256':sha256_file(evidence),'core_code_unchanged':True})
        print('REUSED_VERIFIED_AUGMENTATION_SMOKE',evidence,flush=True)

    def train(recipe,seed,models=('B',)):
        dest=out/(recipe['id']+'_seed'+str(seed)+('_AC' if models==('A','C') else ''))
        arguments=[*vocab_args,'--train',inputs/'ynat_inputs_train.npz',
                   '--valid',inputs/'ynat_inputs_val.npz','--vectors',out/'cbow_vectors.npz',
                   '--out-dir',dest,'--models',*models,'--epochs',20,'--patience',3,
                   '--batch-size',64,'--lr',recipe.get('lr',0.001),'--clip-norm',5,'--seed',seed,
                   '--word-dropout',recipe['word_dropout']]
        if recipe['train_unk']:arguments.append('--train-unk')
        execute('ynat_modeling.train_models',arguments)
        return dest,read(dest/'validation_comparison.json')

    grid=[]
    for recipe in candidates:
        dest,summary=train(recipe,42)
        row={'recipe':recipe,'directory':str(dest),**summary[0]}
        grid.append(row)
        write_json(out/(recipe['id']+'_selection_result.json'),row)
        print('CANDIDATE_RESULT',json.dumps(row),flush=True)
    write_json(out/'grid_comparison.json',grid)
    winner=max(grid,key=lambda row:row['valid_macro_f1'])
    baseline_recipe={'id':'baseline','word_dropout':0.0,'train_unk':False}
    confirmation={'initial_candidate':winner['recipe'],'baseline':[{'seed':42,**base_comparison['B']}],
                  'candidate':[{'seed':42,**{k:v for k,v in winner.items() if k not in ('recipe','directory')}}]}
    improves=winner['valid_macro_f1']>base_comparison['B']['valid_macro_f1']
    if improves:
        for seed in (43,44):
            _,summary=train(baseline_recipe,seed)
            confirmation['baseline'].append({'seed':seed,**summary[0]})
            _,summary=train(winner['recipe'],seed)
            confirmation['candidate'].append({'seed':seed,**summary[0]})
        for label in ('baseline','candidate'):
            scores=[r['valid_macro_f1'] for r in confirmation[label]]
            confirmation[label+'_mean']=float(np.mean(scores))
            confirmation[label+'_std']=float(np.std(scores,ddof=1))
        improves=confirmation['candidate_mean']>confirmation['baseline_mean']
    confirmation['improved_on_validation']=bool(improves)
    write_json(out/'seed_confirmation.json',confirmation)
    if improves:
        ac_dir,ac_summary=train(winner['recipe'],42,('A','C'))
        paths={'A':ac_dir/'A.npz','B':Path(winner['directory'])/'B.npz','C':ac_dir/'C.npz'}
        selected_comparison=[ac_summary[0],{k:winner[k] for k in base_comparison['B']},ac_summary[1]]
        selected=max(selected_comparison,key=lambda r:r['valid_macro_f1'])
        selection={'recorded_at_kst':now(),'recipe':winner['recipe'],'seed':42,
                   'model':selected['model'],'selected_validation_macro_f1':selected['valid_macro_f1'],
                   'candidates':selected_comparison,'checkpoint_sha256':{k:sha256_file(p) for k,p in paths.items()},
                   'selection_data':'internal_validation_only','test_context':'follow_up_on_previously_evaluated_official_dev'}
        write_json(out/'selection_before_dev.json',selection)
        ids,lengths,_=collate(valid[:32],0)
        for kind,p in paths.items():
            model,_=load_checkpoint(p,vectors,vector_sha,0)
            probs=model.predict_proba(ids,lengths)
            assert probs.shape==(32,7) and np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
        write_json(out/'selected_models_reload.json',{'status':'OK','examples_each':32,'models':['A','B','C']})
        execute('ynat_modeling.evaluate',[*vocab_args,'--train',inputs/'ynat_inputs_train.npz',
                '--valid',inputs/'ynat_inputs_val.npz','--test',inputs/'ynat_inputs_dev.npz',
                '--vectors',out/'cbow_vectors.npz','--checkpoints',*[paths[k] for k in 'ABC'],
                '--output',out/'followup_dev_metrics.json'])
    else:
        selection={'model':'B','recipe':baseline_recipe,'reason':'No improvement confirmed on internal validation; retain baseline.'}
        write_json(out/'selection_before_dev.json',selection)
    for name,digest in input_hashes.items():assert sha256_file(inputs/name)==digest,name
    assert sha256_file(base/'cbow/cbow_vectors.npz')==vector_sha
    write_json(out/'experiment_result.json',{'status':'OK','finished_at_kst':now(),'improved_on_validation':bool(improves),
               'selection':selection,'steps':commands,'original_inputs_unchanged':7,'baseline_vectors_unchanged':True})
    print('ROBUSTNESS_EXPERIMENT_OK',out,flush=True)


if __name__=='__main__':
    main()
