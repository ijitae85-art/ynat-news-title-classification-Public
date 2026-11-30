"""Add boundary-overlap evidence using cached predictions; no further model inference."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,html,json,shutil,sys
import numpy as np
ROOT=Path.cwd()
OUT=ROOT/'output/ynat_prediction_review_20261108/social_diagnosis'
INPUT=ROOT/'YNAT_전처리_확인자료/outputs'
a=json.loads((OUT/'analysis.json').read_text())
with (INPUT/'vocab.tsv').open() as f:tokens={int(r['id']):r['token'] for r in csv.DictReader(f,delimiter='\t')}
with np.load(INPUT/'ynat_inputs_train.npz',allow_pickle=False) as z:
    ids=z['input_ids'];labels=z['label'];length=z['length'];guids=z['guid']
with np.load(OUT/'train_val_diagnostic_predictions.npz',allow_pickle=False) as z:
    assert np.array_equal(guids,z['train_guid'])
    pred=z['train_prediction']
freq=np.bincount(ids[ids>0],minlength=len(tokens))
by_class=[]
for c,name in enumerate(a['labels']):
    actual=ids[labels==c];actual=actual[actual>0]
    by_class.append({'label':name,'singleton_token_share':float((freq[actual]==1).mean()),
                     'frequency_le2_token_share':float((freq[actual]<=2).mean()),'length_lt5_share':float((length[labels==c]<5).mean())})
wrong=np.flatnonzero((labels==2)&(pred!=2))
sampled=np.random.default_rng(42).choice(wrong,12,replace=False)
cases=[{'guid':str(guids[i]),'tokens':' '.join(tokens[int(t)] for t in ids[i,:length[i]]),
        'label':'사회','predicted':a['labels'][pred[i]],'original_title':False} for i in sampled]
a['training_social_wrong_sample']={'selection':'12 incorrect social train rows sampled without replacement with numpy.default_rng(42); not representative estimates of error types.','rows':cases}
a['training_representation_by_class']=by_class
a['main_interpretation']={
 'observed':'Social recall was already low on training (50.54%) and internal validation (39.77%); official Dev is 42.34%, not a further decline in class recall from internal validation.',
 'supported_explanations':['Insufficient discrimination of the broad social label is visible even in training and in zero-UNK inputs; sampled provided social labels overlap semantically with sports, IT, politics and economics.',
 'Exact-token coverage and label associations differ for some evaluation topics; class-prior shift alone does not explain social recall.',
 'High UNK inputs have lower recall within length bands; all UNK words share an untrained initial vector, but this is not the sole reason.'],
 'unproven':['The fraction of errors caused by each factor has not been isolated.','Possible annotation mistakes require original titles and label criteria; they are not established by token inspection.']}
a['checks']['diagnostic_command']='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$PWD/.cloud-backup/.run/matplotlib" XDG_CACHE_HOME="$PWD/.cloud-backup/.run/cache" .venv/bin/python -B .cloud-backup/.run/analyze_social_errors.py'
a['checks']['diagnostic_exit_code']=0
a['checks']['new_training_performed']=False
a['checks']['dev_inference_performed_in_this_diagnosis']=False
a['checks']['model_selection_performed']=False
for path,expected in a['checks']['protected_hashes_before'].items():
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected
with (OUT/'analysis.json').open('w',encoding='utf-8') as f:json.dump(a,f,ensure_ascii=False,indent=2,allow_nan=False)
with (OUT/'training_social_error_examples.csv').open('x',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)

def table(headers,items):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in items)+'</tbody></table>'
report=(OUT/'report.html').read_text()
old='<p class="note">자료 분포와 세부 주제의 차이, 모르는 단어로 인한 정보 손실, 분야 간 경계 혼동이 함께 관찰됩니다. 아래 수치는 관찰 결과이며 원인별 인과 효과를 분리한 실험은 아닙니다.</p>'
new='<p class="note"><b>핵심: 사회를 구분하는 능력은 학습 단계부터 약했습니다.</b> 사회 정답률은 학습 50.54%, 내부 검증 39.77%, 공식 Dev 42.34%입니다. 사회의 재현율이 내부 검증보다 평가에서 더 떨어진 것은 아닙니다. 분야 경계의 겹침, 일부 평가 주제의 학습 표본 부족, UNK 정보 손실이 함께 관찰되며 각각의 인과 효과를 분리한 실험은 아닙니다.</p>'
assert old in report
report=report.replace(old,new)
anchor='<h2>1. 학습과 평가의 사회 내용이 다릅니다</h2>'
section='<h2>1. 학습 단계부터 사회의 분야 경계를 충분히 구분하지 못했습니다</h2>'
section+=table(['분할','전체 정확도','사회 정답률','스포츠 정답률'],[(name,f'{100*a["metrics"][s]["accuracy"]:.2f}%',f'{100*a["metrics"][s]["recall"][2]:.2f}%',f'{100*a["metrics"][s]["recall"][5]:.2f}%') for s,name in [('train','학습 (이미 본 자료)'),('val','내부 검증'),('dev','공식 Dev')]])
section+='<p>학습 사회 오답에서 고정 난수로 뽑은 12건입니다. 제공된 정답은 모두 사회이나 스포츠·IT·정치·경제 등과 내용이 겹치는 제목이 있습니다. 원문과 분류 기준을 확인하기 전에는 정답 라벨이 잘못됐다고 단정하지 않습니다. 원문 인용이 아니라 기존 ID에서 복원한 토큰입니다.</p>'
section+=table(['GUID','학습 사회 입력 토큰','모델 예측'],[(r['guid'],r['tokens'],r['predicted']) for r in cases])
section+='<h2>2. 일부 평가 주제의 학습 표본이 적습니다</h2>'
assert anchor in report
report=report.replace(anchor,section).replace('<h2>2. UNK','<h2>3. UNK').replace('<h2>3. 사회를','<h2>4. 사회를').replace('<h2>4. 표현','<h2>5. 표현')
report=report.replace('사회 내부의 내용도 달라졌음을 보여주는 예시입니다.','사회 내부의 일부 단어·주제 분포도 달라졌음을 보여주는 예시입니다. 사회 전체의 낮은 성능을 이 차이만으로 설명할 수는 없습니다.')
with (OUT/'report.html').open('w',encoding='utf-8') as f:f.write(report)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
x=np.arange(3);splits=['train','val','dev'];ax=axes[0]
for offset,c,color,label in [(-.19,2,'#c76e36','사회'),(.19,5,'#167d82','스포츠')]:
    values=[100*a['metrics'][s]['recall'][c] for s in splits]
    ax.bar(x+offset,values,.36,color=color,label=label)
    for xx,v in zip(x+offset,values):ax.text(xx,v+1.2,f'{v:.1f}%',ha='center',fontsize=10)
ax.set(xticks=x,xticklabels=['학습\n(이미 본 자료)','내부 검증','공식 Dev'],ylim=(0,108),ylabel='각 실제 분야에서 맞힌 비율 (%)',title='사회 분류는 학습 단계부터 낮았습니다')
ax.legend(loc='upper right',ncols=2,fontsize=9)
groups=[r for r in a['unknown_groups'] if r['split']=='dev' and r['group']=='social']
ax=axes[1]
for i,r in enumerate(groups):
    v=100*r['accuracy'];ax.bar(i,v,color='#167d82' if i<3 else '#c76e36')
    ax.text(i,v+2,f'{v:.1f}%\n({r["correct"]}/{r["n"]})',ha='center',fontsize=9)
ax.set(xticks=range(5),xticklabels=['0%','0% 초과\n25% 이하','25% 초과\n50% 이하','50% 초과\n75% 이하','75% 초과'],ylim=(0,70),ylabel='사회 정답률 (%)',xlabel='제목에서 [UNK]가 차지하는 비율',title='단어 누락이 많을수록 낮은 경향도 있습니다')
for ax in axes:
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.savefig(OUT/'social_diagnosis.png',dpi=170);plt.close(fig)
source=OUT/'analyze_social_errors.py'
with source.open('xb') as f:f.write((ROOT/'.cloud-backup/.run/analyze_social_errors.py').read_bytes())
# Static report consistency and local link checks; no browser or network required.
from html.parser import HTMLParser
class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src'):self.links.append(v)
p=Links();p.feed(report)
for link in p.links:assert (OUT/link).is_file(),link
assert '39.77%' in report and '50.54%' in report and '42.34%' in report
artifacts={str(p.relative_to(OUT)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in OUT.iterdir() if p.is_file() and p.name!='artifact_manifest.json'}
with (OUT/'artifact_manifest.json').open('x',encoding='utf-8') as f:json.dump({'generated_kst':datetime.now(timezone(timedelta(hours=9))).isoformat(),'files':artifacts,'local_links_verified':p.links},f,ensure_ascii=False,indent=2)
print(json.dumps({'status':'PASS','artifacts':len(artifacts),'local_links_verified':p.links,'protected_hashes_unchanged':len(a['checks']['protected_hashes_before']), 'train_examples':cases},ensure_ascii=False,indent=2))
