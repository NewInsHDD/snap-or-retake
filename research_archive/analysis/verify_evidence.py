"""Independent Stage1 CSV evidence checks using only the Python standard library."""
from pathlib import Path
import csv,json,math,hashlib,collections,re
ROOT=Path.cwd();S=ROOT/'data/work/round_notes/2026-12-11_stage1_evidence';X=S/'rtx_export';R=S/'server_supplement';A=S/'aws_export/snap_or_retake_finished_experiments_20261209_1923/experiments/fast'
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
truth=rows(ROOT/'data/raw/train.csv');T={r['image_id']:r for r in truth};assert len(T)==1841
sizes=collections.Counter(int(r['group_strict']) for r in truth);load=[0]*4;allocation={}
for unit in sorted(sizes,key=lambda x:(-sizes[x],x)):
 k=min(range(4),key=lambda j:load[j]);allocation[unit]=k;load[k]+=sizes[unit]
F={r['image_id']:allocation[int(r['group_strict'])] for r in truth};COUNTS={0:380,1:326,2:526,3:562}
assert {k:sum(F[i]==k and T[i]['eval_ok']=='1' for i in T) for k in range(4)}==COUNTS
all_results={};maps={};errors=[]
def check(name,paths,column='pred',subset=False,scope='strict OOF'):
 try:
  part=[]
  for p in paths:
   for r in rows(p):
    if 'fold' not in r:
     match=re.search(r'fold([0-3])',Path(p).name);assert match,'Missing explicit source fold';r['fold']=match.group(1)
    part.append(r)
  assert part,name+' empty';ids=[r['image_id'] for r in part];assert len(ids)==len(set(ids)),name+' duplicate IDs';assert set(ids)<=set(T),name+' unknown IDs'
  folds=sorted({F[i] for i in ids});scored=[];mapping={}
  for r in part:
   i=r['image_id']
   if 'usability' not in r and 'target' in r:r['usability']=r['target']
   if 'eval_ok' not in r:r['eval_ok']=T[i]['eval_ok']
   assert int(float(r['fold']))==F[i],(name,i,'fold')
   assert abs(float(r['usability'])-float(T[i]['usability']))<1e-7,(name,i,'target')
   assert int(float(r['eval_ok']))==int(T[i]['eval_ok']),(name,i,'eval_ok')
   p=float(r[column]);assert math.isfinite(p) and 0<=p<=1,(name,i,'prediction');mapping[i]=p
   if T[i]['eval_ok']=='1':scored.append(i)
  if not subset:
   expected={i for i in T if F[i] in folds and T[i]['eval_ok']=='1'};assert set(scored)==expected,(name,'scored coverage',len(scored),len(expected))
  def metric(selected):
   e=[mapping[i]-float(T[i]['usability']) for i in selected]
   return {'n':len(e),'rmse':math.sqrt(sum(v*v for v in e)/len(e)),'bias':sum(e)/len(e)}
  result={'name':name,'scope':scope,'rows':len(ids),'scored_n':len(scored),'folds':folds,'pooled':metric(scored),'per_fold':{str(k):metric([i for i in scored if F[i]==k]) for k in folds},'prediction_column':column,'files':[str(Path(p).relative_to(ROOT)) for p in paths],'validation':'IDs/uniqueness/official folds/targets/eval_ok/finite range/scored coverage checked'}
  all_results[name]=result;maps[name]=mapping;return result
 except Exception as e:errors.append({'name':name,'error':str(e)});print('CHECK_FAILED',name,str(e));return None

def blend(name,components,scope='strict OOF'):
 common=set.intersection(*(set(maps[n]) for n in components));ordered=[i for i in T if i in common]
 data=[]
 for i in ordered:data.append({'image_id':i,'fold':F[i],'usability':T[i]['usability'],'eval_ok':T[i]['eval_ok'],'pred':sum(w*maps[n][i] for n,w in components.items())})
 p=S/'recomputed_predictions'/f'{name}.csv';p.parent.mkdir(exist_ok=True)
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 return check(name,[p],scope=scope)

for n in [32,34,36,38,99]:check(f'Plan{n}',[X/f'plans/plan{n}/predictions/oof.csv'])
for n in [18,20,35]:
 d=next(R.glob(f'*plan{n}_*'));check(f'Plan{n}',[d/'predictions/oof.csv'])
control=R/'20261204_plan32_convnext_course1024/predictions/comparison_oof.csv';check('Server_original_ConvNeXt_control',[control],'original_convnext')
base20=R/'20261203_plan20_rgb_convnext/predictions/comparison_oof.csv';check('Plan20_gray_control',[base20],'gray_control')
N=ROOT/'data/work/round_notes'
for n,prefix in [(19,'convnext_multilevel1024_fp16_20261203'),(21,'convnext_textaware1024_fp16_20261203')]:
 folder=N/('2026-12-03_experiment19_multilevel' if n==19 else '2026-12-03_experiment21_textaware')/'small_outputs/models'/prefix
 files=sorted(folder.rglob('*_val.csv'));assert len(files)==4,(n,files);check(f'Kaggle{n}',files)
# Preserve original native-detail OOF identity: comparison column is explicit.
p=N/'2026-12-03_experiment27_native/comparison_oof.csv';header=rows(p)[0];print('NATIVE_COLUMNS',list(header))
col='candidate' if 'candidate' in header else ('native' if 'native' in header else 'pred')
check('Kaggle27',[p],col)
LR=N/'2026-12-06_convnext_lr_comparison/analysis_outputs/data/work/round_notes/fullconvnext1024_lr_compare_20261206'
check('Kaggle_LR0p0001',sorted((LR/'A_lr0p0001/predictions').glob('fold*_val.csv')))
check('Kaggle_LR0p0006',sorted((LR/'B_lr0p0006/predictions').glob('fold*_val.csv')),scope='partial strict-fold pilot')
M=X/'plans/plan38_mirror_tta/oof_views_and_blend.csv'
check('Plan38_mirror',[M],'tta');check('CNN_mirror',[M],'blend_mirror_tta')
blend('CNN32_Mobile60_40',{'Plan32':.6,'Plan34':.4})
blend('CNN36_32_34',{'Plan36':.5,'Plan32':.3,'Plan34':.2})
blend('CNN36_38_34',{'Plan36':.5,'Plan38':.3,'Plan34':.2})
blend('CNN36_LR_34',{'Plan36':.5,'Kaggle_LR0p0001':.3,'Plan34':.2})
for w in [.75,.8,.9]:blend(f'Plan100_DINO{int(w*100)}',{'Plan99':w,'CNN_mirror':1-w})
# Local frozen-DINO ensemble has a local crop-ResNet/EfficientNet/ConvNeXt parent, not the later server CNN.
p=N/'2026-12-03_dinov2_blend/paired_oof.csv';print('DINOBLEND_COLUMNS',list(rows(p)[0]))
for col in ['current','equal_four','current_ensemble']:
 if col in rows(p)[0]:check('DINO_blend_'+col,[p],col)
for name,folder,col in [('Plan52_control','20261206_plan52_pseudo_fold2/control','pred'),('Plan52_pseudo','20261206_plan52_pseudo_fold2/pseudo_weight02','pred'),('Plan54_half','20261206_plan54_page_diversity_fold0/half_pages','pred'),('Plan54_all_matched','20261206_plan54_page_diversity_fold0/all_pages_matched_images','pred')]:
 check(name,sorted((R/folder/'predictions').glob('fold*_val.csv')),col,scope='partial strict-fold pilot')
for arm in ['weight02','weight05','weight10']:
 check('Plan56_'+arm,[R/f'20261206_plan56_pseudo_weights/{arm}/oof_completed_folds.csv'],scope='partial pseudo-label pilot; completed folds only')
check('Plan94',[R/'20261209_plan94_sam2_convnext1024_fold0/predictions/fold0_val.csv'],scope='fold0 strict pilot')
for arm in ['A_strict1024','B_resolution_only','control_v1']:
 check('Plan96_'+arm,sorted((R/f'20261209_plan96_sam2_geometry_resolution/runs/{arm}/predictions').glob('fold*_val.csv')),scope='partial strict-fold pilot')
for col in ['pred_filtered','pred_original','pred_sam_unfiltered']:
 check('Plan98_'+col,sorted((R/'20261209_plan98_reviewed_good_control/predictions').glob('fold*_matched_comparison.csv')),col,subset=True,scope='restricted retained validation subset, folds0/2')
# AWS: retain exact run IDs; cross-half names are explicitly marked transductive.
for folder in sorted((A/'runs').iterdir()):
 files=sorted(folder.glob('fold*/val_private.csv'))
 if not files:continue
 scope='transductive outer-validation pseudo-label diagnostic' if folder.name.startswith('x') else ('strict OOF' if len(files)==4 else 'partial strict-fold pilot')
 check('AWS_'+folder.name,files,scope=scope)
blend('AWS_labelled_teacher',{'AWS_h12_s42':.5,'AWS_cnxs12_s42':.5})
blend('AWS_2x2',dict.fromkeys(['AWS_h12_s42','AWS_cnxs12_s42','AWS_h12plTS_s42','AWS_cnxs12plTS_s42'],.25))
# Fixed plain half-model means and TTA avoid inference routing by IDs.
for label,half_names in [('tiny',['xh12a_s42','xh12b_s42']),('small',['xcnxs12a_s42','xcnxs12b_s42']),('tiny2',['x2h12a_s42','x2h12b_s42']),('tiny22k',['xk12a_s42','xk12b_s42']),('small22k',['xks12a_s42','xks12b_s42'])]:
 blend('AWS_halfmean_'+label,{'AWS_'+n:.5 for n in half_names},scope='transductive cross-half plain mean diagnostic')
 for n in half_names:
  files=sorted((A/'runs'/n).glob('fold*/val_private_flip.csv'))
  if len(files)==4:check('AWS_flip_'+n,files,scope='transductive cross-half mirrored-view diagnostic')
 if all('AWS_flip_'+n in maps for n in half_names):
  components={}
  for n in half_names:components['AWS_'+n]=.25;components['AWS_flip_'+n]=.25
  blend('AWS_halfmean_TTA_'+label,components,scope='transductive cross-half mean+mirror diagnostic')
blend('AWS_public0p12380',dict.fromkeys(['AWS_halfmean_TTA_tiny2','AWS_halfmean_TTA_small','AWS_halfmean_TTA_tiny22k'],1/3),scope='transductive cross-half ensemble diagnostic; actual public record separately verified')
blend('AWS_later22k_small_ensemble',dict.fromkeys(['AWS_halfmean_TTA_tiny2','AWS_halfmean_TTA_small22k','AWS_halfmean_TTA_tiny22k'],1/3),scope='transductive cross-half ensemble diagnostic; no later public score established')
# Verify exact final CSV identities and algebra against ID-aligned source predictions.
submissions=[];sample_ids=[r['image_id'] for r in rows(ROOT/'data/raw/sample_submission.csv')]
dino={r['image_id']:float(r['usability']) for r in rows(X/'plans/plan100/inputs/successful_plan99_submission.csv')}
cnnrows=rows(X/'plans/plan100/inputs/cnn_mirror_tta_test_components.csv');cnn={r['image_id']:float(r['cnn_prediction']) for r in cnnrows}
for r in cnnrows:assert abs(float(r['cnn_prediction'])-(.5*float(r['cnn36'])+.3*float(r['cnn38_tta'])+.2*float(r['mobile34'])))<1e-12
expected_hashes={r['filename']:r['sha256'] for r in rows(X/'EXACT_SUBMISSION_HASHES.csv')}
for w in [.75,.8,.9]:
 p=X/f'plans/plan100/submissions/submission_plan100_dino{round(w*100)}_cnn{round((1-w)*100)}.csv';rs=rows(p);assert [r['image_id'] for r in rs]==sample_ids and len(set(sample_ids))==1628
 assert all(abs(float(r['usability'])-(w*dino[r['image_id']]+(1-w)*cnn[r['image_id']]))<1e-12 for r in rs)
 digest=hashlib.sha256(p.read_bytes()).hexdigest();assert digest==expected_hashes[p.name]
 submissions.append({'file':str(p.relative_to(ROOT)),'filename':p.name,'rows':1628,'bytes':p.stat().st_size,'sha256':digest,'formula_verified':True})
# Independently verify available historical local folds without changing original table rows.
old={1:'lr1e-3',2:'resolution1024_20261118',3:'resnet18_frozen1024_20261119',4:'resnet18_lastblock1024_20261119',5:'resnet18_lasttwo1024_20261120',6:'resnet18_lastthree1024_20261124',7:'resnet18_all1024_fp16_20261126',8:'efficientnet_b0_tail1024_fp16_20261127',10:'convnext_tiny_tail1024_fp16_20261127',12:'convnext_tiny_tail1024_enc1e-5_fp16_20261201',13:'convnext_tiny_tail1536_fp16_20261201',15:'convnext_tiny_localviews1024_fp16_20261201'}
for number,folder in old.items():
 files=sorted((ROOT/'models'/folder).glob('*_val.csv'))
 if len(files)==4:check('Historical_row'+str(number),files)
if all('Historical_row'+str(n) in maps for n in [6,8,10]):
 blend('Historical_row9',{'Historical_row6':.5,'Historical_row8':.5})
 blend('Historical_row11',{'Historical_row6':1/3,'Historical_row8':1/3,'Historical_row10':1/3})
check('Historical_row17',[N/'2026-12-02_stroke_features_pilot/oof_comparison.csv'],'blend')
# Compare student/teacher on seen test photographs versus genuinely held-out validation photographs.
imitation={}
for student in ['h12plTS_s42','cnxs12plTS_s42']:
 differences={'pseudo_pool_seen':[],'outer_validation_unseen':[]}
 for k in range(4):
  for filename,key in [('test_pred.csv','pseudo_pool_seen'),('val_private.csv','outer_validation_unseen')]:
   teachers=[]
   for teacher in ['h12_s42','cnxs12_s42']:teachers.append({r['image_id']:float(r['pred']) for r in rows(A/f'runs/{teacher}/fold{k}/{filename}')})
   rs=rows(A/f'runs/{student}/fold{k}/{filename}')
   assert all(r['image_id'] in teachers[0] and r['image_id'] in teachers[1] for r in rs)
   differences[key].extend((float(r['pred'])-.5*(teachers[0][r['image_id']]+teachers[1][r['image_id']]))**2 for r in rs if key=='pseudo_pool_seen' or r['eval_ok']=='1')
 imitation[student]={key:{'n':len(v),'rms_student_minus_teacher':math.sqrt(sum(v)/len(v))} for key,v in differences.items()}
crop_files=sorted((N/'2026-12-02_crop_1024_full_kaggle/small_outputs/models').glob('*_val.csv'))
if len(crop_files)==4:check('Historical_row18_crop',crop_files)
(S/'teacher_imitation_checks.json').write_text(json.dumps(imitation,indent=2))

(S/'recomputed_metrics.json').write_text(json.dumps(all_results,indent=2));(S/'verification_errors.json').write_text(json.dumps(errors,indent=2));(S/'verified_final_submissions.json').write_text(json.dumps(submissions,indent=2))
print('VERIFIED',len(all_results),'metric sets; failures',len(errors),'final submissions',len(submissions))
for name in ['Server_original_ConvNeXt_control','Plan18','Plan20','Plan32','Plan34','Plan35','Plan36','Plan38','Plan38_mirror','CNN36_38_34','CNN_mirror','Plan99','Plan100_DINO75','Plan100_DINO80','Plan100_DINO90','AWS_2x2','AWS_public0p12380']:
 if name in all_results:print(name,all_results[name]['pooled'])
