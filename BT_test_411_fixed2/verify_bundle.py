"""Synthetic wrapper/routing tests; numerical inference core is unchanged."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


def main():
 for path in HERE.glob('*.sh'):subprocess.run(['bash','-n',str(path)],check=True)
 with tempfile.TemporaryDirectory(prefix='fixed2_test_bundle_') as tmp:
  root=Path(tmp);bundle=root/'bundle';shutil.copytree(HERE,bundle,ignore=shutil.ignore_patterns('__pycache__'))
  spec=importlib.util.spec_from_file_location('fixed2_test_driver',HERE/'export_test.py')
  driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver);driver.HERE=bundle
  recipe=json.loads((bundle/'frozen_configuration.json').read_text())['encoder']
  runs=root/'runs';samples=root/'reads';samples.mkdir();references={}
  for code in driver.pd.read_csv(bundle/'test_samples.csv').spygen_code:(samples/f'{code}.csv').write_text('Forward,Reverse\nACGT,ACGT\n')
  for fold in range(1,5):
   run=runs/f'fold_{fold:02d}/seed_0';run.mkdir(parents=True)
   role_path=bundle/f'splits/fold_{fold:02d}.csv';roles=driver.pd.read_csv(role_path)
   shutil.copy2(role_path,run/'sample_roles.csv')
   cfg=dict(recipe,outer_fold=fold,smoke_test=False,inner_validation=False,roles_sha256=driver.sha(role_path),source_sha256={},
        raw_input_stats={f'/training/{c}.csv':[1,1] for c in roles.loc[roles.role.eq('train'),'spygen_code']})
   (run/'config.json').write_text(json.dumps(cfg));(run/'final.ckpt').write_bytes(f'synthetic checkpoint fold{fold}'.encode())
   csha=driver.sha(run/'config.json');ksha=driver.sha(run/'final.ckpt')
   (run/'training_complete.json').write_text(json.dumps(dict(completed_epochs=2,config_sha256=csha,checkpoint_sha256=ksha)))
   references[str(fold)]=dict(completed_epochs=2,config_sha256=csha,checkpoint_sha256=ksha,roles_sha256=cfg['roles_sha256'],generator_sha256=driver.sha(bundle/'vendor_bt/generate_embeddings_fold.py'))
  (bundle/'development_exports.json').write_text(json.dumps(references))
  seen=[]
  def fake_process(args,api,context,roles,config,stats,paths,checkpoint,digest,output,expected,stage):
   assert len(roles)==roles.spygen_code.nunique()==28 and set(roles.role)=={'test'}
   assert checkpoint==runs/f'fold_{args.fold:02d}/seed_0/final.ckpt'
   assert config['views']=='fixed' and config['max_epochs']==2 and args.batch_size==64
   assert output==root/'out'/f'fold_{args.fold:02d}/embeddings'
   assert expected['checkpoint_identities']==[dict(fold=args.fold,checkpoint_sha256=digest)]
   assert expected['completed_epochs']==2 and expected['views']=='fixed'
   seen.append(args.fold)
  driver.process=fake_process
  def invoke(fold):
   argv=['export_test.py','--fold',str(fold),'--runs-root',str(runs),'--samples-dir',str(samples),'--output-root',str(root/'out'),'--scratch-dir',str(root)]
   with patch.object(sys,'argv',argv),patch.object(driver,'verify_model_sources'):
    driver.main()
  for fold in range(1,5):invoke(fold)
  assert seen==[1,2,3,4]
  (runs/'fold_02/seed_0/final.ckpt').write_bytes(b'changed checkpoint')
  try:invoke(2)
  except ValueError:pass
  else:raise AssertionError('Changed checkpoint accepted')
  assert seen==[1,2,3,4]
  # Mock OAR, not an actual server submission.
  mock=root/'bin';mock.mkdir();log=root/'submissions.txt'
  stub=mock/'oarsub';stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$BT_FIXED2_SUBMIT_LOG"\n');stub.chmod(0o755)
  subprocess.run(['bash',str(bundle/'submit_all.sh')],env=dict(os.environ,PATH=str(mock)+':'+os.environ['PATH'],BT_FIXED2_SUBMIT_LOG=str(log)),check=True)
  assert log.read_text().splitlines()==[f'-S ./run_test_fold{f:02d}.sh' for f in range(1,5)]
 report=dict(status='PASS',bash_syntax_scripts=5,mocked_OAR_submissions=4,fold_routing_checked=4,test_IDs_each_fold=28,
    changed_checkpoint_rejected_before_inference=True,actual_server_jobs_submitted=0,
    scope='Synthetic checkpoint/protocol/routing checks. Numerical inference and I/O helpers copied unchanged from verified fixed2 training/export bundle. Model source validation is mocked in these fixture tests.')
 (HERE/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))


if __name__=='__main__':main()
