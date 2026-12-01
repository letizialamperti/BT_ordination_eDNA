"""Export only the28 test samples from their fold-matched fixed2 checkpoints."""
import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile

import pandas as pd
import export_final as api
import export_io as io
from export_staged import process
from final_checks import sha, read_roles, file_stats, run_lock

HERE=Path(__file__).resolve().parent


def verify_model_sources(config):
 from ORDNA.models.barlow_twins import SelfAttentionBarlowTwinsEmbedder
 from ORDNA.models.representation_module import SelfAttentionRepresentationModule
 from ORDNA.utils.sequence_mapper import SequenceMapper
 for name,obj in [('model',SelfAttentionBarlowTwinsEmbedder),('representation',SelfAttentionRepresentationModule),('sequence_mapper',SequenceMapper)]:
  if sha(Path(inspect.getfile(obj)))!=config['source_sha256'][name]:
   raise ValueError(f'Current BT repository {name} differs from training source')


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--fold',type=int,choices=[1,2,3,4],required=True)
 p.add_argument('--runs-root',type=Path,required=True)
 p.add_argument('--samples-dir',type=Path,required=True)
 p.add_argument('--output-root',type=Path,required=True)
 p.add_argument('--scratch-dir',type=Path,default=os.environ.get('BT_SHUFFLE_SCRATCH'))
 args=p.parse_args();args.batch_size=64
 run=args.runs_root/f'fold_{args.fold:02d}/seed_0'
 config=io.read_json(run/'config.json')
 recipe=json.loads((HERE/'frozen_configuration.json').read_text())['encoder']
 if any(config.get(k)!=v for k,v in recipe.items()) or config.get('smoke_test') or config.get('inner_validation') is not False:
  raise ValueError('Expected production fixed2 training without inner holdout')
 if config.get('outer_fold')!=args.fold:raise ValueError('Wrong training fold')
 roles_path=HERE/f'splits/fold_{args.fold:02d}.csv';cohort=read_roles(roles_path,args.fold)
 if config['roles_sha256']!=sha(roles_path) or io.retry(lambda:sha(run/'sample_roles.csv'),'hash training roles')!=sha(roles_path):
  raise ValueError('Training cohort roles differ')
 if {Path(p).stem for p in config['raw_input_stats']}!=set(cohort.loc[cohort.role.eq('train'),'spygen_code']):
  raise ValueError('Training sample membership differs from411 cohort split')
 checkpoint=run/'final.ckpt';checkpoint_sha=io.retry(lambda:sha(checkpoint),'hash fixed2 checkpoint')
 config_sha=io.retry(lambda:sha(run/'config.json'),'hash fixed2 configuration')
 complete=io.read_json(run/'training_complete.json')
 if complete!=dict(completed_epochs=2,checkpoint_sha256=checkpoint_sha,config_sha256=config_sha):
  raise ValueError('Completed two-epoch checkpoint not verified')
 reference=json.loads((HERE/'development_exports.json').read_text())[str(args.fold)]
 if (reference['checkpoint_sha256']!=checkpoint_sha or reference['config_sha256']!=config_sha
     or reference['roles_sha256']!=sha(roles_path) or reference['completed_epochs']!=2):
  raise ValueError('Checkpoint/config does not match the already classified fixed2 development export')
 if reference['generator_sha256']!=sha(HERE/'vendor_bt/generate_embeddings_fold.py'):
  raise ValueError('Numerical generator differs from development export')
 verify_model_sources(config)
 tests=pd.read_csv(HERE/'test_samples.csv')
 if len(tests)!=28 or not tests.spygen_code.is_unique or set(tests.role)!={'test'}:
  raise ValueError('Expected28 unique test IDs')
 if set(tests.spygen_code)&set(cohort.spygen_code):raise ValueError('Test/development overlap')
 roles=tests[['spygen_code','role']].sort_values('spygen_code').reset_index(drop=True)
 paths=[args.samples_dir/f'{code}.csv' for code in roles.spygen_code]
 stats=io.retry(lambda:file_stats(paths),'stat test raw files')
 context=args.output_root/f'fold_{args.fold:02d}';output=context/'embeddings'
 with run_lock(context):
  io.retry(lambda:output.mkdir(parents=True,exist_ok=True),'create test output')
  expected=dict(kind='trained-test',views='fixed',completed_epochs=2,initial_state_verified_shared=False,
      checkpoint_identities=[dict(fold=args.fold,checkpoint_sha256=checkpoint_sha)],config_sha256=config_sha,
      development_reference_sha256=sha(HERE/'development_exports.json'),roles=roles.to_dict('records'),
      source_stats=stats,batch_size=64,exporter_sha256=sha(__file__),
      generator_sha256=sha(HERE/'vendor_bt/generate_embeddings_fold.py'),
      io_sources={n:sha(HERE/n) for n in ['export_final.py','export_staged.py','export_io.py']})
  protocol=output/'export_protocol.json'
  if io.retry(protocol.exists,'check test export protocol') and io.read_json(protocol)!=expected:
   raise ValueError('Existing test export has a different protocol; preserve it and use a separate output root')
  io.write_json(protocol,expected)
  manifest=output/'manifest.json'
  if io.retry(manifest.exists,'check complete test export'):
   io.retry(lambda:api.verified(output,io.read_json(manifest),expected),'verify complete test export',extra=(api.CachedOutputError,))
   io.write_json(context/'progress.json',dict(phase='complete',exported_samples=28))
   print(f'Verified complete test export: {output}',flush=True)
   return
  stage=Path(tempfile.mkdtemp(prefix='bt_fixed2_test_',dir=args.scratch_dir));success=False
  try:
   process(args,api,context,roles,config,stats,paths,checkpoint,checkpoint_sha,output,expected,stage)
   success=True
  finally:
   if success:shutil.rmtree(stage)
   else:print(f'Local diagnostic staging retained: {stage}',flush=True)


if __name__=='__main__':main()
