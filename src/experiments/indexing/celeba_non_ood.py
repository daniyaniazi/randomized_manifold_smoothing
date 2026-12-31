"""Build new CelebA Annoy pixel indices containing attribute-negative references."""
from pathlib import Path
import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
import tempfile
import yaml
from filelock import FileLock
from src.indexing.non_ood_reference import attribute_values,filter_non_ood,source_identity,validate_non_ood_index

ROOT=Path(__file__).resolve().parents[3]
DEFAULT_CONFIG=ROOT/'src/configs/experiments/celeba/non_ood_index.yaml'


def resolve(value):
    path=Path(value)
    return path if path.is_absolute() else ROOT/path


def load_plan(path):
    plan=yaml.safe_load(resolve(path).read_text())
    fields={'source_config','output_root','certification_output_root','batch_size','num_workers','attributes'}
    if not isinstance(plan,dict) or set(plan)!=fields:raise ValueError('Invalid non-OOD index config fields')
    if type(plan['batch_size']) is not int or plan['batch_size']<1:raise ValueError('Invalid batch_size')
    if type(plan['num_workers']) is not int or plan['num_workers']<0:raise ValueError('Invalid num_workers')
    if not isinstance(plan['attributes'],list) or not plan['attributes'] or len(set(plan['attributes']))!=len(plan['attributes']):
        raise ValueError('Specify unique OOD attributes')
    from src.configs.certify_celeba_io import load_certify_config
    for key in ['source_config','output_root','certification_output_root']:plan[key]=str(resolve(plan[key]))
    cfg=load_certify_config(plan['source_config'])
    if cfg.dataset.name.lower()!='celeba' or cfg.dataset.annotation_format!='celeba' or cfg.smoothing.mode!='pixel' or cfg.index.backend!='annoy' or cfg.index.metric!='euclidean':
        raise ValueError('Select a CelebA pixel Annoy/euclidean certification source')
    annotation=Path(cfg.dataset.root_dir)/cfg.dataset.annotation_file
    with annotation.open() as stream:next(stream);names=next(stream).split()
    for attribute in plan['attributes']:
        if attribute not in names:raise ValueError(f'Unknown OOD attribute: {attribute}')
    return plan,cfg


def index_directory(plan,cfg,attribute):
    return Path(plan['output_root'])/attribute.lower()/'pixel'/cfg.index.backend/cfg.index.metric


def certification_config(cfg,plan,attribute,index_path):
    result=deepcopy(cfg)
    result.dataset.ood_attribute=attribute
    result.model.use_ood_classifier=True
    result.model.use_smoothed_classifier=False
    result.index.non_ood_attribute=attribute
    result.index.pixel_index_path=str(Path(index_path).resolve())
    result.index.latent_index_path=None
    result.index.build_if_missing=False
    result.output.output_dir=plan['certification_output_root']
    result.output.neighborhood_geodesic_index_path=None
    result.experiment_name=cfg.experiment_name+'_non_ood_reference_'+attribute.lower()
    return result


def reuse_completed_destination(destination, generated, kept, full_samples):
    """Under the build lock, reuse valid indices or clear an empty placeholder.

    Certification setup can create the index directory before the index exists.
    An empty directory is not a completed build. Nonempty invalid artifacts are
    left untouched and still fail validation.
    """
    if not destination.exists():
        return False
    if destination.is_dir() and not any(destination.iterdir()):
        destination.rmdir()  # Only remove an empty placeholder, never index data.
        print(f'Removed empty index placeholder; building: {destination}', flush=True)
        return False
    validate_non_ood_index(generated, kept, full_samples)
    return True


def build(path,attribute,threads=None,dry_run=False):
    plan,cfg=load_plan(path)
    if attribute not in plan['attributes']:raise ValueError('Attribute is not enabled in experiment config')
    destination=index_directory(plan,cfg,attribute)
    print(json.dumps(dict(attribute=attribute,exclude='attribute=+1',retain='attribute=-1; original training partition only',
        index=str(destination/'index.ann'),image_size=cfg.model.input_size,n_trees=cfg.index.n_trees),indent=2),flush=True)
    if dry_run:return destination
    # Clear both selectors so the shared loader returns the original training
    # partition. Query selection in generated certify.yaml remains independent.
    base=deepcopy(cfg);base.dataset.ood_attribute=None;base.index.non_ood_attribute=None
    from src.experiments.certify.celeba import get_train_test_samples
    full_samples,_=get_train_test_samples(base)
    values=attribute_values(Path(cfg.dataset.root_dir)/cfg.dataset.annotation_file,attribute)
    kept,excluded=filter_non_ood(full_samples,values)
    if set(p for p,_ in kept)&set(p for p,_ in excluded):raise ValueError('Reference/OOD ID overlap')
    if len(kept)<=cfg.smoothing.knn_k:raise ValueError('Insufficient non-OOD references for configured neighborhood')
    identity=source_identity(cfg,full_samples,kept,attribute)
    generated=certification_config(cfg,plan,attribute,destination/'index.ann')
    print(f'Original train: {len(full_samples)}; retained: {len(kept)}; excluded OOD: {len(excluded)}',flush=True)
    print(f'Vector payload alone: {len(kept)*identity["dim"]*4/2**30:.1f} GiB; streaming pixels into Annoy',flush=True)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(destination.parent/'.non_ood_build.lock'),timeout=0):
        if reuse_completed_destination(destination,generated,kept,full_samples):
            print(f'Already complete and validated: {destination}',flush=True)
            return destination
        from annoy import AnnoyIndex
        from src.dataloaders.celeba_smile import build_dataloader_from_samples
        loader=build_dataloader_from_samples(kept,cfg.model.input_size,plan['batch_size'],plan['num_workers'])
        with tempfile.TemporaryDirectory(dir=destination.parent,prefix='.non_ood_index_') as temporary:
            staged=Path(temporary)/'result';staged.mkdir()
            ann=AnnoyIndex(identity['dim'],cfg.index.metric)
            count=0
            for images,_ in loader:
                for vector in images.reshape(len(images),-1).numpy():
                    ann.add_item(count,vector);count+=1
                if count%1000<len(images):print(f'Added {count}/{len(kept)} images',flush=True)
            if count!=len(kept):raise ValueError('Loader/index row count mismatch')
            ann.build(cfg.index.n_trees,n_jobs=threads or int(os.environ.get('SLURM_CPUS_PER_TASK','8')))
            ann.save(str(staged/'index.ann'))
            if ann.get_n_items()!=len(kept):raise ValueError('Annoy item count mismatch')
            ann.unload()
            with (staged/'samples.jsonl').open('w') as stream:
                for i,(image,label) in enumerate(kept):
                    stream.write(json.dumps(dict(row=i,image_path=image,label=label,attribute=attribute,attribute_value=-1))+'\n')
            with (staged/'excluded_ood.jsonl').open('w') as stream:
                for image,label in excluded:stream.write(json.dumps(dict(image_path=image,label=label,attribute_value=1))+'\n')
            (staged/'source_config.yaml').write_bytes(Path(plan['source_config']).read_bytes())
            (staged/'index_experiment.yaml').write_bytes(resolve(path).read_bytes())
            (staged/'certify.yaml').write_text(yaml.safe_dump(asdict(generated),sort_keys=False))
            stat=(staged/'index.ann').stat()
            manifest=dict(format_version=1,complete=True,source=identity,
                index_file=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns),
                builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                reference_rule='Original TRAIN partition; selected attribute must be -1; all +1 excluded',
                query_rule='Unchanged OOD query selection from original training partition; disjoint from this index')
            (staged/'non_ood_index.json').write_text(json.dumps(manifest,indent=2))
            staged.replace(destination)
        validate_non_ood_index(generated,kept,full_samples)
        print(f'Complete: {destination}; certification config: {destination/"certify.yaml"}',flush=True)
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--attribute',required=True)
    parser.add_argument('--threads',type=int)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.threads is not None and args.threads<1:parser.error('threads must be positive')
    build(args.config,args.attribute,args.threads,args.dry_run)


if __name__=='__main__':main()
