"""Explicit CelebA non-OOD reference membership and row-mapping validation."""
from pathlib import Path
import hashlib
import json
import re


def attribute_key(attribute):
    """Use CelebA's underscore separators, accepting human-readable spaces."""
    return re.sub(r'\s+', '_', attribute.strip()).casefold()


def normalize_non_ood_config(cfg):
    """Resolve opt-in reference selection from the OOD query attribute."""
    attribute=getattr(cfg.index,'non_ood_attribute',None)
    if not attribute:return cfg
    if cfg.dataset.ood_attribute:
        cfg.dataset.ood_attribute=re.sub(r'\s+', '_', cfg.dataset.ood_attribute.strip())
    if attribute=='auto':
        attribute=cfg.dataset.ood_attribute
        if not attribute:raise ValueError('non_ood_attribute=auto requires dataset.ood_attribute')
        cfg.index.non_ood_attribute=attribute
    if not isinstance(attribute,str) or not attribute or Path(attribute).name!=attribute:
        raise ValueError('Invalid non-OOD attribute')
    attribute=re.sub(r'\s+', '_', attribute.strip())
    cfg.index.non_ood_attribute=attribute
    if cfg.dataset.ood_attribute and attribute_key(cfg.dataset.ood_attribute)!=attribute_key(attribute):
        raise ValueError('Index exclusion attribute differs from OOD query attribute')
    if cfg.dataset.name.lower()!='celeba' or cfg.smoothing.mode!='pixel' or cfg.index.backend!='annoy' or cfg.index.metric!='euclidean':
        raise ValueError('Non-OOD-only references require CelebA pixel Annoy/euclidean')
    if not cfg.index.pixel_index_path:
        cfg.index.pixel_index_path=str(Path(cfg.output.output_dir)/'smile_classification'/'celeba'/'index'/'non_ood'/attribute.lower()/'pixel'/'annoy'/'euclidean'/'index.ann')
    cfg.index.build_if_missing=False
    return cfg


def attribute_values(annotation, attribute):
    """Strict CelebA +/-1 attributes; missing/unknown values never become ID."""
    values={}
    with Path(annotation).open() as stream:
        next(stream)
        names=next(stream).split()
        matches=[i for i,name in enumerate(names) if attribute_key(name)==attribute_key(attribute)]
        if not matches:raise ValueError(f'Unknown CelebA OOD attribute: {attribute}')
        if len(matches)!=1:raise ValueError(f'Ambiguous CelebA OOD attribute: {attribute}')
        column=matches[0]+1
        for line in stream:
            fields=line.split()
            if not fields:continue
            if len(fields)!=len(names)+1:raise ValueError('Malformed CelebA annotation row')
            value=int(fields[column])
            if value not in {-1,1}:raise ValueError('Expected CelebA attribute values -1/+1')
            if fields[0] in values:raise ValueError('Duplicate annotation image ID')
            values[fields[0]]=value
    return values


def filter_non_ood(samples, values):
    kept=[];excluded=[];seen=set()
    for path,label in samples:
        name=Path(path).name
        if name in seen:raise ValueError('Duplicate reference image ID')
        seen.add(name)
        if name not in values:raise ValueError(f'Missing OOD annotation: {name}')
        (excluded if values[name]==1 else kept).append((str(path),int(label)))
    if not kept:raise ValueError('No non-OOD references remain')
    return kept,excluded


def sample_fingerprint(samples):
    digest=hashlib.sha256()
    for path,label in samples:
        digest.update(json.dumps([str(path),int(label)],separators=(',',':')).encode()+b'\n')
    return digest.hexdigest()


def source_identity(cfg,full_samples,kept,attribute):
    annotation=Path(cfg.dataset.root_dir)/cfg.dataset.annotation_file
    partition=Path(cfg.dataset.root_dir)/'list_eval_partition.txt'
    return dict(attribute=attribute,retained_attribute_value=-1,excluded_attribute_value=1,
        annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
        partition_sha256=hashlib.sha256(partition.read_bytes()).hexdigest() if partition.exists() else None,
        dataset=cfg.dataset.name,root_dir=str(Path(cfg.dataset.root_dir).resolve()),image_dir=cfg.dataset.image_dir,
        split_seed=cfg.dataset.split_seed,train_ratio=cfg.dataset.train_ratio,val_ratio=cfg.dataset.val_ratio,
        source_training_samples=len(full_samples),kept_samples=len(kept),excluded_samples=len(full_samples)-len(kept),
        full_samples_sha256=sample_fingerprint(full_samples),samples_sha256=sample_fingerprint(kept),
        space='pixel',image_size=cfg.model.input_size,dim=3*cfg.model.input_size**2,
        preprocessing='RGB Resize((input_size,input_size)) ToTensor; no augmentation/normalization',
        backend=cfg.index.backend,metric=cfg.index.metric,n_trees=cfg.index.n_trees)


def validate_non_ood_index(cfg,samples,full_samples=None):
    normalize_non_ood_config(cfg)
    attribute=getattr(cfg.index,'non_ood_attribute',None)
    if not attribute:return None
    if cfg.dataset.name.lower()!='celeba' or cfg.dataset.annotation_format!='celeba' or cfg.smoothing.mode!='pixel':
        raise ValueError('Non-OOD reference indices currently support CelebA pixel space only')
    if cfg.dataset.ood_attribute and cfg.dataset.ood_attribute.casefold()!=attribute.casefold():
        raise ValueError('Index exclusion attribute differs from OOD query attribute')
    if not cfg.index.pixel_index_path:raise ValueError('Explicit non-OOD pixel_index_path required')
    index_path=Path(cfg.index.pixel_index_path)
    manifest=index_path.parent/'non_ood_index.json'
    if not manifest.is_file() or not index_path.is_file():
        raise FileNotFoundError(f'Build the non-OOD-only index first: {manifest}')
    data=json.loads(manifest.read_text())
    if not data.get('complete') or data.get('format_version')!=1:raise ValueError('Incomplete/unsupported non-OOD index')
    expected=data['source']
    if attribute_key(attribute)!=attribute_key(expected['attribute']) or sample_fingerprint(samples)!=expected['samples_sha256']:
        raise ValueError('Non-OOD index membership/order differs from certification references')
    if len(samples)!=expected['kept_samples'] or cfg.model.input_size!=expected['image_size'] or cfg.index.backend!=expected['backend'] or cfg.index.metric!=expected['metric']:
        raise ValueError('Non-OOD index dimensions/settings differ from config')
    if full_samples is not None:
        if source_identity(cfg,full_samples,samples,expected['attribute'])!=expected:
            raise ValueError('Non-OOD index annotation/split/preprocessing provenance changed')
    stat=index_path.stat()
    if dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=data['index_file']:
        raise ValueError('Non-OOD index artifact changed since publication')
    return data


def certification_references(cfg,full_samples):
    """Filter index references only; caller keeps its original OOD query pool."""
    normalize_non_ood_config(cfg)
    attribute=getattr(cfg.index,'non_ood_attribute',None)
    if not attribute:return full_samples
    values=attribute_values(Path(cfg.dataset.root_dir)/cfg.dataset.annotation_file,attribute)
    kept,_=filter_non_ood(full_samples,values)
    validate_non_ood_index(cfg,kept,full_samples)
    return kept
