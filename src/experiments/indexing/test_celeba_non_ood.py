import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import yaml
from src.configs.certify_celeba_schema import CertifyConfig
from src.indexing.non_ood_reference import attribute_values,filter_non_ood,source_identity,certification_references,validate_non_ood_index
from .celeba_non_ood import certification_config, reuse_completed_destination


class NonOodTest(unittest.TestCase):
    def fixture(self,root):
        annotation=root/'attrs.txt'
        annotation.write_text('4\nWearing_Hat Smiling\na.jpg 1 1\nb.jpg -1 -1\nc.jpg -1 1\nd.jpg 1 -1\n')
        cfg=CertifyConfig();cfg.dataset.root_dir=str(root);cfg.dataset.annotation_file='attrs.txt'
        cfg.dataset.ood_attribute='Wearing_Hat';cfg.index.non_ood_attribute='Wearing_Hat';cfg.smoothing.knn_k=1
        index=root/'non_ood';index.mkdir();path=index/'index.ann';path.write_bytes(b'fixture index')
        cfg.index.pixel_index_path=str(path)
        full=[(str(root/name),label) for name,label in [('a.jpg',1),('b.jpg',0),('c.jpg',1),('d.jpg',0)]]
        values=attribute_values(annotation,'Wearing_Hat');kept,excluded=filter_non_ood(full,values)
        stat=path.stat()
        (index/'non_ood_index.json').write_text(json.dumps(dict(format_version=1,complete=True,
            source=source_identity(cfg,full,kept,'Wearing_Hat'),index_file=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns))))
        return cfg,full,kept,excluded

    def test_empty_placeholder_can_be_built_but_artifacts_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root/'new_index'
            self.assertFalse(reuse_completed_destination(destination, None, [], []))
            destination.mkdir()
            self.assertFalse(reuse_completed_destination(destination, None, [], []))
            self.assertFalse(destination.exists())
            cfg, full, kept, _ = self.fixture(root)
            destination = Path(cfg.index.pixel_index_path).parent
            self.assertTrue(reuse_completed_destination(destination, cfg, kept, full))
            (destination/'non_ood_index.json').unlink()
            with self.assertRaises(FileNotFoundError):
                reuse_completed_destination(destination, cfg, kept, full)
            self.assertTrue((destination/'index.ann').exists())

    def test_filter_membership_order_and_unknown_annotations(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg,full,kept,excluded=self.fixture(Path(folder))
            self.assertEqual([Path(p).name for p,_ in kept],['b.jpg','c.jpg'])
            self.assertEqual([Path(p).name for p,_ in excluded],['a.jpg','d.jpg'])
            self.assertEqual(certification_references(cfg,full),kept)
            # Config/folder spelling must not change attribute membership or
            # invalidate an existing manifest with CelebA's original spelling.
            cfg.index.non_ood_attribute='wearing_hat'
            self.assertEqual(attribute_values(Path(folder)/'attrs.txt','wearing_hat'),
                             attribute_values(Path(folder)/'attrs.txt','Wearing_Hat'))
            self.assertEqual(attribute_values(Path(folder)/'attrs.txt','wearing hat'),
                             attribute_values(Path(folder)/'attrs.txt','Wearing_Hat'))
            self.assertEqual(certification_references(cfg,full),kept)
            with self.assertRaisesRegex(ValueError,'membership/order'):validate_non_ood_index(cfg,kept[::-1])
            with self.assertRaisesRegex(ValueError,'Missing OOD'):filter_non_ood([('unknown.jpg',0)],{})
            with self.assertRaisesRegex(ValueError,'Unknown CelebA'):attribute_values(Path(folder)/'attrs.txt','Unknown')
            cfg.index.non_ood_attribute=None
            self.assertIs(certification_references(cfg,full),full)

    def test_lowercase_male_annotation_lookup(self):
        with tempfile.TemporaryDirectory() as folder:
            annotation=Path(folder)/'attrs.txt'
            annotation.write_text('2\nMale Smiling\na.jpg 1 -1\nb.jpg -1 1\n')
            self.assertEqual(attribute_values(annotation,'male'),{'a.jpg':1,'b.jpg':-1})
            self.assertEqual(attribute_values(annotation,'Male'),attribute_values(annotation,'male'))

    def test_query_pool_is_preserved_and_index_has_no_ood(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg,full,kept,excluded=self.fixture(Path(folder))
            from src.experiments.certify import celeba
            bundle=SimpleNamespace(train_loader=SimpleNamespace(dataset=SimpleNamespace(samples=full)),
                                   test_loader=SimpleNamespace(dataset=SimpleNamespace(samples=[])))
            with patch.object(celeba,'build_smile_dataloaders',return_value=bundle):
                references,queries=celeba.get_train_test_samples(cfg)
            self.assertEqual(references,kept)
            self.assertEqual(queries,excluded)
            self.assertFalse(set(p for p,_ in references)&set(p for p,_ in queries))

    def test_manifest_and_generated_config_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg,full,kept,_=self.fixture(Path(folder))
            generated=certification_config(cfg,dict(certification_output_root=str(Path(folder)/'new_results')),
                'Wearing_Hat',cfg.index.pixel_index_path)
            self.assertFalse(generated.index.build_if_missing)
            self.assertNotEqual(generated.output.output_dir,cfg.output.output_dir)
            self.assertEqual(generated.dataset.ood_attribute,'Wearing_Hat')
            self.assertEqual(generated.index.non_ood_attribute,'Wearing_Hat')
            validate_non_ood_index(generated,kept,full)
            from src.configs.certify_celeba_io import load_certify_config,save_certify_config
            config_path=Path(folder)/'certify.yaml'
            save_certify_config(generated,config_path)
            restored=load_certify_config(config_path)
            self.assertEqual(restored.index.non_ood_attribute,'Wearing_Hat')
            validate_non_ood_index(restored,kept,full)
            # Replacing an index must not be accepted under the old manifest.
            Path(cfg.index.pixel_index_path).write_bytes(b'changed artifact')
            with self.assertRaisesRegex(ValueError,'artifact changed'):validate_non_ood_index(cfg,kept)


if __name__=='__main__':unittest.main()
