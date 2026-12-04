"""No-network coverage for online preparation and offline GPU launching."""
import base64
from contextlib import ExitStack,redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile


class LauncherModeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        # Generated bundles include the template so these checks also run on
        # compute nodes rather than silently disappearing from the test suite.
        cls.template=root/'tools/colab_entry.py'

    def launch(self,mode):
        namespace=runpy.run_path(str(self.template),run_name='launcher_test')
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w'):
            pass
        namespace['EMBEDDED_BUNDLE']=base64.b64encode(buffer.getvalue()).decode()
        # run_path returns a copied globals mapping; patch the function's real globals.
        globals_=namespace['main'].__globals__
        globals_['EMBEDDED_BUNDLE']=namespace['EMBEDDED_BUNDLE']
        commands=[]
        def logged(command,path,allowed_codes=(0,)):
            commands.append(command)
            if 'framing.train_experiments' in command:
                return 75
            return 0
        globals_['run_logged']=logged
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            old_cwd=Path.cwd()
            stack.callback(os.chdir,old_cwd)
            stack.enter_context(patch.dict(os.environ,{},clear=False))
            probe=stack.enter_context(patch.object(subprocess,'run',return_value=subprocess.CompletedProcess([],0)))
            stack.enter_context(redirect_stdout(io.StringIO()))
            namespace['main']([mode,'--skip-install','--project-dir',tmp])
            environment={key:os.environ.get(key) for key in ['HF_HOME','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE']}
            return commands,probe.call_count,environment

    def test_prepare_only_does_not_probe_or_train_on_gpu(self):
        commands,probes,environment=self.launch('--prepare-only')
        self.assertEqual(probes,0)
        self.assertTrue(any('framing.prepare_models' in command for command in commands))
        self.assertFalse(any('framing.train_experiments' in command for command in commands))
        self.assertEqual(environment['HF_HUB_OFFLINE'],'0')

    def test_offline_disables_installs_and_checks_cache(self):
        commands,probes,environment=self.launch('--offline')
        self.assertEqual(probes,1)
        self.assertFalse(any('install' in command for command in commands))
        preparation=next(command for command in commands if 'framing.prepare_models' in command)
        self.assertIn('--offline',preparation)
        self.assertEqual(environment['HF_HUB_OFFLINE'],'1')
        self.assertEqual(environment['TRANSFORMERS_OFFLINE'],'1')

    def test_validation_review_uses_existing_predictions_without_gpu_or_installs(self):
        commands,probes,_=self.launch('--review-selection')
        self.assertEqual(probes,0)
        self.assertFalse(any('install' in command for command in commands))
        self.assertTrue(any('framing.audit' in command for command in commands))
        command=next(command for command in commands if 'framing.train_experiments' in command)
        self.assertIn('--optimize-only',command)
        self.assertIn('--reuse-root',command)

    def test_reselection_skips_training_and_preserves_output_paths(self):
        commands,probes,_=self.launch('--reselect-only')
        self.assertEqual(probes,1)
        self.assertFalse(any('install' in command for command in commands))
        training=next(command for command in commands if 'framing.train_experiments' in command)
        self.assertIn('--select-only',training)
        self.assertIn('--output-dir',training)
        output=training[training.index('--out')+1]
        self.assertIn('h100_selection_v5_512',output)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'GPU training dependencies are not installed')
class CachedModelTests(unittest.TestCase):
    def test_downloads_only_one_weight_format(self):
        from framing.prepare_models import weight_patterns
        self.assertEqual(weight_patterns(['model.safetensors','pytorch_model.bin']),['model.safetensors'])
        self.assertEqual(weight_patterns(['pytorch_model.bin']),['pytorch_model.bin'])
        with self.assertRaises(ValueError):
            weight_patterns(['config.json'])

    def test_rejects_incomplete_sharded_weights(self):
        from framing.prepare_models import verify_weights
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'model.safetensors.index.json').write_text('{"weight_map":{"a":"model-1.safetensors","b":"model-2.safetensors"}}')
            (root/'model-1.safetensors').write_bytes(b'example shard')
            with self.assertRaises(ValueError):
                verify_weights(root)
            (root/'model-2.safetensors').write_bytes(b'example shard')
            self.assertEqual(len(verify_weights(root)),3)

    def test_offline_preparation_never_queries_remote_api(self):
        import framing.prepare_models as preparation
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp)
            (root/'pytorch_model.bin').write_bytes(b'example weights')
            old_cwd=Path.cwd()
            os.chdir(root)
            stack.callback(os.chdir,old_cwd)
            api=stack.enter_context(patch.object(preparation,'HfApi'))
            snapshot=stack.enter_context(patch.object(preparation,'snapshot_download',return_value=str(root)))
            stack.enter_context(patch.object(preparation.AutoConfig,'from_pretrained'))
            stack.enter_context(patch.object(preparation.AutoTokenizer,'from_pretrained'))
            manifest=preparation.prepare('balanced',256,offline=True)
            api.assert_not_called()
            snapshot.assert_called_once_with('microsoft/deberta-v3-base',local_files_only=True)
            self.assertEqual(len(manifest),1)


if __name__=='__main__':
    unittest.main()
