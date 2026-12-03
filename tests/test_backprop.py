"""Regression coverage for the reported DeBERTa second-backward crash."""
import importlib.util
import json
import unittest


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'GPU training dependencies are not installed')
class BackwardRegressionTests(unittest.TestCase):
    def test_relative_attention_checkpointing_and_accumulated_backward(self):
        from framing.training_checks import backward_smoke_test
        result = backward_smoke_test()
        self.assertEqual(result['status'], 'passed')
        self.assertGreater(result['compared_parameters'], 0)
        print('\nDEBERTA_BACKWARD_SMOKE_TEST ' + json.dumps(result), flush=True)


if __name__ == '__main__':
    unittest.main()
