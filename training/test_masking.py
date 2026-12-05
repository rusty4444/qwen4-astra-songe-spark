# SPDX-License-Identifier: Apache-2.0
import ast,pathlib,unittest
from masking import assistant_labels
class MaskTests(unittest.TestCase):
 def test_masks_all_prompt_tokens(self):self.assertEqual(assistant_labels([1,2,3,4],[1,2]),[-100,-100,3,4])
 def test_no_assistant_tokens_rejected(self):
  with self.assertRaises(ValueError):assistant_labels([1,2],[1,2])
 def test_prefix_mismatch_rejected(self):
  with self.assertRaises(ValueError):assistant_labels([1,2,3],[1,9])
 def test_single_answer_token_supported(self):self.assertEqual(assistant_labels([1,2],[1]),[-100,2])
 def test_input_not_mutated(self):
  ids=[1,2,3];labels=assistant_labels(ids,[1,2]);labels[-1]=9;self.assertEqual(ids,[1,2,3])
 def test_training_batch_uses_mask_not_full_input_labels(self):
  tree=ast.parse(pathlib.Path(__file__).with_name('train_lora.py').read_text())
  batch=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='batch')
  self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='assistant_labels' for n in ast.walk(batch)))
  self.assertFalse(any(isinstance(n,ast.Attribute) and n.attr=='clone' for n in ast.walk(batch)))
if __name__=='__main__':unittest.main()