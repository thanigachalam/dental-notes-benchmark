import importlib.util, pathlib, tempfile, unittest
p=pathlib.Path(__file__).resolve().parents[1]/'scripts/01_release_integrity.py'; s=importlib.util.spec_from_file_location('audit',p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
class TestAudit(unittest.TestCase):
 def test_duplicate_and_invalid(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.jsonl'; p.write_text('{"note_id":"a","source_prompt_id":"p","input_note":"note"}\n'*2+'bad\n'); r=m.audit(p); self.assertFalse(r['passed']); self.assertEqual(len(r['errors']),2); self.assertEqual(r['unique_ids'],1)
 def test_small_valid_fails_release_gate(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'x.jsonl'; p.write_text('{"note_id":"a","source_prompt_id":"p","input_note":"note"}\n'); r=m.audit(p); self.assertFalse(r['passed']); self.assertEqual(r['errors'],[])
