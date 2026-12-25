import unittest,sys
from pathlib import Path
from importlib import import_module
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
m=import_module('11b_visit_type_baselines')
class VisitBaselineTests(unittest.TestCase):
 def test_unseen(self):
  r=m.metrics(['a','b'],['a','a'],{'a'},['a','b']);self.assertEqual(r['accuracy'],.5);self.assertEqual(r['seen_accuracy'],1)
 def test_no_seen(self):
  r=m.metrics(['b'],['a'],{'a'},['a','b']);self.assertIsNone(r['seen_accuracy']);self.assertEqual(r['accuracy'],0)
