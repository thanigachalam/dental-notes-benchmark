import sys,unittest,importlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import numpy as np
m=importlib.import_module('10a_baseline_metric_audit')
class MetricTests(unittest.TestCase):
 def test_single_seen_column(self):
  y=np.array([[1,1],[0,1],[1,0]]);p=np.array([[1,0],[1,0],[0,0]])
  r=m.verified_score(y,p,np.array([True,False]));self.assertEqual(r['seen_tp'],1);self.assertAlmostEqual(r['seen_micro_f1'],.5);self.assertAlmostEqual(r['all_micro_f1'],1/3)
 def test_empty_prediction(self):
  y=np.array([[1,0],[0,1]]);r=m.verified_score(y,np.zeros_like(y),np.array([True,False]));self.assertEqual(r['seen_micro_f1'],0);self.assertEqual(r['all_fn'],2)
 def test_fixed_scope(self):
  y=np.array([[1,0,0],[0,1,0]]);seen=np.array([True,True,False]);a=m.verified_score(y,y,seen);b=m.verified_score(y,np.ones_like(y),seen);self.assertEqual(a['all_label_count'],b['all_label_count']);self.assertEqual(a['all_macro_f1'],2/3)
