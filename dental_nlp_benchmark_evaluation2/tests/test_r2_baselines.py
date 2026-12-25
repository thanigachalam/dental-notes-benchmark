import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import importlib,numpy as np
m=importlib.import_module('10_classical_baselines')
class BaselineTests(unittest.TestCase):
 def test_unseen(self):
  y=np.array([[1,1],[1,0]]);p=np.array([[1,0],[1,0]]);s=m.score(y,p,np.array([True,False]));self.assertEqual(s['seen_macro_f1'],1);self.assertEqual(s['all_macro_f1'],.5)
 def test_encode(self):self.assertEqual(m.encode([{'B'}],['A','B']).tolist(),[[0,1]])
