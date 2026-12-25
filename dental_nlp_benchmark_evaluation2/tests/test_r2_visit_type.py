import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from importlib import import_module
m=import_module('11_visit_type_audit')
class VisitTypeTests(unittest.TestCase):
 def test_disjoint(self):self.assertEqual(m.coverage(['a'],['b','b'])[3:6],(0,2,0.0))
 def test_partial(self):self.assertEqual(m.coverage(['a'],['a','b'])[3:6],(1,2,0.5))
 def test_invalid(self):
  with self.assertRaises(ValueError):m.target({'visit_type':''})
