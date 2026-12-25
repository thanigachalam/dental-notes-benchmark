import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from r2_common import *
class TestFamily(unittest.TestCase):
 def test_valid(self):self.assertEqual(family('P_PED_RECALL_12'),'P_PED_RECALL')
 def test_invalid(self):
  for p in ['P_PED_RECALL_13','P_UNKNOWN_01','P_PED_RECALL_00']:
   with self.assertRaises(ValueError):family(p)
 def test_labels(self):self.assertEqual(labels({'procedures':[{'procedure_code':'X_1','procedure_code_base':'X'}]},'procedure'),{'X'})
 def test_rotation(self):
  for f in FAMILIES:self.assertEqual(Counter(rotation(i)[f] for i in range(5)),{'train':3,'validation':1,'test':1})
