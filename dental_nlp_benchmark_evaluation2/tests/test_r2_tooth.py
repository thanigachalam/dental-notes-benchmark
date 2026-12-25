import unittest,sys,importlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
m=importlib.import_module('12_tooth_audit')
class ToothTests(unittest.TestCase):
 def test_mentions(self):self.assertEqual(m.mentions('tooth #12 and tooth 3; 120 mg'),{'12','3'})
 def test_duplicate(self):
  a,_,_=m.audit({'tooth_level':[{'tooth_number':12},{'tooth_number':'12'}],'input_note':'#12 #13'});self.assertEqual((a['duplicate_entries'],a['mention_without_annotation']),(1,1))
 def test_invalid(self):
  with self.assertRaises(ValueError):m.tooth_value(True)
