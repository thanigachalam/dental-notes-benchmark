import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from importlib import import_module
m=import_module('08_lexical_diversity')
class TestLexical(unittest.TestCase):
 def test_mask(self):self.assertEqual(m.tokens('A [MASK] B',True),['a','b'])
 def test_metrics(self):
  r=m.metrics([['a']*50,['b','c']]);self.assertEqual(r['tokens'],52);self.assertEqual(r['unique_bigrams'],2);self.assertEqual(r['mattr50'],.02)
