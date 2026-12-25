import sys,unittest,importlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
m=importlib.import_module('07_label_masking')
class TestMasking(unittest.TestCase):
    def test_longest(self):
        self.assertEqual(m.mask('Acute pulpitis and pulpitis',m.pattern(['pulpitis','acute pulpitis']),m.pattern(['K04.1'])),('[MASK] and [MASK]',0,2))
    def test_boundary(self):
        self.assertEqual(m.mask('K04.1 K04.10',m.pattern(['pulpitis']),m.pattern(['K04.1'])),('[MASK] K04.10',1,0))
