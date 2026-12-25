import sys,unittest,random,importlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
m=importlib.import_module('09_cluster_analysis')
class TestClusters(unittest.TestCase):
 def test_join(self):
  rng=random.Random(42);sets=[set(rng.sample(range(20),rng.randint(8,20))) for _ in range(100)]
  for t in (80,90,95):
   actual={(i,j) for i,j,_,_ in m.pairs(sets,t)}
   expected={(i,j) for j,b in enumerate(sets) for i,a in enumerate(sets[:j]) if 100*len(a&b)>=t*len(a|b)}
   self.assertEqual(actual,expected)
 def test_transitive(self):
  d=m.DSU(4);d.union(0,1);d.union(1,2);self.assertEqual(d.find(0),d.find(2));self.assertNotEqual(d.find(0),d.find(3));self.assertEqual(m.norm(' A\n B '),'a b')
