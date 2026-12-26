import unittest
import numpy as np
from search import rank, build_index, evaluate
from unittest.mock import patch

class Ranking(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[.8,.6],[.6,-.8],[-1,0]],dtype=np.float32)
        self.index = build_index(self.x)
        self.v = np.array([[1,0],[0,1],[.8,.6],[.6,.8]],dtype=np.float32)

    def test_exclusion(self):
        r = rank(self.index,self.v)
        self.assertEqual(r['Include only'][0],0)
        self.assertEqual(r['Exclusion score'][0],1)
        self.assertEqual(len(r['Exclusion score']),3)

    def test_zero(self):
        r = rank(self.index,self.v,0)
        np.testing.assert_array_equal(r['Include only'],r['Exclusion score'])

    def test_scores(self):
        with patch('search.CASES',{16:'a dog'}), patch('search.search',return_value={'test':[0,1]}):
            row = evaluate(None,None,None,[{16},{16,0},{16}],k=2)[0]
            for key in ('precision','recall','violations'):
                self.assertEqual(row[key],0.5)

if __name__=='__main__':
    unittest.main()
