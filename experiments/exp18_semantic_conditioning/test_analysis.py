"""Synthetic checks for the paired analysis. No checkpoints or dataset needed."""
import unittest

import numpy as np

from analyze import MODELS, N, analyze


def evaluate(control, graft, full):
    data = {m: np.packbits(x).tobytes().hex() for m,x in zip(MODELS,(control,graft,full),strict=True)}
    return analyze({"hits":data})


class Tests(unittest.TestCase):
    def setUp(self):
        self.equal = np.zeros((6,N),dtype=int)
        self.benefit = self.equal.copy()
        self.benefit[0] = 1

    def test_conditional_pass(self):
        r = evaluate(self.equal,self.benefit,self.benefit)
        self.assertEqual(r["primary"],"passes")
        self.assertEqual(r["preservation"],"passes")
        self.assertEqual(r["contrasts"]["interaction"]["ci"], [1.,1.])

    def test_interaction_without_graft_benefit(self):
        r = evaluate(1-self.benefit,self.equal,self.benefit)
        self.assertEqual(r["contrasts"]["interaction"]["mean"],1.)
        self.assertEqual(r["primary"],"contrary")
        self.assertEqual(r["preservation"],"not gated in")

    def test_near_zero(self):
        x = self.equal.copy()
        x[0,0] = x[1,-1] = 1
        r = evaluate(self.equal,x,self.benefit)
        self.assertEqual(r["primary"],"inconclusive")
        self.assertEqual(r["contrasts"]["graft"]["counts"],{"-1":1,"0":N-2,"1":1})

    def test_loss_of_sensitivity(self):
        x = self.benefit.copy()
        x[0,:100] = 0
        r = evaluate(self.equal,x,self.benefit)
        self.assertEqual(r["primary"],"passes")
        self.assertEqual(r["preservation"],"unresolved")


if __name__ == "__main__":
    unittest.main()
