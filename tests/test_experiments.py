import math
import unittest
import torch
from model import GPT,GPTConfig
from prepare_data import split_documents
from style.check_overlap import ngrams,overlap_ratio
from tools.evaluation import score_text


class ExperimentTests(unittest.TestCase):
    def test_ngram_argument(self):
        text='abcdefghijklmnopqrstuvwxyz0123456789'
        for n in (8,12,20):
            self.assertEqual(overlap_ratio(text,ngrams(text,n),n),1.0)

    def test_document_holdout(self):
        docs=[f'document {i}' for i in range(100)]
        a,b=split_documents(docs,.1,42)
        self.assertFalse(set(a)&set(b))
        self.assertEqual(len(a)+len(b),100)
        self.assertEqual((a,b),split_documents(docs,.1,42))

    def test_causal_attention(self):
        torch.manual_seed(0)
        m=GPT(GPTConfig(vocab_size=16,block_size=8,n_layer=2,n_head=2,n_embd=16)).eval()
        a=torch.tensor([[1,2,3,4,5,6]])
        b=a.clone();b[:,3:]=9
        la,_=m(a,a);lb,_=m(b,b)
        torch.testing.assert_close(la[:,:3],lb[:,:3])

    def test_sliding_scores_each_target_once(self):
        m=GPT(GPTConfig(vocab_size=4,block_size=4,n_layer=1,n_head=1,n_embd=8)).eval()
        for p in m.parameters(): p.data.zero_()
        text='甲乙丙丁甲乙丙丁甲乙丙'
        encode=lambda t: ['甲乙丙丁'.index(c) for c in t]
        for stride in (1,2,4):
            r=score_text(m,encode,text,stride=stride)
            self.assertEqual(r['scored_tokens'],len(text)-1)
            self.assertAlmostEqual(r['nll'],(len(text)-1)*math.log(4),places=5)
            self.assertAlmostEqual(r['bpc'],r['bpb']*3,places=6)

    def test_evaluation_validation(self):
        m=GPT(GPTConfig(vocab_size=4,block_size=4,n_layer=1,n_head=1,n_embd=8))
        with self.assertRaises(ValueError): score_text(m,lambda _: [1],'a')
        with self.assertRaises(ValueError): score_text(m,lambda _: [1,2],'ab',stride=5)
        with self.assertRaises(ValueError): score_text(m,lambda _: [1,2],'ab',stride=0)


if __name__=='__main__': unittest.main()
