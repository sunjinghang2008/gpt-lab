import unittest
import numpy as np
import torch
from model import GPT,GPTConfig
from tools.word_candidates import prefix_parts,lexical_candidates,score_words,build_tasks


class WordCandidateTests(unittest.TestCase):
    def test_complete_context_and_partial_word(self):
        self.assertEqual(prefix_parts('the lit'),('the','lit'))
        self.assertEqual(lexical_candidates('the li',['fox','little','light']),['little','light'])
        self.assertEqual(lexical_candidates('the l',['little']),[])

    def test_uniform_conditional_likelihood(self):
        m=GPT(GPTConfig(vocab_size=4,block_size=16,n_layer=1,n_head=1,n_embd=8)).eval()
        for p in m.parameters():p.data.zero_()
        encode=lambda s:[ord(c)%4 for c in s]
        score=score_words(m,encode,'a',['b','cd'],0,'cpu')
        np.testing.assert_allclose(score,-np.log(4)*np.array([2,3]),atol=1e-6)

    def test_task_document_split(self):
        docs=['The little fox went home.','A kind bird shared some apples.']
        tasks=build_tasks(docs)
        self.assertEqual([t['split'] for t in tasks],['dev','test'])
        self.assertEqual(tasks[0]['target'],'the little fox went home.')


if __name__=='__main__':unittest.main()
