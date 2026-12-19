"""Unit tests for pure-USVS ReadingLoop ambiguity deliberation, question invariance, and abstention."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from naomi.encoder import ReadingBundle, USVSReading  # noqa: E402
from naomi.reading_loop import ReadingLoop  # noqa: E402
from naomi.types import Node, Tree  # noqa: E402


class _StubUSVS:
    axes = ["UNKNOWN", "SOMEONE", "SOMETHING", "SEE", "DUCK_N", "DUCK_V", "SWIM", "CROUCH", "HE", "SHE", "MINE"]

    def __init__(self):
        self._vecs = {
            "who": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "what": [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            "they": [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            "her_det": [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1],
            "her_pron": [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            "she": [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            "saw": [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            "duck_n": [0, 0, 1, 0, 1, 0, 0.5, 0, 0, 0, 0],
            "duck_v": [0, 0, 0, 0, 0, 1, 0, 0.6, 0, 0, 0],
            "swam": [0, 0, 0, 0, 0.4, 0, 1, 0, 0, 0, 0],
            "crouch": [0, 0, 0, 0, 0, 0.6, 0, 1, 0, 0, 0],
        }

    def sense_dense(self, sid):
        arr = self._vecs.get(sid)
        return np.array(arr, dtype=np.float32) if arr is not None else None

    def sense_signature(self, sid):
        arr = self._vecs.get(sid)
        if arr is None:
            return {}
        return {a: float(v) for a, v in zip(self.axes, arr) if v}


def _reading(root_node):
    return USVSReading(tree=Tree("", root_node, source="encoder"), canonical_key=((0,),))


class ReadingLoopTests(unittest.TestCase):
    def test_ambiguous_with_continuations_and_question_invariance(self):
        usvs = _StubUSVS()

        # Reading A: duck noun + her DET
        n_they = Node("SUBJECT", "they", 0, "they", "PRON", senses=["they"], sense="they")
        n_her_det = Node("DESCRIPTION", "her", 2, "her", "DET", senses=["her_det"], sense="her_det")
        n_duck_n = Node("OBJECT", "duck", 3, "duck", "NOUN", senses=["duck_n"], sense="duck_n", children=[n_her_det])
        r_bird = _reading(Node("ROOT", "saw", 1, "see", "VERB", senses=["saw"], sense="saw", children=[n_they, n_duck_n]))

        # Reading B: duck verb + her PRON actor
        n_they2 = Node("SUBJECT", "they", 0, "they", "PRON", senses=["they"], sense="they")
        n_her_pr = Node("INDIRECT_OBJECT", "her", 2, "her", "PRON", senses=["her_pron"], sense="her_pron")
        n_duck_v = Node("OBJECT", "duck", 3, "duck", "VERB", senses=["duck_v"], sense="duck_v")
        r_act = _reading(Node("ROOT", "saw", 1, "see", "VERB", senses=["saw"], sense="saw", children=[n_they2, n_her_pr, n_duck_v]))

        # Shared question: "Who saw?"
        q_shared = ReadingBundle("Who saw?", [_reading(
            Node("ROOT", "saw", 1, "see", "VERB", senses=["saw"], sense="saw",
                 children=[Node("SUBJECT", "who", 0, "who", "PRON", senses=["who"], sense="who")])
        )])
        # Reading-A question: "What saw-object?"
        q_what = ReadingBundle("What did they see?", [_reading(
            Node("ROOT", "saw", 1, "see", "VERB", senses=["saw"], sense="saw",
                 children=[Node("OBJECT", "what", 0, "what", "PRON", senses=["what"], sense="what")])
        )])
        # Reading-B question: "Who ducked?"
        q_ducked = ReadingBundle("Who ducked?", [_reading(
            Node("ROOT", "duck", 1, "duck", "VERB", senses=["duck_v"], sense="duck_v",
                 children=[Node("SUBJECT", "who", 0, "who", "PRON", senses=["who"], sense="who")])
        )])

        # 1. No continuation: shared succeeds, dependent abstains, digest invariant across questions
        loop = ReadingLoop(usvs)
        loop.observe(ReadingBundle("They saw her duck.", [r_bird, r_act]))
        loop.deliberate()
        d0 = loop.evidence_digest()
        self.assertEqual(loop.answer(q_shared).text, "they")
        self.assertFalse(loop.answer(q_what).stated)
        self.assertFalse(loop.answer(q_ducked).stated)
        self.assertEqual(d0, loop.evidence_digest())

        # 2. Continuation A ("The duck swam") -> selects bird reading
        loop_a = ReadingLoop(usvs)
        loop_a.observe(ReadingBundle("They saw her duck.", [r_bird, r_act]))
        loop_a.observe(ReadingBundle("The duck swam.", [_reading(
            Node("ROOT", "swam", 1, "swim", "VERB", senses=["swam"], sense="swam",
                 children=[Node("SUBJECT", "duck", 0, "duck", "NOUN", senses=["duck_n"], sense="duck_n")])
        )]))
        loop_a.deliberate()
        self.assertEqual(loop_a.slots[0].active, [0])
        self.assertEqual(loop_a.answer(q_what).text, "duck")
        self.assertFalse(loop_a.answer(q_ducked).stated)

        # 3. Continuation B ("She crouched") -> selects action reading
        loop_b = ReadingLoop(usvs)
        loop_b.observe(ReadingBundle("They saw her duck.", [r_bird, r_act]))
        loop_b.observe(ReadingBundle("She crouched.", [_reading(
            Node("ROOT", "crouched", 1, "crouch", "VERB", senses=["crouch"], sense="crouch",
                 children=[Node("SUBJECT", "she", 0, "she", "PRON", senses=["she"], sense="she")])
        )]))
        loop_b.deliberate()
        self.assertEqual(loop_b.slots[0].active, [1])
        self.assertEqual(loop_b.answer(q_ducked).text, "her")
        self.assertFalse(loop_b.answer(q_what).stated)


if __name__ == "__main__":
    unittest.main()
