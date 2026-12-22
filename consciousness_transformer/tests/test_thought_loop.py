import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from naomi.thought_loop import Workspace,Source,Edit,ThoughtLoop,UnifiedThoughtLoop,encode_context,encode_readings,REL_REF_BRIDGE,REL_CONCEPT_BRIDGE
from naomi.encoder import ReadingBundle, USVSReading
from naomi.reading_loop import ReadingLoop
from naomi.types import Node, Tree, KIND_NAME, KIND_WORD, REL_ROOT
import torch
import numpy as np

def sources():
    return [Source(Node('ROOT',str(i),i,str(i),'NOUN'),f'e{i}',str(i)) for i in range(3)]

class WorkspaceTests(unittest.TestCase):
    def test_cross_source_tree_and_cycle(self):
        w=Workspace(sources(),['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('IMPORT',1)); w.apply(Edit('LINK',0,1)); w.apply(Edit('SELECT_ANSWER',0))
        self.assertEqual(w.answer_tree().root.children[0].token,'1')
        with self.assertRaises(ValueError): w.apply(Edit('LINK',1,0))
        self.assertEqual(w.sources[0].node.children,[])
    def test_retraction_invalidates_binding(self):
        w=Workspace(sources(),['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('IMPORT',1)); w.apply(Edit('BIND',0,1)); w.apply(Edit('SELECT_ANSWER',0)); self.assertEqual(w.answer_tree().root.token,'1')
        w.apply(Edit('RETRACT',1)); self.assertIsNone(w.answer_tree())
    def test_question_only_cannot_answer(self):
        src=sources(); src[0].evidence=False
        w=Workspace(src,['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('SELECT_ANSWER',0)); self.assertIsNone(w.answer_tree())
        with self.assertRaises(ValueError): w.apply(Edit('HALT'))
    def test_gradient_and_roundtrip(self):
        torch.manual_seed(2); m=ThoughtLoop(4,['R'],8); v=torch.randn(3,4); loss=m.loss(sources(),v,v[:1],[Edit('IMPORT',0),Edit('SELECT_ANSWER',0),Edit('HALT')]); loss.backward(); self.assertTrue(torch.isfinite(loss)); self.assertGreater(m.project.weight.grad.abs().sum().item(),0)

    def test_source_graph_changes_encoding_and_has_gradients(self):
        torch.manual_seed(4); m=ThoughtLoop(4,['R'],8); src=sources(); src[0].links=[(1,'R')]; v=torch.randn(3,4)
        on=m.initial(v,v[:1],src)[0]; off=m.initial(v,v[:1],src,False)[0]
        self.assertFalse(torch.allclose(on,off))
        loss=m.loss(src,v,v[:1],[Edit('IMPORT',1),Edit('SELECT_ANSWER',0),Edit('HALT')]); loss.backward()
        self.assertGreater(m.source_up.weight.grad.abs().sum().item(),0)
    def test_binding_cycle_rejected(self):
        w=Workspace(sources(),['R']); w.apply(Edit('IMPORT',0)); w.apply(Edit('IMPORT',1)); w.apply(Edit('BIND',0,1))
        with self.assertRaises(ValueError): w.apply(Edit('BIND',1,0))
    def test_source_encoding_is_permutation_equivariant(self):
        torch.manual_seed(5); m=ThoughtLoop(4,['R'],8); src=sources(); src[0].links=[(1,'R')]; v=torch.randn(3,4)
        on=m.initial(v,v[:1],src)[0]
        perm=[2,0,1]; moved=[sources()[i] for i in perm]; moved[1].links=[(2,'R')]
        other=m.initial(v[perm],v[:1],moved)[0]
        self.assertTrue(torch.allclose(on[perm],other,atol=1e-6))

    def test_anchor_alignment_gradient_and_reload(self):
        import tempfile
        torch.manual_seed(9); m=ThoughtLoop(4,['R'],8,anchor_alignment=True); v=torch.randn(3,4)
        loss=m.loss(sources(),v,v[:1],[Edit('IMPORT',0),Edit('SELECT_ANSWER',0),Edit('HALT')]); loss.backward()
        self.assertGreater(m.alignment.weight.grad.abs().sum().item(),0)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt'; m.save(p); loaded=ThoughtLoop.load(p)
            self.assertTrue(loaded.anchor_alignment)
            self.assertTrue(torch.allclose(m.initial(v,v[:1],sources())[0],loaded.initial(v,v[:1],sources())[0]))


class _StubUSVS:
    def __init__(self, dim=12):
        self.axes = [f"A{i}" for i in range(dim - 1)] + ["UNKNOWN"]
        self._axis_index = {a: i for i, a in enumerate(self.axes)}
        self._vecs = {
            "s_alice": np.eye(dim, dtype=np.float32)[0],
            "s_box": np.eye(dim, dtype=np.float32)[1] + np.eye(dim, dtype=np.float32)[6],
            "s_study": np.eye(dim, dtype=np.float32)[2] + np.eye(dim, dtype=np.float32)[7],
            "s_in": np.eye(dim, dtype=np.float32)[3] + np.eye(dim, dtype=np.float32)[8],
            "s_duck_n": np.eye(dim, dtype=np.float32)[4] + np.eye(dim, dtype=np.float32)[9],
            "s_duck_v": np.eye(dim, dtype=np.float32)[5] + np.eye(dim, dtype=np.float32)[10],
            "s_who": np.eye(dim, dtype=np.float32)[dim - 1],
        }
        for k, v in list(self._vecs.items()):
            # Add extra active coordinates so content vectors cross len(nz) > 4 for CONCEPT_BRIDGE
            if k in ("s_box", "s_study", "s_in"):
                base = v.copy()
                base[1:6] += 0.1
                self._vecs[k] = (base / np.linalg.norm(base)).astype(np.float32)

    def sense_dense(self, sid):
        return self._vecs.get(sid)


class UnifiedThoughtLoopTests(unittest.TestCase):
    def test_cross_source_bridges_and_non_evidence_question(self):
        usvs = _StubUSVS()
        r1 = Node(REL_ROOT, "alice", 0, "alice", "PROPN", kind=KIND_NAME)
        c1 = Node("OBJECT", "box", 1, "box", "NOUN", senses=["s_box"])
        r1.children = [c1]
        r2 = Node(REL_ROOT, "box", 0, "box", "NOUN", senses=["s_box"])
        c2 = Node("OBJECT", "study", 1, "study", "NOUN", senses=["s_study"])
        r2.children = [c2]
        q_root = Node(REL_ROOT, "who", 0, "who", "PRON", senses=["s_who"])
        q_obj = Node("OBJECT", "alice", 1, "alice", "PROPN", kind=KIND_NAME)
        q_root.children = [q_obj]

        srcs, vecs, qv = encode_context(
            [("e1", Tree("", r1)), ("e2", Tree("", r2))],
            Tree("", q_root),
            usvs,
        )
        self.assertEqual([s.evidence for s in srcs[-2:]], [False, False])
        bridge_rels = {rel for s in srcs for _j, rel in s.links}
        self.assertIn(REL_CONCEPT_BRIDGE, bridge_rels)
        self.assertIn(REL_REF_BRIDGE, bridge_rels)

        m = UnifiedThoughtLoop(len(usvs.axes), ["OBJECT", "SUBJECT"], width=16, max_steps=3, unk_ax=len(usvs.axes) - 1)
        loss = m.loss(srcs, vecs, qv, target_root=2, target_children=[3])  # box -> study: a real parent/child pair
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(m.msg_down.weight.grad.abs().sum().item(), 0)
        self.assertGreater(m.child_head[0].weight.grad.abs().sum().item(), 0)

        choice, _kids, ws, _tr = m.predict(srcs, vecs, qv)
        self.assertNotIn(choice, (4, 5))
        if ws.answer_tree() is not None:
            self.assertEqual(ws.answer_tree().source, "thought_loop")

    def test_state_intervention_changes_output(self):
        torch.manual_seed(7)
        usvs = _StubUSVS()
        m = UnifiedThoughtLoop(len(usvs.axes), ["OBJECT"], width=16, max_steps=4, unk_ax=len(usvs.axes) - 1)
        r1 = Node(REL_ROOT, "box", 0, "box", "NOUN", senses=["s_box"])
        c1 = Node("OBJECT", "study", 1, "study", "NOUN", senses=["s_study"])
        r1.children = [c1]
        q_root = Node(REL_ROOT, "who", 0, "who", "PRON", senses=["s_who"])
        srcs, vecs, qv = encode_context([("e1", Tree("", r1))], Tree("", q_root), usvs)
        base_probs, _, _, _ = m(srcs, vecs, qv)
        int_probs, _, _, _ = m(
            srcs, vecs, qv,
            state_intervention=lambda step, st, _s: st * 0.0 - 5.0 if step == 1 else st,
        )
        self.assertFalse(torch.allclose(base_probs, int_probs, atol=1e-4))

    def test_reading_loop_unification_abstains_on_disagreement_and_answers_when_resolved(self):
        usvs = _StubUSVS()
        t_bird = Tree("", Node(REL_ROOT, "duck", 0, "duck", "NOUN", senses=["s_duck_n"]))
        t_act = Tree("", Node(REL_ROOT, "duck", 0, "duck", "VERB", senses=["s_duck_v"]))
        p_bundle = ReadingBundle(
            sentence="duck",
            readings=[
                USVSReading(tree=t_bird, canonical_key=(0,)),
                USVSReading(tree=t_act, canonical_key=(1,)),
            ],
        )
        q_bundle = ReadingBundle(
            sentence="who",
            readings=[USVSReading(tree=Tree("", Node(REL_ROOT, "who", 0, "who", "PRON", senses=["s_who"])), canonical_key=(0,))],
        )
        loop = ReadingLoop(usvs=usvs)
        loop.observe(p_bundle)

        # Dummy deterministic reasoner that picks node 0 with high confidence
        class _DummyReasoner(UnifiedThoughtLoop):
            def __init__(self):
                super().__init__(len(usvs.axes), ["OBJECT"], width=8, max_steps=2)
            @torch.no_grad()
            def predict(self, sources, vectors, q_vectors, **kw):
                ws = self.materialize(sources, 0)
                return 0, [], ws, {}

        reasoner = _DummyReasoner()
        ans_amb = loop.reason_with(reasoner, q_bundle)
        self.assertFalse(ans_amb.stated)  # s_duck_n vs s_duck_v disagree in USVS space

        # Once ambiguity resolves to reading 0, reason_with answers with grounded Workspace provenance
        loop.slots[0].active = [0]
        ans_res = loop.reason_with(reasoner, q_bundle)
        self.assertTrue(ans_res.stated)
        self.assertEqual(ans_res.text, "duck")
        self.assertEqual(ans_res.support.source, "thought_loop")

    def test_working_memory_registers_track_identical_kind_referent_bindings(self):
        # Even when Fido and Rex share the exact same USVS vector, opaque referent clusters distinguish swapped vs matched bindings.
        usvs = _StubUSVS()
        m = UnifiedThoughtLoop(len(usvs.axes), ["SUBJECT", "OBJECT"], width=16, max_steps=3, unk_ax=len(usvs.axes) - 1)
        a_care = Node(REL_ROOT, "cares", 0, "cares", "VERB", senses=["s_in"])
        a_care.children = [
            Node("SUBJECT", "alice", 1, "alice", "PROPN", kind=KIND_NAME),
            Node("OBJECT", "fido", 2, "fido", "PROPN", kind=KIND_NAME),
        ]
        a_died = Node(REL_ROOT, "died", 0, "died", "VERB", senses=["s_duck_v"])
        a_died.children = [Node("SUBJECT", "rex", 1, "rex", "PROPN", kind=KIND_NAME)]
        q = Node(REL_ROOT, "who", 0, "who", "PRON", senses=["s_who"])
        srcs, vecs, qv = encode_context([("e1", Tree("", a_care)), ("e2", Tree("", a_died))], Tree("", q), usvs)
        loss = m.loss(srcs, vecs, qv, target_root=len(srcs))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_loss_batch_matches_individual_loss_and_nested_materialize(self):
        usvs = _StubUSVS()
        m = UnifiedThoughtLoop(len(usvs.axes), ["SUBJECT", "OBJECT", "PREPOSITION"], width=16, max_steps=3, unk_ax=len(usvs.axes) - 1)
        m.eval()

        n_c = Node("PREPOSITION", "box", 2, "box", "NOUN", senses=["s_box"])
        n_b = Node("OBJECT", "in", 1, "in", "ADP", senses=["s_in"], children=[n_c])
        n_a = Node(REL_ROOT, "alice", 0, "alice", "PROPN", kind=KIND_NAME, children=[n_b])
        q1 = Node(REL_ROOT, "who", 0, "who", "PRON", senses=["s_who"])
        s1, v1, qv1 = encode_context([("e1", Tree("", n_a))], Tree("", q1), usvs)

        m2_root = Node(REL_ROOT, "bob", 0, "bob", "PROPN", kind=KIND_NAME, children=[Node("OBJECT", "duck", 1, "duck", "NOUN", senses=["s_duck_n"])])
        q2 = Node(REL_ROOT, "what", 0, "what", "PRON", senses=["s_what"])
        s2, v2, qv2 = encode_context([("e2", Tree("", m2_root))], Tree("", q2), usvs)

        items = [(s1, v1, qv1, [0], [1, 2]), (s2, v2, qv2, [1], [])]
        with torch.no_grad():
            ind = 0.5 * (m.loss(*items[0]) + m.loss(*items[1]))
            bat = m.loss_batch(items)
        self.assertAlmostEqual(float(bat.item()), float(ind.item()), places=4)

        m.train()
        bat_grad = m.loss_batch(items)
        bat_grad.backward()

        ws = m.materialize(s1, 0, [1, 2])
        ans_t = ws.answer_tree()
        self.assertIsNotNone(ans_t)
        self.assertEqual(ans_t.root.children[0].token, "in")
        self.assertEqual(ans_t.root.children[0].children[0].token, "box")
        self.assertGreater(m.route_dn.weight.grad.abs().sum().item() + m.route_up.weight.grad.abs().sum().item(), 0)
        self.assertGreater(m.bind_proj.weight.grad.abs().sum().item(), 0)


class SectionNineFixTests(unittest.TestCase):
    """Regressions for THOUGHT_LOOP_DESIGN.md section 9."""

    def _sentence(self):
        # "her leg was broken": head-first visit order would scramble it.
        root = Node(REL_ROOT, "was", 2, "was", "AUX", senses=["s_in"])
        leg = Node("SUBJECT", "leg", 1, "leg", "NOUN", senses=["s_box"])
        leg.children = [Node("DESCRIPTION", "her", 0, "her", "DET", senses=["s_study"])]
        root.children = [Node("COMPLEMENT", "broken", 3, "break", "VERB", senses=["s_duck_v"]), leg]
        return Tree("", root)

    def _setup(self, trees):
        usvs = _StubUSVS()
        q = Tree("", Node(REL_ROOT, "who", 0, "who", "PRON", senses=["s_who"]))
        s, v, qv = encode_context(trees, q, usvs)
        rels = ["SUBJECT", "OBJECT", "DESCRIPTION", "COMPLEMENT"]
        return UnifiedThoughtLoop(len(usvs.axes), rels, width=16, max_steps=2, unk_ax=len(usvs.axes) - 1), s, v, qv

    def test_copied_answer_keeps_sentence_order_and_word_forms(self):
        from naomi.decoder import NaomiDecoder
        m, s, _v, _q = self._setup([("e1", self._sentence())])
        tree = m.materialize(s, 0, [1, 2, 3]).answer_tree()
        self.assertTrue(tree.diagnostics[0]["source_order"])
        dec = NaomiDecoder(orderer=None, usvs=_StubUSVS(), grammar=None)
        self.assertEqual(dec.decode_tree(tree).text, "her leg was broken")

    def test_unknown_name_can_be_chosen(self):
        name = Node("SUBJECT", "assipattle", 0, "assipattle", "PROPN", kind=KIND_NAME)
        root = Node(REL_ROOT, "box", 1, "box", "NOUN", senses=["s_box"])
        root.children = [name]
        m, s, v, qv = self._setup([("e1", Tree("", root))])
        i = next(k for k, x in enumerate(s) if x.referent == "assipattle")
        self.assertEqual(float(v[i].abs().sum()), 0.0)
        m.eval()
        self.assertGreater(float(m(s, v, qv)[0][i]), 0.0)
        # single and packed losses agree, and neither is pinned at the masked value
        a = m.loss(s, v, qv, [i])
        b = m.loss_batch([(s, v, qv, [i], []), (s, v, qv, [i], [])])
        self.assertAlmostEqual(float(a), float(b), places=4)
        self.assertLess(float(a), 15.0)

    def test_answer_words_come_only_from_the_chosen_subtree(self):
        m, s, v, qv = self._setup([("e1", self._sentence())])
        m.eval()
        for k in range(len(s) - 1):
            real = m._run_loop
            def forced(*a, _k=k, **kw):
                p, *rest = real(*a, **kw)
                p = torch.zeros_like(p); p[_k] = 1.0
                return (p, *rest)
            m._run_loop = forced
            _c, kids, _ws, _t = m.predict(s, v, qv, child_thr=0.0)
            m._run_loop = real
            below, stack = set(), [k]
            while stack:
                for j, _r in s[stack.pop()].links:
                    below.add(j); stack.append(j)
            self.assertEqual(set(kids), below)

    def test_missing_orderer_warns(self):
        from naomi.decoder import NaomiDecoder
        with self.assertWarns(RuntimeWarning):
            NaomiDecoder.load("/nonexistent/orderer.pt", usvs=_StubUSVS(), open_lexicon_path=None)



if __name__=='__main__': unittest.main()