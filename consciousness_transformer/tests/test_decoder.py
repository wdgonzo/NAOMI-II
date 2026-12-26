"""The decoder: words from the files backwards, order from the counts, and a net that can learn both."""
import numpy as np
import torch

import train_decoder as T
from naomi import treebank as TB
from naomi.decoder import SAYS_ID, Batch, Decoder, Lexicon, Paradigms, SayNet, paradigms_of, put_in_order, written
from naomi.types import KIND_NAME, REL_ROOT, Node, Tree

ROWS = [("the", "the", "DET", "Definite=Def", 2, "det"), ("dogs", "dog", "NOUN", "Number=Plur", 3, "nsubj"), ("chased", "chase", "VERB", "Tense=Past|VerbForm=Fin", 0, "root"),
        ("a", "a", "DET", "Definite=Ind", 6, "det"), ("small", "small", "ADJ", "Degree=Pos", 6, "amod"), ("cat", "cat", "NOUN", "Number=Sing", 3, "obj")]


def sent(rows=ROWS):
    return TB.parse_conllu(["# text = " + " ".join(r[0] for r in rows)] + ["\t".join([str(i + 1), w, l, u, "_", f, str(h), d, "_", "_"]) for i, (w, l, u, f, h, d) in enumerate(rows)])[0]


def sentences():
    two = [("dogs", "dog", "NOUN", "Number=Plur", 2, "nsubj"), ("chase", "chase", "VERB", "Tense=Pres|VerbForm=Fin", 0, "root"), ("cats", "cat", "NOUN", "Number=Plur", 2, "obj")]
    ss = [sent(), sent(two)]
    p = Paradigms(paradigms_of([ss]))
    return [T.sentence_of(s, "english", p, False) for s in ss]


def test_words_backwards():
    en, es = Lexicon("en"), Lexicon("es")
    assert "walked" in en.p.forms("VERB", "walk").words
    f = es.p.forms("VERB", "caminar")                       # never counted in the past: made from its ending
    assert f.says[f.words.index("caminó"), SAYS_ID["Tense=Past"]] > 0.8
    n = Node(REL_ROOT, "house", 0, "house", "NOUN", senses=["house.n.01"])
    assert "casa" in es.forms(n, "en").words


def test_order_from_the_tree_and_its_places():
    assert put_in_order(np.array([1, -1, 1, 1]), np.array([False, False, True, True]), np.array([[0, 0], [0, 0], [0, 1.0], [0, 2.0]])) == [0, 1, 3, 2]


def test_untrained_it_says_what_the_counts_say():
    dog = Node("SUBJECT", "dog", 1, "dog", "NOUN", children=[Node("DESCRIPTION", "the", 0, "the", "DET", senses=["fn.en.the.1"])])
    tree = Tree("", Node(REL_ROOT, "saw", 2, "see", "VERB", senses=["see.v.01"], form={"BEFORE": 1.0, "NOW": 1.0}, children=[Node("OBJECT", "anna", 3, "anna", "PROPN", kind=KIND_NAME), dog]))
    ways = Decoder().say(tree, "en", k=3)
    assert ways[0].text == "the dog saw anna" and len(ways) == 3 and abs(sum(w.weight for w in ways) - 1) < 0.01


def test_as_it_is_written():
    assert written(["fue", "a", "el", "río"], "es") == "fue al río"


def test_made_up_order_is_whole_and_the_tables_say_so():
    s = sentences()[0]
    for k in range(20):
        o = T.other_order(s, np.random.default_rng(k))
        assert sorted(o.pos.tolist()) == sorted(s.pos.tolist())
        assert (o.up == s.up).all() and o.lang[1].shape == T.tables_of(s.lang)[1].shape


def test_it_learns_a_few_sentences():
    torch.manual_seed(0)
    ss, net = sentences() * 4, SayNet(hidden=32, rounds=2)
    assert sum(p.numel() for p in SayNet().parameters()) < 1_000_000
    opt, seen = torch.optim.Adam(net.parameters(), lr=1e-2), []
    for _ in range(8):
        loss = T.loss_of(net, ss)
        opt.zero_grad(), loss.backward(), opt.step()
        seen.append(float(loss.detach()))
    assert seen[-1] < seen[0]


def test_a_place_does_not_go_into_the_network():
    s = sentences()[0]
    x = Batch([s]).x
    s.pos = s.pos[::-1].copy()
    assert torch.equal(x, Batch([s]).x)
