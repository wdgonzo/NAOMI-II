"""Tell it something, ask it something: encoder -> memory -> mind. Nothing else decides.

  python -m naomi.ask runs/loop_X/best.pt "Anna gave the lamp to Peter. Peter went home." "Who has the lamp?"
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List, Tuple

import torch

from .mind import RELATIONS, Batch, Grapher, Mind, answers_of, worth_of
from .memory import Memory
from .reader import Reader, _sense_space, languages
from .types import LAYERS


@dataclass
class Said:
    how: str                    # the lexicon's word for how it stands: yes, no, maybe, not known
    what: str                   # the word it points at; "" where it says that it does not know
    sure: float                 # how likely it holds what it says to be
    steps: int
    thoughts: List[str]         # what it wrote on the way, in words


class Naomi:
    def __init__(self, model: str, lang="en", care: str = "normal", dials: Tuple[float, float] = (0.5, 0.5)):
        """``care``: what a mistake costs, a table of data/worth.json; "" says whatever is likeliest. ``dials``: how careful and how much time,
        0 to 1, for a mind that has learned what to make of them; ``care`` says nothing to that one.
        ``lang``: a language, or several that are all understood at once; it answers in the first."""
        self.usvs, self.lang = _sense_space(), lang
        self.mind, self.meta = Mind.load(model, self.usvs)
        self.dials = torch.tensor([dials])
        self.memory, self.worth = Memory(), worth_of(care) if care else None
        self.reader, self.graph = Reader(lang=lang, words=self.memory.words), Grapher(self.usvs, answers_of(languages(lang)[0]))

    def tell(self, text: str, layer: str = LAYERS[0]) -> None:
        from nsm_ct.corpus_text import _split_raw_sentences
        for s in _split_raw_sentences(text, self.lang):
            r = self.reader.read(s, known_names=self.memory.names())
            if r.tree is not None:
                self.memory.add(r.tree, layer, s, r.sure)

    @torch.no_grad()
    def ask(self, question: str) -> Said:
        r = self.reader.read(question, known_names=self.memory.names())
        if r.tree is None:
            raise ValueError(f"no words in the question {question!r}")
        g = self.graph([s.tree for s in self.memory.reach(r.tree)], r.tree)
        b, a = Batch([g], self.graph.points, dials=self.dials), self.meta["args"]
        o = self.mind(b, 1 if a["one_step"] else a["steps"], len(self.graph.answers), not a["no_writes"])
        how, p, what, stop = self.mind.answers(o, self.worth)
        last = int(stop[0])
        silent = int(how[0]) == len(self.graph.answers) - 1
        return Said(self.graph.answers[int(how[0])][0], "" if silent else g.words[int(what[0].argmax())], round(float(p[0]), 2), last + 1, self.thoughts(g, o, last))

    def thoughts(self, g, o, last: int) -> List[str]:
        """Each written thought: what its parts point at most, and its own values on the function-word dimensions."""
        names = [self.usvs.axes[i] for i in self.mind.own.tolist()]
        k, n, out = o.parts.shape[2], len(g.words), []

        def word(i: int) -> str:
            return g.words[i] if i < n else f"#{i - n + 1}"
        for t in range(last):
            for j in range(k):
                at = o.parts[t, 0, j]                   # [PARTS, N + thoughts]
                parts = [f"{word(int(r.argmax()))}" for r in at if float(r.max()) > 0.3]
                tone = [names[int(i)] for i in o.tone[t, 0, j].topk(3).indices if float(o.tone[t, 0, j][i]) > 0.5]
                out.append(f"#{t * k + j + 1}: " + " ".join(parts) + (f"  [{' '.join(tone)}]" if tone else ""))
        return out


def main() -> None:
    n = Naomi(sys.argv[1])
    n.tell(sys.argv[2])
    for q in sys.argv[3:]:
        a = n.ask(q)
        print(q, "->", a.how, a.what, a.sure, f"({a.steps} steps)")
        print("   " + "\n   ".join(a.thoughts))


if __name__ == "__main__":
    main()
