"""The chat program: it hears every line, replies when it is given the turn, and starts over when asked to."""
import builtins

import chat
import train_thinker


def test_it_replies_when_it_has_the_turn(monkeypatch, capsys):
    class Stub:
        def __init__(self, _path):
            self.trees = []

        def hear(self, line):
            self.trees.append(line)

        def answer(self):
            return f"heard {len(self.trees)}", 2, [["ball"], ["ball"]]
    typed = iter(["", "one", "two", "", "new", "", "three", "", "bye"])
    monkeypatch.setattr(train_thinker, "Conversation", Stub)
    monkeypatch.setattr(builtins, "input", lambda _p: next(typed))
    monkeypatch.setattr("sys.argv", ["chat.py", "--why"])
    chat.main()
    out = capsys.readouterr().out
    assert "heard 2" in out and "heard 1" in out and out.count("NAOMI  >") == 2 and "2 thoughts; rests on: ball" in out
