"""Tree helpers: traversal, JSON, human renderings, and the language-neutral graph -> tree attachment.

``attach_graph`` is pure graph traversal over the parser's typed edges. It knows no word, tag or
relation name: edge types are copied through as relation labels. Anything the graph does not attach
is attached to the root as UNATTACHED and written to the diagnostics (never repaired).
"""

from __future__ import annotations

import json
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .types import KIND_WORD, REL_ROOT, REL_UNATTACHED, Node, Tree

ROOT_TOKEN = "ROOT"


# ----------------------------------------------------------------------------- traversal
def walk(node: Node, depth: int = 0) -> Iterator[Tuple[Node, int, Optional[Node]]]:
    """Pre-order (node, depth, parent)."""
    stack = [(node, depth, None)]
    while stack:
        n, d, parent = stack.pop()
        yield n, d, parent
        for c in reversed(n.children):
            stack.append((c, d + 1, n))


def copy_node(n: Node) -> Node:
    return Node(n.rel, n.token, n.token_index, n.lemma, n.pos, n.kind, list(n.senses), n.sense, n.label, list(n.subtypes),
                [copy_node(c) for c in n.children], n.originally, instance=n.instance, implied=n.implied, sure=n.sure, form=dict(n.form), helpers=list(n.helpers), also=list(n.also), folded=[copy_node(c) for c in n.folded])


def copy_tree(t: Tree) -> Tree:
    return Tree(t.sentence, copy_node(t.root), t.source, [dict(d) for d in t.diagnostics], list(t.open), t.second, t.other and copy_tree(t.other))


def token_nodes(tree: Tree) -> List[Node]:
    """All real (non-synthetic) nodes in token order."""
    return sorted((n for n, _, _ in walk(tree.root) if n.token_index is not None), key=lambda n: n.token_index)


def reading_confidence(tree: Tree) -> float:
    """Share of the words that found a place in the tree."""
    words = token_nodes(tree)
    loose = sum(1 for n in words if n.rel == REL_UNATTACHED)
    return 1.0 - loose / len(words) if words else 0.0


def max_depth(tree: Tree) -> int:
    return max(d for _, d, _ in walk(tree.root))


# ----------------------------------------------------------------------------- JSON
def node_to_dict(n: Node) -> dict:
    d = {"rel": n.rel, "token": n.token, "token_index": n.token_index, "lemma": n.lemma, "pos": n.pos,
         "kind": n.kind, "senses": list(n.senses), "sense": n.sense, "label": n.label,
         "subtypes": list(n.subtypes), "children": [node_to_dict(c) for c in n.children]}
    if n.originally is not None:
        d["originally"] = n.originally
    if n.instance is not None:
        d["instance"] = n.instance
    if n.form:
        d["form"] = dict(n.form)
    if n.also:
        d["also"] = [list(x) for x in n.also]
    if n.helpers:
        d["helpers"] = list(n.helpers)
    if n.folded:
        d["folded"] = [node_to_dict(c) for c in n.folded]
    if n.implied is not None:
        d["implied"], d["sure"] = n.implied, n.sure
    return d


def node_from_dict(d: dict) -> Node:
    return Node(rel=d["rel"], token=d["token"], token_index=d["token_index"], lemma=d["lemma"], pos=d["pos"],
                kind=d["kind"], senses=list(d["senses"]), sense=d["sense"], label=d["label"],
                subtypes=list(d["subtypes"]), children=[node_from_dict(c) for c in d["children"]],
                originally=d.get("originally"), instance=d.get("instance"), implied=d.get("implied"), sure=d.get("sure", 1.0), form=dict(d.get("form", {})), helpers=list(d.get("helpers", ())), folded=[node_from_dict(c) for c in d.get("folded", ())], also=[tuple(x) for x in d.get("also", ())])


def tree_to_dict(t: Tree) -> dict:
    return {"sentence": t.sentence, "source": t.source, "diagnostics": [dict(x) for x in t.diagnostics],
            "root": node_to_dict(t.root), "open": [list(x) for x in t.open], **({"second": True} if t.second else {}), **({"other": tree_to_dict(t.other)} if t.other else {})}


def tree_from_dict(d: dict) -> Tree:
    return Tree(sentence=d["sentence"], root=node_from_dict(d["root"]), source=d["source"],
                diagnostics=[dict(x) for x in d["diagnostics"]], open=[tuple(x) for x in d.get("open", ())], second=d.get("second", False), other=tree_from_dict(d["other"]) if d.get("other") else None)


def tree_to_json(t: Tree) -> str:
    return json.dumps(tree_to_dict(t), sort_keys=True, ensure_ascii=False)


def tree_from_json(s: str) -> Tree:
    return tree_from_dict(json.loads(s))


# ----------------------------------------------------------------------------- renderings
def render(tree: Tree) -> str:
    """Indented, one node per line: relation, token#index, lemma, pos, kind."""
    lines = []
    for n, d, _ in walk(tree.root):
        idx = "" if n.token_index is None else f"#{n.token_index}"
        lines.append(f"{'  ' * d}{n.rel}  {n.token}{idx}  {n.lemma}  {n.pos}  {n.kind}")
    return "\n".join(lines)


def _compact(n: Node) -> str:
    if not n.children:
        return n.token
    return n.token + "(" + " ".join(f"{c.rel}:{_compact(c)}" for c in n.children) + ")"


def compact(tree: Tree) -> str:
    """One line: ``head(REL:dep REL:dep(REL:dep))``."""
    return _compact(tree.root)


# ----------------------------------------------------------------------------- graph -> tree
def attach_graph(tokens: Sequence[str], pos: Sequence[str], edges: Sequence[Tuple[str, int, int]],
                 roots: Sequence[int], make_node: Callable[[int], Node],
                 skip: Callable[[int], bool]) -> Tuple[Node, List[dict]]:
    """Build the nested tree from the parser's typed edges ``(type, parent, child)``.

    * every token ``i`` with ``skip(i)`` False becomes exactly one node (``make_node(i)``);
    * connected components of the edge set are grown from a top node: edges are followed in the
      parser's own order, first in their given direction (parent -> child), and only when no such
      edge remains against it (child -> parent), so a modifier the parser points *at* its head is
      still attached under that head. The edge type is the relation label either way;
    * an edge that would give a token a second head (or close a cycle) is dropped and recorded;
    * tokens in no edge, and component tops other than the main one, hang from the root as
      UNATTACHED (recorded); several multi-token components get a synthetic ROOT holding them.
    """
    diags: List[dict] = []
    toks = [i for i in range(len(tokens)) if not skip(i)]
    keep = set(toks)
    es = [(t, p, c) for t, p, c in edges if p in keep and c in keep and p != c]
    nbr: Dict[int, set] = {i: set() for i in toks}
    for _t, p, c in es:
        nbr[p].add(c)
        nbr[c].add(p)
    comp_of: Dict[int, int] = {}
    comps: List[List[int]] = []
    for i in toks:
        if i in comp_of:
            continue
        stack, cur = [i], []
        comp_of[i] = len(comps)
        while stack:
            x = stack.pop()
            cur.append(x)
            for y in nbr[x]:
                if y not in comp_of:
                    comp_of[y] = len(comps)
                    stack.append(y)
        comps.append(sorted(cur))
    has_parent = {c for _t, _p, c in es}

    def top_of(comp: List[int]) -> int:
        for r in roots:
            if r in comp_of and comp_of[r] == comp_of[comp[0]]:
                return r
        free = [i for i in comp if i not in has_parent]
        return free[0] if free else comp[0]

    multi = [c for c in comps if len(c) > 1]
    single = [c[0] for c in comps if len(c) == 1]
    main = None
    for r in roots:
        if r in comp_of and len(comps[comp_of[r]]) > 1:
            main = comps[comp_of[r]]
            break
    if main is None:
        main = multi[0] if multi else None
    nodes: Dict[int, Node] = {i: make_node(i) for i in toks}

    def grow(top: int, comp: List[int]) -> None:
        inside = set(comp)
        used: set = set()
        in_tree = {top}
        nodes[top].rel = REL_ROOT
        while True:
            step = None
            for k, (t, p, c) in enumerate(es):
                if k not in used and p in in_tree and c not in in_tree and c in inside:
                    step = (k, t, p, c, False)
                    break
            if step is None:
                for k, (t, p, c) in enumerate(es):
                    if k not in used and c in in_tree and p not in in_tree and p in inside:
                        step = (k, t, c, p, True)
                        break
            if step is None:
                break
            k, t, head, dep, rev = step
            used.add(k)
            nodes[dep].rel = t
            nodes[head].children.append(nodes[dep])
            in_tree.add(dep)
            if rev:
                diags.append({"kind": "reversed_edge", "type": t, "index": dep, "token": tokens[dep]})
        for k, (t, p, c) in enumerate(es):
            if k not in used and p in inside:
                diags.append({"kind": "extra_edge", "type": t, "index": c, "token": tokens[c],
                              "parent": p, "parent_token": tokens[p]})

    if not toks:
        return Node(rel=REL_ROOT, token=ROOT_TOKEN, token_index=None, lemma=ROOT_TOKEN, pos=ROOT_TOKEN,
                    kind=KIND_WORD), diags
    main_top = top_of(main) if main else single[0]
    if main:
        grow(main_top, main)
    else:
        nodes[main_top].rel = REL_ROOT
    others = [c for c in multi if c is not main]
    if others:
        diags.append({"kind": "multiple_components", "count": len(others) + 1})
        root = Node(rel=REL_ROOT, token=ROOT_TOKEN, token_index=None, lemma=ROOT_TOKEN, pos=ROOT_TOKEN,
                    kind=KIND_WORD)
        tops = [(main_top, main)] + [(top_of(c), c) for c in others]
        tops.sort(key=lambda tc: tc[1][0])
        for top, comp in tops:
            if comp is not main:
                grow(top, comp)
                nodes[top].rel = REL_UNATTACHED
                diags.append({"kind": "unattached_component", "index": top, "token": tokens[top],
                              "size": len(comp)})
            root.children.append(nodes[top])
        anchor = root
    else:
        root = anchor = nodes[main_top]
    for i in single:
        if i == main_top and not main:
            continue
        nodes[i].rel = REL_UNATTACHED
        anchor.children.append(nodes[i])
        diags.append({"kind": "unattached_token", "index": i, "token": tokens[i], "pos": pos[i]})
    for n, _d, _p in walk(root):
        n.children.sort(key=lambda c: (c.token_index is None, c.token_index))
    return root, diags


def names_joined(root, known=()):
    """A name that hangs on a name is part of it: "Marie Curie" is one somebody, whose name has two words. ``known``: the names spoken of so far; one that is a part of just one of these ("Curie") is that somebody, and where one of them stands word for word in the sentence it is one, however the words of it were hung"""
    from .types import KIND_NAME
    known = [k.split() for k in known]

    def spelled(name):
        """the nodes that are ``name``, one after the other, with what each hangs on; of one place in the sentence at a time"""
        at = {n.token_index: (n, d, up) for n, d, up in walk(root) if n.token_index is not None}
        for i in sorted(at):
            here = [at.get(i + k) for k in range(len(name))]
            if all(here) and [x[0].lemma.lower() for x in here] == name:
                yield here
    for name in sorted((k for k in known if len(k) > 1), key=len, reverse=True):
        for here in list(spelled(name)):
            top = min(here, key=lambda x: (x[1], x[0].kind != KIND_NAME, x[0].token_index))[0]
            for n, _d, up in here:
                if n is not top:
                    up.children = [c for c in up.children if c is not n]
                    top.children += [c for c in n.children if not any(c is x[0] for x in here)]
            top.token = top.lemma = " ".join(name)
            top.kind, top.pos, top.senses, top.also = KIND_NAME, next((x[0].pos for x in here if x[0].kind == KIND_NAME), top.pos), [], []

    def join(n):
        for c in list(n.children):
            join(c)
        parts = [c for c in n.children if c.kind == KIND_NAME and c.rel == "DESCRIPTION" and not c.children] if n.kind == KIND_NAME else []
        if parts:
            whole = sorted([n, *parts], key=lambda x: (x.token_index is None, x.token_index or 0))
            n.token, n.lemma = (" ".join(getattr(x, k) for x in whole) for k in ("token", "lemma"))
            n.children = [c for c in n.children if not any(c is p for p in parts)]
    join(root)
    for n, _d, _p in list(walk(root)):                          # only now: a part of a name that is there whole is nobody by itself
        mine = n.lemma.split()
        longer = {" ".join(k) for k in known if len(k) > len(mine) and set(mine) <= set(k)} if n.kind == KIND_NAME else ()
        if len(longer) == 1:
            n.token = n.lemma = longer.pop()
    return root
