"""Source-aware fusion for unary entity-type claims in controlled prose."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TypeClaim:
    entity: str
    kind: str
    source: str
    record: str
    confidence: float = 1.0


def resolve_types(facts, claims, weights):
    """Compare the strongest supported claim per type; duplicates add no votes."""
    claims = tuple(claims)
    observed = {}
    challenged = {claim.entity for claim in claims if claim.confidence * weights[claim.source] > 0}
    scores = {}
    audit = {}
    for fact in facts:
        for role in ('source', 'target'):
            entity = fact[role]
            observed[entity] = fact[role+"_kind"]
            scores.setdefault(entity, {})
    def consider(claim):
        if claim.entity not in scores:
            return
        weight = weights[claim.source]
        if not all(isfinite(x) and 0 <= x <= 1 for x in (weight, claim.confidence)):
            raise ValueError('trust and confidence must be finite values between zero and one')
        score = weight * claim.confidence
        if score > 0:
            values = scores[claim.entity]
            values[claim.kind] = max(score, values.get(claim.kind, 0))
            audit.setdefault(claim.entity, []).append(dict(kind=claim.kind, source=claim.source,
                                                           record=claim.record, score=score))
    for i, fact in enumerate(facts):
        for role in ('source', 'target'):
            consider(TypeClaim(fact[role], fact[role+'_kind'], 'reader', str(i)))
    for claim in claims:
        consider(claim)
    winners = {}
    for entity, values in scores.items():
        if entity not in challenged:
            winners[entity] = observed[entity]
            continue
        best = [kind for kind, score in values.items() if score == max(values.values())]
        winners[entity] = best[0] if len(best) == 1 else None
    return winners, audit
