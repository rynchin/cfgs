"""Finite-depth, length-conditioned prefix-expression PCFGs with exact oracles."""
from functools import lru_cache
from itertools import product

import numpy as np
from numba import njit


LENGTH = 16
VOCAB_SIZE = 16
CELL_IDS = tuple(f"s{s}-d{d}-a{a}" for s, d, a in product((2, 4), (5, 8), (0, 1)))


def _rules(states, ambiguous):
    """One observed terminal per node. Child states follow from its parent and rule."""
    token = np.zeros((states, 16), dtype=np.uint8)
    left = np.full(token.shape, -1, np.int8)
    right = left.copy()
    weights = np.zeros(token.shape)
    for s in range(states):
        for k, p in enumerate((.20, .18, .16, .14, .11, .09, .07, .05)):
            token[s, k] = (3*s + k) % 8
            weights[s, k] = .45 * p
        for k, p in enumerate((.37, .28, .21, .14)):
            token[s, 8+k] = 8 + (2*s + k) % 4
            token[s, 12+k] = 12 + (2*s + k) % 4
            # Overlap two unary and two binary emissions with leaves. The states
            # retain complementary operator terminals across the vocabulary.
            if ambiguous and k < 2:
                token[s, 8+k] = (3*s + k) % 8
            if ambiguous and k >= 2:
                token[s, 12+k] = (3*s + k) % 8
            left[s, 8+k] = (s + k) % states
            left[s, 12+k] = (s + k) % states
            right[s, 12+k] = (s + k + 1) % states
            weights[s, 8+k] = .30 * p
            weights[s, 12+k] = .25 * p
    return token, left, right, weights


def _tables(token, left, right, weights, depth, length):
    states, rules = token.shape
    shape = (depth+1, states, length+1)
    mass = np.zeros(shape)
    initial = np.zeros((*shape, VOCAB_SIZE))
    count = np.zeros(shape, dtype=np.int16)
    option_rule = np.zeros((*shape, rules*length), np.int8)
    option_width = np.zeros_like(option_rule)
    cdf = np.zeros(option_rule.shape)
    for d in range(1, depth+1):
        for s, n in product(range(states), range(1, length+1)):
            for r in range(rules):
                a, b = left[s,r], right[s,r]
                if a < 0:
                    options = [(0, 1.)] if n == 1 else []
                elif b < 0:
                    options = [(n-1, mass[d-1,a,n-1])]
                else:
                    options = [(w, mass[d-1,a,w]*mass[d-1,b,n-1-w]) for w in range(1,n-1)]
                for w, continuation_mass in options:
                    joint = weights[s,r] * continuation_mass
                    if joint == 0.:
                        continue
                    idx = count[d,s,n]
                    option_rule[d,s,n,idx] = r
                    option_width[d,s,n,idx] = w
                    count[d,s,n] += 1
                    mass[d,s,n] += joint
                    cdf[d,s,n,idx] = mass[d,s,n]
                    initial[d,s,n,token[s,r]] += joint
            if count[d,s,n]:
                cdf[d,s,n,:count[d,s,n]] /= mass[d,s,n]
    return mass, initial, count, option_rule, option_width, cdf


@njit(cache=True)
def _sample(uniforms, token, left, right, count, option_rule, option_width, cdf):
    rows, length = uniforms.shape
    depth = count.shape[0] - 1
    tokens = np.empty((rows,length), np.uint8)
    spans = np.zeros((rows,length,length), np.bool_)
    actual_depth = np.zeros(rows, np.uint8)
    ds = np.empty(length, np.int16)
    ss = np.empty(length, np.int16)
    widths = np.empty(length, np.int16)
    for row in range(rows):
        ds[0], ss[0], widths[0] = depth, 0, length
        for i in range(length):
            d, s, n = ds[i], ss[i], widths[i]
            m = count[d,s,n]
            idx = np.searchsorted(cdf[d,s,n,:m], uniforms[row,i], 'right')
            r = option_rule[d,s,n,idx]
            w = option_width[d,s,n,idx]
            tokens[row,i] = token[s,r]
            spans[row,i,i+n-1] = True
            actual_depth[row] = max(actual_depth[row], depth-d+1)
            if left[s,r] >= 0:
                ds[i+1], ss[i+1], widths[i+1] = d-1, left[s,r], w
            if right[s,r] >= 0:
                j = i+1+w
                ds[j], ss[j], widths[j] = d-1, right[s,r], n-w-1
    return tokens, spans, actual_depth


@njit(cache=True)
def _inside(x, token_rules, matching, left, right, p, depth):
    length, states = len(x), p.shape[0]
    shape = (depth+1,states,length,length+1)
    mass = np.zeros(shape)
    count = np.zeros(shape, np.int64)
    for d in range(1,depth+1):
        for i in range(length):
            for s in range(states):
                for slot in range(matching[s,x[i]]):
                    r = token_rules[s,x[i],slot]
                    a, b, weight = left[s,r], right[s,r], p[s,r]
                    if a < 0:
                        mass[d,s,i,1] += weight
                        count[d,s,i,1] += 1
                    elif b < 0:
                        for n in range(2,length-i+1):
                            mass[d,s,i,n] += weight*mass[d-1,a,i+1,n-1]
                            count[d,s,i,n] += count[d-1,a,i+1,n-1]
                    else:
                        for w in range(1,length-i-1):
                            c = count[d-1,a,i+1,w]
                            if c == 0:
                                continue
                            v = weight*mass[d-1,a,i+1,w]
                            j = i+1+w
                            for w2 in range(1,length-j+1):
                                n = 1+w+w2
                                mass[d,s,i,n] += v*mass[d-1,b,j,w2]
                                count[d,s,i,n] += c*count[d-1,b,j,w2]
    return mass, count[depth,0,0,length]


@njit(cache=True)
def _posterior(x, token_rules, matching, left, right, p, inside):
    depth, states, length, _ = inside.shape
    depth -= 1
    outside = np.zeros_like(inside)
    outside[depth,0,0,length] = 1.
    spans = np.zeros((length,length))
    for d in range(depth,0,-1):
        for i in range(length):
            for n in range(1,length-i+1):
                for s in range(states):
                    weight = outside[d,s,i,n]
                    if weight == 0. or inside[d,s,i,n] == 0.:
                        continue
                    spans[i,i+n-1] += weight * inside[d,s,i,n]
                    for slot in range(matching[s,x[i]]):
                        r = token_rules[s,x[i],slot]
                        a, b = left[s,r], right[s,r]
                        alpha = weight*p[s,r]
                        if a >= 0 and b < 0 and n >= 2:
                            outside[d-1,a,i+1,n-1] += alpha
                        elif b >= 0:
                            for w in range(1,n-1):
                                j = i+1+w
                                outside[d-1,a,i+1,w] += alpha*inside[d-1,b,j,n-1-w]
                                outside[d-1,b,j,n-1-w] += alpha*inside[d-1,a,i+1,w]
    return spans / inside[depth,0,0,length]


@njit(cache=True)
def _prefix(x, token_rules, matching, left, right, p, inside, wildcard, initial):
    # Follow the unique ancestral path to position k in every compatible tree.
    # Its left siblings match observed tokens; right siblings contribute the
    # length-conditioned wildcard mass. No token after k enters the evidence.
    depth, states, length, _ = inside.shape
    depth -= 1
    preds = np.zeros((length,VOCAB_SIZE))
    active = np.zeros_like(inside)
    for k in range(length):
        active.fill(0.)
        active[depth,0,0,length] = 1.
        for d in range(depth,0,-1):
            for i in range(k+1):
                for n in range(k-i+1,length-i+1):
                    for s in range(states):
                        alpha = active[d,s,i,n]
                        if alpha == 0.:
                            continue
                        if i == k:
                            for t in range(VOCAB_SIZE):
                                preds[k,t] += alpha*initial[d,s,n,t]
                            continue
                        for slot in range(matching[s,x[i]]):
                            r = token_rules[s,x[i],slot]
                            a, b = left[s,r], right[s,r]
                            if a < 0:
                                continue
                            prior = alpha * p[s,r]
                            if b < 0:
                                active[d-1,a,i+1,n-1] += prior
                            else:
                                for w in range(1,n-1):
                                    j = i+1+w
                                    if k < j:
                                        active[d-1,a,i+1,w] += prior*wildcard[d-1,b,n-1-w]
                                    else:
                                        active[d-1,b,j,n-1-w] += prior*inside[d-1,a,i+1,w]
        preds[k] /= preds[k].sum()
    return preds


class Grammar:
    def __init__(self, states, depth, ambiguous, length=LENGTH):
        if not 1 <= length <= LENGTH:
            raise ValueError(f"length must be 1..{LENGTH} for exact integer counts")
        self.length = length
        self.depth = depth
        self.token, self.left, self.right, self.p = _rules(states, ambiguous)
        tables = _tables(self.token, self.left, self.right, self.p, depth, length)
        self.mass, self.initial, *self._choices = tables
        if not self.mass[depth,0,length]:
            raise ValueError("Impossible length under this depth cap")
        self.token_rules = np.zeros((states,VOCAB_SIZE,16), np.int8)
        self.matching = np.zeros((states,VOCAB_SIZE), np.int8)
        rules = []
        for s,r in product(range(states),range(16)):
            t = int(self.token[s,r])
            children = [int(c) for c in (self.left[s,r],self.right[s,r]) if c >= 0]
            rules.append(dict(parent=s, token=t, children=children, probability=float(self.p[s,r])))
            self.token_rules[s,t,self.matching[s,t]] = r
            self.matching[s,t] += 1
        self.spec = dict(family="prefix_expression_v1", cell_id=f"s{states}-d{depth}-a{int(ambiguous)}",
                         states=states, rule_count=len(rules), max_depth=depth, length=length,
                         vocabulary_size=VOCAB_SIZE, start_state=0, ambiguity_setting=int(ambiguous),
                         depth_unit="nonterminal nodes on longest root-to-leaf path",
                         conditioning="joint event yield length equals length and depth <= max_depth",
                         condition_probability=float(self.mass[depth,0,length]), rules=rules)

    def sample(self, rng, n):
        """Exactly n independent conditioned draws; each observed token starts a subtree."""
        return _sample(rng.random((n,self.length)), self.token, self.left, self.right, *self._choices)

    def oracle(self, tokens):
        x = np.asarray(tokens)
        if x.shape != (self.length,) or x.dtype.kind not in 'iu' or x.min() < 0 or x.max() >= VOCAB_SIZE:
            raise ValueError("Expected one fixed-length string of integer terminal IDs")
        x = np.ascontiguousarray(x, dtype=np.uint8)
        args = self.token_rules, self.matching, self.left, self.right, self.p
        inside, count = _inside(x, *args, self.depth)
        if count == 0:
            raise ValueError("String outside grammar support")
        preds = _prefix(x, *args, inside, self.mass, self.initial)
        spans = _posterior(x, *args, inside)
        return preds.astype(np.float32), spans.astype(np.float32), int(count)


@lru_cache(maxsize=8)
def get_grammar(cell_id):
    if cell_id not in CELL_IDS:
        raise ValueError(f"Unknown grammar cell {cell_id!r}")
    s, d, a = (int(field[1:]) for field in cell_id.split('-'))
    return Grammar(s,d,a)
