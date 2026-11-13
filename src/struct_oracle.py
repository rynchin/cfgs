"""Exact causal and full-sentence parent posteriors in prefix-expression PCFGs."""

import numpy as np
from numba import njit

import grammar


@njit(cache=True)
def _joint(x, token_rules, matching, left, right, prob, inside, wildcard, initial):
    # active represents the ancestor path to k. The instant a child starts at k,
    # emit its first-token masses under the index of the node that spawned it.
    depth, states, length, _ = inside.shape
    depth -= 1
    joint = np.zeros((length, length+1, initial.shape[-1]))
    joint[0,length] = initial[depth,0,length] / wildcard[depth,0,length]
    active = np.zeros_like(inside)
    for k in range(1,length):
        active.fill(0.)
        active[depth,0,0,length] = 1.
        for d in range(depth,0,-1):
            for i in range(k):
                for n in range(k-i+1,length-i+1):
                    for s in range(states):
                        alpha = active[d,s,i,n]
                        if alpha == 0.:
                            continue
                        for slot in range(matching[s,x[i]]):
                            r = token_rules[s,x[i],slot]
                            a, b = left[s,r], right[s,r]
                            if a < 0:
                                continue
                            prior = alpha*prob[s,r]
                            if b < 0:
                                if k == i+1:
                                    joint[k,i] += prior*initial[d-1,a,n-1]
                                else:
                                    active[d-1,a,i+1,n-1] += prior
                                continue
                            for w in range(1,n-1):
                                j = i+1+w
                                if k < j:
                                    weight = prior*wildcard[d-1,b,n-1-w]
                                    if k == i+1:
                                        joint[k,i] += weight*initial[d-1,a,w]
                                    else:
                                        active[d-1,a,i+1,w] += weight
                                else:
                                    # The left sibling ends strictly before k.
                                    weight = prior*inside[d-1,a,i+1,w]
                                    if k == j:
                                        joint[k,i] += weight*initial[d-1,b,n-1-w]
                                    else:
                                        active[d-1,b,j,n-1-w] += weight
        joint[k] /= joint[k].sum()
    return joint


@njit(cache=True)
def _parents(x, token_rules, matching, left, right, prob, inside):
    depth, states, length, _ = inside.shape
    depth -= 1
    outside = np.zeros_like(inside)
    outside[depth,0,0,length] = 1.
    parents = np.zeros((length,length+1))
    total = inside[depth,0,0,length]
    parents[0,length] = total
    for d in range(depth,0,-1):
        for i in range(length):
            for n in range(2,length-i+1):
                for s in range(states):
                    if outside[d,s,i,n] == 0. or inside[d,s,i,n] == 0.:
                        continue
                    for slot in range(matching[s,x[i]]):
                        r = token_rules[s,x[i],slot]
                        a, b = left[s,r], right[s,r]
                        if a < 0:
                            continue
                        alpha = outside[d,s,i,n]*prob[s,r]
                        if b < 0:
                            outside[d-1,a,i+1,n-1] += alpha
                            parents[i+1,i] += alpha*inside[d-1,a,i+1,n-1]
                        else:
                            for w in range(1,n-1):
                                j = i+1+w
                                lm = inside[d-1,a,i+1,w]
                                rm = inside[d-1,b,j,n-1-w]
                                outside[d-1,a,i+1,w] += alpha*rm
                                outside[d-1,b,j,n-1-w] += alpha*lm
                                path_mass = alpha*lm*rm
                                parents[i+1,i] += path_mass
                                parents[j,i] += path_mass
    return parents / total


def structural_oracle(model, x):
    """Return the prefix joint, smoothed parent/span probabilities, and parse count."""
    x = np.asarray(x)
    if (x.shape != (model.length,) or x.dtype.kind not in 'iu' or
            x.min() < 0 or x.max() >= grammar.VOCAB_SIZE):
        raise ValueError('Expected one fixed-length string of integer terminal IDs')
    x = np.ascontiguousarray(x, dtype=np.uint8)
    args = model.token_rules, model.matching, model.left, model.right, model.p
    chart, count = grammar._inside(x, *args, model.depth)
    if count == 0:
        raise ValueError('String outside grammar support')
    joint = _joint(x, *args, chart, model.mass, model.initial)
    full_parent = _parents(x, *args, chart)
    full_span = grammar._posterior(x, *args, chart)
    # Cross-check the independently implemented v1 prefix oracle and complete-string evidence.
    marginal = joint.sum(axis=1)
    original = grammar._prefix(x, *args, chart, model.mass, model.initial)
    observed = marginal[np.arange(model.length), x]
    evidence = chart[model.depth,0,0,model.length]/model.mass[model.depth,0,model.length]
    if (not np.allclose(marginal, original, rtol=1e-11, atol=1e-12) or
            np.any(observed <= 0.) or abs(np.log(observed).sum()-np.log(evidence)) > 1e-9 or
            not np.allclose(full_parent.sum(axis=1), 1., rtol=1e-11, atol=1e-12) or
            not np.allclose(full_span.sum(axis=1), 1., rtol=1e-11, atol=1e-12)):
        raise ValueError('Inconsistent causal or smoothing probabilities')
    return joint, full_parent, full_span, int(count)


def _labels(g, tokens):
    n, length = tokens.shape
    joint = np.empty((n,length,length+1,grammar.VOCAB_SIZE), np.float32)
    full_parent = np.empty((n,length,length+1), np.float32)
    full_span = np.empty((n,length,length), np.float32)
    parse_count = np.empty(n, np.int64)
    for i,x in enumerate(tokens):
        joint[i], full_parent[i], full_span[i], parse_count[i] = structural_oracle(g, x)
    for p in (joint, full_parent, full_span):
        if not np.isfinite(p).all() or p.min() < 0. or p.max() > 1.000001:
            raise ValueError('Invalid posterior range')
    return dict(tokens=tokens, joint=joint, full_parent=full_parent,
                full_span=full_span, parse_count=parse_count)
