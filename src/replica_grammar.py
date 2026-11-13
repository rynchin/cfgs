"""Independent prefix-expression grammar pairs matched on positional token marginals.

Given a length- and depth-conditioned production-index tree, every expression node's
state is uniform: the announced root state is uniform and the child map along every
path is a composition of permutations. The tree indices themselves are independent
of this initial state because their weights and arities are identical across states.
Reassigning emission rows within a fixed rule index therefore leaves the token law
at every position unchanged. This is unconditional on the observed header. The
grammar pairs can have different joint laws, including different prefix laws.
"""
from functools import lru_cache
import hashlib
import json
import re

import numpy as np
from numba import njit

import grammar


DEPTH = 9
VOCAB_SIZE = 16
REPLICAS = tuple(range(6))
LENGTHS = (16, 32)
CELL_IDS = tuple(f'r{r}-l{n}-a{a}' for r in REPLICAS for n in LENGTHS for a in (0, 1))
GRAMMAR_SEED = 16205121


def array_hash(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(json.dumps([array.dtype.str, array.shape]).encode())
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def _rules(replica, overlap):
    rng = np.random.default_rng(np.random.SeedSequence([GRAMMAR_SEED, replica]))
    lexical = np.stack([rng.permutation(VOCAB_SIZE) for _ in range(4)]).astype(np.uint8)
    token = np.full((5,16), 255, dtype=np.uint8)
    left = np.full((5,16), -1, dtype=np.int8)
    right = left.copy()
    prob = np.zeros((5,16), dtype=np.float64)
    # Four active wrapper rules. The sentinel has neither lexical nor parser support.
    token[0,:4] = np.arange(4)
    left[0,:4] = 1 + np.arange(4)
    prob[0,:4] = .25
    token[1:] = lexical
    prob[1:,:8] = .45 * np.array([.20,.18,.16,.14,.11,.09,.07,.05])
    prob[1:,8:12] = .30 * np.array([.37,.28,.21,.14])
    prob[1:,12:] = .25 * np.array([.37,.28,.21,.14])
    for rule in range(8,16):
        left[1:,rule] = 1 + rng.permutation(4)
        if rule >= 12:
            right[1:,rule] = 1 + rng.permutation(4)
    # Conjugating two different cyclic shifts makes distinct fixed-point-free bijections.
    order = rng.permutation(4)
    if overlap:
        token[1+order,8:12] = lexical[np.roll(order,1),8:12]
        token[1+order,12:] = lexical[np.roll(order,2),12:]
    return token, left, right, prob


class ReplicaGrammar(grammar.Grammar):
    def __init__(self, replica, length, overlap, depth=DEPTH):
        if replica not in REPLICAS or not 2 <= length <= 32 or not 2 <= depth <= DEPTH:
            raise ValueError((replica, length, depth))
        if overlap not in (False, True):
            raise ValueError(overlap)
        self.length, self.depth = length, depth
        self.token, self.left, self.right, self.p = _rules(replica, overlap)
        self.mass, self.initial, *self._choices = grammar._tables(
            self.token, self.left, self.right, self.p, depth, length)
        if self.mass[depth,0,length] <= 0:
            raise ValueError('Length impossible at the configured cap')
        self.token_rules = np.zeros((5,VOCAB_SIZE,16), dtype=np.int8)
        self.matching = np.zeros((5,VOCAB_SIZE), dtype=np.int8)
        rules = []
        for s,r in zip(*np.nonzero(self.p)):
            t = int(self.token[s,r])
            kids = [int(j) for j in (self.left[s,r],self.right[s,r]) if j >= 0]
            self.token_rules[s,t,self.matching[s,t]] = r
            self.matching[s,t] += 1
            rules.append(dict(parent=int(s), index=int(r), token=t, children=kids,
                              probability=float(self.p[s,r])))
        self.latent_table_sha256 = array_hash(self.left, self.right, self.p)
        self.rule_table_sha256 = array_hash(self.token, self.left, self.right, self.p)
        self.spec = dict(family='state_permutation_wrapper_v1', replica=replica,
                         generator_seed=GRAMMAR_SEED, overlap=int(overlap),
                         cell_id=f'r{replica}-l{length}-a{int(overlap)}', length=length,
                         start_state=0, expression_states=[1,2,3,4], vocabulary_size=VOCAB_SIZE,
                         rule_count=len(rules), expression_rule_count=64, max_depth=depth,
                         expression_depth_cap=depth-1, rule_table_sha256=self.rule_table_sha256,
                         latent_table_sha256=self.latent_table_sha256,
                         conditioning='yield length includes one observed header; maximum depth includes wrapper',
                         condition_probability=float(self.mass[depth,0,length]), rules=rules)


@lru_cache(maxsize=24)
def get_grammar(cell):
    if cell not in CELL_IDS:
        raise ValueError(f'unknown replica cell {cell}')
    replica, length, overlap = map(int, re.fullmatch(r'r(\d+)-l(\d+)-a(\d)', cell).groups())
    return ReplicaGrammar(replica, length, overlap)


@njit(cache=True)
def _position_masses(token, left, right, prob, wildcard):
    # Unnormalized inside first moments indexed by (state, width, position, token).
    # No realized sentence or state-uniformity assumption enters this calculation.
    depth, states, ncols = wildcard.shape
    old = np.zeros((states,ncols,ncols-1,VOCAB_SIZE))
    for d in range(1,depth):
        moment = np.zeros_like(old)
        for s in range(states):
            for r in range(prob.shape[1]):
                w = prob[s,r]
                if w == 0:
                    continue
                a,b,t = left[s,r],right[s,r],token[s,r]
                if a < 0:
                    moment[s,1,0,t] += w
                elif b < 0:
                    for u in range(1,ncols-1):
                        lm = wildcard[d-1,a,u]
                        if lm > 0:
                            moment[s,1+u,0,t] += w*lm
                            moment[s,1+u,1:1+u] += w*old[a,u,:u]
                else:
                    for u in range(1,ncols-2):
                        lm = wildcard[d-1,a,u]
                        if lm == 0:
                            continue
                        for v in range(1,ncols-1-u):
                            rm = wildcard[d-1,b,v]
                            if rm > 0:
                                n = 1+u+v
                                moment[s,n,0,t] += w*lm*rm
                                moment[s,n,1:1+u] += w*rm*old[a,u,:u]
                                moment[s,n,1+u:n] += w*lm*old[b,v,:v]
        old = moment
    return old[0,-1] / wildcard[-1,0,-1]


def position_unigrams(g):
    return _position_masses(g.token,g.left,g.right,g.p,g.mass)
