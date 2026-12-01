#!/usr/bin/env python3
"""Deterministic toy QGP candidate coverage test, not an LLM benchmark."""
import json
from ternrefine import enumerate_cpsr_moves, qgp_score, apply_relocations, changed_coordinates

GROUPS=[([1,1,0,0],[10.,8.,0.,0.]),([1,0],[1.,0.])]
def candidates():
    all_moves=[]
    for group,(state,grads) in enumerate(GROUPS):
        all_moves += enumerate_cpsr_moves(
            layer=0,module="q_proj",row=0,group=group,
            ternary_group=state,receiver_signs=[1]*len(state),
            score_fn=lambda d,r,ds,rs,g=grads:qgp_score(g[d],g[r],0.,1.,ds,rs))
    return all_moves

def choose(moves,capped):
    chosen=[];touched=set();used=set()
    for m in sorted(moves,key=lambda m:(-m.score,m.group,m.donor,m.receiver)):
        if capped and m.group in used:continue
        if (m.group,m.donor) in touched or (m.group,m.receiver) in touched:continue
        chosen.append(m);used.add(m.group)
        touched.update([(m.group,m.donor),(m.group,m.receiver)])
        if len(chosen)==2:break
    return chosen

def validate(moves):
    assert len(moves)==2
    for i,(state,_) in enumerate(GROUPS):
        sub=[m for m in moves if m.group==i]
        new=apply_relocations(state,sub)
        assert sum(x!=0 for x in state)==sum(x!=0 for x in new)
        assert changed_coordinates(state,new)==2*len(sub)

def main():
    all_moves=candidates()
    capped=choose(all_moves,True);uncapped=choose(all_moves,False)
    validate(capped);validate(uncapped)
    scores=[sum(m.score for m in x) for x in (capped,uncapped)]
    assert scores==[11.,18.], scores
    print(json.dumps({
        "status":"MECHANISM_ONLY",
        "primary_metric":"toy_preselection_score_gap",
        "one_per_group_qgp_score":scores[0],
        "uncapped_disjoint_qgp_score":scores[1],
        "gap":scores[1]-scores[0],
        "budget_relocations":2,
        "legal_group_cardinality_checked":True,
        "real_model_evaluated":False
    },indent=2))
if __name__=="__main__":main()
