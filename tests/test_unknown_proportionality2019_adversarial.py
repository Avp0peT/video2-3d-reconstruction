"""Independent exact directional-predicate adversaries; no kernel oracle reuse."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import combinations,permutations
import json,math
import pytest
from kozlov_lab.coding import unknown_proportionality2019 as api

A={0:(0,0),1:(1,0),2:(2,0),3:(0,1)}
B={0:(0,0),1:(1,1),2:(2,0),3:(0,1)}


def area(points,triple):
    # Independent expanded absolute determinant, all arithmetic exact.
    (x,y),(u,v),(s,t)=[tuple(F(q) for q in points[i]) for i in triple]
    return abs(x*v+u*t+s*y-y*u-v*s-t*x)


def mapping_predicate(source,target,mapping):
    ratios=[]
    for triple in combinations(sorted(source),3):
        sa=area(source,triple)
        if not sa:continue  # The defining one-way exception, NOT a zero ratio.
        ta=area(target,tuple(mapping[i] for i in triple))
        if not ta:return False
        ratios.append(sa/ta)
    return None if not ratios else all(q==ratios[0] and q>0 for q in ratios)


def brute_force(source,target):
    if not any(area(source,t) for t in combinations(sorted(source),3)):return None
    if len(source)!=len(target):return False
    return any(mapping_predicate(source,target,dict(zip(sorted(source),image))) for image in permutations(sorted(target)))


def independent_rejection(source,target,image,proof):
    mapping=dict(zip(sorted(source),image))
    if proof[0]=='TARGET_ZERO':return area(source,proof[1])>0 and area(target,tuple(mapping[i] for i in proof[1]))==0
    if proof[0]=='RATIO_MISMATCH':
        sa,ta=area(source,proof[1]),area(target,tuple(mapping[i] for i in proof[1]));sb,tb=area(source,proof[2]),area(target,tuple(mapping[i] for i in proof[2]))
        return all((sa,ta,sb,tb)) and sa*tb!=sb*ta
    return False


def certificate(source,target,positive=True):
    result=api.search_unknown_proportionality2019(source,target)
    assert result['status']==('PROPORTIONAL' if positive else 'NOT_PROPORTIONAL')
    assert result['paper_proportionality'] is positive and result['unknown_mapping_decided'] is True
    assert api.assess_unknown_proportionality2019(source,target,result['certificate'])['status']=='VERIFIED'
    return result


def test_strong_one_way_positive_must_not_enforce_source_zero_pattern():
    assert mapping_predicate(A,B,dict(zip(A,B))) is True
    assert area(A,(0,1,2))==0 and area(B,(0,1,2))>0
    result=certificate(A,B);c=result['certificate'];mapping=dict(c['mapping'])
    assert mapping_predicate(A,B,mapping) is True
    assert c['constant']==F(1) and len(c['ledger'])==4
    assert any(row[2]==0 and row[3]>0 and row[4]=='NOT_QUANTIFIED' for row in c['ledger'])
    assert c['degeneracy_preserved'] is False
    assert result['degeneracy_preserved'] is False and result['full_area_proportionality'] is False
    assert result['theorem_domain'] is False and result['theorem_conclusion']=='NOT_APPLICABLE'
    assert result['affine_matrix_constructed'] is False


def test_reverse_strong_counterexample_requires_all24_independent_rejections():
    assert brute_force(B,A) is False
    result=certificate(B,A,False);c=result['certificate'];rows=[row for chunk in c['rejection_chunks'] for row in chunk]
    assert len(rows)==math.factorial(4)
    assert [row[0] for row in rows]==list(permutations(sorted(A)))
    assert all(independent_rejection(B,A,image,proof) for image,proof in rows)
    assert result['full_area_proportionality'] is None


@pytest.mark.parametrize('labels_a,labels_b,reverse_insert',[
    ((11,99,-4,701),(55,-99,2,400),False),
    ((2**63-1,-2**63,0,41),(7,6,-5,18),True),
    ((100,300,200,400),(400,100,300,200),False),
])
def test_relabelling_and_insertion_order_cannot_change_direction(labels_a,labels_b,reverse_insert):
    source=dict(zip(labels_a,A.values()));target=dict(zip(labels_b,B.values()))
    if reverse_insert:source=dict(reversed(list(source.items())));target=dict(reversed(list(target.items())))
    assert brute_force(source,target) is True and brute_force(target,source) is False
    positive=certificate(source,target);negative=certificate(target,source,False)
    assert set(dict(positive['certificate']['mapping']))==set(labels_a)
    assert set(dict(positive['certificate']['mapping']).values())==set(labels_b)
    assert len([r for c in negative['certificate']['rejection_chunks'] for r in c])==24


@pytest.mark.parametrize('source,target',[
    ({0:(0,0),1:(1,0),2:(0,1)},{4:(1,2),8:(4,2),12:(1,8)}),
    ({0:(0,0),1:(1,0),2:(1,1),3:(0,1)},{0:(0,0),1:(1,0),2:(2,2),3:(0,1)}),
    ({0:(0,0),1:(1,0),2:(2,0),3:(0,1),4:(1,2)},{9:(0,0),7:(1,0),5:(2,0),3:(1,1),1:(3,2)}),
    ({0:(0,0),1:(1,0),2:(0,1),3:(2,2),4:(3,1)},{0:(1,1),1:(2,3),2:(3,0),3:(0,2),4:(4,4)}),
])
def test_small_integer_sets_match_independent_complete_permutation_oracle(source,target):
    expected=brute_force(source,target)
    result=certificate(source,target,expected)
    if expected:
        assert mapping_predicate(source,target,dict(result['certificate']['mapping'])) is True
    else:
        rows=[row for chunk in result['certificate']['rejection_chunks'] for row in chunk]
        assert len(rows)==math.factorial(len(source)) and all(independent_rejection(source,target,*row) for row in rows)


def test_local_collinearity_does_not_automatically_exclude_the_paper_plane_domain():
    source={0:(0,0),1:(1,0),2:(2,0),3:(0,1),4:(1,2)}
    target={100-7*i:(x+y,y) for i,(x,y) in source.items()}
    assert area(source,(0,1,2))==0 and brute_force(source,target) is True
    result=certificate(source,target)
    assert result['theorem_domain'] is True
    assert result['theorem_conclusion']=='AFFINE_EQUIVALENT'
    mapping=dict(result['certificate']['mapping'])
    preserved=all((area(source,t)==0)==(area(target,tuple(mapping[i] for i in t))==0) for t in combinations(source,3))
    assert result['degeneracy_preserved'] is preserved and result['full_area_proportionality'] is preserved


@pytest.mark.parametrize('source,target',[
    ({0:(0,0)},{9:(4,5)}),
    ({0:(0,0),1:(1,0)},{8:(2,1),9:(2,3)}),
    ({0:(0,0),1:(1,0),2:(2,0)},{0:(0,0),1:(1,0),2:(0,1)}),
    ({0:(0,0),1:(1,0),2:(3,0),3:(7,0)},{0:(0,0),1:(1,0),2:(2,0),3:(3,0)}),
])
def test_allzero_source_never_becomes_vacuous_true_or_false(source,target):
    assert brute_force(source,target) is None
    result=api.search_unknown_proportionality2019(source,target)
    assert result['status']=='UNSUPPORTED' and result['certificate'] is None
    assert result['paper_proportionality'] is None and result['unknown_mapping_decided'] is False
    assert result['full_area_proportionality'] is None


def test_rank_two_source_to_allzero_target_is_not_unknown_or_unsupported():
    source={i:(i,i*i) for i in range(6)};target={100+i:(i,0) for i in range(6)}
    assert brute_force(source,target) is False
    result=certificate(source,target,False);chunks=result['certificate']['rejection_chunks']
    assert tuple(map(len,chunks))==(256,256,208)
    rows=[row for chunk in chunks for row in chunk]
    assert [row[0] for row in rows]==list(permutations(sorted(target)))
    assert all(independent_rejection(source,target,*row) for row in rows)
    wire=api.encode_unknown_proportionality2019(result['certificate']);restored=api.decode_unknown_proportionality2019(json.loads(json.dumps(wire,allow_nan=False)))
    assert api.assess_unknown_proportionality2019(source,target,restored)['status']=='VERIFIED'


def test_maximum_eight_points_have_complete_56_triple_rational_ledger_roundtrip():
    source={i:(F(i,3),F(i*i,7)) for i in range(8)};target={i:(2*x+y+F(1,5),x+3*y-F(2,11)) for i,(x,y) in source.items()}
    # Identity is an explicit independent witness; do not waste8! oracle work.
    assert mapping_predicate(source,target,dict(zip(source,target))) is True
    result=certificate(source,target);c=result['certificate']
    assert len(c['ledger'])==56 and c['constant']==F(1,5)
    restored=api.decode_unknown_proportionality2019(json.loads(json.dumps(api.encode_unknown_proportionality2019(c),allow_nan=False)))
    assert restored==c and type(restored['constant']) is F
    assert api.assess_unknown_proportionality2019(source,target,restored)['status']=='VERIFIED'


@pytest.mark.parametrize('mutation',['missing_ledger','zero_as_zero','zero_as_one','invert_constant','wrong_target_triple','wrong_area','missing_mapping','duplicate_target','bool_label','degeneracy','theorem','source','embedded_plane'])
def test_positive_certificate_adversaries_are_independently_invalid(mutation):
    c=deepcopy(certificate(A,B)['certificate'])
    if mutation=='missing_ledger':c['ledger']=c['ledger'][:-1]
    elif mutation in ('zero_as_zero','zero_as_one'):
        rows=list(c['ledger']);i=next(i for i,row in enumerate(rows) if row[2]==0);row=rows[i];rows[i]=row[:4]+(F(0 if mutation=='zero_as_zero' else 1),);c['ledger']=tuple(rows)
    elif mutation=='invert_constant':c['constant']=F(2)  # True constant1: change it.
    elif mutation=='wrong_target_triple':
        rows=list(c['ledger']);row=rows[0];rows[0]=(row[0],(0,1,3),*row[2:]);c['ledger']=tuple(rows)
    elif mutation=='wrong_area':
        rows=list(c['ledger']);row=rows[-1];rows[-1]=(row[0],row[1],row[2]+1,row[3],row[4]);c['ledger']=tuple(rows)
    elif mutation=='missing_mapping':c['mapping']=c['mapping'][:-1]
    elif mutation=='duplicate_target':c['mapping']=tuple((i,c['mapping'][0][1]) for i,_ in c['mapping'])
    elif mutation=='bool_label':c['mapping']=((True,c['mapping'][0][1]),)+c['mapping'][1:]
    elif mutation=='degeneracy':c['degeneracy_preserved']=True
    elif mutation=='theorem':c['theorem_domain']=True
    elif mutation=='source':c['source']='S-2019-CODES:59'
    else:c['source_code']['plane_domain']=not c['source_code']['plane_domain']
    assert api.assess_unknown_proportionality2019(A,B,c)['status']=='INVALID'


@pytest.mark.parametrize('mutation',['missing','duplicate','out_of_order','foreign_image','false_target_zero','equal_ratios','wrong_verdict'])
def test_negative_coverage_and_false_rejections_are_invalid(mutation):
    c=deepcopy(certificate(B,A,False)['certificate']);rows=list(c['rejection_chunks'][0]);image,proof=rows[0]
    if mutation=='missing':rows.pop()
    elif mutation=='duplicate':rows[-1]=rows[0]
    elif mutation=='out_of_order':rows[0],rows[1]=rows[1],rows[0]
    elif mutation=='foreign_image':rows[0]=((999,)+image[1:],proof)
    elif mutation=='false_target_zero':
        mapping=dict(zip(sorted(B),image));triple=next(t for t in combinations(sorted(B),3) if area(A,tuple(mapping[i] for i in t))>0);rows[0]=(image,('TARGET_ZERO',triple))
    elif mutation=='equal_ratios':
        mapping=dict(zip(sorted(B),image));triple=next(t for t in combinations(sorted(B),3) if area(A,tuple(mapping[i] for i in t))>0);rows[0]=(image,('RATIO_MISMATCH',triple,triple))
    else:c['verdict']='PROPORTIONAL'
    c['rejection_chunks']=(tuple(rows),)
    assert api.assess_unknown_proportionality2019(B,A,c)['status']=='INVALID'


@pytest.mark.parametrize('budget',[dict(max_work=0),dict(seconds=0)])
def test_search_and_independent_assessment_exhaustion_never_emit_false(budget):
    c=certificate(B,A,False)['certificate'];result=api.search_unknown_proportionality2019(B,A,**budget)
    assert result['status']=='UNKNOWN' and result['certificate'] is None and result['paper_proportionality'] is None
    assert result['unknown_mapping_decided'] is False and result['full_area_proportionality'] is None
    assessed=api.assess_unknown_proportionality2019(B,A,c,**budget)
    assert assessed['status']=='UNKNOWN' and assessed.get('paper_proportionality') is not False


@pytest.mark.parametrize('mutation',['schema','extra','missing','chunk_type','float','bool_constant','nan','zero_denominator','unreduced'])
def test_json_tampering_cannot_decode_and_independently_verify(mutation):
    wire=json.loads(json.dumps(api.encode_unknown_proportionality2019(certificate(A,B)['certificate']),allow_nan=False))
    if mutation=='schema':wire['schema']='ellipse-equivalence-2019-codec-v1'
    elif mutation=='extra':wire['unexpected']=1
    elif mutation=='missing':del wire['source_code']
    elif mutation=='chunk_type':wire['rejection_chunks']={}
    elif mutation=='float':wire['core']['constant']=1.0
    elif mutation=='bool_constant':wire['core']['constant']=True
    elif mutation=='nan':wire['core']['constant']=float('nan')
    elif mutation=='zero_denominator':wire['core']['constant']={'$exact':'rational','numerator':'1','denominator':'0'}
    else:wire['core']['constant']={'$exact':'rational','numerator':'2','denominator':'2'}
    try:restored=api.decode_unknown_proportionality2019(wire)
    except (ValueError,TypeError,KeyError,ArithmeticError):return
    assert api.assess_unknown_proportionality2019(A,B,restored)['status']=='INVALID'


@pytest.mark.parametrize('positive',[True,False])
def test_assessor_remains_independent_when_search_and_constructors_are_disabled(monkeypatch,positive):
    source,target=(A,B) if positive else (B,A);c=certificate(source,target,positive)['certificate']
    def forbidden(*args,**kwargs):raise AssertionError('constructor/candidate called during verification')
    monkeypatch.setattr(api,'search_unknown_proportionality2019',forbidden)
    monkeypatch.setattr(api,'_candidate',forbidden)
    monkeypatch.setattr(api.ec,'_build',forbidden)
    assert api.assess_unknown_proportionality2019(source,target,c)['status']=='VERIFIED'
