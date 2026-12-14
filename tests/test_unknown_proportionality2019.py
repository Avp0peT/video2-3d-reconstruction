"""Exact directional unknown correspondence; no ellipse-domain expansion."""
from fractions import Fraction as F
import copy,json
import pytest
from kozlov_lab.coding import unknown_proportionality2019 as u
from kozlov_lab.registration.fixed_orientation import _Budget

A={-4:(0,0),2:(1,0),8:(0,1),19:(1,1)}
B={5:(3,4),7:(5,4),11:(3,7),21:(5,7)}

def test_positive_complete_ledger_and_independent_verify(monkeypatch):
 r=u.search_unknown_proportionality2019(A,B);assert r['status']=='PROPORTIONAL' and r['paper_proportionality'] is True and r['unknown_mapping_decided']
 c=r['certificate'];assert len(c['ledger'])==4 and c['constant']==F(1,6)
 monkeypatch.setattr(u,'_candidate',lambda *a:pytest.fail('constructor used by verifier'))
 monkeypatch.setattr(u.ec,'_build',lambda *a:pytest.fail('environment builder used by verifier'))
 assert u.assess_unknown_proportionality2019(A,B,c)['status']=='VERIFIED'

def test_negative_exhaustive_and_no_universal_degeneracy_claim():
 target={0:(0,0),1:(2,0),2:(0,1),3:(3,2)}
 r=u.search_unknown_proportionality2019(A,target);assert r['status']=='NOT_PROPORTIONAL' and r['paper_proportionality'] is False
 c=r['certificate'];assert sum(map(len,c['rejection_chunks']))==24 and c['degeneracy_preserved'] is None
 assert u.assess_unknown_proportionality2019(A,target,c)['status']=='VERIFIED'

@pytest.mark.parametrize('source',[{0:(0,0)},{0:(0,0),1:(1,0)},{0:(0,0),1:(1,0),2:(2,0)}])
def test_rankzero_rankone_source_not_vacuously_true(source):
 r=u.search_unknown_proportionality2019(source,A);assert r['status']=='UNSUPPORTED' and r['certificate'] is None and r['paper_proportionality'] is None

def test_ranktwo_to_allzero_target_is_proved_negative():
 a={0:(0,0),1:(1,0),2:(0,1)};b={0:(0,0),1:(1,0),2:(2,0)}
 r=u.search_unknown_proportionality2019(a,b);assert r['status']=='NOT_PROPORTIONAL'
 assert all(row[1][0]=='TARGET_ZERO' for c in r['certificate']['rejection_chunks'] for row in c)
 assert u.assess_unknown_proportionality2019(a,b,r['certificate'])['status']=='VERIFIED'

def test_local_collinear_and_independent_namespaces_codec():
 a={0:(0,0),1:(1,0),2:(2,0),3:(0,1)};b={0:(0,0),1:(2,0),2:(4,0),3:(0,3)}
 r=u.search_unknown_proportionality2019(a,b);assert r['status']=='PROPORTIONAL'
 c=r['certificate'];assert any(x[-1]=='NOT_QUANTIFIED' for x in c['ledger'])
 restored=u.decode_unknown_proportionality2019(json.loads(json.dumps(u.encode_unknown_proportionality2019(c))))
 assert u.ec._same(c,restored) and u.assess_unknown_proportionality2019(a,b,restored)['status']=='VERIFIED'

@pytest.mark.parametrize('change',['zero','ledger','constant','mapping','domain'])
def test_positive_tampering_rejected(change):
 c=copy.deepcopy(u.search_unknown_proportionality2019(A,B)['certificate'])
 if change=='zero':c['source_code']['zero_denominators']=('fake',)
 elif change=='ledger':c['ledger']=c['ledger'][:-1]
 elif change=='constant':c['constant']=F(1)
 elif change=='mapping':c['mapping']=c['mapping'][:-1]
 else:c['theorem_domain']=not c['theorem_domain']
 assert u.assess_unknown_proportionality2019(A,B,c)['status']=='INVALID'

@pytest.mark.parametrize('change',['missing','repeat','falseproof'])
def test_negative_coverage_and_refutation_tampering(change):
 b={0:(0,0),1:(1,0),2:(2,0)};a={0:(0,0),1:(1,0),2:(0,1)};c=copy.deepcopy(u.search_unknown_proportionality2019(a,b)['certificate']);rows=list(c['rejection_chunks'][0])
 if change=='missing':rows.pop()
 elif change=='repeat':rows[1]=rows[0]
 else:rows[0]=(rows[0][0],('RATIO_MISMATCH',(0,1,2),(0,1,2)))
 c['rejection_chunks']=(tuple(rows),)
 assert u.assess_unknown_proportionality2019(a,b,c)['status']=='INVALID'

def test_shared_budget_reports_call_delta_and_unknown_never_false():
 shared=_Budget(2000000,30);first=u.search_unknown_proportionality2019(A,B,_budget=shared);before=shared.used
 checked=u.assess_unknown_proportionality2019(A,B,first['certificate'],_budget=shared)
 assert checked['work_used']==shared.used-before and checked['status']=='VERIFIED'
 exhausted=u.search_unknown_proportionality2019(A,B,max_work=0);assert exhausted['status']=='UNKNOWN' and exhausted['certificate'] is None and exhausted['paper_proportionality'] is None
 assert u.assess_unknown_proportionality2019(A,B,first['certificate'],max_work=0)['status']=='UNKNOWN'

@pytest.mark.parametrize('bad',[True,1.,float('nan')])
def test_nonexact_coordinate_rejected(bad):
 a=dict(A);a[-4]=(bad,0);assert u.search_unknown_proportionality2019(a,B)['status']=='UNSUPPORTED'

def test_duplicate_coordinates_and_unequal_cardinality():
 a=dict(A);a[99]=a[-4];assert u.search_unknown_proportionality2019(a,B)['status']=='UNSUPPORTED'
 r=u.search_unknown_proportionality2019(A,{0:(0,0)});assert r['status']=='NOT_PROPORTIONAL' and r['certificate']['rejection_chunks']==()

def test_n8_complete_environment_codec_chunks_without_generic_tree_overflow():
 a={i:(i,i*i) for i in range(8)};r=u.search_unknown_proportionality2019(a,a)
 assert r['status']=='PROPORTIONAL'
 encoded=u.encode_unknown_proportionality2019(r['certificate']);restored=u.decode_unknown_proportionality2019(json.loads(json.dumps(encoded)))
 assert u.assess_unknown_proportionality2019(a,a,restored)['status']=='VERIFIED'
 encoded['schema']='wrong'
 with pytest.raises(ValueError):u.decode_unknown_proportionality2019(encoded)
