"""Bounded unknown-bijection search for the directional S-2019 p58 predicate.

Source zero-area triples are not quantified. This is neither symmetric code
 equivalence nor an affine solver. Allzero source has no predicate evidence.
"""
from fractions import Fraction as F
from itertools import combinations,permutations
import math
from . import environment_code as ec
from ..registration.fixed_orientation import _Budget,_Exhausted,_fraction
from ..kozlov2025.exact_center import encode_exact,decode_exact

SCHEMA='unknown-proportionality-2019-v1'
CODEC_SCHEMA='unknown-proportionality-2019-codec-v1'
SOURCE='S-2019-CODES:58'
FIELDS={'schema','source','source_code','target_code','verdict','mapping','ledger','constant','rejection_chunks','theorem_domain','degeneracy_preserved'}

def _get_budget(shared,work,seconds):
 if shared is not None and not isinstance(shared,_Budget):raise ValueError('shared budget required')
 return shared if shared is not None else _Budget(work,seconds)
def _tree(v,b,depth=0):
 b.spend()
 if depth>24:raise ValueError('certificate depth bound')
 if v is None or type(v) is bool:return
 if type(v) in (int,F):_fraction(v,16384)
 elif type(v) is str:
  if len(v)>5000:raise ValueError('string bound')
 elif type(v) in (dict,tuple,list):
  if len(v)>4096:raise ValueError('container bound')
  if type(v) is dict:
   for k,x in v.items():
    if type(k) is not str:raise ValueError('string fields required')
    _tree(k,b,depth+1);_tree(x,b,depth+1)
  else:
   for x in v:_tree(x,b,depth+1)
 else:raise ValueError('exact tree required')
def _area(coords,t):
 a,c,d=(coords[i] for i in t);return abs((c[0]-a[0])*(d[1]-a[1])-(c[1]-a[1])*(d[0]-a[0]))
def _expanded(coords,t):
 (ax,ay),(bx,by),(cx,cy)=(coords[i] for i in t)
 return abs(ax*by+bx*cy+cx*ay-ay*bx-by*cx-cy*ax)
def _inputs(a,b,budget):
 left,right=ec._points(a),ec._points(b);budget.spend(len(left)+len(right))
 if not any(_expanded(dict(left),t)>0 for t in combinations(dict(left),3)):raise ValueError('source has no nonzero area triple; predicate unsupported')
 return left,right

def _candidate(a,b,mapping,budget):
 rows=[];anchor=None;preserved=True
 for t in combinations(a,3):
  budget.spend(20);u=tuple(sorted(mapping[i] for i in t));sa,ta=_area(a,t),_area(b,u);preserved &= ((sa==0)==(ta==0))
  row=(t,u,sa,ta,'NOT_QUANTIFIED' if not sa else ('UNDEFINED' if not ta else sa/ta));rows.append(row)
  if sa:
   if not ta:return None,('TARGET_ZERO',t),None,None
   if anchor is None:anchor=row
   elif row[4]!=anchor[4]:return None,('RATIO_MISMATCH',anchor[0],t),None,None
 return tuple(rows),None,anchor[4],bool(preserved)

def _summary(c):
 positive=c['verdict']=='PROPORTIONAL'
 return dict(paper_proportionality=positive,theorem_domain=c['theorem_domain'],theorem_conclusion=('AFFINE_EQUIVALENT' if positive else 'NOT_AFFINE_EQUIVALENT') if c['theorem_domain'] else 'NOT_APPLICABLE',unknown_mapping_decided=True,degeneracy_preserved=c['degeneracy_preserved'],full_area_proportionality=c['degeneracy_preserved'] if positive else None,affine_matrix_constructed=False)

def _verify(a,b,c,budget):
 _tree(c,budget)
 if type(c) is not dict or set(c)!=FIELDS or c['schema']!=SCHEMA or c['source']!=SOURCE:raise ValueError('certificate fields/schema/source')
 for pts,key in ((a,'source_code'),(b,'target_code')):ec._verify(pts,c[key],budget,False)
 domain=c['source_code']['plane_domain'] and c['target_code']['plane_domain']
 if type(c['theorem_domain']) is not bool or c['theorem_domain']!=domain:raise ValueError('theorem domain')
 ac,bc=dict(a),dict(b);labels=tuple(ac);targets=tuple(bc)
 if c['verdict']=='PROPORTIONAL':
  pairs=c['mapping']
  if type(pairs) is not tuple or any(type(x) is not tuple or len(x)!=2 for x in pairs):raise ValueError('mapping rows')
  for i,j in pairs:ec._label(i);ec._label(j)
  mapping=dict(pairs)
  if len(a)!=len(b) or len(pairs)!=len(mapping) or tuple(sorted(mapping.items()))!=pairs or set(mapping)!=set(ac) or set(mapping.values())!=set(bc):raise ValueError('complete bijection')
  if c['rejection_chunks']!=():raise ValueError('positive cannot claim exhaustion')
  triples=tuple(combinations(labels,3));ledger=c['ledger']
  if type(ledger) is not tuple or len(ledger)!=len(triples):raise ValueError('complete ledger')
  constant=None;preserved=True
  for t,row in zip(triples,ledger):
   budget.spend(30);u=tuple(sorted(mapping[i] for i in t));sa,ta=_expanded(ac,t),_expanded(bc,u);preserved &= ((sa==0)==(ta==0))
   if not sa:ratio='NOT_QUANTIFIED'
   else:
    if not ta:raise ValueError('positive has zero denominator')
    ratio=sa/ta
    if constant is None:constant=ratio
    if ratio!=constant:raise ValueError('nonconstant positive ratio')
   if not ec._same(row,(t,u,sa,ta,ratio)):raise ValueError('ledger exact identity')
  if not ec._same(c['constant'],constant) or type(c['degeneracy_preserved']) is not bool or c['degeneracy_preserved']!=preserved:raise ValueError('constant/degeneracy witness')
 elif c['verdict']=='NOT_PROPORTIONAL':
  if c['mapping']!=() or c['ledger']!=() or c['constant'] is not None or c['degeneracy_preserved'] is not None:raise ValueError('negative witness fields')
  chunks=c['rejection_chunks']
  if type(chunks) is not tuple or len(chunks)>158 or any(type(x) is not tuple or not 1<=len(x)<=256 for x in chunks):raise ValueError('rejection chunks')
  total=sum(len(x) for x in chunks);expected=math.factorial(len(a)) if len(a)==len(b) else 0
  if total!=expected:raise ValueError('complete permutation coverage')
  rows=(r for chunk in chunks for r in chunk)
  for row,image in zip(rows,permutations(targets) if len(a)==len(b) else ()):
   budget.spend(30)
   if type(row) is not tuple or len(row)!=2 or not ec._same(row[0],image):raise ValueError('permutation order/coverage')
   mapping=dict(zip(labels,image));proof=row[1]
   if type(proof) is not tuple or not proof:raise ValueError('rejection proof')
   def areas(t):
    if type(t) is not tuple or len(t)!=3:raise ValueError('source triple proof')
    for i in t:ec._label(i)
    if t not in tuple(combinations(labels,3)):raise ValueError('source triple proof')
    return _expanded(ac,t),_expanded(bc,tuple(sorted(mapping[i] for i in t)))
   if len(proof)==2 and proof[0]=='TARGET_ZERO':
    sa,ta=areas(proof[1])
    if not sa or ta:raise ValueError('false zero-denominator rejection')
   elif len(proof)==3 and proof[0]=='RATIO_MISMATCH':
    sa,ta=areas(proof[1]);sb,tb=areas(proof[2])
    if not all((sa,ta,sb,tb)) or sa*tb==sb*ta:raise ValueError('false unequal-ratio rejection')
   else:raise ValueError('rejection reason')
 else:raise ValueError('verdict')
 return c

def search_unknown_proportionality2019(a,b,*,max_work=2000000,seconds=30,_budget=None):
 budget=None;start=0
 try:
  budget=_get_budget(_budget,max_work,seconds);start=budget.used;budget.spend();left,right=_inputs(a,b,budget)
  lc,rc=ec._build(left,budget),ec._build(right,budget)
  c=dict(schema=SCHEMA,source=SOURCE,source_code=lc,target_code=rc,verdict='NOT_PROPORTIONAL',mapping=(),ledger=(),constant=None,rejection_chunks=(),theorem_domain=lc['plane_domain'] and rc['plane_domain'],degeneracy_preserved=None)
  rejects=[]
  if len(left)==len(right):
   for image in permutations(dict(right)):
    budget.spend();mapping=dict(zip(dict(left),image));ledger,proof,constant,preserved=_candidate(dict(left),dict(right),mapping,budget)
    if proof is None:
     c.update(verdict='PROPORTIONAL',mapping=tuple(sorted(mapping.items())),ledger=ledger,constant=constant,degeneracy_preserved=preserved);break
    rejects.append((image,proof))
   else:c['rejection_chunks']=tuple(tuple(rejects[i:i+256]) for i in range(0,len(rejects),256))
  _verify(left,right,c,budget)
  return dict(status=c['verdict'],certificate=c,work_used=budget.used-start,**_summary(c))
 except _Exhausted as exc:return dict(status='UNKNOWN',reason=str(exc),certificate=None,work_used=budget.used-start,paper_proportionality=None,theorem_domain=None,theorem_conclusion='NOT_DECIDED',unknown_mapping_decided=False,degeneracy_preserved=None,full_area_proportionality=None)
 except (ValueError,TypeError,KeyError,ArithmeticError) as exc:return dict(status='UNSUPPORTED',reason=str(exc),certificate=None,work_used=budget.used-start if budget else 0,paper_proportionality=None,theorem_domain=None,theorem_conclusion='NOT_DECIDED',unknown_mapping_decided=False,degeneracy_preserved=None,full_area_proportionality=None)

def assess_unknown_proportionality2019(a,b,certificate,*,max_work=2000000,seconds=30,_budget=None):
 budget=None;start=0
 try:
  budget=_get_budget(_budget,max_work,seconds);start=budget.used;budget.spend();left,right=_inputs(a,b,budget);c=_verify(left,right,certificate,budget)
  return dict(status='VERIFIED',verdict=c['verdict'],work_used=budget.used-start,**_summary(c))
 except _Exhausted as exc:return dict(status='UNKNOWN',reason=str(exc),work_used=budget.used-start)
 except (ValueError,TypeError,KeyError,ArithmeticError) as exc:return dict(status='INVALID',reason=str(exc),work_used=budget.used-start if budget else 0)

def _structure(c,budget):
 _tree(c,budget)
 if type(c) is not dict or set(c)!=FIELDS or c['schema']!=SCHEMA or c['source']!=SOURCE:raise ValueError('codec fields/schema')
 if type(c['rejection_chunks']) is not tuple or len(c['rejection_chunks'])>158 or any(type(x) is not tuple or not 1<=len(x)<=256 for x in c['rejection_chunks']):raise ValueError('bounded rejection chunks')

def encode_unknown_proportionality2019(certificate,*,max_work=2000000,seconds=30,_budget=None):
 budget=_get_budget(_budget,max_work,seconds);_structure(certificate,budget)
 core={k:v for k,v in certificate.items() if k not in ('rejection_chunks','source_code','target_code')};result=dict(schema=CODEC_SCHEMA,core=encode_exact(core),source_code=encode_exact(certificate['source_code']),target_code=encode_exact(certificate['target_code']),rejection_chunks=[])
 for chunk in certificate['rejection_chunks']:budget.spend();result['rejection_chunks'].append(encode_exact(chunk))
 budget.spend(0)
 return result

def decode_unknown_proportionality2019(envelope,*,max_work=2000000,seconds=30,_budget=None):
 budget=_get_budget(_budget,max_work,seconds);_tree(envelope,budget)
 if type(envelope) is not dict or set(envelope)!={'schema','core','source_code','target_code','rejection_chunks'} or envelope['schema']!=CODEC_SCHEMA or type(envelope['rejection_chunks']) is not list or len(envelope['rejection_chunks'])>158:raise ValueError('codec envelope')
 core=decode_exact(envelope['core'])
 if type(core) is not dict or any(k in core for k in ('rejection_chunks','source_code','target_code')):raise ValueError('codec core')
 core['source_code']=decode_exact(envelope['source_code']);core['target_code']=decode_exact(envelope['target_code'])
 chunks=[]
 for chunk in envelope['rejection_chunks']:budget.spend();chunks.append(decode_exact(chunk))
 core['rejection_chunks']=tuple(chunks);_structure(core,budget);return core
