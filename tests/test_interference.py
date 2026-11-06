import numpy as np
from babel.interference import joint, conflict, information, association


def test_conflict_distinguishes_symbol_overlap_from_attribute_agreement():
    messages=np.array([[0,0,0],[0,0,0],[1,1,1],[1,1,1]])
    a=joint(messages,[1,1,2,2]); same=conflict(a,a)
    assert same['attribute_conflict']==0 and same['marginal_overlap']==1
    b=joint(messages,[2,2,1,1]); assert conflict(a,b)['attribute_conflict']==1
    assert conflict(a,b)['message_js_bits']==0
    assert information(a)['attribute_mi_bits']==1
    c=joint(np.array([[2,2,2]]*4),[1,1,2,2])
    assert conflict(a,c)['attribute_conflict']==0
    assert conflict(a,c)['marginal_overlap']==0


def test_null_information_and_degenerate_correlation_are_explicit():
    table=joint(np.zeros((4,3),int),[1,1,2,2])
    assert information(table)['attribute_mi_bits']==0
    result=association([1,1,1],[1,2,3],resamples=20)
    assert result['pearson_r'] is None and result['low'] is None
    assert result['invalid_bootstrap_resamples']==20
