import numpy as np
import pytest
from inference import sample, preprocess, predict, load_model, LABELS

@pytest.mark.parametrize('label',LABELS)
def test_prediction(label):
    p=predict(load_model(),sample(label,12345)); assert max(p,key=p.get)==label; assert sum(p.values())==pytest.approx(1)

def test_repeatability(): assert np.array_equal(sample('Circle',1),sample('Circle',1))
@pytest.mark.parametrize('a',[np.zeros((32,32)),np.zeros((12,12),dtype=np.uint8)])
def test_invalid(a):
    with pytest.raises(ValueError): preprocess(a)

def test_invalid_seed():
    with pytest.raises(ValueError): sample('Circle',-1)
