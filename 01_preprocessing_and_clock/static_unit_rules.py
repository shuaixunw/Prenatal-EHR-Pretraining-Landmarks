"""Fixed field-dictionary units for anthropometry; no magnitude-based inference."""
import re
import numpy as np
def measure(raw,kind):
    text=str(raw).strip().lower().replace(' ','')
    m=re.fullmatch(r'([+-]?\d+(?:\.\d+)?)([a-z\u4e00-\u9fff]*)',text)
    if not m:return np.nan
    value=float(m[1]);unit=m[2]
    if kind=='height':
        factors={'':1,'cm':1,'厘米':1,'公分':1,'m':100,'米':100,'mm':.1,'毫米':.1};lo,hi=100,250
    else:
        factors={'':1,'kg':1,'千克':1,'公斤':1,'斤':.5,'市斤':.5,'g':.001,'克':.001};lo,hi=20,300
    if unit not in factors:return np.nan
    result=value*factors[unit]
    return result if lo<=result<=hi else np.nan
assert np.isnan(measure('1.65','height'))
assert measure('1.65m','height')==165
assert measure('165','height')==165
