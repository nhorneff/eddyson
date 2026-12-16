"""Explicit native HAWC2 history files retain their physical channel metadata."""
import numpy as np
from wetb.gtsdf import gtsdf
from reference_repos.eddyson.src.eddyson.io.hawc2 import load_hawc2_history


def test_explicit_hdf5_history(tmp_path):
    path=tmp_path/'loads.hdf5'
    time=np.arange(5,dtype=float)*.02
    values=np.column_stack([np.arange(5),np.arange(5)**2]).astype(float)
    gtsdf.save(str(path),values,time=time,attribute_names=['root','tip'],
        attribute_units=['kNm','m'],attribute_descriptions=['root moment','tip deflection'])
    actual_time,actual_values,info=load_hawc2_history(path)
    np.testing.assert_allclose(actual_time,time)
    np.testing.assert_allclose(actual_values,values,rtol=1e-3,atol=1e-3)
    assert list(info['attribute_units'])==['kNm','m']
    assert list(info['attribute_descriptions'])==['root moment','tip deflection']
