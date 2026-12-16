import numpy as np
import pytest
from wetb.gtsdf import gtsdf
from reference_repos.eddyson.src.eddyson.io.hawc2 import load_radial_moment_snapshot


@pytest.mark.parametrize('extension', ['.hdf5', '.sel'])
def test_radial_moment_snapshot(extension, tmp_path):
    # Out-of-order stations and interleaved forces verify sorting and selection.
    descriptions = [f'{component} radial_moment_r={r}' for r in (10, 0)
                    for component in ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')]
    units = ['kN', 'kN', 'kN', 'kNm', 'kNm', 'kNm'] * 2
    values = np.arange(24, dtype=float).reshape(2, 12) * 1000
    path = tmp_path / ('moments' + extension)
    if extension == '.hdf5':
        gtsdf.save(str(path), values, time=np.array([0., 1.]),
                   attribute_names=descriptions, attribute_units=units,
                   attribute_descriptions=descriptions)
    else:
        header = ['HAWC2 test output', '', '', '', '', '', '', '', '2 13 1 ASCII', '', '', '']
        channels = ['    1 ' + 'Time'.ljust(31) + 's'.ljust(11) + 'Time']
        channels += [f'{i + 2:5d} ' + 'channel'.ljust(31) + u.ljust(11) + d
                     for i, (u, d) in enumerate(zip(units, descriptions))]
        path.write_text('\n'.join(header + channels) + '\n')
        np.savetxt(path.with_suffix('.dat'), np.column_stack(([0., 1.], values)))
    radius, moments = load_radial_moment_snapshot(path)
    np.testing.assert_array_equal(radius, [0, 10])
    np.testing.assert_allclose(moments, [[21, 22, 23], [15, 16, 17]], atol=.001)


def test_missing_sensors(tmp_path):
    path = tmp_path / 'missing.sel'
    path.write_text('1 Time s Time\n')
    with pytest.raises(ValueError, match='missing spanwise moment sensors'):
        load_radial_moment_snapshot(path)


def test_optional_missing_does_not_hide_incomplete_sensors(tmp_path):
    path = tmp_path / 'missing.sel'
    path.write_text('1 Time s Time\n')
    assert load_radial_moment_snapshot(path, allow_missing=True) is None
    path.write_text('2 Mx kNm radial_moment_r=0\n')
    with pytest.raises(ValueError, match='missing spanwise moment sensors'):
        load_radial_moment_snapshot(path, allow_missing=True)
