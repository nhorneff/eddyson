"""Native Cartesian EllipSys v22 restart and mesh reader for Q plots."""
from contextlib import contextmanager
from pathlib import Path
import struct
import zipfile
import numpy as np
from reference_repos.eddyson.src.eddyson.flow.fields import compute_q

class records:
    """Checked little-endian Fortran sequential records, usable on ZIP streams."""
    def __init__(self, stream):
        self.stream = stream

    def read(self):
        marker = self.stream.read(4)
        if len(marker) != 4:
            raise ValueError('Unexpected end of Fortran record stream')
        size = struct.unpack('<i', marker)[0]
        if not 0 <= size <= 256 * 1024**2:
            raise ValueError('Unsupported record size/endianness (expected little-endian int32 markers)')
        payload = self.stream.read(size)
        if len(payload) != size or self.stream.read(4) != marker:
            raise ValueError('Truncated or mismatched Fortran record')
        return payload

    def integer(self):
        payload = self.read()
        if len(payload) != 4:
            raise ValueError('Expected a scalar INTEGER record')
        return struct.unpack('<i', payload)[0]

    def label(self):
        payload = self.read()
        if len(payload) != 20:
            raise ValueError('Expected a 20-byte named-record label')
        return payload.decode('ascii').strip()


@contextmanager
def open_restart(path, member='grid.RST.01'):
    path = Path(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            with archive.open(member) as stream:
                yield stream
    else:
        with path.open('rb') as stream:
            yield stream


def read_header(records):
    version = records.label()
    if not version.startswith('v22.') or records.label() != 'New Restart Version':
        raise ValueError(f'Unsupported restart format: {version!r}; expected v22 named records')
    return version


def read_mesh(path):
    """Read Basis3D flags then x/y/z records; retain only Cartesian edge axes.

    Each coordinate block has (bsize+3)^3 entries in Fortran order. Physical
    vertices occupy [1:bsize+2]; flags precede the three coordinate groups.
    """
    with Path(path).open('rb') as stream:
        records = records(stream)
        size, count = records.integer(), records.integer()
        if size < 2 or count < 1:
            raise ValueError('Invalid X3D block dimensions')
        shape = (size + 3,) * 3
        for _ in range(count):
            if len(records.read()) != np.prod(shape) * 4:
                raise ValueError('Unsupported X3D flag layout')
        blocks = [[None] * 3 for _ in range(count)]
        for world_axis in range(3):
            for block in range(count):
                payload = records.read()
                if len(payload) != np.prod(shape) * 8:
                    raise ValueError('Expected float64 X3D coordinates')
                xyz = np.frombuffer(payload, '<f8').reshape(shape, order='F')
                xyz = xyz[1:size+2, 1:size+2, 1:size+2]
                spans = [np.ptp(np.moveaxis(xyz, a, 0)[:, 0, 0]) for a in range(3)]
                local_axis = int(np.argmax(spans))
                line = np.moveaxis(xyz, local_axis, 0)[:, 0, 0].copy()
                view_shape = [1, 1, 1]
                view_shape[local_axis] = size + 1
                if not np.isfinite(xyz).all() or not np.allclose(xyz, line.reshape(view_shape), rtol=0, atol=1e-8):
                    raise ValueError('Only Cartesian X3D blocks are supported; curved mesh detected')
                if not (np.all(np.diff(line) > 0) or np.all(np.diff(line) < 0)):
                    raise ValueError('Non-monotonic X3D coordinate axis')
                blocks[block][world_axis] = (local_axis, line)
        if any(len({item[0] for item in block}) != 3 for block in blocks):
            raise ValueError('Degenerate X3D block axes')
    # Shared vertices in the binary mesh must match exactly.
    edges = [np.unique(np.concatenate([block[a][1] for block in blocks])) for a in range(3)]
    placements = []
    occupied = np.zeros(tuple(len(e)-1 for e in edges), dtype=bool)
    for block in blocks:
        slices = []
        for a, (_, line) in enumerate(block):
            indices = np.searchsorted(edges[a], np.sort(line))
            if not np.all(np.diff(indices) == 1):
                raise ValueError('Mesh blocks do not form a conforming Cartesian grid')
            slices.append(slice(indices[0], indices[-1]))
        slices = tuple(slices)
        if occupied[slices].any():
            raise ValueError('Overlapping mesh blocks')
        occupied[slices] = True
        placements.append(slices)
    if not occupied.all():
        raise ValueError('Mesh does not fill a rectangular Cartesian domain')
    return size, blocks, edges, placements


def load_velocity(restart, mesh, member='grid.RST.01'):
    size, blocks, edges, placements = read_mesh(mesh)
    shape = tuple(len(e)-1 for e in edges)
    velocity = np.empty(shape + (3,), dtype=np.float64)
    metadata = {}
    found = set()
    with open_restart(restart, member) as stream:
        records = records(stream)
        metadata['version'] = read_header(records)
        while len(found) < 3:
            name, dtype, mode = records.label(), records.label(), records.label()
            length = records.integer()
            if mode == 'STOP':
                raise ValueError(f'Restart is missing velocity components: {set("uvw") - found}')
            if mode not in ('BCAST', 'SCATTER'):
                raise ValueError(f'Unsupported restart distribution: {mode}')
            if mode == 'SCATTER' and 'nblock' not in metadata:
                raise ValueError('Missing nblock header')
            count = metadata['nblock'] if mode == 'SCATTER' else 1
            for b in range(count):
                payload = records.read()
                if name in ('bsize', 'nblock'):
                    if dtype != 'INTEGER' or len(payload) != 4:
                        raise ValueError(f'Invalid {name} header')
                    metadata[name] = struct.unpack('<i', payload)[0]
                    expected = size if name == 'bsize' else len(blocks)
                    if metadata[name] != expected:
                        raise ValueError(f'Restart {name}={metadata[name]} but mesh has {expected}; supply the matching grid.X3D')
                elif name == 'time':
                    metadata[name] = struct.unpack('<d', payload)[0]
                elif name == 'frame' and any(payload):
                    raise ValueError('Moving-frame restarts are not supported')
                elif name in ('u', 'v', 'w'):
                    if dtype != 'REAL' or mode != 'SCATTER' or length != (size+3)**3 or len(payload) != length*8:
                        raise ValueError(f'Unsupported {name} velocity layout')
                    local = np.frombuffer(payload, '<f8').reshape((size+3,)*3, order='F')
                    # Index 0 and size+1 are halos; size+2 is unused padding.
                    interior = local[1:size+1, 1:size+1, 1:size+1]
                    interior = interior.transpose([item[0] for item in blocks[b]])
                    flips = tuple(slice(None, None, -1 if line[-1] < line[0] else 1) for _, line in blocks[b])
                    velocity[placements[b] + ('uvw'.index(name),)] = interior[flips]
            if name in ('u', 'v', 'w'):
                found.add(name)
                print(f'Loaded {name}: {count} blocks', flush=True)
    if not np.isfinite(velocity).all():
        raise ValueError('Non-finite velocity values')
    centers = [(e[:-1]+e[1:])/2 for e in edges]
    return centers, velocity, metadata




def extract_surface(centers, velocity, iso_value):
    import pyvista as pv
    q = compute_q(centers, velocity)
    print(f'Q range: {q.min():.6g} to {q.max():.6g} 1/s²', flush=True)
    if not q.min() < iso_value < q.max():
        raise ValueError(f'Q={iso_value:g} is outside the computed range; adjust iso_value')
    field = pv.RectilinearGrid(*centers)
    field.point_data['qcriterion'] = q.ravel(order='F')
    field.point_data['velocity_magnitude'] = np.linalg.norm(velocity, axis=-1).ravel(order='F')
    surface = field.contour([iso_value], scalars='qcriterion')
    if not surface.n_cells:
        raise ValueError('The requested Q isosurface is empty')
    return surface




def iter_plot3d_velocity(directory):
    """Read EllipSys float32 multiblock PLOT3D coordinates and velocity.

    Yield one native curvilinear block at a time to limit memory use.
    grid.nam supplies the component order in the function file.
    """
    import pyvista as pv
    directory = Path(directory)
    names = [line.split(';')[0].strip() for line in
             (directory / 'grid.nam').read_text().splitlines() if line.strip()]
    components = [names.index(f'{axis}-velocity') for axis in 'uvw']
    with (directory / 'grid.xyz').open('rb') as xyz, (directory / 'grid.f').open('rb') as functions:
        mesh, fields = records(xyz), records(functions)
        count = mesh.integer()
        if count < 1 or fields.integer() != count:
            raise ValueError('PLOT3D mesh and function block counts must match')
        dimensions = np.frombuffer(mesh.read(), '<i4').reshape(count, 3)
        field_dimensions = np.frombuffer(fields.read(), '<i4').reshape(count, 4)
        if (not np.array_equal(dimensions, field_dimensions[:, :3])
                or np.any(dimensions < 2) or np.any(field_dimensions[:, 3] != len(names))):
            raise ValueError('PLOT3D dimensions or grid.nam variable count do not match')
        for index, shape in enumerate(dimensions):
            size = int(np.prod(shape))
            points = np.frombuffer(mesh.read(), '<f4').reshape(3, size).T.copy()
            values = np.frombuffer(fields.read(), '<f4').reshape(len(names), size)
            velocity = values[components].T.copy()
            if not np.isfinite(points).all() or not np.isfinite(velocity).all():
                raise ValueError(f'Non-finite PLOT3D coordinates/velocity in block {index}')
            field = pv.StructuredGrid()
            field.points = points
            field.dimensions = shape
            field['velocity'] = velocity
            field['velocity_magnitude'] = np.linalg.norm(velocity, axis=1)
            yield field
            if (index + 1) % 100 == 0:
                print(f'EL3D-BR: {index + 1}/{count} blocks', flush=True)
        if xyz.read(1) or functions.read(1):
            raise ValueError('Unexpected trailing PLOT3D records')


def extract_plot3d_surface(directory, iso_value):
    """Compute native-block Q; block edges use one-sided derivatives."""
    import pyvista as pv
    surfaces = []
    for field in iter_plot3d_velocity(directory):
        field = field.compute_derivative(scalars='velocity', gradient=False,
                                         qcriterion='qcriterion')
        surface = field.contour([iso_value], scalars='qcriterion')
        if surface.n_cells:
            surfaces.append(surface)
    if not surfaces:
        raise ValueError(f'EL3D-BR Q={iso_value:g} isosurface is empty')
    return pv.merge(surfaces, merge_points=True)


def sample_plot3d_velocity(directory, points):
    """Sample native-coordinate points inside blocks; leave missing samples NaN."""
    import pyvista as pv
    points = np.asarray(points, dtype=float)
    velocity = np.full((len(points), 3), np.nan)
    for field in iter_plot3d_velocity(directory):
        bounds = np.asarray(field.bounds).reshape(3, 2)
        inside = np.all((points >= bounds[:, 0]) & (points <= bounds[:, 1]), axis=1)
        indices = np.flatnonzero(inside & ~np.isfinite(velocity).all(axis=1))
        if not indices.size:
            continue
        sampled = pv.PolyData(points[indices]).sample(field, pass_point_data=False,
                                                     pass_cell_data=False)
        values = np.asarray(sampled['velocity'])
        valid = sampled['vtkValidPointMask'].astype(bool) & np.isfinite(values).all(axis=1)
        velocity[indices[valid]] = values[valid]
    return velocity
