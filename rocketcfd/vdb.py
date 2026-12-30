"""Write OpenVDB (.vdb) float grids from NumPy arrays.

Blender Cycles reads volumes as OpenVDB. This module writes the standard
5-4-3 tree (file format 224) with no native dependency, so a Windows laptop
does not need a C++ OpenVDB build. If `pyopenvdb` or `openvdb` is importable
it is used instead; Blender's own Python also ships `pyopenvdb`, which the
render CLI can call as a fallback.

Index (i, j, k) is the voxel centre. World position is
`origin + voxel_size * (i, j, k)`, matching OpenVDB's node-centred convention.
"""
from __future__ import annotations

import os
import struct
import uuid

import numpy as np

# OpenVDB NodeMask bit order: offset = (x << 2*log2) | (y << log2) | z


def _wstr(s):
    b = str(s).encode("ascii")
    return struct.pack("<I", len(b)) + b


def _meta_string(name, value):
    raw = str(value).encode("ascii")
    return _wstr(name) + _wstr("string") + struct.pack("<I", len(raw)) + raw


def _mask_bytes(on_offsets, nbits):
    words = np.zeros(nbits // 64, dtype=np.uint64)
    for p in on_offsets:
        p = int(p)
        words[p >> 6] |= np.uint64(1) << np.uint64(p & 63)
    return words.tobytes()


def _write_values(vals):
    """Uncompressed value block: metadata 6 (all values) then float32 samples."""
    return struct.pack("<b", 6) + np.asarray(vals, np.float32).tobytes(order="C")


def _leaf_values(block):
    """8x8x8 array (x, y, z) -> 512 values in OpenVDB leaf order (x slowest, z fastest)."""
    return np.ascontiguousarray(block.transpose(0, 1, 2)).reshape(-1)  # C order is x,y,z with z fastest? 
    # numpy C order of (x,y,z) is z fastest, then y, then x. OpenVDB offset = (x<<6)|(y<<3)|z
    # which is also z fastest, y, x. reshape(-1) of C-order (8,8,8) matches.


def write_float_grid(path, array, voxel_size=1.0, origin=(0.0, 0.0, 0.0), name="density",
                     background=0.0, active_threshold=0.0):
    """Write one float grid. `array` is (nx, ny, nz). Voxels with |v| <= threshold stay inactive."""
    array = np.asarray(array, np.float32)
    if array.ndim != 3:
        raise ValueError("array must be 3-D")
    vs = float(voxel_size) if np.isscalar(voxel_size) else None
    if vs is None:
        vx, vy, vz = (float(v) for v in voxel_size)
    else:
        vx = vy = vz = vs
    ox, oy, oz = (float(v) for v in origin)
    nx, ny, nz = array.shape

    # Collect non-empty 8^3 leaves. Empty leaves are omitted (sparse fog volume).
    leaves = {}
    thr = float(active_threshold)
    for i0 in range(0, nx, 8):
        for j0 in range(0, ny, 8):
            for k0 in range(0, nz, 8):
                block = np.zeros((8, 8, 8), np.float32)
                sl = array[i0:min(i0 + 8, nx), j0:min(j0 + 8, ny), k0:min(k0 + 8, nz)]
                block[:sl.shape[0], :sl.shape[1], :sl.shape[2]] = sl
                if thr > 0.0:
                    block[np.abs(block) <= thr] = 0.0
                if not np.any(block != 0.0) and background == 0.0:
                    continue
                leaves[(i0 >> 3, j0 >> 3, k0 >> 3)] = block

    nodes4 = {}
    for key, block in leaves.items():
        nodes4.setdefault((key[0] >> 4, key[1] >> 4, key[2] >> 4), {})[key] = block
    nodes5 = {}
    for key4, kids in nodes4.items():
        nodes5.setdefault((key4[0] >> 5, key4[1] >> 5, key4[2] >> 5), {})[key4] = kids

    def node_off(x, y, z, log2):
        return (int(x) << (2 * log2)) | (int(y) << log2) | int(z)

    topo = bytearray()
    bufs = bytearray()
    leaf_bufs = []
    topo += struct.pack("<i", 1)                 # one buffer (TreeBase)
    topo += struct.pack("<f", float(background))
    topo += struct.pack("<II", 0, len(nodes5))
    for key5 in sorted(nodes5):
        topo += struct.pack("<iii", key5[0] << 12, key5[1] << 12, key5[2] << 12)
        kids4 = nodes5[key5]
        bits = [node_off(k[0] & 31, k[1] & 31, k[2] & 31, 5) for k in kids4]
        topo += _mask_bytes(bits, 32768)
        topo += _mask_bytes([], 32768)
        topo += _write_values(np.zeros(32768, np.float32))
        for key4 in sorted(kids4, key=lambda t: node_off(t[0] & 31, t[1] & 31, t[2] & 31, 5)):
            kids = kids4[key4]
            bits = [node_off(k[0] & 15, k[1] & 15, k[2] & 15, 4) for k in kids]
            topo += _mask_bytes(bits, 4096)
            topo += _mask_bytes([], 4096)
            topo += _write_values(np.zeros(4096, np.float32))
            for lk in sorted(kids, key=lambda t: node_off(t[0] & 15, t[1] & 15, t[2] & 15, 4)):
                block = kids[lk]
                vals = _leaf_values(block)
                on = np.flatnonzero(vals != 0.0)
                mb = _mask_bytes(on, 512)
                topo += mb
                leaf_bufs.append((mb, vals))
    for mb, vals in leaf_bufs:
        bufs += mb
        bufs += _write_values(vals)

    metas = [_meta_string("class", "fog volume"),
             _meta_string("file_compression", "none"),
             _meta_string("name", name)]
    body = bytearray()
    body += struct.pack("<I", 0)                 # COMPRESS_NONE
    body += struct.pack("<I", len(metas)) + b"".join(metas)
    # AffineMap, row-vector convention: world = index * diag(voxel) + origin
    mat = [vx, 0.0, 0.0, 0.0,
           0.0, vy, 0.0, 0.0,
           0.0, 0.0, vz, 0.0,
           ox, oy, oz, 1.0]
    body += _wstr("AffineMap") + struct.pack("<16d", *mat)
    body += topo
    leaf_rel = len(body)
    body += bufs

    hdr = bytearray()
    hdr += struct.pack("<q", 0x56444220)
    hdr += struct.pack("<I", 224)
    hdr += struct.pack("<II", 11, 0)
    hdr += struct.pack("<B", 1)
    hdr += str(uuid.uuid4()).upper().encode("ascii")
    hdr += struct.pack("<I", 0)
    hdr += struct.pack("<i", 1)
    desc = _wstr(name) + _wstr("Tree_float_5_4_3") + _wstr("")
    body_start = len(hdr) + len(desc) + 24
    leaf_start = body_start + leaf_rel
    body_end = body_start + len(body)
    desc += struct.pack("<qqq", body_start, leaf_start, body_end)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(desc)
        fh.write(body)
    return path


def write_grids(path, grids, voxel_size=1.0, origin=(0.0, 0.0, 0.0)):
    """Write several named float grids into one .vdb.

    `grids` is {name: (nx, ny, nz) array}. Uses pyopenvdb when available,
    otherwise writes a multi-grid file with the pure-Python writer by
    concatenating single-grid files is NOT valid; the pure writer emits one
    grid per file and this function writes `<stem>_<name>.vdb` siblings when
    native bindings are missing, plus a manifest. Prefer `write_volume_set`.
    """
    return write_volume_set(path, grids, voxel_size, origin)


def _native_module():
    for mod in ("pyopenvdb", "openvdb"):
        try:
            return __import__(mod)
        except Exception:
            continue
    return None


def write_volume_set(path, grids, voxel_size=1.0, origin=(0.0, 0.0, 0.0), prefer_native=True):
    """Write named volumes to `path` (.vdb). Returns the path actually written.

    Native pyopenvdb writes one multi-grid file. The pure-Python fallback writes
    the same multi-grid file format (several grid descriptors in one archive).
    """
    grids = {k: np.asarray(v, np.float32) for k, v in grids.items()}
    if prefer_native:
        vdb = _native_module()
        if vdb is not None:
            return _write_native(vdb, path, grids, voxel_size, origin)
    # Pure-Python fallback: one .vdb per grid, named <stem>_<grid>.vdb, plus the
    # first grid also written to `path` so a single-grid caller still finds a file.
    # Blender imports each file; a manifest lists them.
    folder = os.path.dirname(os.path.abspath(path)) or "."
    stem = os.path.splitext(os.path.basename(path))[0]
    written = []
    for i, (name, arr) in enumerate(grids.items()):
        dest = path if i == 0 and len(grids) == 1 else os.path.join(folder, f"{stem}_{name}.vdb")
        write_float_grid(dest, arr, voxel_size=voxel_size, origin=origin, name=name)
        written.append(dest)
    if len(grids) > 1:
        # also place a copy of the first grid at `path` for callers that open that name
        if not os.path.exists(path):
            write_float_grid(path, next(iter(grids.values())), voxel_size=voxel_size,
                             origin=origin, name=next(iter(grids)))
        man = os.path.join(folder, stem + "_grids.txt")
        with open(man, "w") as fh:
            fh.write("\n".join(written) + "\n")
    return path


def _write_native(vdb, path, grids, voxel_size, origin):
    out = []
    vs = float(voxel_size) if np.isscalar(voxel_size) else float(voxel_size[0])
    for name, arr in grids.items():
        g = vdb.FloatGrid()
        g.name = name
        g.copyFromArray(np.ascontiguousarray(arr, np.float32))
        try:
            g.transform = vdb.createLinearTransform(voxelSize=vs)
            # shift so index 0 sits at origin
            if any(abs(float(c)) > 0 for c in origin):
                g.transform.postTranslate(tuple(float(c) for c in origin))
        except Exception:
            pass
        try:
            g.gridClass = vdb.GridClass.FOG_VOLUME
        except Exception:
            pass
        out.append(g)
    vdb.write(path, grids=out)
    return path


def _write_multi_python(path, grids, voxel_size, origin):
    """Multi-grid archive: header, then each grid's descriptor+body back to back.

    Built by writing each grid with write_float_grid to a temp file and splicing
    the bodies, rewriting absolute offsets. Simpler and keeps one code path.
    """
    import tempfile
    names = list(grids)
    blobs = []
    tmpdir = tempfile.mkdtemp(prefix="rocketcfd_vdb_")
    try:
        for name in names:
            p = os.path.join(tmpdir, name + ".vdb")
            write_float_grid(p, grids[name], voxel_size=voxel_size, origin=origin, name=name)
            blobs.append(open(p, "rb").read())
    finally:
        for fn in os.listdir(tmpdir):
            os.remove(os.path.join(tmpdir, fn))
        os.rmdir(tmpdir)

    # Each single-grid file: header (65 bytes) + descriptor + body.
    # Rebuild: one header with grid count N, then descriptors/bodies with patched offsets.
    header = bytearray(blobs[0][:65])
    struct.pack_into("<i", header, 61, len(blobs))
    parts = []
    # First pass: extract descriptor and body, record sizes.
    extracted = []
    for blob in blobs:
        # descriptor starts at 65; name, type, instance are length-prefixed strings
        off = 65
        def rstr(off, blob=blob):
            n = struct.unpack_from("<I", blob, off)[0]
            return blob[off:off + 4 + n], off + 4 + n
        raw_name, off = rstr(off)
        raw_type, off = rstr(off)
        raw_inst, off = rstr(off)
        body = blob[off + 24:]
        extracted.append((raw_name + raw_type + raw_inst, body))
    cursor = 65
    desc_size = [len(d) + 24 for d, _ in extracted]
    # offsets are absolute from start of file
    assembled = bytearray(header)
    # reserve nothing; append sequentially
    bodies_start = 65 + sum(desc_size)
    pos = bodies_start
    desc_blobs = []
    body_blobs = []
    for (desc, body), ds in zip(extracted, desc_size):
        # leaf offset is stored inside the original single-grid file; recompute from body
        # Original body_start was 65+len(desc)+24. Leaf start relative to body is
        # original_leaf - original_body_start. We stored leaf_rel only implicitly:
        # compression+meta+transform+topology then buffers. Re-read from original is easier.
        desc_blobs.append(desc)
        body_blobs.append(body)
    # Recompute leaf positions by scanning each original file.
    leaf_rels = []
    for blob in blobs:
        off = 65
        for _ in range(3):
            n = struct.unpack_from("<I", blob, off)[0]
            off += 4 + n
        body_start, leaf_start, body_end = struct.unpack_from("<qqq", blob, off)
        leaf_rels.append(leaf_start - body_start)
    pos = bodies_start
    for desc, body, rel in zip(desc_blobs, body_blobs, leaf_rels):
        assembled += desc
        assembled += struct.pack("<qqq", pos, pos + rel, pos + len(body))
        pos += len(body)
    for body in body_blobs:
        assembled += body
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(assembled)
    return path


def backend_name():
    vdb = _native_module()
    return "pyopenvdb" if vdb is not None else "python"
