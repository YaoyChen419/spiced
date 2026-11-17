"""Versioned WOMD extension to the unchanged SPiCED binary payload.

The original Scenario message preserves lane IDs, topology and original point
indices without resampling. It is metadata, not a policy observation. Runtime
observation producers must only expose the current frame and static map.
Inspired by PufferDrive 3.0 tagged tail sections; this is a project-specific ABI.
"""
import ast
import hashlib
import math
import struct
from pathlib import Path

import numpy as np
if __package__:
    from . import pipeline
else:
    import pipeline

FOOTER = struct.Struct('<8sQQ32s')
MAGIC = b'SPIDM001'


def write(scenario, source, destination, unique_map_id=0):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    converted = pipeline.convert(scenario, source)
    source_code = (pipeline.ROOT/'drive_source.py').read_text(encoding='utf-8')
    names = {'infer_human_actions', 'calculate_area', 'dist', 'simplify_polyline', 'save_map_binary'}
    functions = [node for node in ast.parse(source_code).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names:
        raise RuntimeError('Incomplete binary writer source')
    namespace = dict(np=np, math=math, struct=struct)
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'baseline_binary_writer', 'exec'), namespace)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix+'.partial')
    with temporary.open('xb'):
        pass
    try:
        namespace['save_map_binary'](converted, temporary, unique_map_id)
        prefix = temporary.read_bytes()
        raw = scenario.SerializeToString(deterministic=True)
        with temporary.open('ab') as f:
            f.write(raw)
            f.write(FOOTER.pack(MAGIC, len(prefix), len(raw), hashlib.sha256(prefix+raw).digest()))
        read(temporary)
        temporary.rename(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return converted


def read(path):
    data = Path(path).read_bytes()
    if len(data) < FOOTER.size:
        raise ValueError('Truncated enhanced binary')
    tag, prefix_length, raw_length, checksum = FOOTER.unpack(data[-FOOTER.size:])
    if tag != MAGIC or prefix_length+raw_length+FOOTER.size != len(data):
        raise ValueError('Unknown format version or invalid section lengths')
    payload = data[:-FOOTER.size]
    if hashlib.sha256(payload).digest() != checksum:
        raise ValueError('Enhanced binary checksum mismatch')
    scenario = pipeline.scenario_pb2.Scenario.FromString(payload[prefix_length:])
    return scenario, payload[:prefix_length]
