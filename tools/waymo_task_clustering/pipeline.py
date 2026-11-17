"""Server-only WOMD task database, clustering and raw-scenario export."""
import argparse
import ast
import csv
import hashlib
import json
import sqlite3
import struct
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'protos'), str(ROOT / 'vendor')]
import numpy as np
import google_crc32c
from waymo_open_dataset.protos import scenario_pb2
if __package__:
    from .selection import Config, validate, centered_for_selection, select
    from .source_check import check
else:
    from selection import Config, validate, centered_for_selection, select
    from source_check import check


class UnsupportedScene(ValueError):
    """Known data/converter limitation; never use for programming errors."""


def timing(s):
    times = np.asarray(s.timestamps_seconds, dtype=np.float64)
    intervals = np.diff(times)
    if len(times) < 2 or not np.isfinite(times).all() or (intervals <= 0).any():
        raise UnsupportedScene('Recorded timestamps must be finite and strictly increasing')
    # Integrate each observed interval once. Last observation has no duration.
    return times, np.r_[intervals, 0.]


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def crc(data):
    n = google_crc32c.value(data)
    return ((n >> 15 | n << 17) + 0xa282ead8) & 0xffffffff


def records(path):
    with path.open('rb') as f:
        index = 0
        while True:
            offset = f.tell()
            head = f.read(12)
            if not head:
                return
            if len(head) != 12 or crc(head[:8]) != struct.unpack('<I', head[8:])[0]:
                raise ValueError(f'Invalid TFRecord header: {path}:{index}')
            size = struct.unpack('<Q', head[:8])[0]
            if size > 1024**3:
                raise ValueError('Unexpected record size')
            data, tail = f.read(size), f.read(4)
            if len(data) != size or len(tail) != 4 or crc(data) != struct.unpack('<I', tail)[0]:
                raise ValueError(f'Invalid TFRecord payload: {path}:{index}')
            yield index, offset, data
            index += 1


def convert(s, source):
    from scenariomax.raw_to_unified.datasets.waymo.extractor import convert_waymo_scenario
    from scenariomax.unified_to_gpudrive.convert_to_json import convert as to_json
    original_id = s.scenario_id
    s.scenario_id = original_id + '|' + str(source)
    try:
        result = to_json(convert_waymo_scenario(s, 'source-protobuf'))
    finally:
        s.scenario_id = original_id
    if result is None:
        raise UnsupportedScene('ScenarioMax rejected 3D road structure')
    # Conversion can omit all-invalid vehicles. Do not silently reuse raw indices.
    ids = [o['id'] for o in result['objects']]
    expected = [t.id for t in s.tracks]
    if ids != expected:
        raise UnsupportedScene('Converted object order/count differs from raw tracks; requires explicit converter adaptation')
    if len(s.timestamps_seconds) != 91:
        raise UnsupportedScene('Current binary writer expects 91 trajectory frames')
    if any(o['type'] not in ('vehicle', 'pedestrian', 'cyclist') for o in result['objects']):
        raise UnsupportedScene('Object type unsupported by current binary writer')
    return result


def entities(converted):
    mapping = {'vehicle': 1, 'pedestrian': 2, 'cyclist': 3}
    actors = []
    for o in converted['objects']:
        goal = o['goalPosition']
        actors.append(dict(type=mapping[o['type']], id=o['id'],
                           xyz=np.array([[p[k] for p in o['position']] for k in ('x', 'y', 'z')], dtype=np.float32),
                           heading=np.array(o['heading'], dtype=np.float32),
                           valid=np.array(o['valid'], dtype=np.int32), expert=int(o['mark_as_expert']),
                           scalars=np.array([o['width'], o['length'], o['height'], goal['x'], goal['y'], goal['z']], dtype=np.float32)))
    # Execute only the three snapshotted pure geometry functions, no simulator import.
    tree = ast.parse((ROOT / 'drive_source.py').read_text(encoding='utf-8'))
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('calculate_area', 'dist', 'simplify_polyline')]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'snapshot_geometry', 'exec'), namespace)
    roads = []
    for r in converted['roads']:
        geometry = r['geometry']
        road_type = 2 if r['type'] == 'lane' else 15 if r['type'] == 'road_edge' else r['map_element_id']
        if len(geometry) > 10 and road_type <= 16:
            geometry = namespace['simplify_polyline'](geometry, .1, 250)
        roads.append(dict(type=4, xyz=np.array([[p[k] for p in geometry] for k in ('x', 'y', 'z')], dtype=np.float32)))
    return actors, roads


def metrics(s, converted, config, goal_radius=2.5):
    actors, roads = entities(converted)
    centered, center = centered_for_selection(actors, roads)
    assignment = select(centered, converted['metadata']['sdc_track_index'], config)
    times, weights = timing(s)
    tasks = []
    for i in assignment['policy']:
        a = actors[i]
        if a['type'] != 1:
            continue
        start = config.init_steps
        end = start
        while end < len(a['valid']) and a['valid'][end]:
            end += 1
        goal_distance = np.linalg.norm(a['xyz'][:2, start:end].T-a['scalars'][3:5], axis=1)
        reached = np.flatnonzero(goal_distance < goal_radius)
        if len(reached):
            end = start+int(reached[0])+1
        p = a['xyz'][:, start:end].T
        length = float(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum())
        duration = float(times[end-1]-times[start]) if end > start else 0.
        task_weights = weights[start:end].copy()
        if len(task_weights):
            task_weights[-1] = 0.
        counts = np.zeros(end-start, dtype=int)
        moving_counts = np.zeros(end-start, dtype=int)
        relations = set()
        for j in assignment['created']:
            if j == i or assignment['controllers'][j] == 'unmanaged':
                continue
            b = actors[j]
            q = b['xyz'][:, start:end].T
            near = (b['valid'][start:end] == 1) & (np.linalg.norm(p[:, :2]-q[:, :2], axis=1) <= 15) & (np.abs(p[:, 2]-q[:, 2]) <= 2)
            # Record-trajectory proxy for every created participant, including static/policy controllers.
            edges = np.flatnonzero(np.diff(np.r_[False, near, False]))
            sustained = np.zeros_like(near)
            for lo, hi in zip(edges[::2], edges[1::2]):
                if task_weights[lo:hi].sum() >= .5:
                    sustained[lo:hi] = True
            counts += sustained
            o = converted['objects'][j]
            velocity = np.array([[v['x'],v['y']] for v in o['velocity'][start:end]])
            moving = np.linalg.norm(velocity, axis=1) >= 1. if len(velocity) else np.zeros(0, bool)
            if assignment['controllers'][j] == 'static':
                moving[:] = False
            moving_counts += sustained & moving
            if sustained.any():
                delta = a['heading'][start:end]-b['heading'][start:end]
                angle = float(np.median(np.abs(np.degrees(np.arctan2(np.sin(delta[sustained]), np.cos(delta[sustained]))))))
                relations.add('same' if angle < 35 else 'opposing' if angle > 145 else 'cross')
        delta = np.diff(p[:, :2], axis=0)
        delta = delta[np.linalg.norm(delta, axis=1) >= .2]
        angles = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
        turn = float(np.degrees(np.abs(np.diff(angles)).sum()))
        tasks.append(dict(object_index=i, track_id=a['id'], start_frame=start, end_frame=end-1,
                          start_xyz=p[0].tolist() if len(p) else None,
                          goal_xyz=a['scalars'][3:6].tolist(), length_m=length, duration_s=duration,
                          useful=int(length >= 15 and duration >= 3), turn_deg=turn,
                          exposure_s=float(np.dot(counts > 0, task_weights)),
                          participant_seconds=float(np.dot(moving_counts, task_weights)),
                          all_participant_seconds=float(np.dot(counts, task_weights)),
                          moving_exposure_s=float(np.dot(moving_counts > 0, task_weights)),
                          endpoint_kind='converted_goal_first_entry_or_first_invalid',
                          controller=assignment['controllers'][i],
                          max_nearby=int(counts.max()) if len(counts) else 0, relations=sorted(relations)))
    useful = [t for t in tasks if t['useful']]
    median = lambda key: float(np.median([t[key] for t in useful])) if useful else 0.
    lanes = [m for m in s.map_features if m.HasField('lane') and len(m.lane.polyline) >= 2]
    row = dict(policy_vehicles=len(tasks), useful_cars=len(useful), created=len(assignment['created']),
               median_length_m=median('length_m'), median_exposure_s=median('exposure_s'),
               median_participant_seconds=median('participant_seconds'), median_turn_deg=median('turn_deg'),
               median_moving_exposure_s=median('moving_exposure_s'),
               recorded_dt_min=float(np.diff(times).min()), recorded_dt_median=float(np.median(np.diff(times))),
               recorded_dt_max=float(np.diff(times).max()), simulation_dt=config.dt,
               max_nearby=max([t['max_nearby'] for t in useful], default=0),
               relation_kinds=len(set(r for t in useful for r in t['relations'])), lanes=len(lanes),
               eligible=int(bool(useful) and bool(lanes)),
               map_hash=hashlib.sha256(b''.join(m.SerializeToString(deterministic=True) for m in sorted(s.map_features, key=lambda m:m.id))).hexdigest())
    return row, tasks, dict(**assignment, center=center)


def build(args):
    report = check(args.drive_source)
    if not report['pass_check']:
        raise ValueError(json.dumps(report))
    server_python = args.drive_source.with_name('drive.py')
    if server_python.read_bytes().replace(b'\r\n', b'\n') != (ROOT/'drive_source.py').read_bytes().replace(b'\r\n', b'\n'):
        raise ValueError('Server drive.py differs from snapshot; review serialization/geometry rules before analysis')
    config = Config(max_actors=args.max_actors, control_slots=args.control_slots,
                    init_steps=args.init_steps, init_mode=args.init_mode, control_mode=args.control_mode,
                    sdc_controller='policy', non_sdc_controller='policy', non_vehicle_controller='policy',
                    max_controlled_agents=args.control_slots, dt=args.dt)
    validate(config)
    args.output.mkdir(parents=True, exist_ok=False)
    files = sorted({p.resolve() for pattern in args.input for p in Path(args.raw_dir).glob(pattern) if p.is_file()})
    if not files:
        raise ValueError('No raw TFRecord files matched')
    provenance = dict(config=asdict(config), source_check=report,
                      time_basis='Recorded timestamps for trajectory metrics; dt for simulator provenance only',
                      goal_radius=args.goal_radius, goal_behavior=0,
                      compiled_cap_evidence=args.cap_evidence,
                      converter_commit='fcc3579970d31ee72f7db503cc9dfa5e7ab49cb3',
                      inputs=[dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in files])
    from importlib.metadata import version
    provenance['packages'] = {name:version(name) for name in ('numpy', 'protobuf', 'google-crc32c', 'scipy', 'trimesh', 'python-fcl', 'scikit-learn')}
    dump(args.output/'provenance.json', provenance)
    db = sqlite3.connect(args.output/'scenarios.sqlite')
    db.executescript('CREATE TABLE scenes (id TEXT PRIMARY KEY, source TEXT, record_index INTEGER, offset INTEGER, size INTEGER, sha256 TEXT, features TEXT, assignment TEXT); CREATE TABLE tasks (scenario_id TEXT, object_index INTEGER, data TEXT); CREATE TABLE errors (source TEXT, record_index INTEGER, error TEXT);')
    successful = rejected = processed = 0
    started = time.monotonic()
    for path in files:
        for index, offset, data in records(path):
            if args.limit is not None and processed >= args.limit:
                break
            processed += 1
            s = scenario_pb2.Scenario.FromString(data)
            try:
                timing(s)
                converted = convert(s, path)
                row, tasks, assignment = metrics(s, converted, config, args.goal_radius)
            except UnsupportedScene as error:
                db.execute('INSERT INTO errors VALUES (?,?,?)', (str(path), index, repr(error)))
                db.commit()
                rejected += 1
                print(f'Unsupported {s.scenario_id}: {error}', flush=True)
            else:
                # Unexpected exceptions and duplicate IDs terminate with traceback.
                db.execute('INSERT INTO scenes VALUES (?,?,?,?,?,?,?,?)', (s.scenario_id, str(path), index, offset, len(data), hashlib.sha256(data).hexdigest(), json.dumps(row), json.dumps(assignment)))
                db.executemany('INSERT INTO tasks VALUES (?,?,?)', [(s.scenario_id, t['object_index'], json.dumps(t)) for t in tasks])
                db.commit()
                successful += 1
            if processed == 1 or processed % 10 == 0:
                print(f'Processed={processed} stored={successful} unsupported={rejected} elapsed_s={time.monotonic()-started:.1f}', flush=True)
            if processed >= 20 and successful == 0:
                raise RuntimeError('First 20 records all unsupported; inspect errors table before continuing')
        print(f'Completed {path.name}', flush=True)
        if args.limit is not None and processed >= args.limit:
            break
    summary = dict(scenes=successful, rejected=rejected, processed=processed, elapsed_s=time.monotonic()-started)
    dump(args.output/'build_summary.json', summary)
    print(json.dumps(summary), flush=True)
    db.close()


FEATURES = ['median_length_m', 'median_moving_exposure_s', 'median_participant_seconds', 'useful_cars', 'max_nearby', 'relation_kinds', 'median_turn_deg']


def shortlist(args):
    from sklearn.cluster import KMeans
    from scipy.stats import rankdata
    db = sqlite3.connect(args.database)
    rows = [dict(id=i, **json.loads(features)) for i, features in db.execute('SELECT id,features FROM scenes ORDER BY id')]
    rows = [r for r in rows if r['eligible']]
    if not rows:
        raise ValueError('No eligible scenarios')
    x = np.array([[r[k] for k in FEATURES] for r in rows])
    # Equal percentile weights are transparent defaults, not validated difficulty labels.
    ranks = np.column_stack([rankdata(x[:, j], method='average')/len(x) for j in range(x.shape[1])])
    k = min(args.clusters, len(np.unique(ranks, axis=0)))
    labels = KMeans(n_clusters=k, n_init=10, random_state=args.seed).fit_predict(ranks)
    for r, label, score in zip(rows, labels, ranks.mean(axis=1)):
        r.update(cluster=int(label), score=float(score), selected=0)
    buckets = [sorted([r for r in rows if r['cluster'] == c], key=lambda r:(-r['score'],r['id'])) for c in range(k)]
    chosen, seen = [], set()
    while len(chosen) < args.count and any(buckets):
        for bucket in buckets:
            while bucket:
                r = bucket.pop(0)
                if not args.deduplicate_maps or r['map_hash'] not in seen:
                    r['selected'] = 1
                    chosen.append(r)
                    seen.add(r['map_hash'])
                    break
            if len(chosen) >= args.count:
                break
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'ranking.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r:(-r['score'],r['id'])))
    dump(args.output/'selection.json', dict(requested=args.count, selected=len(chosen), seed=args.seed, clusters=k,
        available=len(rows), clustering_status='single_scene_pipeline_check' if len(rows)==1 else 'multi_scene_clustering',
        features=FEATURES, weights='equal percentile weights', deduplicate_maps=args.deduplicate_maps,
        ids=[r['id'] for r in chosen], cluster_counts={str(c):sum(r['cluster']==c for r in chosen) for c in range(k)}))
    print(f'Selected {len(chosen)} of {len(rows)} eligible scenarios (requested {args.count}).')
    db.close()


def export(args):
    selection = json.loads(args.selection.read_text(encoding='utf-8'))
    db = sqlite3.connect(args.database)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for index, sid in enumerate(selection['ids']):
        row = db.execute('SELECT source,record_index,offset,size,sha256 FROM scenes WHERE id=?', (sid,)).fetchone()
        if row is None:
            raise ValueError('Selected ID missing in database: '+sid)
        source, record_index, offset, size, sha = row
        with Path(source).open('rb') as f:
            f.seek(offset)
            head, payload, tail = f.read(12), f.read(size), f.read(4)
        if len(head)!=12 or struct.unpack('<Q',head[:8])[0]!=size or crc(head[:8])!=struct.unpack('<I',head[8:])[0] or len(tail)!=4 or crc(payload)!=struct.unpack('<I',tail)[0] or hashlib.sha256(payload).hexdigest()!=sha:
            raise ValueError('Source changed or corrupted: '+source)
        name = f'scenario_{index:06d}.tfrecord'
        (args.output/name).write_bytes(head+payload+tail)
        manifest.append(dict(scenario_id=sid, file=name, source=source, record_index=record_index, sha256=sha))
    dump(args.output/'manifest.json', manifest)
    dump(args.output/'selection.json', selection)
    print(f'Exported {len(manifest)} raw scenarios; no binary maps generated.')
    db.close()


def run(args):
    from argparse import Namespace
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    build_args = Namespace(**vars(args))
    build_args.output = root/'database'
    build(build_args)
    shortlist(Namespace(database=root/'database/scenarios.sqlite', count=args.count,
                        clusters=args.clusters, seed=args.seed, deduplicate_maps=args.deduplicate_maps,
                        output=root/'selection'))
    export(Namespace(database=root/'database/scenarios.sqlite', selection=root/'selection/selection.json',
                     output=root/'training_raw'))
    print(f'Analysis complete: {root.resolve()}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    for stage in ('build', 'run'):
        b = sub.add_parser(stage)
        b.add_argument('--raw-dir', required=True)
        b.add_argument('--input', nargs='+', default=['*.tfrecord-*'])
        b.add_argument('--drive-source', type=Path, default=Path('pufferlib/ocean/drive/drive.h'))
        b.add_argument('--max-actors', type=int, default=32)
        b.add_argument('--control-slots', type=int, default=32)
        b.add_argument('--init-steps', type=int, default=0)
        b.add_argument('--init-mode', choices=['create_all_valid', 'create_only_controlled'], default='create_all_valid')
        b.add_argument('--control-mode', choices=['control_agents','control_vehicles','control_mixed_play'], default='control_agents')
        b.add_argument('--dt', type=float, default=.1)
        b.add_argument('--goal-radius', type=float, default=2.5)
        b.add_argument('--cap-evidence', default='Server binding.MAX_AGENTS verified as 32 in this session')
        b.add_argument('--limit', type=int, help='Limit processed records for an explicit smoke check')
        b.add_argument('--output', type=Path, required=True)
        if stage == 'run':
            b.add_argument('--count', type=int, default=2000)
            b.add_argument('--clusters', type=int, default=12)
            b.add_argument('--seed', type=int, default=42)
            b.add_argument('--deduplicate-maps', action='store_true')
    c = sub.add_parser('select')
    c.add_argument('--database', type=Path, required=True)
    c.add_argument('--count', type=int, default=2000)
    c.add_argument('--clusters', type=int, default=12)
    c.add_argument('--seed', type=int, default=42)
    c.add_argument('--deduplicate-maps', action='store_true')
    c.add_argument('--output', type=Path, required=True)
    e = sub.add_parser('export')
    e.add_argument('--database', type=Path, required=True)
    e.add_argument('--selection', type=Path, required=True)
    e.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.stage in ('select', 'run') and (args.count <= 0 or args.clusters <= 0):
        parser.error('count and clusters must be positive')
    if args.stage in ('build','run') and (args.goal_radius <= 0 or (args.limit is not None and args.limit <= 0)):
        parser.error('goal-radius and limit must be positive')
    {'build':build, 'select':shortlist, 'export':export, 'run':run}[args.stage](args)


if __name__ == '__main__':
    main()
