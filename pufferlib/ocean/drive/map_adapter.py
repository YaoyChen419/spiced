"""Reuse the project's Drive BIN converter; keep original maps and scene selection intact."""
import json
import os
from pathlib import Path


def prepare_maps(directory, num_maps):
    from scripts.convert_drive_bin import convert

    source = Path(directory).resolve()
    files = sorted(source.glob('*.bin'))
    if len(files) < num_maps:
        raise ValueError(f'{source}: requested {num_maps} maps, found {len(files)}')
    files = files[:num_maps]
    destination = source / '.spiced_adapter'
    destination.mkdir(exist_ok=True)
    for index, path in enumerate(files):
        target = destination / f'map_{index:03d}.bin'
        record_path = target.with_suffix('.json')
        source_stat = path.stat()
        record = dict(adapter_version=3, source=str(path), size=source_stat.st_size, mtime_ns=source_stat.st_mtime_ns)
        previous = json.loads(record_path.read_text()) if record_path.exists() else None
        if target.exists() and previous == record:
            continue
        temporary = target.with_name(f'{target.name}.{os.getpid()}.partial')
        convert(path, temporary, unique_map_id=index)
        os.replace(temporary, target)
        temporary_record = record_path.with_name(f'{record_path.name}.{os.getpid()}.partial')
        temporary_record.write_text(json.dumps(record))
        os.replace(temporary_record, record_path)
    return str(destination)
