"""Lossless diagnostic records with one copy of shared data.

Actuator packets are unchanged. Archive readers use expand_packet/read_decisions;
the command-line exporter produces the historical fully expanded JSONL format.
"""
import argparse
import json
from pathlib import Path

SCHEMA = 'navigation_diagnostics_shared_fields_v1'


def compact_packet(packet):
    if '_diagnostic_layout' in packet:
        raise ValueError('Packet already has a diagnostic layout')
    result = dict(packet)
    v4 = dict(packet.get('v4', {}))
    result['v4'] = v4
    shared = [key for key, value in packet.get('v3', {}).items()
              if key in v4 and v4[key] == value]
    if 'v3' in packet:
        result['v3'] = {key: value for key, value in packet['v3'].items() if key not in shared}
    region_alias = bool('task_region' in v4 and 'target_track' in v4 and
                        v4['task_region'] == v4['target_track'])
    if region_alias:
        del v4['task_region']
    result['_diagnostic_layout'] = dict(schema=SCHEMA, v3_shared_with_v4=shared,
                                         task_region_aliases_target_track=region_alias)
    return result


def expand_packet(record):
    layout = record.get('_diagnostic_layout')
    if layout is None:
        return record
    if layout.get('schema') != SCHEMA:
        raise ValueError('Unknown diagnostic schema')
    result = dict(record)
    del result['_diagnostic_layout']
    v4 = dict(record['v4'])
    result['v4'] = v4
    shared = layout['v3_shared_with_v4']
    if shared:
        v3 = dict(record['v3'])
        for key in shared:
            if key in v3 or key not in v4:
                raise ValueError('Invalid shared diagnostic field: ' + key)
            v3[key] = v4[key]
        result['v3'] = v3
    if layout['task_region_aliases_target_track']:
        if 'task_region' in v4 or 'target_track' not in v4:
            raise ValueError('Invalid target diagnostic alias')
        v4['task_region'] = v4['target_track']
    return result


def read_decisions(path):
    with Path(path).open() as stream:
        for line in stream:
            yield expand_packet(json.loads(line))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        parser.error('Choose a new output path')
    with args.output.open('x') as stream:
        for packet in read_decisions(args.input):
            stream.write(json.dumps(packet, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
