"""Freeze category-balanced validation cases for Scheme A motion diagnostics."""
import argparse
from pathlib import Path

from .evaluation import prepare, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-seconds',type=float,default=30.)
    parser.add_argument('--categories',nargs='+',choices=['sink','stove','fridge','microwave','toaster'])
    args=parser.parse_args()
    if not 0 < args.max_seconds <= 120:
        raise ValueError('Duration must be in (0,120]')
    config=Path(__file__).parent/'config/kitchen_l1_scheme_a.json'
    manifest=prepare(args.output,'val',config,max_seconds=args.max_seconds)
    selected={}
    for case in manifest['cases']:
        selected.setdefault(case['task']['target']['name'],case)
    requested=set(args.categories or manifest['categories'])
    selected={name:case for name,case in selected.items() if name in requested}
    if set(selected)!=requested:
        raise RuntimeError('Validation split does not cover all five categories')
    manifest.update(cases=list(selected.values()),subset=True,purpose='category_balanced_validation',
        implementation='apexnav_rgb_l1_'+manifest['adapter_config']['implementation_version'],
        selection='First original validation case per category, sorted by original task ID; no result-based selection.',
        scope=f'{len(selected)} original validation cases, shortened motion diagnostics; not a full test success-rate measurement.')
    write_json(args.output/'manifest.json',manifest)
    write_json(args.output/'status.json',{'phase':'prepared','expected_episodes':len(selected)})
    print({name:case['id'] for name,case in selected.items()})


if __name__=='__main__':main()
