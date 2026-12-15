"""Write the data and sim settings from params.yaml to a JSON file that MATLAB can read."""
import argparse
import json
import os

from utils import PARAMS_FILE, load_params

OUT_FILE = '../data/config.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--params', default=PARAMS_FILE)
    parser.add_argument('--out', default=OUT_FILE)
    args = parser.parse_args()

    p = load_params(args.params)
    cfg = {'data': p['data'], 'sim': p['sim']}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f'Saved {args.out}: {len(p["data"]["harmonics"])} harmonic orders, '
          f'{p["data"]["n_per_level"]} scenarios per L level, load sampling {p["data"]["load_sampling"]}')


if __name__ == '__main__':
    main()
