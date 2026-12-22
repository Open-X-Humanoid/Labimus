"""Verify a completed formal run and print the identity to pin in evaluation."""
import argparse
import json
from pathlib import Path
from labimus.policies.remote_identity import build_identity
from labimus.training.checkpoint_acceptance import NAME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    record = json.loads((args.run / NAME).read_text())
    print(json.dumps(build_identity(args.run, args.run / record['model_path'], record['model_family']), indent=2))


if __name__ == '__main__':
    main()
