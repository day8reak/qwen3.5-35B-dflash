"""Decode token IDs printed by the Target command or the 1024-token timing client."""
import argparse
from pathlib import Path
import sys
from tokenizers import Tokenizer

def output_ids(lines):
    streamed = []
    measured = None
    for line in lines:
        fields = line.split()
        if fields[:1] == ['TOKEN']:
            if len(fields) != 2:
                raise ValueError('Malformed TOKEN line')
            streamed.append(int(fields[1]))
        elif fields[:1] == ['GENERATED_IDS']:
            if measured is not None:
                raise ValueError('Multiple measured requests in one log')
            measured = [int(x) for x in fields[1:]]
    if measured is not None and streamed and measured != streamed:
        raise ValueError('Streamed IDs differ from measured IDs')
    ids = streamed or measured
    if not ids or any(x < 0 or x >= 248320 for x in ids):
        raise ValueError('Expected valid generated token IDs from one Target request')
    return ids

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer_json', type=Path)
    parser.add_argument('log', nargs='?', type=argparse.FileType('r',encoding='utf-8'), default=sys.stdin)
    args = parser.parse_args()
    print(Tokenizer.from_file(str(args.tokenizer_json)).decode(output_ids(args.log), skip_special_tokens=False))
