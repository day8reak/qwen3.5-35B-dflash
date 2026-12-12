"""Decode token IDs printed by the Target command or the 1024-token timing client."""
import argparse
from pathlib import Path
import sys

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

def requests(lines):
    """Stream one list per independent prompt, preserving the legacy single-request format."""
    batch = []
    next_index = 0
    for line in lines:
        fields = line.split()
        if fields[:1] == ['REQUEST']:
            if fields != ['REQUEST', str(next_index)]:
                raise ValueError('Out-of-order request marker')
            if next_index:
                yield output_ids(batch)
            elif batch:
                raise ValueError('Token IDs before first request marker')
            batch = []
            next_index += 1
        elif fields[:1] in (['TOKEN'], ['GENERATED_IDS']):
            batch.append(line)
    yield output_ids(batch)

if __name__ == '__main__':
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer_json', type=Path)
    parser.add_argument('log', nargs='?', type=argparse.FileType('r',encoding='utf-8'), default=sys.stdin)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    for ids in requests(args.log):
        print(tokenizer.decode(ids, skip_special_tokens=False))
