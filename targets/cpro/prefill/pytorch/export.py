"""Export the complete Target model at Prefill or Decode width."""
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--layers', default=40, type=int, choices=(4, 40))
    parser.add_argument('--mapped-weights',action='store_true')
    parser.add_argument('--rows',type=int,choices=(1,64,128,256),default=64)
    parser.add_argument('--context',type=int,default=None,help='Max KV cache context length (multiple of 32, up to 131072)')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    from cpro.export_driver import export
    export(args)
