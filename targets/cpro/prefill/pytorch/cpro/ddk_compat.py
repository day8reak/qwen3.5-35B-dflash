"""Check optional frontend IR features using the selected public GE registry."""
from functools import lru_cache
from pathlib import Path
import os
import re
import subprocess

DDK = Path(os.environ['ASCEND_HOME_PATH'])
PROBE = Path(os.environ['GE_SCHEMA_PROBE'])
PROTO = DDK / 'opp/built-in/op_proto/lib/linux/x86_64/libopsproto.so'
LIB = DDK / 'x86_64-linux/lib64'

@lru_cache(maxsize=1)
def _installed_ir_inputs():
    result={}
    pattern=re.compile(r'\bREG_OP\((\w+)\)(.*?)\.OP_END_FACTORY_REG\(\1\)', re.S)
    for header in (DDK / 'opp/built-in/op_proto/inc').glob('*.h'):
        for op, body in pattern.findall(header.read_text(errors='replace')):
            ports=re.findall(r'\.(?:OPTIONAL_|DYNAMIC_)?INPUT\((\w+)\s*,', body)
            result.setdefault(op,set()).update(ports)
    return result

@lru_cache(maxsize=None)
def _check(name, inputs, attrs):
    proc = subprocess.run([str(PROBE), str(PROTO), name, *inputs],
        env={**os.environ, 'LD_LIBRARY_PATH': str(LIB)}, text=True, capture_output=True)
    if proc.returncode:
        return f'KirinX90 GE registry could not open {name}: {proc.returncode} {proc.stderr[-300:]}'
    fields=set(proc.stdout.splitlines())
    missing=[port for port in inputs if 'i '+port not in fields and port not in _installed_ir_inputs().get(name,set())]
    missing.extend(attr for attr in attrs if 'a '+attr not in fields)
    return f'KirinX90 GE {name} lacks {missing}' if missing else ''

def check(name, inputs, attrs):
    return _check(name, tuple(inputs), tuple(attrs))
