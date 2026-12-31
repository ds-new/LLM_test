"""部署端只读校验冻结文件。"""
import hashlib
import json
from pathlib import Path


def verify(root):
    manifest=json.loads((root/'FREEZE_R2M1_v5.json').read_text())
    for name, expected in manifest['sha256'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('冻结文件不符: '+name)
    return len(manifest['sha256'])

if __name__=='__main__':
    print('冻结文件通过:',verify(Path(__file__).resolve().parents[2]))
