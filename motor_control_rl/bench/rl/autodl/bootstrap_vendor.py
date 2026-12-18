"""从静态配置创建冻结加载器需要的最小输入；不复制历史结果。"""
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[2]
    config=json.loads((root/'vendor/pmsm_svpwm_native/configuration.json').read_text())
    target=root/'vendor/pmsm_foc/identification/summary.json'
    value={'machine':config['machine']}
    if target.exists():
        if json.loads(target.read_text()).get('machine')!=value['machine']:
            raise ValueError('已有参数不一致；拒绝覆盖')
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as f: json.dump(value,f)

if __name__=='__main__': main()
