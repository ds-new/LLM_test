import os
import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def pytest_configure(config):
    config.addinivalue_line('markers', 'perf: 沙箱 wall time 性能测试，PMSM_PERF=1 启用')

def pytest_collection_modifyitems(items):
    if os.environ.get('PMSM_PERF') != '1':
        for item in items:
            if 'perf' in item.keywords:
                item.add_marker(pytest.mark.skip(reason='设置 PMSM_PERF=1 启用'))
