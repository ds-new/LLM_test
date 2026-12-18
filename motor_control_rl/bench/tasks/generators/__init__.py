"""可信生成端；只将返回对象的 public 提供给策略。"""
import sys
sys.dont_write_bytecode = True
from . import tuning, design, estimation
GENERATORS={'F-TUN':tuning.generate,'F-DES':design.generate,'F-EST':estimation.generate}
