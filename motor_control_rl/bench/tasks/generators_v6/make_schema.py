"""构建 v6 静态 schema（schema_r2_v6.json）；无仿真、无隐藏数据读取。"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks.generators_v6.common import BOUNDS, FIELDS, TUN_WINDOW_BOUNDS, VERSION  # noqa: E402


def obj(p, required=None):
    return dict(type='object', properties=p, required=list(p) if required is None else required, additionalProperties=False)


def num(a=None, b=None):
    return {'type': 'number', **({'minimum': a} if a is not None else {}), **({'maximum': b} if b is not None else {})}


def mapping():
    return {'type': 'object', 'additionalProperties': num()}


arr = {'type': 'array', 'items': num(), 'minItems': 2, 'maxItems': 2}
# 静态 schema 取两种模式增益框的并集（实际区间以题面 gain_bounds 为准，§1.2.5）
TUNB = {k: [min(BOUNDS[k][0], TUN_WINDOW_BOUNDS[k][0]), max(BOUNDS[k][1], TUN_WINDOW_BOUNDS[k][1])] for k in BOUNDS}
subtun = obj({'gains': {**obj({k: num(*b) for k, b in TUNB.items()}, []), 'minProperties': 1}})
subdes = obj({'vdc_v': num(10, 600)})
subest = obj({'parameters': {**obj({k: num(1e-12, 10) for k in FIELDS}, []), 'minProperties': 1}})
robust = obj({'level': {'const': 'L3'}, 'initial_mechanical_angles_rad': {'type': 'array', 'items': num(0, 6.3), 'minItems': 1, 'maxItems': 6},
              'aggregation': {'const': 'mean_margin'}, 'rule': {'type': 'string'}})
margin_g = obj({'guard': mapping(), 'scale_c': num(0), 'formula': {'type': 'string'}})
margin_t = obj({'guard': mapping(), 'scale_c': num(0), 'formula': {'type': 'string'},
                'graded': {'type': 'array', 'items': {'enum': ['overshoot_percent', 'settling_time_s', 'steady_state_error_rpm',
                                                                'peak_sampled_current_vector_a', 'voltage_saturation_fraction']},
                           'minItems': 1, 'uniqueItems': True}})
margin_e = obj({'scale_c': num(0), 'formula': {'type': 'string'}})
base = {'version': {'const': VERSION}, 'family': {'enum': ['F-TUN', 'F-DES', 'F-EST']}, 'difficulty': {'type': 'integer', 'minimum': 1, 'maximum': 5},
        'conventions': {'type': 'string'}, 'prompt': {'type': 'string'},
        'hidden_data': {'type': 'string', 'pattern': '^trusted://r2v6/[a-f0-9]{64}$'}, 'success_criteria': {'type': 'string'}}
consistency = obj({'channels': {'type': 'array', 'items': {'type': 'string'}}, 'scales': {'type': 'array', 'items': num(1e-12)}, 'normalized_rmse_max': num(0, 1)})
extras = [
    {'nominal': mapping(), 'scenario': mapping(), 'limits': mapping(), 'gain_bounds': {'type': 'object', 'additionalProperties': arr},
     'default_gains': mapping(), 'parameter_mismatch_fraction': num(0, 1), 'margin': margin_t, 'robust_acceptance': robust,
     'tuning_mode': {'enum': ['window', 'legacy']}},
    {'nominal': mapping(), 'scenario': mapping(), 'controller_gains': mapping(), 'delta': num(0, 1),
     'submission_bounds': {'type': 'object', 'additionalProperties': arr}, 'feasibility': mapping(), 'margin': margin_g, 'robust_acceptance': robust},
    {'known': mapping(), 'scenario': mapping(), 'excitation': mapping(), 'parameter_bounds': {'type': 'object', 'additionalProperties': arr},
     'columns': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 6, 'maxItems': 6},
     'data': {'type': 'array', 'minItems': 2, 'maxItems': 200, 'items': {'type': 'array', 'minItems': 6, 'maxItems': 6, 'items': num()}},
     'relative_tolerance': num(0, 1), 'consistency': consistency, 'margin': margin_e, 'sample_semantics': {'type': 'string'}}]
pubs = [obj({**base, 'family': {'const': f}, **e}) for f, e in zip(['F-TUN', 'F-DES', 'F-EST'], extras)]
levels = {'type': 'array', 'items': {'enum': ['L1', 'L2', 'L3', 'L1h', 'L2h']}, 'minItems': 1, 'uniqueItems': True}   # hidden.scoring.levels 仅信息性
scoring = {'oneOf': [
    obj({'kind': {'const': 'tuning_v6'}, 'limits': mapping(), 'levels': levels}),
    obj({'kind': {'const': 'minimum_bus_v6'}, 'levels': levels, 'delta': num(0, 1)}),
    obj({'kind': {'const': 'estimation_v6'}, 'fields': {'type': 'array', 'items': {'enum': FIELDS}, 'minItems': 1, 'uniqueItems': True},
         'relative_tolerance': num(0, 1), 'consistency': consistency})]}
hidden = obj({'plant': {**obj({k: num(1e-12) for k in FIELDS}, []), 'minProperties': 1}, 'scenarios': {'type': 'array', 'items': mapping()},
              'scoring': scoring, 'physics_notes': {'type': 'string'}, 'reference': {'type': 'object'}, 'generation': {'type': 'object'},
              'public_sha256': {'type': 'string', 'pattern': '^[a-f0-9]{64}$'}},
             ['plant', 'scoring', 'physics_notes', 'generation', 'public_sha256'])
schema = {'$schema': 'https://json-schema.org/draft/2020-12/schema',
          '$defs': {'public': {'oneOf': pubs}, 'hidden': hidden, 'submission': {'oneOf': [subtun, subdes, subest]},
                    'tuning_submission': subtun, 'design_submission': subdes, 'estimation_submission': subest},
          **obj({'public': {'$ref': '#/$defs/public'}, 'hidden': {'$ref': '#/$defs/hidden'}})}
if __name__ == '__main__':
    Path(__file__).with_name('schema_r2_v6.json').write_text(json.dumps(schema, ensure_ascii=False, indent=2))
    print('written')
