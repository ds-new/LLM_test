"""Do the equations in a reply hold? (exploratory item X4, fixed on 2026-12-26 before any result of the suite; written and tested on
starting-model replies to scratch tasks only, where it reads a step in 92% of the Qwen3-4B and 87% of the GLM-4-9B replies and finds a false one in 11% and 28%)
Every step  expression = value  whose expression holds only numbers is recomputed. A step is false when no reasonable reading of the expression comes within 5% of the
number written for it (or within half a unit of its last digit, when that is more). Readings: ordinary precedence; and everything behind a slash as the denominator, because replies
write 'a / b * c' for a / (b c). Powers of ten that follow a number belong to it. Steps with variables, unit conversions without an operation, and lines that cannot be
read are skipped, never counted as false."""
import ast, math, operator, re

TOL = .05
SUP = str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺', '0123456789-+')
UNIT = (r'(?:%|°\s?[CF]|°|µm|μm|Ω|ohms?|kg|mg|g|km|cm|mm|nm|m|min|ms|µs|μs|s|hours?|hrs?|h|kN|MN|mN|N|GPa|MPa|kPa|Pa|bar|kJ|MJ|mJ|J|kWh|Wh|kW|MW|mW|W|kV|mV|V|mA|A|kHz|MHz|GHz|Hz|mH|µH|μH|H|µF|μF|nF|pF|F|K|C|'
        r'liters?|litres?|L|mL|mol|rad|deg|degrees?|keV|MeV|eV|mT|T|Wb|lm|lx|dB|rpm|people|persons?|days?|weeks?|months?|years?|dollars?|USD|units?|items?|cans?|bags?|boxes?|tiles?|rolls?|cups?|slices?|kcal|cal)')
UNITS = re.compile(rf'(?<![A-Za-z_])(?<=[\d)\]\s*/·]){UNIT}(?:\s*\*\*\s*\(?-?\d+\)?)?(?:\s*[/*·]\s*{UNIT}(?:\s*\*\*\s*\(?-?\d+\)?)?)*(?![A-Za-z_(])')
FUN = {'sqrt': math.sqrt, 'ln': math.log, 'log': math.log, 'log10': math.log10, 'exp': math.exp, 'sin': math.sin, 'cos': math.cos, 'tan': math.tan, 'tanh': math.tanh, 'arctan': math.atan, 'atan': math.atan}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}


def _frac(s):          # \frac{a}{b}, innermost first
    p = re.compile(r'\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}')
    while (t := p.sub(r'((\1)/(\2))', s)) != s: s = t
    return s


def normal(s):
    s = s.replace('−', '-').replace('–', '-').replace('\\left', '').replace('\\right', '').replace('\\,', ' ').replace('\\;', ' ').replace('\\!', '').replace('\\%', '%').replace('\\$', '').replace('\\approx', '=').replace('≈', '=').replace('≃', '=').replace('\\simeq', '=')
    s = re.sub(r'\\(?:text|mathrm|textbf|mathbf|operatorname)\s*\{([^{}]*)\}', r' \1 ', s); s = re.sub(r'\\\(|\\\)|\\\[|\\\]|\$|\*\*(?=[A-Za-z])|`', ' ', s)
    s = re.sub(r'\\sqrt\s*\{([^{}]*)\}', r'sqrt(\1)', s); s = _frac(s); s = re.sub(r'\\sqrt\s*\{([^{}]*)\}', r'sqrt(\1)', s); s = _frac(s); s = re.sub(r'√\s*\(', 'sqrt(', s); s = re.sub(r'√\s*(\d+(?:\.\d+)?)', r'sqrt(\1)', s)
    s = re.sub(r'\\(ln|log|exp|sin|cos|tan|tanh)\b', r'\1', s); s = s.replace('\\times', '*').replace('\\cdot', '*').replace('\\div', '/').replace('\\pi', 'π').replace('×', '*').replace('·', '*').replace('⋅', '*').replace('÷', '/')
    s = re.sub(r'([\d)A-Za-zΩ°])([⁻⁺]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)', lambda m: f'{m[1]}**({m[2].translate(SUP)})', s); s = re.sub(r'\^\s*\{([^{}]*)\}', r'**(\1)', s); s = re.sub(r'\^\s*(-?\d+(?:\.\d+)?)', r'**(\1)', s); s = re.sub(r'\^\s*\(', '**(', s)
    s = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s); s = s.replace('[', '(').replace(']', ')').replace('{', '(').replace('}', ')')
    s = re.sub(r'(\d(?:[\d.]*)?)\s*\*\s*10\s*\*\*\s*\(?\s*(-?\+?\d+)\s*\)?', lambda m: f'{m[1]}e{int(m[2])}', s); s = re.sub(r'(?<![\d.])10\s*\*\*\s*\(?\s*(-?\+?\d+)\s*\)?', lambda m: f'1e{int(m[1])}', s)
    return s


def bare(s):          # units away, percent into a factor, pi in, implicit products
    s = re.sub(r'(\d(?:[\d.]*)(?:e[+-]?\d+)?)\s*%', r'(\1/100)', s); s = UNITS.sub(' ', s); s = s.replace('π', ' 3.141592653589793 ')
    s = re.sub(r'\(\s*\)', '', s); s = re.sub(r'(?<=[\d.)])\s*(?=\()', '*', s); s = re.sub(r'(?<=\))\s*(?=[\d.])', '*', s); s = re.sub(r'(?<=\d)\s+(?=3\.141592653589793)|(?<=3\.141592653589793)\s+(?=\d|\()', '*', s)
    return s.strip().rstrip('.,;:').strip()


def value(s):
    s = (s or '').strip()
    if not s or len(s) > 160: return None
    try: tree = ast.parse(s, mode='eval').body
    except (SyntaxError, ValueError, MemoryError, RecursionError): return None
    def go(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float): return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)): return -go(n.operand) if isinstance(n.op, ast.USub) else go(n.operand)
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            a, b = go(n.left), go(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 60 or abs(a) > 1e60): raise ValueError
            return OPS[type(n.op)](a, b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUN and len(n.args) == 1 and not n.keywords: return FUN[n.func.id](go(n.args[0]))
        raise ValueError
    try: v = go(tree)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError, RecursionError): return None
    return v if isinstance(v, float) and math.isfinite(v) else None


def readings(s):
    out = [value(s)]
    if '/' in s:          # everything behind the last slash at the outer level is the denominator
        d = 0
        for i in range(len(s) - 1, -1, -1):
            d += (s[i] == ')') - (s[i] == '(')
            if s[i] == '/' and d == 0: a, b = value(s[:i]), value(s[i + 1:]); out.append(a / b if a is not None and b else None); break
    return [v for v in out if v is not None]


LABEL = re.compile(r'^.*[A-Za-z_:,?]\)?:?\s+(?=-?[\d(]|sqrt|ln|log|exp)'); NUMBER = re.compile(r'-?\d+(?:\.\d+)?(?:e[+-]?\d+)?'); OPERATION = re.compile(r'[\d)]\s*(?:\*\*|[*/+-])\s*[\d(.s]|sqrt|ln|log|exp|sin|cos|tan')


def steps(text):
    """[(expression, number written for it, best value found, true or false)] for every step that can be recomputed. A step is 'expression = number' in one line, or the same
    quantity on two lines in a row ('P = 8.68**2 * 10.89', then 'P = 824.2'). 'Expression = expression' is left out: replies also use it to run on (a * b = c * d = e)."""
    i = max(text.rfind('{"answer"'), text.rfind('```json')) if '"answer"' in text else -1; out = []; before = None
    for line in re.split(r'\s#[^\n]*|\n|(?<=[^\d]);|, so |\. (?=[A-Z])|→|=>|\\\\', text[:i] if i >= 0 else text):
        raw = re.split(r'(?<![<>!≤≥])=', re.sub(r'^\s*(?:\d+[.)]|[-*•])\s+', '', normal(line))); part = [bare(p) for p in raw]
        if not line.strip(): continue
        name = re.sub(r'\s', '', raw[0]); pairs = list(zip(part, part[1:]))
        if len(part) > 1 and before and before[0] == name and re.search('[^\\W\\d]', name): pairs.insert(0, (before[1], part[1]))
        before = (name, part[-1]) if len(part) > 1 else None
        for a, b in pairs:
            a, b = LABEL.sub('', a), re.sub(r'\s+(?:[A-Za-z(].*)?$', '', b) if NUMBER.match(b) and not OPERATION.search(b) else b          # words in front of the expression ('Tax: 80 * 0.07') and behind the number
            if not OPERATION.search(a): continue
            vals = readings(a) if NUMBER.fullmatch(b) and float(b) else []          # '... = 0' is an equation to be solved, not a result
            if not vals: continue
            m = re.fullmatch(r'-?\d+(?:\.(\d+))?(?:e([+-]?\d+))?', b); last = 10. ** (int(m[2] or 0) - len(m[1] or '')) if m[1] or m[2] else 1.
            w = float(b); v = min(vals, key=lambda v: abs(v - w)); out.append((a, w, v, abs(v - w) <= max(TOL * abs(v), .5001 * last)))
    return out


def judge(text):
    s = steps(text or ''); return dict(steps=len(s), false=sum(not x[3] for x in s))
