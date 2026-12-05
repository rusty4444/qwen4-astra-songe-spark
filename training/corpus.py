# SPDX-License-Identifier: Apache-2.0
"""Deterministic invented tasks and fail-closed, CPU-only content validators."""
import ast
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import subprocess
import sys

CATEGORIES = ('json', 'math', 'tools', 'python')
BUILTINS = ('len', 'sum', 'min', 'max', 'sorted', 'range', 'enumerate', 'abs', 'str', 'int', 'list', 'dict', 'bool', 'round')
METHODS = ('append', 'get', 'lower', 'upper', 'strip', 'items', 'keys', 'values', 'count')
ALLOWED_NODES = {getattr(ast, name) for name in (
    'Module FunctionDef arguments arg Return Assign AugAssign For If IfExp '
    'Expr ListComp DictComp comprehension List Dict Tuple Set Subscript Slice '
    'Name Load Store Constant BinOp UnaryOp BoolOp Compare Call Attribute keyword '
    'Add Sub Mult Div FloorDiv Mod USub UAdd Not And Or Eq NotEq Lt LtE Gt GtE '
    'In NotIn Is IsNot Pass Break Continue').split()}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate key')
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError('nonfinite JSON')))


def function_schema(name, field):
    return {'type': 'function', 'function': {
        'name': name, 'description': 'Read-only lookup; never modifies data.',
        'parameters': {'type': 'object', 'properties': {field: {'type': 'string'}},
                       'required': [field], 'additionalProperties': False}}}


def python_case(group, offset):
    rows = [{'name': name, 'value': offset + index - 2, 'active': index % 2 == 0}
            for index, name in enumerate(('  LARCH ', 'moss', 'FERN', 'reed'))]
    if group == 0:
        expected = [row['value'] + offset for row in rows]
        body = f"[r['value'] + {offset} for r in rows]"
        description = f"Return each row's value plus {offset}, in input order."
    elif group == 1:
        expected = [row['name'].strip().lower() for row in rows]
        body = "[r['name'].strip().lower() for r in rows]"
        description = 'Return names stripped and lowercased, in input order.'
    elif group == 2:
        expected = [row['value'] for row in rows if row['active']]
        body = "[r['value'] for r in rows if r['active']]"
        description = 'Return values of active rows, in input order.'
    elif group == 3:
        expected = sum(row['value'] for row in rows)
        body = "sum([r['value'] for r in rows])"
        description = 'Return the sum of all values; zero for empty rows.'
    elif group == 4:
        expected = [row['value'] * row['value'] for row in rows]
        body = "[r['value'] * r['value'] for r in rows]"
        description = 'Return the square of each value, in input order.'
    elif group == 5:
        expected = sorted(row['value'] for row in rows)
        body = "sorted([r['value'] for r in rows])"
        description = 'Return all values sorted ascending.'
    elif group == 6:
        expected = {row['name']: row['value'] for row in rows}
        body = "{r['name']: r['value'] for r in rows}"
        description = 'Return a dictionary mapping each name to its value (last duplicate wins).'
    elif group == 7:
        expected = len([row for row in rows if row['value'] > offset])
        body = f"len([r for r in rows if r['value'] > {offset}])"
        description = f'Return the count of rows with value strictly greater than {offset}.'
    elif group == 8:
        expected = [row['name'].upper() for row in rows if row['value'] >= offset]
        body = f"[r['name'].upper() for r in rows if r['value'] >= {offset}]"
        description = f'Return uppercased names where value is at least {offset}, in input order.'
    else:
        expected = [{'label': row['name'], 'double': 2 * row['value']} for row in rows]
        body = "[{'label': r['name'], 'double': 2*r['value']} for r in rows]"
        description = 'Return dictionaries with label equal to name and double equal to twice value, in input order.'
    return rows, expected, body, description


def build_corpus():
    tasks = []
    resources = ('atlas', 'beacon', 'canopy', 'delta', 'estuary', 'fjord', 'grove', 'harbor', 'islet', 'jetty')
    for category in CATEGORIES:
        for group in range(10):
            for variant in range(4):
                number = group * 4 + variant + 1
                task = {'id': f'{category}-{group:02d}-{variant}',
                        'split': 'train' if group < 8 else 'heldout',
                        'category': category, 'group': f'{category}-{group:02d}'}
                if category == 'json':
                    fields = {f'{resources[group]}_code': f'VX-{number:03d}',
                              'units': number + 3, 'sealed': variant % 2 == 0}
                    schema = {'type': 'object', 'properties': {
                        key: {'type': type_name} for key, type_name in
                        ((f'{resources[group]}_code', 'string'), ('units', 'integer'), ('sealed', 'boolean'))},
                        'required': list(fields), 'additionalProperties': False}
                    task.update(prompt=f'Invented inventory facts: {canonical(fields)}. Populate this schema: {canonical(schema)}. Return only the populated JSON object, not the schema.', oracle=fields)
                elif category == 'math':
                    a, b, c = Decimal(number) / 10, Decimal((2, 4, 5, 8)[variant]), Decimal(group + 3) / 100
                    expressions = (
                        (f'({a} + {b}) * {c}', (a + b) * c),
                        (f'{a} * {b} - {c}', a * b - c),
                        (f'{a} / {b} + {c}', a / b + c),
                        (f'({a} - {c}) * {b}', (a - c) * b),
                        (f'{a} + {b} + {c}', a + b + c),
                        (f'{a} * {b} * {c}', a * b * c),
                        (f'{a} - {b} - {c}', a - b - c),
                        (f'({a} + {c}) / {b}', (a + c) / b),
                        (f'{b} - {a} * {c}', b - a * c),
                        (f'{a} * {a} + {c}', a * a + c))
                    expression, expected = expressions[group]
                    task.update(prompt=f'Compute exactly using decimal arithmetic: {expression}. Return only the final decimal number, no explanation.', oracle=str(expected), expression=expression)
                elif category == 'tools':
                    field = f'{resources[group]}_id'
                    name = f'lookup_{resources[group]}'
                    tools = [function_schema(name, field),
                             function_schema(f'search_{resources[group]}', 'query'),
                             function_schema('lookup_weather', 'station')]
                    args = {field: f'R-{number:03d}'}
                    task.update(prompt=f'Read the exact {resources[group]} record with {field} R-{number:03d}; do not search or request weather. Available read-only function schemas: {canonical(tools)}. Return the actual function call as only a JSON object with name and arguments; no explanation.', tools=tools, oracle={'name': name, 'arguments': args})
                else:
                    rows, expected, body, description = python_case(group, variant + 1)
                    tests = [{'rows': rows, 'expected': expected}]
                    for offset in (0, 7):
                        other, _, _, _ = python_case(group, offset)
                        # Independent oracle uses the requested parameter, not the test data's offset.
                        tests.append({'rows': other, 'expected': python_expected(group, variant + 1, other)})
                    tests.extend([{'rows': [], 'expected': python_expected(group, variant + 1, [])},
                                  {'rows': rows + rows[:1], 'expected': python_expected(group, variant + 1, rows + rows[:1])}])
                    task.update(prompt=f'Write a single Python def transform(rows). {description} Rows contain name (string), value (integer), active (boolean). Example input: {canonical(rows)}. Use only pure builtins/list/dict operations; no imports. Return un-fenced function source only.', tests=tests, oracle='def transform(rows):\n    return ' + body)
                tasks.append(task)
    return tasks


def python_expected(group, parameter, rows):
    """Reference loops deliberately differ from candidate comprehension fixtures."""
    result = []
    mapping = {}
    total = 0
    for row in rows:
        value, name = row['value'], row['name']
        if group == 0: result.append(value + parameter)
        elif group == 1: result.append(name.strip().lower())
        elif group == 2 and row['active']: result.append(value)
        elif group == 3: total += value
        elif group == 4: result.append(value ** 2)
        elif group == 5: result.append(value)
        elif group == 6: mapping[name] = value
        elif group == 7 and value > parameter: total += 1
        elif group == 8 and value >= parameter: result.append(name.upper())
        elif group == 9: result.append({'label': name, 'double': value + value})
    if group in (3, 7): return total
    if group == 6: return mapping
    if group == 5: return sorted(result)
    return result


def check_python_ast(source):
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('single function required')
    function = tree.body[0]
    args = function.args
    if (function.name != 'transform' or function.decorator_list or function.returns
            or len(args.args) != 1 or args.args[0].arg != 'rows'
            or args.posonlyargs or args.kwonlyargs or args.defaults or args.kw_defaults
            or args.vararg or args.kwarg or args.args[0].annotation):
        raise ValueError('expected def transform(rows)')
    nodes = list(ast.walk(tree))
    if len(nodes) > 1500:
        raise ValueError('AST too large')
    for node in nodes:
        if type(node) not in ALLOWED_NODES:
            raise ValueError('unsupported AST node')
        if isinstance(node, ast.FunctionDef) and node is not function:
            raise ValueError('nested function')
        if isinstance(node, ast.Name) and (node.id.startswith('_') or node.id in ('transform',)):
            raise ValueError('private/recursive name')
        if isinstance(node, ast.Attribute) and node.attr not in METHODS:
            raise ValueError('unsupported attribute')
        if isinstance(node, ast.Call):
            valid = ((isinstance(node.func, ast.Name) and node.func.id in BUILTINS)
                     or (isinstance(node.func, ast.Attribute) and node.func.attr in METHODS))
            if not valid:
                raise ValueError('unsupported call')
    return tree


CHILD = r'''
import sys, json, resource, builtins
resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
if sys.platform != 'darwin':
    resource.setrlimit(resource.RLIMIT_AS, (256*1024*1024, 256*1024*1024))
# Darwin rejects RLIMIT_AS on this host. CPU/wall/file/fd bounds remain hard;
# trace checks provide an additional sampled RSS guard, not a hard allocation cap.
def guard(frame, event, arg):
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    ceiling = 256*1024*1024 if sys.platform == 'darwin' else 256*1024
    if rss > ceiling:
        raise MemoryError('RSS budget')
    return guard
sys.settrace(guard)
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
payload = json.loads(sys.stdin.read())
safe = {name: getattr(builtins, name) for name in payload['builtins']}
namespace = {'__builtins__': safe}
try:
    exec(compile(payload['source'], '<candidate>', 'exec'), namespace)
    valid = True
    for test in payload['tests']:
        actual = namespace['transform'](test['rows'])
        if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(test['expected'], sort_keys=True, allow_nan=False):
            valid = False
            break
    print('ok' if valid else 'wrong')
except BaseException:
    print('error')
'''


def validate(task, answer):
    """Return a receipt; never treat schema conformance as correctness."""
    receipt = {'id': task['id'], 'accepted': False, 'reason': 'invalid content'}
    if not isinstance(answer, str) or len(answer) > 16000:
        return receipt
    try:
        category = task['category']
        if category == 'python':
            check_python_ast(answer)
            payload = {'source': answer, 'tests': task['tests'], 'builtins': BUILTINS}
            child = subprocess.run([sys.executable, '-I', '-S', '-c', CHILD],
                                   input=canonical(payload), capture_output=True, text=True,
                                   env={}, cwd=Path(__file__).resolve().parent, timeout=3)
            accepted = child.returncode == 0 and child.stdout.strip() == 'ok'
        elif category == 'math':
            accepted = bool(re.fullmatch(r'-?(?:0|[1-9]\d*)(?:\.\d+)?', answer)) and Decimal(answer) == Decimal(task['oracle'])
        else:
            accepted = canonical(strict_json(answer)) == canonical(task['oracle'])
        receipt.update(accepted=bool(accepted), reason='correct' if accepted else 'incorrect answer')
    except (ValueError, SyntaxError, TypeError, InvalidOperation, RecursionError,
            subprocess.TimeoutExpired, OSError):
        receipt['reason'] = 'rejected or bounded execution failed'
    return receipt


def public_task(task):
    return {key: task[key] for key in ('id', 'prompt', 'tools') if key in task}


if __name__ == '__main__':
    for item in build_corpus():
        print(canonical(item))