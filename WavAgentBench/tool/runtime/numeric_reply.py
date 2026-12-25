"""Match quantitative reply facts by exact decimal value and their declared unit."""
from decimal import Decimal
import re

NUMBER = r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
AMOUNT = re.compile(
    r'(?<![\w.+−-])(?<!\d,)(?P<sign>[+−-]?)\s*(?P<currency>\$\s*|USD\s+)?'
    r'(?P<inner_sign>[+−-]?)(?P<number>' + NUMBER + r')'
    r'(?!\d|[.,]\d|[eE][+-]?\d)', re.I
)
RATE = r'(?!\s*(?:/|per\b))'
UNIT = {
    'GB': re.compile(r'\s*(?:GB|gigabytes?)\b' + RATE, re.I),
    'USD': re.compile(r'\s*(?:USD|(?:US )?dollars?)\b' + RATE, re.I),
}


def has_quantity(text, expected, unit=None):
    target = Decimal(str(expected))
    for match in AMOUNT.finditer(text):
        sign = match['sign'] + match['inner_sign']
        if len(sign) > 1:
            continue
        value = Decimal(match['number'].replace(',', ''))
        if sign in ('-', '−'):
            value = value.copy_negate()
        if value != target:
            continue
        suffix = text[match.end():]
        if match['currency']:
            if unit in (None, 'USD') and not re.match(r'\w|\s*(?:/|per\b|GB\b|MB\b|EUR\b|CAD\b|AUD\b|%)', suffix, re.I):
                return True
        elif unit:
            if UNIT[unit].match(suffix):
                return True
        elif not re.match(r'\w|\s*%', suffix):
            return True
    return False


def metric_requirements(private):
    """Recognize old standalone amount rules in any order, leaving prose/ID rules intact."""
    facts = {}
    data_readback = private.get('cut_state', {}).get('mode') == 'native_business_replay' and any(
        c['name'] == 'get_data_usage' for c in private['allowed_paths'][0]
    )
    proof = private.get('cut_state', {}).get('state_proof') or {}
    for rule in private['reply_rules']['required']:
        if rule.isdigit() and (proof.get('kind') == 'profile_from_order' or re.fullmatch(r'(?:19|20)\d{2}', rule)):
            facts[rule] = (rule, 'verbatim')
            continue
        if data_readback and rule == '15[.]1':
            facts[rule] = ('15.1', 'GB')
            continue
        # Only replace a full expression for a measurement. An expression that
        # additionally asks for a status or phrase keeps its original semantics.
        match = re.search(r'\d+(?:(?:\[\.\]|\\\.)\d+)?', rule)
        if not match:
            continue
        value = match[0].replace('[.]', '.').replace(r'\.', '.')
        for unit, example in [('GB', f'{value} GB'), ('USD', f'${value}')]:
            if re.fullmatch(rule, example, re.I):
                facts[rule] = (value, unit)
                break
    return facts


# Normalize an integral decimal in a contextual count such as "5.00 CS courses".
# Exclude dotted versions, IDs, signed fragments, larger decimals and file names.
INTEGRAL = re.compile(r'(?<![\w.+−-])([0-9]+)\.0+(?![\w:/-]|\.[\w])')


def contextual_rule(pattern, text):
    views = (text, INTEGRAL.sub(r'\1', text))
    for view in dict.fromkeys(views):
        for match in re.finditer(pattern, view, re.I):
            start, end = match.span()
            if start == end:
                continue
            if view[start].isdigit() and start and (view[start-1].isdigit() or view[start-1] in '.−-'):
                continue
            if view[end-1].isdigit() and re.match(r'\d|[.]\d', view[end:]):
                continue
            return True
    return False


def bounded_rule(pattern, text):
    # Apply exact numeric comparison to standalone counts and their authorized word
    # alternatives. Leave identifiers, years, phone numbers, and address text literal.
    values = []
    words = []
    for option in pattern.split('|'):
        literal = option.removeprefix(r'\b').removesuffix(r'\b').replace(',?', '').replace('[.]', '.')
        if literal.isdecimal() and (len(literal) < 7 or ',?' in option):
            values.append(literal)
        elif re.fullmatch(r'[A-Za-z]+', option):
            words.append(option)
        else:
            # Explicit phone numbers, dates, clock times, filenames and UUIDs are
            # literal evidence rather than measured quantities.
            if any(token in pattern.replace('(?:','(') for token in (':','/','[.]',r'\.','-')) or re.search(r'\d{7,}', pattern):
                return re.search(pattern, text, re.I) is not None
            return contextual_rule(pattern, text)
    return (any(has_quantity(text, n) for n in values) or
            any(re.search(r'\b' + w + r'\b', text, re.I) for w in words))


def matches_rule(pattern, text, quantities):
    if pattern not in quantities:
        # Stay on the historical lexical path for patterns without numeric operands.
        if not re.search(r'\d', pattern):
            return re.search(pattern, text, re.I) is not None
        return bounded_rule(pattern, text)
    amount, unit = quantities[pattern]
    if unit == 'verbatim':
        return re.search(r'(?<![\w.])' + re.escape(amount) + r'(?!\w|[.]\d)', text) is not None
    if has_quantity(text, amount, unit):
        return True
    word = {'2':'two', '4':'four'}.get(amount)
    return bool(word and word in pattern and re.search(r'\b' + word + UNIT[unit].pattern, text, re.I))
