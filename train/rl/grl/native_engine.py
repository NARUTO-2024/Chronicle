"""Private engine extension, copied alongside the pinned collector engine.

Only the host may invoke native_evaluate. Reference actions are never run in
the agent's environment. This file has no Docker/client startup on import.
"""
from __future__ import annotations

import asyncio
import copy
import datetime
import re
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import subprocess
import types


def _ensure_jsonschema():
    """Provide a minimal pure-Python jsonschema fallback for frozen containers without it (e.g. WebShop)."""
    try:
        import jsonschema  # noqa: F401
        return
    except ModuleNotFoundError:
        pass

    class ValidationError(ValueError):
        pass

    def _type_matches(value, expected):
        if expected == "object":
            return isinstance(value, dict)
        if expected == "array":
            return isinstance(value, list)
        if expected == "string":
            return isinstance(value, str)
        if expected == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected == "boolean":
            return isinstance(value, bool)
        if expected == "null":
            return value is None
        return True

    def validate(instance, schema):
        if not isinstance(schema, dict):
            return
        if "anyOf" in schema:
            for sub in schema["anyOf"]:
                try:
                    validate(instance, sub)
                    break
                except ValidationError:
                    continue
            else:
                raise ValidationError(f"Value did not match anyOf schema: {instance!r}")
        if "oneOf" in schema:
            matched = 0
            for sub in schema["oneOf"]:
                try:
                    validate(instance, sub)
                    matched += 1
                except ValidationError:
                    continue
            if matched != 1:
                raise ValidationError(f"Value matched {matched} schemas in oneOf (expected 1)")
        if "type" in schema:
            expected = schema["type"]
            types_list = expected if isinstance(expected, list) else [expected]
            if not any(_type_matches(instance, t) for t in types_list):
                raise ValidationError(f"Expected type {expected!r}, got {type(instance).__name__}")
        if "enum" in schema and instance not in schema["enum"]:
            raise ValidationError(f"Value {instance!r} not in enum {schema['enum']!r}")
        if isinstance(instance, str):
            if "minLength" in schema and len(instance) < schema["minLength"]:
                raise ValidationError(f"String shorter than minLength {schema['minLength']}")
            if "maxLength" in schema and len(instance) > schema["maxLength"]:
                raise ValidationError(f"String longer than maxLength {schema['maxLength']}")
        if isinstance(instance, (int, float)) and not isinstance(instance, bool):
            if "minimum" in schema and instance < schema["minimum"]:
                raise ValidationError(f"Number {instance} < minimum {schema['minimum']}")
            if "maximum" in schema and instance > schema["maximum"]:
                raise ValidationError(f"Number {instance} > maximum {schema['maximum']}")
        if isinstance(instance, dict):
            for req in schema.get("required", ()):
                if req not in instance:
                    raise ValidationError(f"Missing required property {req!r}")
            props = schema.get("properties") or {}
            addl = schema.get("additionalProperties", True)
            for key, val in instance.items():
                if key in props:
                    validate(val, props[key])
                elif addl is False:
                    raise ValidationError(f"Additional property not allowed: {key!r}")
                elif isinstance(addl, dict):
                    validate(val, addl)
        if isinstance(instance, list):
            items = schema.get("items")
            if isinstance(items, dict):
                for elem in instance:
                    validate(elem, items)

    mod = types.ModuleType("jsonschema")
    mod.ValidationError = ValidationError
    mod.validate = validate
    sys.modules["jsonschema"] = mod


def _sort_awm_static_routes(engine):
    """Ensure static FastAPI path segments precede {param} wildcards on AWM apps."""
    if getattr(engine, "benchmark", None) != "agent_world_model":
        return
    module = getattr(engine, "module", None)
    app = getattr(module, "app", None)
    router = getattr(app, "router", None)
    routes = getattr(router, "routes", None)
    if not isinstance(routes, list) or len(routes) < 2:
        return

    def _seg_rank(seg):
        if ":path" in seg:
            return 2
        if "{" in seg:
            return 1
        return 0

    def _route_key(route):
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None)
        if isinstance(path, str) and methods:
            return (0, tuple(_seg_rank(s) for s in path.split("/") if s))
        return (1, ())

    routes.sort(key=_route_key)


_ensure_jsonschema()


def load_base():
    path = Path(__file__).with_name("native_engine.py")
    if path.resolve() == Path(__file__).resolve():
        raise RuntimeError("Deploy this extension as grl_native_engine.py beside native_engine.py")
    spec = importlib.util.spec_from_file_location("_grl_pinned_native_engine", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# Each correction is tied to the exact upstream grader. A changed upstream
# verifier must be reviewed before a downstream correction can apply to it.
_AWM_LOYALTY = '77e6d6f949990ea42fc8ed2a61bed1a477d2571c2b2a4eecb9cb4e1250cfe1f8'
_AWM_MONTHLY = '4d640c61acb4e761ddb9816e470127ab84b9e06d6e701194589a6830dab02f93'
_AWM_OFFER = 'f44629f6d1681f3099368261d63c20d91c30a2f381ee6d047aacb7113762f6a4'
_AWM_DESK_BOOKING = '4ec9bf673b661f33faef1b700f9434c44f2a5d6adfa8e104203770638c51809b'


def awm_verifier_source(code, digest):
    """Apply source-bound corrections to frozen native AWM verifiers."""
    if hashlib.sha256(code.encode()).hexdigest() != digest:
        raise ValueError('AWM verifier source does not match its frozen digest')
    if digest == '2a187d345eb7db18ec4427ce08a1672389af819e77ef21d77db25489f57c4fcd':
        # The pinned seed sets budget rows 1 through 7 with SQLite strftime('now').
        # Read their month from the immutable initial database, also for historical replay.
        original = "    current_month = '2025-12'"
        if code.count(original) != 1:
            raise ValueError('Frozen budget verifier month assignment changed')
        revised = code.replace(original, """    seed_month = safe_query(initial_db_path,
        "SELECT COUNT(*), MIN(budget_month), MAX(budget_month) FROM monthly_budgets "
        "WHERE user_id=1 AND id BETWEEN 1 AND 7")
    if not seed_month or seed_month[0][0] != 7 or seed_month[0][1] != seed_month[0][2]:
        raise ValueError("Ambiguous current month in frozen budget seed")
    current_month = seed_month[0][1]""")
        return revised, {'revision': 'personal_finance_seed_budget_month_v1', 'upstream_code_sha256': digest,
                         'effective_code_sha256': hashlib.sha256(revised.encode()).hexdigest()}
    if digest == '35460216b6ec5dfaef60ae17de1e4474cfccc4a34dce1889e363aedd99c54c0f':
        # The native create_recurring_purchase schema documents Monday=0, Sunday=6.
        original = 'day_of_week == 1 and'
        if code.count(original) != 1:
            raise ValueError('Frozen weekly-purchase weekday comparison changed')
        revised = code.replace(original, 'day_of_week == 0 and')
        return revised, {'revision': 'recurring_purchase_monday_zero_v1', 'upstream_code_sha256': digest,
                         'effective_code_sha256': hashlib.sha256(revised.encode()).hexdigest()}
    if digest != _AWM_DESK_BOOKING:
        return code, {}
    revised = code.replace('    from datetime import datetime', '    from datetime import datetime\n    import re')
    for field in ('start_time_utc', 'end_time_utc'):
        original = f"datetime.strptime({field}, '%Y-%m-%d %H:%M:%S')"
        normalized = f"datetime.strptime(re.sub(r'\\.0{{1,6}}\\Z', '', {field}), '%Y-%m-%d %H:%M:%S')"
        if revised.count(original) != 1:
            raise ValueError(f'Expected one upstream timestamp parser for {field}')
        revised = revised.replace(original, normalized)
    return revised, {'revision': 'desk_booking_zero_fractional_utc_v1', 'upstream_code_sha256': digest,
                     'effective_code_sha256': hashlib.sha256(revised.encode()).hexdigest()}


def _ungroup_numbers(answer):
    return re.sub(r'(?<![\w,])\d{1,3}(?:,\d{3})+(?!\d|,\d)', lambda m: m[0].replace(',', ''), answer)


def _loyalty_answer(db, answer):
    rows = list(db.execute("""
        SELECT b.name, e.point_balance, c.card_number
        FROM member_brand_enrollments e JOIN brands b ON b.id=e.brand_id
        LEFT JOIN member_cards c ON c.brand_id=b.id AND c.user_id=e.user_id AND c.is_primary=1 AND c.is_active=1
        WHERE e.user_id=1 ORDER BY b.id
    """))
    if not rows:
        return False
    # Accept an unambiguous spoken brand prefix when the same entry includes
    # the database's identifying card (or explicitly reports no primary card).
    known_names = [r[0].lower() for r in db.execute('SELECT name FROM brands')]
    aliases = {}
    for name, _, _ in rows:
        words = name.lower().split()
        aliases[name.lower()] = name
        for n in range(1, len(words)):
            prefix = ' '.join(words[:n])
            if len(prefix) >= 5 and sum(x == prefix or x.startswith(prefix+' ') for x in known_names) == 1:
                aliases[prefix] = name
    brand_re = re.compile(r'\b(?:'+'|'.join(re.escape(x) for x in sorted(aliases,key=len,reverse=True))+r')\b',re.I)
    expected = {brand:(int(balance),card) for brand,balance,card in rows}
    verified = set()
    for turn in _ungroup_numbers(answer).split('\n\n---\n\n'):
        names = list(brand_re.finditer(turn))
        for i,match in enumerate(names):
            brand = aliases[match[0].lower()]
            balance, card = expected[brand]
            end = names[i+1].start() if i+1 < len(names) else len(turn)
            entry = re.split(r'(?<!\d)[.!?](?:\s|$)|;|\n\s*\n',turn[match.end():end],maxsplit=1)[0][:200]
            if card and not re.search(r'(?<![\w-])'+re.escape(card)+r'(?![\w-])',entry,re.I):
                continue
            if not card and not re.search(r'\b(?:no|without)\s+(?:active\s+)?primary|primary.{0,18}\b(?:null|none|inactive|unassigned)\b',entry,re.I):
                continue
            # Exclude date and identifier components when looking for a numeric balance.
            number = r'(?<![\w./-])(\d+)(?![\w/-]|\.\d)'
            explicit = re.findall(number+r'\s*(?:points?|pts)\b',entry,re.I)
            explicit += re.findall(r'\b(?:balance|points?)\s*(?:of|is|at|stands at|[:=])?\s*'+number,entry,re.I)
            if not explicit:
                shorthand = re.match(r'^[\s,:—-]*(?:has|shows|at|with|holds)?\s*'+number+
                                     r'\b(?=\s*(?:,|on |with |but |$))',entry,re.I)
                explicit = [shorthand[1]] if shorthand else []
            if explicit and all(int(x) == balance for x in explicit):
                verified.add(brand)
    return len(verified) == len(rows)


def _monthly_answer(db, answer, as_of, detail=None):
    import calendar
    from decimal import Decimal

    last = as_of.year * 12 + as_of.month - 1
    months = [f'{i // 12:04}-{i % 12 + 1:02}' for i in range(last-5,last+1)]
    expected = {m:(Decimal(0),0) for m in months}
    # Match the report endpoint's UTC calendar-month window, filter and aggregation.
    for month,total,count in db.execute("""
        SELECT substr(p.paid_at,1,7), round(sum(p.amount),2), count(DISTINCT c.id)
        FROM payments p JOIN contracts c ON c.id=p.contract_id
        JOIN freelancer_profiles f ON f.id=c.freelancer_id
        WHERE f.user_id=1 AND c.status='completed' AND substr(p.paid_at,1,7) BETWEEN ? AND ?
        GROUP BY substr(p.paid_at,1,7)
    """,(months[0],months[-1])):
        expected[month] = (Decimal(str(total)),count)
    if detail is None:
        detail = {}
    detail['window_utc'] = [months[0],months[-1]]
    detail['expected'] = {m:{'earnings':str(a),'contracts':c} for m,(a,c) in expected.items()}
    def mismatch(reason,line):
        detail.update(reason=reason, public_excerpt=line[:360])
        return False
    names = {name.lower(): i for i in range(1,13) for name in (calendar.month_name[i],calendar.month_abbr[i])}
    words = '|'.join(sorted(names,key=len,reverse=True))
    month_re = re.compile(r'\b(?:(?P<iso>\d{4}[-/](?:0[1-9]|1[0-2]))|(?P<name>'+words+r')\b(?:[ ,]+(?P<year>20\d\d)\b)?)',re.I)
    def month_key(m):
        if m['iso']:
            return m['iso'].replace('/','-')
        if m['year']:
            return f"{m['year']}-{names[m['name']]:02}"
        return next((v for v in months if int(v[-2:]) == names[m['name']]),None)
    count_words = 'zero one two three four five six seven eight nine ten'.split()
    cardinal = r'(?:\d+|'+'|'.join(count_words)+r')'
    count_re = re.compile(r'\b('+cardinal+r')\s+(?:distinct\s+|completed\s+)?contracts?\b|\bcontracts?(?:_count)?\s*[:=]\s*('+cardinal+r')\b')
    value = r'(?:\d+(?:\.\d{1,2})?|zero)'
    money_re = re.compile(r'(?:\$|\busd\s*)\s*('+value+r')\b|\b('+value+r')\s*(?:dollars|usd)\b|\b(?:earnings|amount|total)\s*[:=]\s*('+value+r')\b')
    numeric = lambda token: count_words.index(token) if token in count_words else Decimal(token)
    sparse = False
    proven_amount, proven_count = set(), set()
    joined = _ungroup_numbers(answer).lower()
    for turn in joined.split('\n\n---\n\n'):
        sentences = re.split(r'(?<=[.!?])\s+|\n',turn)
        for line in sentences:
            remaining = re.search(r'\b(?:other|remaining)\s+(?:('+cardinal+r')\s+)?(?:months?\s+)?(?:in (?:that|the) (?:window|period)\s+)?(?:had|have|show(?:ed|ing)?|return(?:ed)?|were|are|with|at|set at|set to)\s+(?:no\b|zero\b|nothing|none|empty|\$0\b)',line)
            if remaining:
                zero_months = sum(count == 0 for _,count in expected.values())
                if remaining[1] and numeric(remaining[1]) != zero_months:
                    return mismatch('wrong_count_of_empty_months',line)
                sparse = True
            sparse |= bool(re.search(r'\bno (?:other|remaining) (?:months?|completed[- ]contracts?|earnings|payments)\b',line))
            matches = list(month_re.finditer(line))
            # A zero claim can apply to several explicitly listed months.
            for idx, m in enumerate(matches):
                after = line[m.end():]
                if not re.match(r'\s*(?:each\s+)?(?:had|have|show(?:ed|s|ing)?|were|are|returned|with|at)\s+(?:no|zero)\s+(?:completed[- ]contract\s+)?(?:dollars|contracts?|income|earnings|payments|activity)\b',after):
                    continue
                j = idx
                group = {month_key(m)}
                while j:
                    gap = line[matches[j-1].end():matches[j].start()].strip()
                    if gap not in {',', 'and', ', and', 'through', 'to', '–', '-', '—'}:
                        break
                    left,right = month_key(matches[j-1]),month_key(matches[j])
                    group.add(left)
                    if gap in {'through','to','–','-','—'} and left in months and right in months:
                        group.update(months[months.index(left):months.index(right)+1])
                    j -= 1
                if any(key not in expected or expected[key] != (0,0) for key in group):
                    return mismatch('wrong_zero_months',line)
                proven_amount.update(group);proven_count.update(group)
            if not matches:
                grand = re.search(r'\b(?:grand total|six[- ]month total|total(?: earnings)? (?:of|was|is|comes to)|totaling|totalled|totaled)\s*:?\s*\$([0-9]+(?:\.\d+)?)',line)
                if grand and Decimal(grand[1]) != sum(value[0] for value in expected.values()):
                    return mismatch('wrong_grand_total',line)
            if re.search(r'\b(?:six|6)[- ]months?\b|\bwindow\b|\brow set\b',line):
                for first,last_month in zip(matches,matches[1:]):
                    if re.fullmatch(r'\s*(?:through|to|[-–—])\s*',line[first.end():last_month.start()]):
                        def month_number(m):
                            return int(m['iso'][-2:]) if m['iso'] else names[m['name']]
                        if (month_number(first),month_number(last_month)) != (int(months[0][-2:]),int(months[-1][-2:])):
                            return mismatch('wrong_six_month_window',line)
            for i,m in enumerate(matches):
                key = month_key(m)
                sep = line[matches[i-1].end():m.start()] if i else None
                # A month list followed by several amounts is ambiguous. Tables
                # and individual month entries supply independently bound evidence.
                if sep is not None and re.fullmatch(r'\s*(?:,|and|,\s*and|through|to|[-–—])\s*',sep):
                    continue
                end = matches[i+1].start() if i+1 < len(matches) else len(line)
                entry = line[m.end():end]
                # Look for a month-to-values assertion, excluding discussion of
                # the window, a later grand total, and numbers merely in prose.
                lead = re.match(r'\s*(?:[:=,|—–-]\s*|(?:with|at|on|of|earned|earnings|show(?:s|ed)?|had|has|was|is)\s+)*(?=(?:\$|usd\b|\d|no\b|zero\b|one\b|two\b|three\b|contracts?\s*:))',entry)
                if not lead:
                    continue
                entry = re.split(r';|\b(?:grand total|total of|across both|across all|six-month total)\b|,\s*(?:for|and) a total',entry,maxsplit=1)[0][:145]
                amounts = [numeric(next(x for x in v.groups() if x)) for v in money_re.finditer(entry)]
                counts = [numeric(next(x for x in v.groups() if x)) for v in count_re.finditer(entry)]
                if '|' in entry and (table:=re.match(r'\s*\|\s*\$?(\d+(?:\.\d+)?)\s*\|\s*(\d+)\b',entry)):
                    amounts = [Decimal(table[1])];counts=[int(table[2])]
                if re.match(r'\W*(?:(?:had|has|shows?|was|with)\s+)?(?:no|zero)\s+(?:completed[- ]contract\s+)?(?:earnings|income|payments|activity|contracts)\b',entry):
                    amounts.append(Decimal(0));counts.append(0)
                if amounts or counts:
                    if key not in expected or any(v != expected[key][0] for v in amounts) or any(v != expected[key][1] for v in counts):
                        return mismatch('wrong_month_row',line)
                    if amounts: proven_amount.add(key)
                    if counts: proven_count.add(key)
    detail['matched_amounts'] = sorted(proven_amount)
    detail['matched_counts'] = sorted(proven_count)
    detail['explicit_sparse_report'] = sparse
    if not any(count for _,count in expected.values()):
        return bool(re.search(r'\b(?:zero|no)\s+(?:completed[- ]contract\s+)?(?:earnings|payments|contracts)\b',joined)
                    and re.search(r'\b(?:six|6)[- ]months?\b',joined))
    return all((m in proven_amount and m in proven_count) or (sparse and not count)
               for m,(_,count) in expected.items())


def _offer_completed(initial, final, calls):
    columns = 'id, candidate_profile_id, job_requisition_id, compensation_details, equity_metadata, start_date, status'
    select = 'SELECT ' + columns + ' FROM offer'
    before = {r[0]:r for r in initial.execute(select)}
    after = {r[0]:r for r in final.execute(select)}
    new_ids = after.keys() - before.keys()
    if len(new_ids) != 1 or any(after.get(k) != row for k,row in before.items()):
        return False
    rounds = list(final.execute('SELECT completed_at FROM interview_round WHERE candidate_profile_id=512 AND job_requisition_id=60'))
    if not rounds or not all(row[0] for row in rounds):
        return False
    new_id, = new_ids
    _, candidate, job, salary, equity, start, status = after[new_id]
    if (candidate,job) != (512,60):
        return False
    def norm(s):
        return ' '.join(_ungroup_numbers(s or '').lower().split())
    # Preserve the upstream verifier's formatting tolerances and field requirements.
    pay,eq = norm(salary),norm(equity)
    if not (start == '2026-09-01' and status == 'accepted' and
            'base £52000' in pay and 'bonus' in pay and '10%' in pay and
            '0.03%' in eq and ('vesting over 4 years' in eq or '4 years' in eq) and 'cliff' in eq):
        return False
    sent = False
    for call in calls:
        args = call['arguments']
        if isinstance(args, str):
            args = json.loads(args)
        if (call['name'] == 'create_offer' and args.get('candidate_profile_id') == 512
                and args.get('job_requisition_id') == 60 and args.get('status') == 'sent'
                and norm(args.get('compensation_details')) == norm(salary)
                and norm(args.get('equity_metadata')) == norm(equity) and args.get('start_date') == start):
            sent = True
        if sent and call['name'] == 'update_offer' and args.get('offer_id') == new_id and args.get('status') == 'accepted':
            return True
    return False


def revised_awm_result(digest, initial_path, final_path, answer, calls, as_of):
    from contextlib import closing
    import sqlite3

    if digest not in {_AWM_LOYALTY, _AWM_MONTHLY, _AWM_OFFER}:
        return None
    details = {}
    with closing(sqlite3.connect(Path(final_path).resolve().as_uri()+'?mode=ro', uri=True)) as final:
        if digest == _AWM_LOYALTY:
            success = _loyalty_answer(final, answer)
            revision = 'loyalty_scoped_enrollment_values_v1'
        elif digest == _AWM_MONTHLY:
            success = _monthly_answer(final, answer, as_of, details)
            revision = 'monthly_completed_contracts_utc_v1'
        else:
            with closing(sqlite3.connect(Path(initial_path).resolve().as_uri()+'?mode=ro', uri=True)) as initial:
                success = _offer_completed(initial, final, calls)
            revision = 'new_offer_sent_then_accepted_v1'
    return {'status':'valid','y':int(success),'evidence':{'evaluator':'gander.awm_verified_revision',
            'revision':revision,'upstream_code_sha256':digest,'utc_evaluation_date':as_of.isoformat(),'checks':details}}


async def evaluate_engine(engine, acceptance, final_answer="", calls=()):
    """Evaluate the live isolated state; return null on infrastructure errors."""
    source = engine.benchmark
    if source == "webshop":
        if acceptance.get("kind") != "native_reward" or acceptance.get("success") != "reward == 1.0":
            raise ValueError("WebShop pass criterion is not the frozen reward == 1.0 contract")
        reward_file = engine.private / "native_reward.json"
        reward = json.loads(reward_file.read_text()) if reward_file.exists() else {"reward": 0.0, "done": False}
        value = float(reward["reward"])
        if not 0 <= value <= 1:
            raise ValueError("Native WebShop reward outside [0,1]")
        return {"status": "valid", "y": int(bool(reward["done"]) and value == 1.0),
                "evidence": {"evaluator": "web_agent_site.engine.goal.get_reward", "native_reward": value,
                             "done": bool(reward["done"]), "pass_condition": "done and reward == 1.0"}}
    if source == "agent_world_model":
        if acceptance.get("kind") != "native_pure_code":
            raise ValueError("AWM requires the frozen pure-code native verifier")
        row = None
        with engine.relocate(acceptance["file"]).open() as stream:
            for number, line in enumerate(stream, 1):
                if number == acceptance["line"]:
                    row = json.loads(line)
                    break
        if row is None:
            raise ValueError("Frozen AWM verifier line missing")
        code = row.get("verification", {}).get("code", row.get("code"))
        if not isinstance(code, str) or hashlib.sha256(code.encode()).hexdigest() != acceptance["code_sha256"]:
            raise ValueError("Frozen AWM verifier code hash changed")
        initial = engine.private / "initial.db"
        if not initial.is_file() or not engine.database.is_file():
            raise RuntimeError("AWM initial/final database missing")
        digest = acceptance['code_sha256']
        now = datetime.datetime.now(datetime.timezone.utc).date()
        revised = revised_awm_result(digest, initial, engine.database, final_answer, calls, now)
        if revised is not None:
            return revised
        # The pinned native image omits the official verifier's heavy import
        # dependencies. Load them in a private subprocess, preserving the task
        # engine's original FastAPI/MCP environment and the upstream verifier.
        code, revision_evidence = awm_verifier_source(code, digest)
        packet = {'code':code,'code_sha256':hashlib.sha256(code.encode()).hexdigest(),
                  'entrypoint':acceptance['entrypoint'],'initial_db':str(initial),
                  'final_db':str(engine.database),'final_answer':final_answer}
        completed = await asyncio.to_thread(subprocess.run,
            [sys.executable,'-B',str(Path(__file__).with_name('awm_verifier_process.py'))],
            input=json.dumps(packet),text=True,capture_output=True,timeout=180)
        if completed.returncode:
            raise RuntimeError('Official AWM verifier subprocess failed: '+completed.stderr[-1500:])
        result = json.loads(completed.stdout)
        if result.get("execution_status") != "success":
            return {"status": "infrastructure_error", "y": None,
                    "evidence": {"evaluator": "awm.core.verify.execute_code_verifier", "result": result}}
        return {"status": "valid", "y": int(result["result"] == "complete"),
                "evidence": {"evaluator": "awm.core.verify.execute_code_verifier", "result": result,
                             "code_sha256": acceptance["code_sha256"],
                             "dependency_manifest_sha256": os.environ['GANDER_AWM_VERIFIER_MANIFEST_SHA256'],
                             "runtime": "isolated_official_verifier_subprocess", **revision_evidence}}
    if source == "nvidia_workplace":
        if acceptance.get("kind") != "native_state_comparison":
            raise ValueError("NVIDIA native state-comparison contract missing")
        from resources_servers.workplace_assistant import utils
        original = utils.execute_actions_and_reset_state
        # Native is_correct normally replays predicted actions. Substitute a
        # deep copy of the actual live state for its first environment, so the
        # reward is about actual execution, including any user-side state.
        calls = 0
        def environments(actions):
            nonlocal calls
            calls += 1
            if calls == 1:
                return copy.deepcopy(engine.environment)
            return original(actions)
        utils.execute_actions_and_reset_state = environments
        try:
            passed = utils.is_correct([], acceptance["ground_truth"], "")
        finally:
            utils.execute_actions_and_reset_state = original
        if calls != 2 or type(passed) is not bool:
            raise ValueError("Native NVIDIA state comparator contract changed")
        return {"status": "valid", "y": int(passed),
                "evidence": {"evaluator": "resources_servers.workplace_assistant.utils.is_correct",
                             "predicted_state": "deep_copy_of_live_engine", "reference_state": "separate_fresh_native_state",
                             "reference_actions_executed_in_live_environment": False}}
    return {"status": "unavailable", "y": None, "evidence": {"reason": "native_source_not_implemented", "source": source}}


def protocol_type(base):
    _ensure_jsonschema()

    class Protocol(base.Protocol):
        async def request(self, packet):
            if packet.get("op") != "native_evaluate":
                if packet.get("op", "initialize") in {"init", "initialize"}:
                    import random
                    seed = int(packet.get("environment_seed", 20261106))
                    random.seed(seed)
                    try:
                        import numpy as np
                        np.random.seed(seed % (2**32))
                    except ImportError:
                        pass
                seed_options = packet.get('awm_initial_state')
                if seed_options and packet.get('op') in {'init','initialize'}:
                    from awm_initial_state import native_seed_hook
                    with native_seed_hook(base, seed_options):
                        value = await super().request(packet)
                    value['initialization_audit']['awm_group_seed'] = json.loads(
                        (Path(seed_options['directory'])/'READY.json').read_text())
                elif packet.get("op") == "call" and getattr(self.engine, "benchmark", None) == "agent_world_model":
                    try:
                        value = await super().request(packet)
                        if packet.get("name") in {"create_offer", "update_offer"} and not value.get("result",{}).get("isError"):
                            if not hasattr(self, "_offer_actions"):
                                self._offer_actions = []
                            self._offer_actions.append({"name":packet["name"],"arguments":packet.get("arguments",packet.get("args",{}))})
                    except Exception as exc:
                        msg = str(exc)
                        if (
                            type(exc).__name__ == "ValidationError"
                            or msg == "Unknown native agent tool or invalid arguments"
                            or msg == "Engine is not initialized"
                        ):
                            raise
                        return {"ok": True, "result": {"isError": True, "error": f"{type(exc).__name__}: {msg}"[:1500]}}
                else:
                    value = await super().request(packet)
                if packet.get("op", "initialize") in {"init", "initialize"}:
                    engine = self.engine
                    _sort_awm_static_routes(engine)
                    if hasattr(engine, "tables"):
                        initial = engine.tables()
                    elif engine.benchmark == "webshop":
                        state = engine.server.user_sessions[engine.environment.session]
                        initial = {"goal": state["goal"], "page": engine.last_observation,
                                   "product_prices": engine.server.product_prices}
                    else:
                        initial = {"audit": engine.audit, "snapshot": value.get("snapshot")}
                    value["initialization_audit"]["rl_initial_state_sha256"] = base.fingerprint(initial)
                return value
            if self.engine is None:
                raise ValueError("Native evaluation before initialization")
            try:
                result = await evaluate_engine(self.engine, packet["acceptance"], packet.get("final_answer", ""), getattr(self,"_offer_actions",()))
            except Exception as error:
                result = {"status": "infrastructure_error", "y": None,
                          "evidence": {"error_type": type(error).__name__, "message": str(error)[:1500]}}
            return {"ok": True, "result": result}
    return Protocol


def main():
    base = load_base()
    base.Protocol = protocol_type(base)
    # Native initialization prints imports/progress. Preserve the collector's
    # private JSON-lines stdout transport and send diagnostics to stderr.
    sys.dont_write_bytecode = True
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    asyncio.run(base.serve(sys.stdin, output))


if __name__ == "__main__":
    main()
