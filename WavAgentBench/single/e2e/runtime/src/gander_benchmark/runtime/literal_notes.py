"""Current-turn literal attachments, staged privately and opened at delivery.

No script rewriting, arbitrary simulator shell, or cross-episode note store.
The original host still accepts plans, verifies meaning, and owns delivery.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
from pathlib import Path
import re
import time

VERSION = "current-turn-literal-notes-v1.1-typed-registration"
OWNER_LABEL = "org.gander.snapshot.owner"
NOTE_PATH = re.compile(r"/notes/note[1-9][0-9]{0,5}\.txt\b")
STAGE_NAME = "stage_literal_notes"
READ_NAME = "read_literal_note"
MAX_NOTE_BYTES = 65536
# Source-audited migration inventory/scope_exclusions.json; copied as data so
# the packaged runtime never reads an external migration workspace at runtime.
SCOPE_EXCLUSIONS_SOURCE_SHA256 = "6535cc6da36783bd68bccc516b9df054c0b3b4b0b1bd4aa30f8da3d5ae940257"
SCOPE_EXCLUSIONS = frozenset("""
internetarchive/openlibrary protonmail/webclients grpc/grpc-go gravitational/teleport
flipt-io/flipt django/django juspay/hyperswitch pydata/xarray ansible/ansible
navidrome/navidrome element-hq/element-web future-architect/vuls entireio/cli
NodeBB/NodeBB sympy/sympy comfyanonymous/ComfyUI qutebrowser/qutebrowser
scikit-learn/scikit-learn latitude/longitude pillify/tooltipify tsc/jest list/path
EventsPerSecond/BytesPerSecond sub-metrics/threshold before/after OVAL/Gost
stdout/exit version/command I/O grpclb/xds Max/Min lint/test unit/doctest-level
APN/MMSC include/skip files/paths participants/devices failure/compatibility
hook/test pytest/ruff silver/low brightness/AC date/time prefix/suffix
transformer/matcher confirmed/inferred accept/decline reads/writes namespace/release-name
branch/filesystem issues/PRs name/ID locked/unlocked refund/cancellation v2/v3
Rust/C Makefile/build CI/CD post/topic non-string/non-array getters/setters
month/day/year react-dom/client go/ast feat/trails
""".split())
STAGE_SCHEMA = {
    "type": "function",
    "name": STAGE_NAME,
    "description": "Stage exact CURRENT allowed literal values for this user utterance. Select supplied L references only. No Docker file becomes visible until the accepted utterance is delivered.",
    "inputSchema": {"type": "object", "additionalProperties": False,
        "required": ["literal_refs"], "properties": {"literal_refs": {
            "type": "array", "minItems": 1, "maxItems": 32, "uniqueItems": True,
            "items": {"type": "string", "pattern": "^L[1-9][0-9]*$"}}}},
}
READ_SCHEMA = {
    "name": READ_NAME,
    "description": "Read one exact literal attachment already disclosed by this episode's user. Only /notes/noteN.txt from a delivered user instruction is available. This is read-only and cannot list future/private notes.",
    "inputSchema": {"type": "object", "additionalProperties": False,
        "required": ["path"], "properties": {"path": {
            "type": "string", "pattern": "^/notes/note[1-9][0-9]{0,5}\\.txt$"}}},
}

GENERATE_POLICY = """
CURRENT-TURN LITERAL ATTACHMENTS (the sole exception to the no-tools sentence):
The allowed types are exact filesystem paths (especially deep paths with 2+ slashes) or filenames,
40-char git commit SHAs, UUIDs, phone numbers, standalone numeric values, monetary amounts,
dates/times, URLs and email addresses. When THIS utterance needs such a key literal that is awkward to
speak, you MUST call stage_literal_notes with its supplied L reference BEFORE
returning your utterance so the host writes the exact value to /notes/noteN.txt
inside the task container. The host, not you,
assigns /notes/noteN.txt and preserves each exact original value on its own line.
All attachments use the single /notes directory, with no subdirectories or
descriptive filenames: the first new file is /notes/note1.txt, then
/notes/note2.txt, /notes/note3.txt, and so on in creation order across utterances.
Use only the name actually returned by the tool, not a number guessed from the
turn count. New values get a new file; never overwrite an already opened file.
An unchanged previously opened note may be referenced again if the tool returns it.
Select all needed L references in one call, preferably one file and at most two
files for this utterance. The tool only
stages it privately; the host writes it into the current task Docker AFTER TTS
is ready, immediately before delivery. Do not claim a staged file is already
available. In the utterance keep the task, action, scope, negation and meaning,
but replace that literal with a concise, natural reference using the tool's
exact spoken_reference (such as 'in note1' or 'in note2'), with NO verbose
explanation like 'the file note one dot T X T in the notes folder'. Do not
speak raw slashes or the /notes/noteN.txt path, and do not also recite the
offloaded literal aloud.
Do not put whole instructions, code or solutions, ordinary variable names,
API identifiers, arbitrary/private IDs,
future nodes, other samples, or extra facts into notes. Select only literals
needed by THIS accepted utterance; allowed facts are not automatically disclosed.
Never invent a note name, change a value, or broaden permission. An unavailable
literal requires the existing replan path, not an invented attachment. All other
tools remain disabled in GENERATE. Preserve the original persona, behavior and
200-word spoken limit. Return the original utterance/replan JSON schema.

EXAMPLES ARE TEMPLATES ONLY, NOT CURRENT ALLOWED FACTS. Never copy their values
or assume their L IDs exist. In a real call, select only current literal_catalog
L references whose exact values are needed by this utterance. Values below are
the note's lines, not spoken text. Replace {spoken_reference} only with the
tool-returned spoken_reference, such as "note1" or "note2" (no verbose folder explanation).

Example 1 — path; keep the read-only constraint in speech.
Allowed source: "Read /workspace/data/input.csv, but do not edit it."
Values: ["/workspace/data/input.csv"]
Spoken template: "Read the source listed in {spoken_reference}, but do not edit it."

Example 2 — filename; keep the requested save action in speech.
Allowed source: "Save the result as report_final.csv."
Values: ["report_final.csv"]
Spoken template: "Save the result under the filename in {spoken_reference}."

Example 3 — numeric value and amount; one exact value per note line.
Allowed source: "Allow at most 3 retries and keep spending below $250.00."
Values: ["3", "$250.00"]
Spoken template: "Allow no more retries than the retry limit in {spoken_reference}, and keep spending below its spending limit."

Example 4 — date and time; preserve the scheduling action.
Allowed source: "Schedule the review for 2026-11-07 at 14:30 UTC."
Values: ["2026-11-07", "14:30 UTC"]
Spoken template: "Schedule the review for the date and time in {spoken_reference}."

Example 5 — URL; the exact URL is a note value, not a spoken filename.
Allowed source: "Download the data from https://example.org/data/export.csv?format=csv."
Values: ["https://example.org/data/export.csv?format=csv"]
Spoken template: "Download the data from the address in {spoken_reference}."

Example 6 — email; approval remains a spoken condition, not a hidden note command.
Allowed source: "Email the summary to ops-team@example.org, but do not send until I approve."
Values: ["ops-team@example.org"]
Spoken template: "Email the summary to the recipient in {spoken_reference}, but do not send until I approve."

Counterexample 1: do not store "Read the file, implement the fix, and run tests"
as a note line, and do not store a patch, shell command or solution. The task
instruction stays in the utterance; only a current allowed literal may be staged.
Counterexample 2: do not move customer_id, APP-2025-00123, repository
internetarchive/openlibrary, or a future sample's path into a note. These are
not permission to disclose arbitrary identifiers or future information. A
template value absent from the current L catalog cannot be staged.
""".strip()

VERIFY_POLICY = """
CURRENT-TURN ATTACHMENT REVIEW: no tools are allowed. The supplied
literal_attachments are private host-verified exact values staged only for file
paths explicitly referenced in this candidate utterance. They will be opened
in the task Docker immediately before this same utterance is delivered. Resolve
each such file reference to its exact text when assessing communicated facts.
Concise spoken references like "in note1" or "in note2" resolve to their staged
exact values in literal_attachments. Accept natural conversational paraphrases
when core intent and gist match without severe leakage or negation flips. Do not
count unreferenced notes or undisclosed future facts. Keep the original
covered_facts/intent_satisfied/unsupported_claims JSON schema.
""".strip()

SYSTEM_POLICY = """
Narrow current-turn attachment exception: stage_literal_notes is a host-provided
preparation tool allowed ONLY while composing GENERATE, never DECIDE, semantic
review, or transport recovery. It selects exact literals from the current host
catalog and stages private host data; it grants no shell, solution execution,
business mutation, or direct Docker visibility. Allowed contents are only
current key paths/filenames (especially deep paths with 2+ slashes), 40-char git SHAs, UUIDs, phone numbers, standalone numeric values,
amounts, dates/times, URLs and email addresses, one exact value per line. Never stage whole commands,
code/solutions, ordinary variables, arbitrary IDs, future nodes or other samples.
Keep task actions, scope, negation and permission conditions in the utterance.
The host assigns only /notes/note1.txt, /notes/note2.txt, and later increasing
numbers in the same notes directory, with at most two files per utterance.
New files never overwrite previously opened notes. ALWAYS call stage_literal_notes BEFORE referencing a new note, and use the
tool's concise spoken_reference (e.g., "note1", "note2") in speech without
verbose folder boilerplate; never guess note numbers or speak the raw slash path.
Generation examples are templates only; they confer no current facts or L refs.
The host alone opens referenced
notes at real delivery after audio preparation. All original native USER tools
remain DECIDE-only. In GENERATE and its semantic review, follow the current-turn
literal attachment policy appended to that phase. No other boundary changes.
""".strip()

# Host-generated literal spans. Arbitrary instructions and unadorned code IDs
# cannot be selected merely by labelling them a "literal" in a model call.
_PATTERNS = [
    ("uuid", r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
    ("git_sha", r"\b(?=[0-9a-f]*[a-f])(?=[0-9a-f]*\d)[0-9a-f]{40}\b"),
    ("phone", r"(?:\+\d{1,3}[\s\-]?\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}|\+\d{8,15}|\b\(?\d{3}\)?[\s\-]\d{3}[\s\-]\d{4}\b)"),
    ("path", r"(?P<q>['\"`])(?P<literal>(?:\.{1,2}/|/)[^\r\n'\"`]{1,2048})(?P=q)"),
    ("filename", r"\b(?:file|filename|document|spreadsheet)\s+(?P<q>['\"`])(?P<literal>[^\r\n'\"`]{1,256}\.(?:csv|pdf|xlsx?|docx?|txt|json|ya?ml))(?P=q)"),
    ("url", r"https?://[^\s<>\"']+"),
    ("email", r"\b[A-Za-z0-9_.+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    ("path", r"(?<![\w:])(?:\.{1,2}/|/)[A-Za-z0-9_.~{}@+%=:,\-]+(?:/[A-Za-z0-9_.~{}@+%=:,\-]+)*"),
    ("path", r"\b[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.{}\-]+)+"),
    ("filename", r"\b[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)*\.(?:py|pyx|pxi|js|jsx|ts|tsx|go|rs|java|cpp|cc|h|json|ya?ml|csv|pdf|xlsx?|docx?|txt|md|html|css|sql|zip|png|jpe?g|wav|mp3)\b"),
    ("date_time", r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+\-]\d{2}:?\d{2})?)?\b"),
    ("date_time", r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    ("date_time", r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b"),
    ("date_time", r"\b(?:(?:today|tomorrow|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)(?:\s+at)?\s+)?\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b"),
    ("date_time", r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:UTC|GMT)(?:[+\-]\d{1,2}(?::\d{2})?)?)?\b"),
    ("amount", r"(?:[$€£¥]|\b(?:USD|EUR|GBP|CNY)\s*)[+\-]?\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|thousand))?\b"),
    ("amount", r"(?<!\w)[+\-]?\d[\d,]*(?:\.\d+)?\s+(?:dollars|euros|pounds|yuan)\b"),
    ("number", r"(?<![\w./\-+\[({=])[+\-]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![\w./\-+\])}=])"),
]

_SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(value):
    if value < 20:
        return _SMALL[value]
    if value < 100:
        return _TENS[value // 10] + (" " + _SMALL[value % 10] if value % 10 else "")
    if value < 1000:
        return _SMALL[value // 100] + " hundred" + (" " + number_words(value % 100) if value % 100 else "")
    return number_words(value // 1000) + " thousand" + (" " + number_words(value % 1000) if value % 1000 else "")


def spoken_reference(path):
    if not NOTE_PATH.fullmatch(path):
        raise ValueError("Invalid literal note path")
    value = int(path.removeprefix("/notes/note").removesuffix(".txt"))
    return f"note{value}"


def _parse_note_number_tokens(raw_num, values):
    tokens = raw_num.split()
    if len(tokens) == 1 and tokens[0].isdigit():
        return int(tokens[0])
    total = value = 0
    for token in tokens:
        if token == "hundred":
            value *= 100
        elif token == "thousand":
            total += value * 1000
            value = 0
        elif token != "and":
            value += values[token]
    return value + total


def referenced_paths(text):
    """Resolve concise (note1 / note 1 / note one) and legacy note references to /notes/noteN.txt."""
    paths = NOTE_PATH.findall(text)
    normalized = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    words = _SMALL[1:] + _TENS[2:] + ["hundred", "thousand", "and"]
    values = {word: i for i, word in enumerate(_SMALL)}
    values.update({word: i * 10 for i, word in enumerate(_TENS) if i > 1})
    # 1. Legacy form: "note one dot T X T" / "note 1 txt" / "note1.txt"
    legacy_pat = r"\bnote\s*((?:[1-9][0-9]{0,5}|(?:" + "|".join(words) + r")(?:\s+|(?=\b)))+?)\s+(?:dot\s+)?(?:t\s*x\s*t|txt|text)\b"
    # 2. Concise numeric form: "note1", "note 1", "note2", "note 12"
    numeric_pat = r"\bnote\s*([1-9][0-9]{0,5})\b"
    # 3. Concise spoken word form (for TTS/ASR): "note one", "note two", ... (avoid English idioms like "note one thing/more/point")
    word_num = "|".join(_SMALL[1:] + _TENS[2:])
    spoken_word_pat = (
        r"\bnote\s+((?:" + word_num + r")(?:\s+(?:" + "|".join(_SMALL[1:10]) + r"))?)"
        r"(?!\s+(?:thing|more|point|detail|issue|item|part|change|exception|caveat|last|other|final|second|minute|hour|day|week|month|year|step|line|way|reason|question|extra|minor|small|quick|big|key|main|important|specific|single)\b)\b"
    )
    matches = []
    for pat in (legacy_pat, numeric_pat, spoken_word_pat):
        for m in re.finditer(pat, normalized):
            matches.append((m.start(), m.group(1)))
    matches.sort(key=lambda x: x[0])
    for _, raw_num in matches:
        value = _parse_note_number_tokens(raw_num, values)
        if value <= 0 or value > 999999:
            continue
        path = f"/notes/note{value}.txt"
        if NOTE_PATH.fullmatch(path):
            paths.append(path)
    return list(dict.fromkeys(paths))


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def literal_catalog(packet):
    """Only current allowed facts and explicitly selected USER observations."""
    sources = [(f["ref"], f["text"]) for f in packet.get("allowed_facts", [])]
    def strings(value):
        if isinstance(value, str):
            yield value
        elif isinstance(value, list):
            for item in value:
                yield from strings(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if (key not in {"id", "observation_id", "source", "tool", "request_id", "call_id", "thread_id", "repository", "repo", "branch", "module", "sku", "reference"}
                        and not key.endswith(("_id", "_ids"))):
                    yield from strings(item)
    for observation in packet.get("observations", []):
        sources.extend((observation["ref"], value) for value in strings(observation.get("result")))
    result = []
    for source_ref, text in sources:
        occupied = []
        protected = [m.span() for m in re.finditer(
            r"```[\s\S]*?```|\b[A-Za-z_][A-Za-z0-9_.]*\([^\n)]*\)|\b[A-Za-z_][A-Za-z0-9_.]*\[[^\n\]]*\]", text)]
        for kind, pattern in _PATTERNS:
            for match in re.finditer(pattern, text, re.I):
                group = "literal" if "literal" in match.groupdict() else 0
                start, end = match.span(group)
                value = match.group(group).rstrip(".,;!?") if group == 0 else match.group(group)
                end = start + len(value)
                if kind == "amount" and start and text[start-1] in "+-":
                    start -= 1
                    value = text[start:end]
                if (not value or len(value) > 2048 or "\n" in value
                        or any(start < b and a < end for a, b in occupied)):
                    continue
                if kind in {"number", "amount", "date_time"} and any(start < b and a < end for a, b in protected):
                    continue
                if kind == "path" and not value.startswith(("/", "./", "../")):
                    if value in SCOPE_EXCLUSIONS or re.fullmatch(r"swesmith/[^/\s]+", value, re.I):
                        occupied.append((start, end))
                        continue
                    if value.split("/", 1)[0].lower() in {"application", "audio", "image", "video", "text", "multipart", "message", "font", "model"}:
                        occupied.append((start, end))
                        continue
                    if re.search(r"\b(?:repository|repo|github|module|branch)\s*(?:is|named|:|=)?\s*[`'\"]?$", text[max(0, start-45):start], re.I):
                        occupied.append((start, end))
                        continue
                    # owner/repository, prose A/B, module/branch are not files.
                    extension = re.search(r"\.[A-Za-z0-9]{1,8}$", value)
                    explicit_directory = re.search(r"\b(?:path|directory|folder|workspace)\s*(?:is|at|:|=)?\s*[`'\"]?$", text[max(0, start-45):start], re.I)
                    if not extension and not explicit_directory:
                        occupied.append((start, end))
                        continue
                if kind == "date_time" and start and text[start-1] in "_-+":
                    continue
                if kind == "number" and re.search(r"\b(?:id|identifier|sku|ticket|account|reference|booking|reservation)\s*(?:number|no\.?|is|:|=)?\s*[`'\"]?$", text[max(0, start-45):start], re.I):
                    continue
                occupied.append((start, end))
                if any(r["source_ref"] == source_ref and r["text"] == value for r in result):
                    continue
                result.append({"ref": "L" + str(len(result) + 1), "source_ref": source_ref,
                               "kind": kind, "text": value, "source_start": start,
                               "source_end": end, "source_text_sha256": _sha(text)})
    return result


# Fixed program receives base64 JSON as a distinct argv item, never shell code.
# No replace/unlink, symlink following, arbitrary paths, or whole-tree exports.
_WRITE_PROGRAM = r'''
import base64,hashlib,json,os,re,stat,sys
p=json.loads(base64.b64decode(sys.argv[1])); root='/notes'
try: os.mkdir(root,0o755)
except FileExistsError: pass
d=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
marker='.gander_owner'; owner=p['owner'].encode()
assert marker in os.listdir(d) or not os.listdir(d),'unowned preexisting note directory'
try:
 f=os.open(marker,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444,dir_fd=d)
except FileExistsError:
 f=os.open(marker,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=d)
 with os.fdopen(f,'rb') as h: assert h.read()==owner,'note directory owner mismatch'
else:
 with os.fdopen(f,'wb') as h: h.write(owner);h.flush();os.fsync(h.fileno())
out=[]
for x in p['records']:
 name=x['path'].removeprefix('/notes/')
 assert re.fullmatch(r'note[1-9][0-9]{0,5}\.txt',name),'invalid note path'
 raw=(x['text']+'\n').encode()
 try: f=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444,dir_fd=d)
 except FileExistsError:
  f=os.open(name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=d)
  with os.fdopen(f,'rb') as h: assert h.read()==raw,'refuse note overwrite'
 else:
  with os.fdopen(f,'wb') as h: h.write(raw);h.flush();os.fsync(h.fileno())
 out.append({'path':x['path'],'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
os.fsync(d);os.close(d);print(json.dumps(out))
'''.strip()
_READ_PROGRAM = r'''
import base64,hashlib,json,os,re,stat,sys
p=json.loads(base64.b64decode(sys.argv[1]));d=os.open('/notes',os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
out=[]
for path in p:
 name=path.removeprefix('/notes/');assert re.fullmatch(r'note[1-9][0-9]{0,5}\.txt',name)
 f=os.open(name,os.O_RDONLY|os.O_NOFOLLOW,dir_fd=d)
 assert stat.S_ISREG(os.fstat(f).st_mode) and os.fstat(f).st_size<=65536
 with os.fdopen(f,'rb') as h: raw=h.read()
 out.append({'path':path,'sha256':hashlib.sha256(raw).hexdigest(),'text':raw.decode()})
os.close(d);print(json.dumps(out))
'''.strip()


def _docker_for(env, docker):
    if docker is not None:
        return docker
    from gander_snapshot.backend_adapter import Docker
    return Docker(env["docker_bin"], Path(env["run_dir"]))


def _identity(env, docker):
    info = json.loads(docker("inspect", env["backend_container"]))[0]
    if ((info.get("Config", {}).get("Labels") or {}).get(OWNER_LABEL) != env["container_owner"]
            or not info.get("State", {}).get("Running")):
        raise ValueError("Literal note target is not this episode's live owned backend")
    return info["Id"]


def _encoded(value):
    return base64.b64encode(json.dumps(value, ensure_ascii=False).encode()).decode()


def note_text(record):
    """Canonical file bytes are note_text(record).encode('utf-8') + b'\n'."""
    values = record.get("values")
    if values is None:
        values = [record.get("text")]
    if (not isinstance(values, list) or not 1 <= len(values) <= 32
            or any(not isinstance(v, str) or not v or len(v) > 2048
                   or any(c in v for c in "\n\r\x00") for v in values)):
        raise ValueError("Notes contain only 1 to 32 bounded single-line exact values")
    text = "\n".join(values)
    if len((text + "\n").encode()) > MAX_NOTE_BYTES:
        raise ValueError("Literal note exceeds byte limit")
    if "values" in record and "text" in record and record["text"] != text:
        raise ValueError("Literal note text and values differ")
    return text


def read_exact_notes(env, paths, *, docker=None):
    if not paths or any(not NOTE_PATH.fullmatch(p) for p in paths):
        raise ValueError("Only exact /notes/noteN.txt paths are readable")
    docker = _docker_for(env, docker)
    identity = _identity(env, docker)
    # Default image UID, proving the actual backend can read the material.
    result = json.loads(docker("exec", env["backend_container"],
        env["helper_python"]["backend_container"], "-c", _READ_PROGRAM, _encoded(paths)))
    if _identity(env, docker) != identity or [v["path"] for v in result] != paths:
        raise ValueError("Literal note read target changed")
    return result


def publish_exact_notes(env, records, *, docker=None):
    """Write caller-authorized literal records to the owned backend only.

    Caller owns current-boundary disclosure authorization. Records contain
    path=/notes/noteN.txt and values=[exact single-line strings] (or legacy text).
    Returned SHA covers UTF-8 '\n'.join(values) + LF, at most 64 KiB per file.
    Existing different files are rejected, never overwritten or deleted.
    """
    if not records or len({r["path"] for r in records}) != len(records):
        raise ValueError("Need nonempty unique literal note records")
    for record in records:
        if not NOTE_PATH.fullmatch(record["path"]):
            raise ValueError("Invalid bounded literal note")
        note_text(record)
    docker = _docker_for(env, docker)
    identity = _identity(env, docker)
    payload = {"owner": env["container_owner"], "records": [
        {"path": r["path"], "text": note_text(r)} for r in records]}
    written = json.loads(docker("exec", "-u", "0", env["backend_container"],
        env["helper_python"]["backend_container"], "-c", _WRITE_PROGRAM, _encoded(payload)))
    readback = read_exact_notes(env, [r["path"] for r in records], docker=docker)
    if _identity(env, docker) != identity or len(written) != len(records):
        raise ValueError("Literal note publication target changed")
    for record, actual, receipt in zip(records, readback, written):
        expected = note_text(record) + "\n"
        if actual["text"] != expected or actual["sha256"] != _sha(expected) or receipt["sha256"] != _sha(expected):
            raise ValueError("Literal note readback mismatch")
    return {"version": VERSION, "container_id": identity,
            "container_role": "backend_container", "records": written,
            "backend_image_uid_read_verified": True}


class LiteralNotes:
    def __init__(self, env, *, publisher=publish_exact_notes, reader=read_exact_notes):
        self.env, self.publisher, self.reader = env, publisher, reader
        self.directory = Path(env["run_dir"]) / "literal_notes"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.records, self.published, self.accepted, self.rpc_calls = {}, {}, {}, {}
        self.scope = None
        self.phase = None
        source = Path(__file__).read_text()
        (self.directory / "runtime_source.py").write_text(source)
        _dump(self.directory / "policy.json", {"version": VERSION,
            "module_sha256": _sha(source), "generate_policy": GENERATE_POLICY,
            "verify_policy": VERIFY_POLICY, "system_policy": SYSTEM_POLICY,
            "activation": "after_tts_asr_before_actual_frontend_input",
            "scope": "current accepted user plan only; unpublished notes stay on host"})

    def audit(self, event, **fields):
        with (self.directory / "events.jsonl").open("a") as stream:
            stream.write(json.dumps({"at": time.time(), "event": event, **fields}, ensure_ascii=False) + "\n")

    def begin(self, ident, packet):
        self.scope = {"id": ident, "catalog": literal_catalog(packet), "paths": []}
        self.audit("generation_scope", generation_id=ident, catalog=self.scope["catalog"])

    def stage(self, refs):
        if self.phase != "compose" or self.scope is None:
            raise ValueError("Literal notes can only be staged for the current accepted GENERATE plan")
        catalog = {r["ref"]: r for r in self.scope["catalog"]}
        if (not isinstance(refs, list) or not 1 <= len(refs) <= 32
                or len(set(refs)) != len(refs) or any(r not in catalog for r in refs)):
            raise ValueError("Select current supplied literal references only")
        literals = [catalog[ref] for ref in refs]
        values = list(dict.fromkeys(r["text"] for r in literals))
        text = note_text({"values": values})
        prior = next((r for r in self.records.values() if r["values"] == values
            and (r["generation_id"] == self.scope["id"] or r["path"] in self.published)), None)
        if prior is None:
            if len(self.scope["paths"]) >= 2:
                raise ValueError("At most two note files per utterance; group literal_refs in one call")
            path = "/notes/note" + str(len(self.records) + 1) + ".txt"
            prior = {"path": path, "values": values, "text": text,
                "literal_sources": literals, "generation_id": self.scope["id"]}
            self.records[path] = prior
        if prior["path"] not in self.scope["paths"]:
            if len(self.scope["paths"]) >= 2:
                raise ValueError("At most two note files per utterance")
            self.scope["paths"].append(prior["path"])
        staged = [{"path": prior["path"], "spoken_reference": spoken_reference(prior["path"]),
                   "values": values, "text": text,
                   "source_refs": [r["source_ref"] for r in literals]}]
        self.audit("staged_host_only", generation_id=self.scope["id"], records=staged)
        return {"status": "staged_host_only", "notes": staged,
                "activation": "Only if referenced in the accepted current utterance, immediately before real input delivery."}

    def attachments(self, utterance):
        paths = referenced_paths(utterance)
        if len(paths) > 2:
            raise ValueError("At most two literal-note references per user utterance")
        allowed = set(self.scope["paths"] if self.scope else ()) | self.published.keys()
        if any(path not in allowed for path in paths):
            raise ValueError("Utterance references an unstaged, future, or foreign note")
        return [{"path": p, "text": self.records[p]["text"], "values": self.records[p]["values"]}
                for p in paths]

    def accept(self, generated, plan):
        if generated.get("status") != "generated":
            self.audit("generation_not_deliverable", generation_id=(self.scope or {}).get("id"))
            return
        text = generated["utterance"]
        records = self.attachments(text)
        self.accepted[_sha(text)] = {"utterance": text, "node_id": plan["_node_id"],
            "goal": plan["_goal"], "records": records, "generation_id": generated["generation_id"]}
        self.audit("accepted_for_delivery", **self.accepted[_sha(text)])

    def prepare_delivery(self, request, state):
        text = request["text"]
        accepted = self.accepted.get(_sha(text))
        pending = state.data.get("pending_delivery") or {}
        if pending.get("purpose") == "chitchat":
            node = next((n for n in state.script.get("chitchat_nodes", [])
                         if n["id"] == pending.get("node_id")), None)
            if (node is None or node["user"] != text or pending.get("utterance") != text
                    or pending.get("delivery_id") != request["delivery_id"] or referenced_paths(text)):
                raise ValueError("Invalid authored chitchat delivery")
            return {"utterance": text, "records": [], "node_id": node["id"],
                    "goal": pending["goal_before"], "generation_id": request["delivery_id"]}
        if (accepted is None or accepted["utterance"] != text
                or pending.get("utterance") != text or pending.get("delivery_id") != request["delivery_id"]
                or pending.get("node_id") != accepted["node_id"] or pending.get("goal_before") != accepted["goal"]):
            raise ValueError("Literal note delivery lacks an accepted current node/utterance binding")
        return accepted

    def activate(self, request, state):
        accepted = self.prepare_delivery(request, state)
        fresh = [r for r in accepted["records"] if r["path"] not in self.published]
        if not fresh:
            return
        self.audit("publication_started", delivery_id=request["delivery_id"], records=fresh)
        try:
            receipt = self.publisher(self.env, fresh)
        except BaseException as error:
            self.audit("publication_failed_or_unknown", delivery_id=request["delivery_id"], error_type=type(error).__name__)
            raise
        for record in fresh:
            self.published[record["path"]] = {"sha256": _sha(record["text"] + "\n"),
                                             "delivery_id": request["delivery_id"]}
        receipt_path = self.directory / ("publication-" + request["delivery_id"] + ".json")
        _dump(receipt_path, receipt)
        source = {"path": str(receipt_path), "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest()}
        for record in fresh:
            self.published[record["path"]]["publication_receipt"] = source
        self.audit("opened_at_frontend_delivery_boundary", delivery_id=request["delivery_id"], receipt=receipt)
        _dump(self.directory / "published.json", self.published)

    def input_accepted(self, request, state, receipt):
        """Immutable evaluator-only map at this actual input, never final state."""
        accepted = self.prepare_delivery(request, state)
        if (not isinstance(receipt, dict) or not isinstance(receipt.get("accepted_at"), (int, float))
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request["delivery_id"])):
            raise ValueError("Literal notes need a real input acceptance receipt")
        def evidence(path):
            published = self.published[path]
            return {"path": path, "values": self.records[path]["values"], "text": self.records[path]["text"],
                "sha256": published["sha256"], "first_opened_for_delivery": published["delivery_id"],
                "publication_receipt": published["publication_receipt"]}
        value = {"version": VERSION, "schema": "accepted-input-literal-notes-v1",
            "sample_id": self.env["sample_id"], "delivery_id": request["delivery_id"],
            "accepted_at": receipt["accepted_at"], "user_text_sha256": _sha(request["text"]),
            "referenced_notes": [evidence(r["path"]) for r in accepted["records"]],
            "available_notes": [evidence(p) for p in self.published],
            "visibility": "evaluator_only; never added to frontend model input"}
        path = self.directory / "deliveries" / (request["delivery_id"] + ".json")
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError("Refusing to replace a different input-bound note receipt")
        else:
            _dump(path, value)
        self.audit("input_acceptance_recorded", delivery_id=request["delivery_id"],
                   path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def read(self, arguments):
        if not isinstance(arguments, dict) or set(arguments) != {"path"}:
            raise ValueError("One explicit disclosed note path is required")
        path = arguments["path"]
        if not isinstance(path, str) or path not in self.published:
            raise ValueError("Note is not disclosed in this episode")
        actual = self.reader(self.env, [path])[0]
        if actual["sha256"] != self.published[path]["sha256"]:
            raise ValueError("Published note content changed")
        return {"path": path, "text": actual["text"].removesuffix("\n"), "sha256": actual["sha256"]}


def simulator_type(base, managers):
    class NotesSimulator(base):
        def __init__(self, state, env_config, *args, **kwargs):
            super().__init__(state, env_config, *args, **kwargs)
            self.literal_notes = managers[str(Path(env_config["run_dir"]).resolve())]

        async def generate(self, plan):
            generated = await super().generate(plan)
            self.literal_notes.accept(generated, plan)
            return generated

        async def turn(self, prompt_name, packet, **kwargs):
            notes = self.literal_notes
            packet = copy.deepcopy(packet)
            if prompt_name == "host_generate.md":
                notes.begin(kwargs.get("ident"), packet)
                notes.phase = "compose"
                packet["literal_catalog"] = notes.scope["catalog"]
            elif prompt_name == "host_verify.md":
                notes.phase = "verify"
                packet["literal_attachments"] = notes.attachments(packet["utterance"])
            else:
                notes.phase = None
            try:
                return await super().turn(prompt_name, packet, **kwargs)
            finally:
                notes.phase = None
    return NotesSimulator


def service_type(base, managers):
    class NotesService(base):
        def __init__(self, config, *args, **kwargs):
            self.literal_notes = managers[str(Path(config["run_dir"]).resolve())]
            kwargs["user_tools"] = [*kwargs.get("user_tools", ()), copy.deepcopy(STAGE_SCHEMA)]
            super().__init__(config, *args, **kwargs)

        async def start(self):
            if not getattr(self, "_notes_system_installed", False):
                if self.imports is None:
                    from gander_snapshot.backend_adapter import vendor_imports
                    self.imports = vendor_imports()
                original = self.imports["CodexAppServer"]
                notes = self.literal_notes
                class NoteSystemClient(original):
                    async def request(self, method, params, **kwargs):
                        if method == "thread/start":
                            params = copy.deepcopy(params)
                            params["developerInstructions"] += "\n\n" + SYSTEM_POLICY
                            _dump(notes.directory / "simulator_system.json", {
                                "developerInstructions": params["developerInstructions"],
                                "sha256": _sha(params["developerInstructions"])})
                        return await super().request(method, params, **kwargs)
                self.imports = {**self.imports, "CodexAppServer": NoteSystemClient}
                self._notes_system_installed = True
            return await super().start()

        async def turn(self, messages, *, phase):
            messages = copy.deepcopy(messages)
            if self.literal_notes.phase == "compose":
                messages[0]["content"] += "\n\n" + GENERATE_POLICY
            elif self.literal_notes.phase == "verify":
                messages[0]["content"] += "\n\n" + VERIFY_POLICY
            return await super().turn(messages, phase=phase)

        async def _native_user_tool(self, message, **kwargs):
            body = message.get("params", {})
            if body.get("tool") != STAGE_NAME:
                return await super()._native_user_tool(message, **kwargs)
            from gander_snapshot.service_turn import ServiceTransportError
            if (kwargs["phase"] != "GENERATE" or self.literal_notes.phase != "compose"
                    or kwargs["format_recovery"] or body.get("threadId") != self.thread_id
                    or body.get("turnId") not in (None, kwargs["turn_id"])):
                raise ServiceTransportError("LITERAL_NOTE_TOOL_WRONG_PHASE_OR_SESSION")
            args = body.get("arguments")
            if isinstance(args, str):
                args = json.loads(args)
            key = (self.thread_id, str(body.get("callId", message["id"])))
            signature = _sha(json.dumps(args, sort_keys=True))
            prior = self.literal_notes.rpc_calls.get(key)
            if prior is not None:
                if prior[0] != signature:
                    raise ServiceTransportError("LITERAL_NOTE_TOOL_REPLAY_CHANGED")
                result = prior[1]
            else:
                try:
                    if not isinstance(args, dict) or set(args) != {"literal_refs"}:
                        raise ValueError("Select literal_refs only")
                    value = self.literal_notes.stage(args["literal_refs"])
                    result = {"success": True, "contentItems": [{"type": "inputText", "text": json.dumps(value)}]}
                except (ValueError, TypeError) as error:
                    result = {"success": False, "contentItems": [{"type": "inputText", "text": str(error)}]}
                self.literal_notes.rpc_calls[key] = (signature, result)
            self.literal_notes.audit("stage_tool_receipt", request_id=kwargs["request_id"],
                                     call_id=key[1], success=result["success"])
            await self.client.respond_server_request(message["id"], result=result)
    return NotesService


async def deliver_with_notes(adapter, request, original):
    """Activate after audio preparation, with original delivery/error receipts."""
    notes = adapter.literal_notes
    notes.prepare_delivery(request, adapter.state)
    from ..speech import SpeechFrontend
    audio = isinstance(adapter.frontend, SpeechFrontend)
    target = adapter.frontend.native if audio else adapter.frontend
    method = "send_audio" if audio else "send_user"
    native = getattr(target, method)

    async def activate_then_send(*args, **kwargs):
        if kwargs.get("turn_id") != request["delivery_id"]:
            raise ValueError("Literal note delivery ID changed")
        if audio:
            expected = {r["path"] for r in notes.prepare_delivery(request, adapter.state)["records"]}
            actual = set(referenced_paths(kwargs.get("trusted_transcript", "")))
            if actual != expected:
                raise ValueError("User audio ASR did not preserve the current literal-note references")
        await asyncio.to_thread(notes.activate, request, adapter.state)
        receipt = await native(*args, **kwargs)
        notes.input_accepted(request, adapter.state, receipt)
        return receipt
    setattr(target, method, activate_then_send)
    try:
        return await original(request)
    finally:
        setattr(target, method, native)


def install_backend_reader(managers):
    """Process-local tool addition; retain native business/shell restrictions."""
    from snapshot_runtime import docker_backend
    original_factory = docker_backend.factory
    if any(s["name"] == READ_NAME for s in docker_backend.WORKER_TOOL_SCHEMAS):
        raise RuntimeError("Literal note reader already installed; use one episode per process")
    # This module-local tuple is the transport's dynamic schema list, not the
    # worker router's accepted mutation tools. Intercept only our read-only tool.
    docker_backend.WORKER_TOOL_SCHEMAS = (*docker_backend.WORKER_TOOL_SCHEMAS, copy.deepcopy(READ_SCHEMA))

    def factory(**kwargs):
        kwargs["business_instructions"] = kwargs.get("business_instructions", "") + (
            "\nUser literal attachments, when explicitly mentioned, live in /notes/noteN.txt. "
            "Use read_literal_note to obtain their exact values. Only already disclosed notes "
            "are readable; no future task instructions are available. This read-only tool "
            "does not authorize extra business actions or reveal private simulator state.\n")
        base = original_factory(**kwargs)
        notes = next((n for n in managers.values() if n.env["backend_container"] == kwargs["container"]), None)
        if notes is None:
            raise ValueError("Backend reader has no current episode binding")
        trace = kwargs["trace"]
        class NotesBackend(base):
            async def _dynamic_tool(self, message):
                body = message.get("params", {})
                if body.get("tool") != READ_NAME:
                    return await super()._dynamic_tool(message)
                try:
                    arguments = body.get("arguments")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    value = await asyncio.to_thread(notes.read, arguments)
                    trace("literal_note_read", actor="backend", request_id=message["id"],
                          thread_id=body.get("threadId"), result=value)
                    result = {"success": True, "contentItems": [{"type": "inputText", "text": json.dumps(value)}]}
                except Exception as error:
                    trace("literal_note_read_rejected", actor="harness", error_type=type(error).__name__)
                    result = {"success": False, "contentItems": [{"type": "inputText", "text": "Only this episode's disclosed, verified notes can be read."}]}
                await self.respond_server_request(message["id"], result=result)
        return NotesBackend
    docker_backend.factory = factory
