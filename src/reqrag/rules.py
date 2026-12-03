"""Rule-based requirement extraction: sentence splitting, detection, normalisation, labels.

Used by the offline heuristic provider, and by the LLM providers to repair statements that
do not follow the "The system shall ..." convention.

Detection works on clauses. A clause is a requirement candidate when it contains a modal or
wish pattern ("shall", "must", "should", "need(s) to", "want(s) to", "would like",
"be able to", "ability to", "<actor> can", "will" with the system as subject). Questions,
undecided items ("whether", "not yet decided"), scope exclusions ("out of scope") and
meeting logistics are skipped.

Normalisation rewrites a clause into one of a few templates:

* system subject:  "The portal must X"          -> "The system shall X"
* actor ability:   "Doctors want to see X"      -> "The system shall allow doctors to see X"
* actor wish:      "The manager would like a X" -> "The system shall provide the manager with a X"
* other subject:   "Patient data must be X"     -> "The system shall ensure that patient data is X"
* ability:         "... ability to X"           -> "The system shall provide the ability to X"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .schema import QUALITY_CATEGORIES, Category, Priority, RequirementType

# --------------------------------------------------------------------------- splitting

ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "e.g", "i.e", "etc", "vs", "no", "fig", "approx"}
BULLET_RE = re.compile("^\\s*([-*\u2022\u25cf]|\\d+[.)])\\s+")
SPEAKER_RE = re.compile(
    r"^(?P<name>[A-Z][\w.']*(?:\s+[A-Z][\w.']*){0,3})\s*\((?P<role>[^)]{2,40})\)\s*:\s*"
)
LABEL_RE = re.compile(r"^(?P<label>[A-Z][\w'-]*(?:\s+[\w'-]+){0,2})\s*:\s+(?=\S)")
SKIP_LABELS = {"open question", "question", "next meeting", "attendees", "date", "action item"}


@dataclass
class Sentence:
    text: str
    speaker_role: str | None = None
    label: str | None = None


def _join_lines(block: str) -> str:
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    out = ""
    for line in lines:
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha() and line[:1].islower():
            out = out + line  # word hyphenated across a line break
        else:
            out = f"{out} {line}" if out else line
    return out


def _split_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for match in re.finditer(r"[.!?](?=\s+[A-Z0-9\"'(])", text):
        before = text[start : match.start()].split()
        last = before[-1].lower().rstrip(".") if before else ""
        if last in ABBREVIATIONS or (len(last) == 1 and last.isalpha()):
            continue
        sentences.append(text[start : match.end()].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def split_sentences(text: str) -> list[Sentence]:
    """Split chunk text into sentences, keeping speaker roles and labels from transcripts."""
    from .chunking import is_heading

    out: list[Sentence] = []
    for block in re.split(r"\n\s*\n", text):
        if not block.strip() or is_heading(block):
            continue
        # Bullets and speaker turns inside one block are separate items.
        items = re.split("\n(?=\\s*(?:[-*\u2022\u25cf]\\s|[A-Z][\\w.' ]{0,40}\\([^)]+\\):))", block)
        for item in items:
            joined = BULLET_RE.sub("", _join_lines(item))
            role = label = None
            speaker = SPEAKER_RE.match(joined)
            if speaker:
                role = speaker.group("role").strip()
                joined = joined[speaker.end() :]
            else:
                labelled = LABEL_RE.match(joined)
                if labelled:
                    label = labelled.group("label").strip().lower()
                    joined = joined[labelled.end() :]
            for sentence in _split_sentences(joined):
                out.append(Sentence(sentence, role, label))
    return out


# --------------------------------------------------------------------------- detection

SYSTEM_SUBJECT = (
    r"(?:the\s+|our\s+|this\s+|a\s+|an\s+)?(?:new\s+|online\s+|web\s+)?"
    r"(?:system|portal|application|app|platform|software|solution|website|site|tool|service)"
)
MODALS = (
    r"shall|must|should|will|would|can|could|may|needs?\s+to|has\s+to|have\s+to|"
    r"(?:is|are)\s+required\s+to"
)
WISH = r"wants?\s+to|would\s+like\s+to|wish(?:es)?\s+to|needs?\s+to|has\s+to|have\s+to"
ADVERBS = r"(?:\s+(?:also|really|definitely|still|usually|ideally|always|all|both))?"

TRIGGER_RE = re.compile(
    r"\b(shall|must|should|needs?\s+to|has\s+to|have\s+to|(?:is|are)\s+required|"
    r"wants?\s+to|would\s+like|wish(?:es)?\s+to|be\s+able\s+to|ability\s+to|"
    r"would\s+be\s+nice|nice\s+to\s+have|can|could|will|needs?)\b",
    re.IGNORECASE,
)
EXCLUDE_RE = re.compile(
    r"out\s+of\s+scope|not\s+in\s+scope|\bwon't\b|\bwill\s+not\b|not\s+(?:be\s+)?required|"
    r"not\s+yet\s+decided|\bwhether\b|\bundecided\b|\bno\s+need\b|\bnext\s+meeting\b|"
    r"\bI'll\b|\bwe'll\b",
    re.IGNORECASE,
)
REPORTED_RE = re.compile(
    r"^.*?\b(?:agreed|said|explained|noted|mentioned|confirmed|decided|stated|suggested|"
    r"requested|asked|insisted|added)\s+(?:that\s+)?",
    re.IGNORECASE,
)
LEAD_RE = re.compile(
    r"^(?:yes|no|ok|okay|also|and|so|but|then|finally|ideally|in addition|additionally|"
    r"overall|basically|honestly)\b[,:]?\s*",
    re.IGNORECASE,
)

ACTOR_WORDS = {
    "user", "patient", "doctor", "receptionist", "staff", "admin", "administrator",
    "manager", "nurse", "customer", "member", "student", "visitor", "operator", "clinician",
    "librarian", "employee", "teacher", "agent", "guest", "owner", "team", "people",
    "we", "i", "they", "you", "everyone", "anyone",
}  # fmt: skip
PERSON_SUFFIXES = ("ist", "ian", "or", "er", "ant", "ent")
NON_ACTORS = {
    "server", "folder", "register", "order", "error", "monitor", "browser", "header", "footer",
    "content", "document", "payment", "appointment", "requirement", "component", "data",
    "number", "letter", "reminder", "filter", "counter", "printer", "computer", "sensor",
}  # fmt: skip
PREPOSITIONS = {"for", "of", "in", "on", "with", "to", "from", "at", "by", "during", "per", "about"}


def _head_noun(subject: str) -> str:
    words = re.findall(r"[A-Za-z][\w'-]*", subject)
    head_words = []
    for word in words:
        if word.lower() in PREPOSITIONS and head_words:
            break
        head_words.append(word)
    return (head_words[-1] if head_words else "").lower().rstrip("'").removesuffix("'s")


def is_actor(subject: str) -> bool:
    head = _head_noun(subject)
    singular = head[:-1] if head.endswith("s") and not head.endswith("ss") else head
    if head in ACTOR_WORDS or singular in ACTOR_WORDS:
        return True
    if singular in NON_ACTORS or head in NON_ACTORS:
        return False
    return len(subject.split()) <= 4 and singular.endswith(PERSON_SUFFIXES) and len(singular) > 4


def pluralize(noun: str) -> str:
    noun = noun.strip()
    if not noun or noun.lower().endswith(("s", "staff", "team")):
        return noun
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    return noun + "s"


def _resolve_actor(actor: str, role: str | None) -> str:
    lowered = actor.lower().strip()
    if lowered in {"we", "i", "they", "you", "us"}:
        return pluralize(role.lower()) if role else "users"
    return _lower_first(actor.strip())


def _lower_first(text: str) -> str:
    if text[:2].isupper():  # keep acronyms such as "SMS"
        return text
    return text[:1].lower() + text[1:]


def _is_plural(subject: str) -> bool:
    head = _head_noun(subject)
    if head in {"data", "staff", "information", "history", "software"}:
        return False
    return head.endswith("s") and not head.endswith(("ss", "us", "is"))


def _third_person(verb: str) -> str:
    if verb == "have":
        return "has"
    if verb == "be":
        return "is"
    if verb.endswith(("s", "sh", "ch", "x", "z", "o")):
        return verb + "es"
    if verb.endswith("y") and verb[-2:-1] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + "s"


def _conjugate(subject: str, vp: str) -> str:
    """Turn the base-form verb phrase after a modal into a present-tense one."""
    negative = vp.lower().startswith("not ")
    if negative:
        vp = vp[4:]
    verb, _, rest = vp.partition(" ")
    plural = _is_plural(subject)
    if verb.lower() == "be":
        verb = "are" if plural else "is"
        return f"{verb} not {rest}".strip() if negative else f"{verb} {rest}".strip()
    if negative:
        return f"{'do' if plural else 'does'} not {verb} {rest}".strip()
    return f"{verb if plural else _third_person(verb)} {rest}".strip()


def _past_to_base(verb: str) -> str:
    irregular = {"was": "be", "were": "be", "had": "have", "did": "do", "could": "can"}
    if verb in irregular:
        return irregular[verb]
    if verb.endswith("ied"):
        return verb[:-3] + "y"
    if verb.endswith("ed"):
        return verb[:-2] if not verb.endswith("eed") else verb[:-1]
    return verb


# --------------------------------------------------------------------------- classification

CATEGORY_PATTERNS: dict[Category, list[str]] = {
    Category.security: [
        r"encrypt", r"password", r"two-factor|2fa|mfa|multi-factor", r"authenticat",
        r"authori[sz]", r"access control|role-based|permission", r"login attempt|audit log",
        r"\blog (?:every|all)\b", r"session", r"\btime out\b|timeout", r"secur", r"privacy",
        r"\btls\b|\bssl\b",
    ],
    Category.performance: [
        r"\d+(?:\.\d+)?\s*(?:ms|milliseconds?|seconds?|secs?)\b", r"response time", r"latency",
        r"\bload(?:s|ed)? (?:within|in)\b", r"throughput", r"concurrent", r"requests per",
        r"\bfast\b", r"\bquick", r"\bspeed", r"performance",
    ],
    Category.availability: [
        r"\b(?:be|is|are|remain)\s+available\b", r"uptime", r"downtime", r"availability",
        r"24/7",
    ],
    Category.reliability: [
        r"backup", r"restor", r"recover", r"failover", r"\bfault", r"\bfail(?:ed|ure|s)?\b",
        r"retry", r"data loss", r"redundan",
    ],
    Category.compliance: [
        r"compl(?:y|iance|iant)", r"regulat", r"\blaw\b|legal", r"gdpr|hipaa|dpdp",
        r"retain(?:ed)? for \d+", r"retention",
    ],
    Category.usability: [
        r"user-?friendly", r"usab", r"\beasy\b|\beasily\b", r"intuitive", r"accessib", r"wcag",
        r"look(?:s|ed)? modern|\bmodern\b", r"language|multilingual|locali[sz]|translat",
        r"\b(?:english|hindi|marathi|tamil|spanish|french|german|arabic)\b", r"mobile-friendly",
    ],
    Category.interface: [
        r"\bsms\b", r"\bsend\b.*\bemail\b|\bemail (?:notification|reminder|confirmation)|"
        r"confirmation email", r"integrat", r"\bapi\b", r"gateway", r"third-party",
        r"\bcalendar\b", r"webhook",
    ],
    Category.data: [
        r"\breport", r"\bexport", r"\bcsv\b", r"\bimport", r"\bstore", r"\brecord",
        r"history", r"archive", r"database", r"\bupload", r"\bdownload",
    ],
}  # fmt: skip
CATEGORY_ORDER = [
    Category.security,
    Category.performance,
    Category.availability,
    Category.reliability,
    Category.compliance,
    Category.usability,
    Category.interface,
    Category.data,
]
_COMPILED = {
    cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in CATEGORY_PATTERNS.items()
}


def classify(text: str) -> tuple[RequirementType, Category]:
    """Pick the category with most keyword hits (ties follow CATEGORY_ORDER)."""
    scores = {cat: sum(1 for p in _COMPILED[cat] if p.search(text)) for cat in CATEGORY_ORDER}
    best = max(CATEGORY_ORDER, key=lambda c: (scores[c], -CATEGORY_ORDER.index(c)))
    category = best if scores[best] > 0 else Category.other
    rtype = (
        RequirementType.non_functional
        if category in QUALITY_CATEGORIES
        else RequirementType.functional
    )
    return rtype, category


def moscow(text: str) -> Priority:
    lowered = text.lower()
    if re.search(r"would be nice|nice to have|\bideally\b|\bcould\b|if possible|\bcan\b", lowered):
        return Priority.could
    if re.search(r"\bshall\b|\bmust\b|needs? to|has to|have to|required|\bneeds?\b", lowered):
        return Priority.must
    return Priority.should


# --------------------------------------------------------------------------- normalisation


@dataclass
class Candidate:
    statement: str
    quote: str
    template: str
    confidence: float
    actor: str | None = None
    action: str | None = None
    notes: list[str] = field(default_factory=list)


TEMPLATE_CONFIDENCE = {
    "system": 0.9,
    "actor_able": 0.85,
    "actor_wish": 0.8,
    "subject": 0.8,
    "actor_thing": 0.75,
    "ability": 0.7,
    "nice": 0.6,
}


def _clean(text: str) -> str:
    text = " ".join(text.split()).strip().rstrip(".;:!")
    return text


def normalize_clause(clause: str, role: str | None = None) -> Candidate | None:
    """Rewrite one clause into 'The system shall ...' form, or return None if it is not one."""
    text = _clean(clause)
    previous = None
    while previous != text:
        previous = text
        text = LEAD_RE.sub("", text)
    if not text:
        return None

    def make(statement: str, template: str, actor=None, action=None) -> Candidate:
        statement = re.sub(r"\s+", " ", statement).strip()
        if not statement.endswith("."):
            statement += "."
        return Candidate(
            statement, clause.strip(), template, TEMPLATE_CONFIDENCE[template], actor, action
        )

    m = re.match(
        rf"^{SYSTEM_SUBJECT}\s+(?:{MODALS})\s+(?P<neg>not\s+)?(?P<rest>.+)$", text, re.IGNORECASE
    )
    if m:
        neg = "not " if m.group("neg") else ""
        return make(f"The system shall {neg}{m.group('rest')}", "system")

    m = re.match(
        rf"^(?P<actor>.+?){ADVERBS}\s+(?:{WISH}|must|should|shall|will|can|could)\s+be\s+able\s+to\s+(?P<vp>.+)$",
        text,
        re.IGNORECASE,
    )
    if m and is_actor(m.group("actor")):
        actor = _resolve_actor(m.group("actor"), role)
        return make(
            f"The system shall allow {actor} to {m.group('vp')}", "actor_able", actor, m.group("vp")
        )

    m = re.match(
        rf"^(?P<actor>.+?){ADVERBS}\s+(?:{WISH}|must|should|shall|can)\s+(?P<vp>.+)$",
        text,
        re.IGNORECASE,
    )
    if m and is_actor(m.group("actor")):
        actor = _resolve_actor(m.group("actor"), role)
        vp = m.group("vp")
        if re.match(r"^(?:the\s+)?(?:system|portal|app)\s+to\s+", vp, re.IGNORECASE):
            return make("The system shall " + re.sub(r"^.*?\bto\s+", "", vp, count=1), "system")
        return make(f"The system shall allow {actor} to {vp}", "actor_wish", actor, vp)

    m = re.match(
        rf"^(?P<actor>.+?){ADVERBS}\s+(?:would\s+like|wants?|needs?|wish(?:es)?)\s+(?P<np>(?:a|an|the|some|their|its)\b.+)$",
        text,
        re.IGNORECASE,
    )
    if m and is_actor(m.group("actor")):
        actor = _resolve_actor(m.group("actor"), role)
        return make(f"The system shall provide {actor} with {m.group('np')}", "actor_thing", actor)

    m = re.match(
        r"^it\s+would\s+be\s+(?:nice|good|great|helpful)\s+if\s+(?:it|the\s+\w+)\s+(?P<verb>\w+)\s*(?P<rest>.*)$",
        text,
        re.IGNORECASE,
    )
    if m:
        return make(
            f"The system shall {_past_to_base(m.group('verb').lower())} {m.group('rest')}", "nice"
        )

    m = re.search(r"\bability\s+to\s+(?P<vp>.+)$", text, re.IGNORECASE)
    if m:
        return make(f"The system shall provide the ability to {m.group('vp')}", "ability")

    m = re.match(
        r"^(?P<subj>.+?)\s+(?:shall|must|should|needs?\s+to|has\s+to|have\s+to|(?:is|are)\s+required\s+to)\s+(?P<vp>.+)$",
        text,
        re.IGNORECASE,
    )
    if m and not is_actor(m.group("subj")):
        subject = _lower_first(m.group("subj"))
        return make(
            f"The system shall ensure that {subject} {_conjugate(subject, m.group('vp'))}",
            "subject",
        )
    return None


def extract_candidates(sentence: Sentence) -> list[Candidate]:
    """Detect and normalise every requirement-bearing clause of one sentence."""
    if sentence.label in SKIP_LABELS:
        return []
    text = sentence.text.strip()
    if not text or text.endswith("?") or EXCLUDE_RE.search(text):
        return []
    candidates = []
    for clause in re.split(r";\s+", text):
        if not TRIGGER_RE.search(clause):
            continue
        reported = REPORTED_RE.match(clause)
        if reported and TRIGGER_RE.search(clause[reported.end() :]):
            clause = clause[reported.end() :]
        candidate = normalize_clause(clause, sentence.speaker_role)
        if candidate:
            candidates.append(candidate)
    return candidates


def ensure_shall_style(statement: str) -> str:
    """Make an LLM-written statement binding: rewrite it with the rules if it lacks 'shall'."""
    if re.search(r"\bshall\b", statement, re.IGNORECASE):
        return statement
    candidate = normalize_clause(statement)
    if candidate:
        return candidate.statement
    declarative = re.match(
        r"^(?P<subj>.+?)\s+(?P<verb>is|are)\s+(?P<rest>.+?)\.?$", statement.strip()
    )
    if declarative:
        subject = _lower_first(declarative.group("subj"))
        return (
            f"The system shall ensure that {subject} "
            f"{declarative.group('verb')} {declarative.group('rest')}."
        )
    return f"The system shall satisfy the following need: {statement.strip().rstrip('.')}."


def acceptance_criteria(candidate: Candidate, rtype: RequirementType) -> list[str]:
    """Template criteria. The heuristic cannot invent test cases, so these stay generic."""
    quantities = re.findall(
        # Numbers with an optional unit; clock times such as 07:00 are skipped.
        r"(?<![\d:.])\d+(?:\.\d+)?(?![\d:])\s*(?:%|ms|milliseconds?|seconds?|minutes?|hours?|"
        r"days?|years?|MB|GB|concurrent users|users)?",
        candidate.statement,
    )
    quantities = [q.strip() for q in quantities if q.strip()]
    criteria = []
    if candidate.actor and candidate.action:
        criteria.append(f"An acceptance test shows that {candidate.actor} can {candidate.action}.")
    if quantities:
        criteria.append(
            "A measurement under test conditions meets the stated value(s): "
            + ", ".join(dict.fromkeys(quantities))
            + "."
        )
    if not criteria and rtype == RequirementType.functional:
        criteria.append("A demonstration or test confirms the described behaviour.")
    return criteria
