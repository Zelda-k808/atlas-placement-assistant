"""Hybrid Tool-Calling + BM25 RAG Agent with Neuro-Symbolic Verification."""
import json
import os
import re
from typing import Any, Dict, List, Optional

import tools_stub
from llm_client import LLMClient
from rag import PolicyRetriever

BACKEND_TOOLS = {
    "check_eligibility",
    "check_drive_status",
    "check_application_status",
    "register_for_drive",
    "withdraw_from_drive",
    "raise_ticket",
    "get_ticket_status",
}

MUTATING_TOOLS = {
    "register_for_drive",
    "withdraw_from_drive",
    "raise_ticket",
}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_policy_docs",
            "description": "Search placement policy documents by topic or keywords.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query or keywords."},
                    "top_k": {"type": "integer", "description": "Max documents to return (default 3)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_policy_doc",
            "description": "Read a policy document by exact .txt filename from the index.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Exact .txt filename."},
                },
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_eligibility",
            "description": "Check student placement profile, CGPA, backlogs, attendance, CRP hours, and offers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "student_id": {"type": "string", "description": "Explicit student ID from query."},
                },
                "required": ["student_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_drive_status",
            "description": "Check live drive details: role, CTC breakup, tier, min CGPA, registration status, hours left.",
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "Company name from query."},
                },
                "required": ["company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_application_status",
            "description": "Check a student's application status for a company drive.",
            "parameters": {
                "type": "object",
                "properties": {
                    "student_id": {"type": "string", "description": "Explicit student ID."},
                    "company": {"type": "string", "description": "Company name."},
                },
                "required": ["student_id", "company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "register_for_drive",
            "description": "Register a student for a drive. ONLY call on explicit register commands, never for 'Can I apply/register?' questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "student_id": {"type": "string", "description": "Explicit student ID."},
                    "company": {"type": "string", "description": "Company name."},
                },
                "required": ["student_id", "company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "withdraw_from_drive",
            "description": "Withdraw a student from an active drive. ONLY call on explicit withdraw commands.",
            "parameters": {
                "type": "object",
                "properties": {
                    "student_id": {"type": "string", "description": "Explicit student ID."},
                    "company": {"type": "string", "description": "Company name."},
                },
                "required": ["student_id", "company"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "raise_ticket",
            "description": "Create a Placement Cell helpdesk ticket. ONLY call when user asks to raise a ticket and gives issue details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "Category (Resume, Portal, Drive, General)."},
                    "description": {"type": "string", "description": "Issue description from user."},
                    "student_id": {"type": "string", "description": "Optional student ID if provided."},
                },
                "required": ["category", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_ticket_status",
            "description": "Check live status of a helpdesk ticket.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string", "description": "Explicit ticket ID from query."},
                },
                "required": ["ticket_id"],
            },
        },
    },
]


def _build_system_prompt(doc_index: List[Dict[str, str]]) -> str:
    doc_lines = "\n".join(f"- {d['file']}: {d['title']}" for d in doc_index)
    return f"""You are the Placement and Internship Cell assistant for Atlas SkillTech University.
Speak in clear, professional English using ONLY tool results and policy documents. Never invent facts, tiers, timelines, or fees.

Policy index (call `read_policy_doc` or `search_policy_docs` before answering any policy question):
{doc_lines}

RULES:
1. GROUNDING: Never answer policy questions from memory. Include every relevant figure, deadline, and condition from the retrieved text; never convert hours to days or invent extra tiers. When a company is mentioned in a drive/application question, call `check_drive_status`. Report only the exact `ineligible_reasons` from `check_eligibility`. Verify before setting `status="unanswerable"`.
2. AMBIGUOUS vs GENERAL: General policy questions need no student ID. Personal checks/actions ("Can I register?", "Can I sit for X?", "Am I eligible?", "What is my status?", "Withdraw me", "Raise a ticket") missing `student_id`, `company`, `ticket_id`, or issue details must NEVER guess IDs—immediately return `status="ambiguous"` asking for the missing details, with `cited_docs=[]`, `cited_tools=[]`.
3. UNANSWERABLE: If absent from retrieved docs and tools, return `status="unanswerable"` with `cited_docs=[]`, `cited_tools=[]`. If a tool returns `"found": false`, report it with `status="answered"` and cite that tool.
4. READ-ONLY vs MUTATING: Questions ("Can I register/apply/sit?") are read-only (`check_eligibility` + `check_drive_status`), NEVER `register_for_drive`. Only mutate on explicit commands.
5. MIXED & SOURCES: When a tool output triggers a policy rule (ineligibility, existing offer, `tier: null`, `hours_to_drive`), also read the governing policy doc (`one_offer_tier_policy.txt`, `ctc_definition.txt`, `career_readiness_program.txt`, `drive_withdrawal_rules.txt`). Follow `computed_*` checks strictly. Cite only the primary docs/tools actually needed.
6. OUTPUT: Respond in English with ONLY a single JSON object:
{{"status": "answered"|"unanswerable"|"ambiguous", "answer": "...", "cited_docs": ["file.txt"], "cited_tools": ["func"], "confidence_or_reasoning": "..."}}"""


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _is_imperative_action(query: str, action: str) -> bool:
    q = query.lower().strip()
    question_prefixes = ("can i ", "am i ", "could i ", "would i ", "may i ", "should i ", "is it possible")
    if any(p in q for p in question_prefixes):
        return False
    if action == "register_for_drive":
        return bool(re.search(r"\b(register|enroll|sign me up|apply)\b", q))
    if action == "withdraw_from_drive":
        return bool(re.search(r"\b(withdraw|cancel|drop|pull out)\b", q))
    if action == "raise_ticket":
        return bool(re.search(r"\b(raise|create|open|log|file|submit)\b.*\bticket\b", q))
    return True


def _id_in_query(identifier: str, query: str) -> bool:
    clean = str(identifier).strip()
    if not clean:
        return False
    return clean.lower() in query.lower()


def _known_companies() -> List[str]:
    if hasattr(tools_stub, "list_companies"):
        return list(tools_stub.list_companies())
    drives = getattr(tools_stub, "_DRIVES", None)
    if isinstance(drives, dict):
        return list(drives.keys())
    return []


def _canonical_company(company: str) -> Optional[str]:
    if hasattr(tools_stub, "canonical_company"):
        return tools_stub.canonical_company(company)
    companies = _known_companies()
    raw = str(company).strip().lower()
    for name in companies:
        if name.lower() == raw:
            return name
    compact = re.sub(r"[^a-z0-9]+", "", raw)
    if len(compact) < 4:
        return None
    matches = []
    for name in companies:
        folded = re.sub(r"[^a-z0-9]+", "", name.lower())
        parts = [p for p in re.findall(r"[a-z0-9]+", name.lower()) if len(p) >= 4]
        if compact in folded or folded in compact or any(part in compact for part in parts):
            matches.append(name)
    return matches[0] if len(matches) == 1 else None


def _company_in_query(company: str, query: str) -> bool:
    """True when the user actually named this company, not a guess by the model."""
    raw = str(company).strip().lower()
    if len(raw) < 3:
        return False
    compact_query = re.sub(r"[^a-z0-9]+", "", query.lower())
    compact_company = re.sub(r"[^a-z0-9]+", "", raw)
    if compact_company and compact_company in compact_query:
        return True
    for name in _known_companies():
        if raw != name.lower() and raw not in name.lower() and name.lower() not in raw:
            continue
        parts = [p for p in re.findall(r"[a-z0-9]+", name.lower()) if len(p) >= 4]
        if any(part in compact_query for part in parts):
            return True
    return False


def _sentences(text: str) -> List[str]:
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text.strip())
    parts = re.split(r"(?<=[.!?])\s+", protected)
    return [part.replace("<DOT>", ".").strip() for part in parts if len(part.strip()) > 40]


def _unsupported_claim_hint(answer: str, evidence: str) -> Optional[str]:
    """Flag tiers and durations that the retrieved evidence does not contain."""
    ev = evidence.lower()
    problems: List[str] = []
    for match in re.finditer(r"\btier\s*(\d+)\b", answer, flags=re.IGNORECASE):
        if not re.search(rf"tier\s*{match.group(1)}\b", ev):
            problems.append(f"Tier {match.group(1)} is not in the evidence")
    for match in re.finditer(
        r"\b(\d+)\s*(day|days|week|weeks|hour|hours|month|months|credit|credits)\b",
        answer,
        flags=re.IGNORECASE,
    ):
        unit = match.group(2).lower().rstrip("s")
        if unit not in ev:
            problems.append(f"'{match.group(0)}' uses a unit the evidence does not use")
    if not problems:
        return None
    return (
        "Revise the answer. Remove every claim that is not written in the tool output or policy text: "
        + "; ".join(problems)
        + ". Do not convert hours into days and do not invent tiers. Return only the JSON object."
    )


def _uncovered_sentences(answer: str, documents: List[str]) -> List[str]:
    """Policy sentences whose numbers the answer dropped."""
    missing: List[str] = []
    for document in documents:
        if len(document) > 900:
            continue
        for sentence in _sentences(document):
            numbers = re.findall(r"\d+(?:\.\d+)?", sentence)
            if numbers and any(number not in answer for number in numbers) and sentence not in missing:
                missing.append(sentence)
    return missing[:2]


def _ambiguous_assumption_hint(query: str, answer: str) -> Optional[str]:
    assumed = []
    query_l = query.lower()
    answer_l = answer.lower()
    for topic in ("resume", "portal", "cgpa", "backlog", "stipend", "password", "fee", "orbit", "nimbus", "zenith", "brightpay"):
        if topic in answer_l and topic not in query_l:
            assumed.append(topic)
    if not assumed:
        return None
    return (
        "The user did not mention "
        + ", ".join(assumed)
        + ". Ask only for the missing student ID, company, ticket ID, or issue description. "
        "Return only the JSON object with status='ambiguous'."
    )


_ADVICE_RE = re.compile(
    r"\b(i recommend|next placement cycle|good luck|please ensure|feel free)\b",
    flags=re.IGNORECASE,
)


def _scrub_unsupported(answer: str, evidence: str) -> str:
    """Drop sentences that add a tier, a duration, or advice the evidence does not contain.

    An answer that is unsupported in full becomes an empty string. The caller
    replaces it from the policy text or the tool result. Returning the original
    text would put the invented sentence back.
    """
    ev = evidence.lower()
    kept: List[str] = []
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", answer.strip())
    for sentence in re.split(r"(?<=[.!?])\s+", protected):
        sentence = sentence.replace("<DOT>", ".")
        drop = False
        for match in re.finditer(r"\btier\s*(\d+)\b", sentence, flags=re.IGNORECASE):
            if not re.search(rf"tier\s*{match.group(1)}\b", ev):
                drop = True
        for match in re.finditer(r"\b\d+\s*(day|days|week|weeks)\b", sentence, flags=re.IGNORECASE):
            unit = match.group(1).lower().rstrip("s")
            if unit not in ev:
                drop = True
        if _ADVICE_RE.search(sentence) and not _ADVICE_RE.search(evidence):
            drop = True
        if not drop and sentence.strip():
            kept.append(sentence.strip())
    return " ".join(kept).strip()


def _missing_ticket_details(query: str, description: str) -> bool:
    q_low = query.lower().strip()
    stripped = re.sub(
        r"\b(please|can you|could you|raise|create|open|log|file|submit|a|an|helpdesk|support|ticket|for|me|my)\b",
        "",
        q_low,
    )
    stripped = re.sub(r"[^a-z0-9]+", "", stripped)
    return len(stripped) < 4 or not description.strip()


class PolicyFigures:
    """Numeric rules read from the policy files, so a document edit is picked up without retraining."""

    def __init__(self, retriever: PolicyRetriever):
        tier_text = str(retriever.read_doc("one_offer_tier_policy.txt").get("content", ""))
        bands = re.search(
            r"below Rs\s+(\d+(?:\.\d+)?)\s+LPA.*?below Rs\s+(\d+(?:\.\d+)?)\s+LPA",
            tier_text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        self.tier3_below = float(bands.group(1)) if bands else 6.0
        self.tier2_below = float(bands.group(2)) if bands else 12.0
        withdrawal = str(retriever.read_doc("drive_withdrawal_rules.txt").get("content", ""))
        late = re.search(r"within\s+(\d+)\s+hours", withdrawal, flags=re.IGNORECASE)
        self.late_withdraw_hours = float(late.group(1)) if late else 48.0

    def tier_for(self, fixed_lpa: float) -> int:
        if fixed_lpa < self.tier3_below:
            return 3
        if fixed_lpa < self.tier2_below:
            return 2
        return 1


def _enrich_tool_result(
    name: str,
    res: Dict[str, Any],
    tool_outputs: Dict[str, Any],
    figures: PolicyFigures,
) -> Dict[str, Any]:
    """Attach deterministic arithmetic/inequality checks so smaller LLMs never invert comparisons."""
    enriched = dict(res)
    if name == "withdraw_from_drive" and enriched.get("success") and "hours_to_drive" in enriched:
        hrs = float(enriched["hours_to_drive"])
        limit = figures.late_withdraw_hours
        if hrs < limit:
            enriched["computed_timing_check"] = (
                f"hours_to_drive={hrs} is LESS than {limit:g} hours (late withdrawal: written warning on first instance, "
                "debarment from next 2 drives on second instance per drive_withdrawal_rules.txt)."
            )
        else:
            enriched["computed_timing_check"] = (
                f"hours_to_drive={hrs} is {limit:g} hours or more (no penalty per drive_withdrawal_rules.txt)."
            )

    if name == "check_drive_status" and enriched.get("found"):
        fixed = enriched.get("fixed_lpa")
        effective_tier = enriched.get("tier")
        if effective_tier is None and fixed is not None:
            effective_tier = figures.tier_for(float(fixed))
            enriched["computed_tier_from_fixed_ctc"] = (
                f"fixed_lpa={fixed} falls in Tier {effective_tier} (note: total_ctc_lpa includes excluded variable/bonus)."
            )
        elig = tool_outputs.get("check_eligibility")
        if isinstance(elig, dict) and elig.get("found") and effective_tier is not None:
            best = elig.get("best_offer_tier")
            if best is not None:
                allowed = effective_tier < best
                allowed_tiers = "Tier 1 only" if best == 2 else ("Tier 2 and Tier 1" if best == 3 else "no further drives")
                enriched["computed_tier_policy_check"] = (
                    f"{'ELIGIBLE' if allowed else 'INELIGIBLE'} under one-offer tier policy: "
                    f"student best_offer_tier=Tier {best} (may sit only for {allowed_tiers}); "
                    f"this drive is Tier {effective_tier}."
                )

    if name == "check_eligibility" and enriched.get("found"):
        if not enriched.get("eligible_for_placement"):
            enriched["computed_eligibility_verdict"] = (
                "INELIGIBLE for placements and CANNOT register for any drive until ineligible_reasons are resolved."
            )
        drive = tool_outputs.get("check_drive_status")
        best = enriched.get("best_offer_tier")
        if isinstance(drive, dict) and drive.get("found") and best is not None:
            effective_tier = drive.get("tier")
            if effective_tier is None and drive.get("fixed_lpa") is not None:
                effective_tier = figures.tier_for(float(drive["fixed_lpa"]))
            if effective_tier is not None:
                allowed = effective_tier < best
                allowed_tiers = "Tier 1 only" if best == 2 else ("Tier 2 and Tier 1" if best == 3 else "no further drives")
                enriched["computed_tier_policy_check"] = (
                    f"{'ELIGIBLE' if allowed else 'INELIGIBLE'} under one-offer tier policy: "
                    f"student best_offer_tier=Tier {best} (may sit only for {allowed_tiers}); "
                    f"drive is Tier {effective_tier}."
                )
    return enriched


def _number_present(number: str, answer: str) -> bool:
    if number in answer:
        return True
    if "." in number:
        whole, frac = number.split(".", 1)
        if set(frac) <= {"0"} and re.search(rf"\b{re.escape(whole)}\b", answer):
            return True
    return False


def _plain_number(value: Any) -> str:
    number = float(value)
    if number == int(number):
        return str(int(number))
    return str(number)


def _required_tool_numbers(name: str, payload: Dict[str, Any], sole_tool: bool) -> List[str]:
    """Numbers a correct reply has to keep. Mixed questions only have to keep the decision figures."""
    if not payload.get("found", payload.get("success", True)):
        return []
    if name == "check_eligibility" and payload.get("found"):
        reasons = payload.get("ineligible_reasons") or []
        if reasons:
            return re.findall(r"\d+(?:\.\d+)?", " ".join(str(reason) for reason in reasons))
        if sole_tool:
            return [
                _plain_number(payload[key])
                for key in ("cgpa", "attendance_percent", "crp_hours")
                if payload.get(key) is not None
            ]
        if payload.get("best_offer_tier") is not None:
            return [str(payload["best_offer_tier"])]
        return []
    if name == "check_drive_status" and payload.get("found"):
        if sole_tool:
            keys = ("total_ctc_lpa", "fixed_lpa", "min_cgpa", "hours_to_registration_close", "hours_to_drive")
            numbers = [_plain_number(payload[key]) for key in keys if payload.get(key) is not None]
            if payload.get("tier") is not None:
                numbers.append(str(payload["tier"]))
            return numbers
        if payload.get("tier") is not None:
            return [str(payload["tier"])]
        if payload.get("fixed_lpa") is not None:
            return [_plain_number(payload["fixed_lpa"])]
        return []
    if name == "withdraw_from_drive" and payload.get("success") and payload.get("hours_to_drive") is not None:
        return [_plain_number(payload["hours_to_drive"])]
    return []


def _answer_conflicts(answer: str, tool_outputs: Dict[str, Any], sole_tool: bool) -> bool:
    lowered = answer.lower()
    for name, payload in tool_outputs.items():
        if not isinstance(payload, dict):
            continue
        verdict = str(payload.get("computed_tier_policy_check", ""))
        if verdict.startswith("INELIGIBLE") and re.search(r"\b(you can apply|eligible to apply|you may apply|registration successful)\b", lowered):
            return True
        if verdict.startswith("ELIGIBLE") and re.search(r"\b(cannot apply|not eligible|ineligible)\b", lowered):
            return True
        if name == "register_for_drive":
            succeeded = bool(payload.get("success"))
            claims_success = bool(re.search(r"\b(successfully registered|registration successful|you have been registered|registration recorded)\b", lowered))
            claims_failure = bool(re.search(r"\b(could not|was not|not completed|registration failed)\b", lowered))
            if succeeded and claims_failure:
                return True
            if not succeeded and claims_success:
                return True
        if name == "check_eligibility" and payload.get("found") and payload.get("ineligible_reasons"):
            if re.search(r"\b(is eligible|you are eligible|can still register|eligible to register|can register)\b", lowered) and not re.search(r"\b(not eligible|ineligible|cannot register)\b", lowered):
                return True
        for number in _required_tool_numbers(name, payload, sole_tool):
            if not _number_present(number, answer):
                return True
    return False


def _doc_body(content: str) -> str:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    body = " ".join(lines[1:] if len(lines) > 1 else lines)
    return re.sub(r"\s+", " ", body).strip()


def _render_tool(name: str, payload: Dict[str, Any]) -> str:
    if not isinstance(payload, dict) or payload.get("blocked") or payload.get("error"):
        return ""
    if name == "check_eligibility":
        if not payload.get("found"):
            return str(payload.get("message") or "No matching student record was found.")
        reasons = payload.get("ineligible_reasons") or []
        if reasons:
            return (
                f"{payload['student_id']} ({payload['name']}) is not eligible for placements: "
                + "; ".join(str(reason) for reason in reasons)
                + "."
            )
        offer = ""
        if payload.get("best_offer_tier") is not None:
            offer = f" The best offer on record is Tier {payload['best_offer_tier']}."
        return (
            f"{payload['student_id']} ({payload['name']}) is eligible for placements. "
            f"CGPA {payload['cgpa']}, attendance {payload['attendance_percent']}%, "
            f"CRP hours {payload['crp_hours']}.{offer}"
        )
    if name == "check_drive_status":
        if not payload.get("found"):
            return str(payload.get("message") or "No matching company drive was found.")
        tier = payload.get("tier")
        tier_text = f"Tier {tier}" if tier is not None else "a tier the Placement Cell has not assigned yet"
        extra = ""
        if payload.get("variable_lpa") is not None or payload.get("joining_bonus_lpa") is not None:
            extra = (
                f" Variable pay is {payload.get('variable_lpa', 0)} LPA and the joining bonus is "
                f"{payload.get('joining_bonus_lpa', 0)} LPA; those amounts are excluded from the tier."
            )
        computed = payload.get("computed_tier_from_fixed_ctc")
        computed_text = f" {computed}" if computed else ""
        return (
            f"{payload['company']} is hiring for {payload['role']}. "
            f"Total CTC is {payload['total_ctc_lpa']} LPA and fixed CTC is {payload['fixed_lpa']} LPA ({tier_text}). "
            f"Minimum CGPA is {payload['min_cgpa']}. Registration status: {payload['status']}. "
            f"{payload['hours_to_registration_close']} hours remain before registration closes, "
            f"and the drive is in {payload['hours_to_drive']} hours.{extra}{computed_text}"
        )
    if name == "check_application_status":
        if not payload.get("found"):
            return str(payload.get("message") or "No matching application was found.")
        return f"Application status for {payload['student_id']} at {payload['company']}: {payload['status']}."
    if name == "register_for_drive":
        if payload.get("success"):
            return f"Registration recorded for {payload['student_id']} on the {payload['company']} drive. Status: {payload.get('status', 'Registered')}."
        reasons = payload.get("reasons") or [payload.get("message") or "the drive could not be joined"]
        return "Registration was not completed: " + "; ".join(str(reason) for reason in reasons) + "."
    if name == "withdraw_from_drive":
        if payload.get("success"):
            timing = payload.get("computed_timing_check")
            timing_text = f" {timing}" if timing else ""
            return (
                f"Withdrawal recorded for {payload['student_id']} from {payload['company']}. "
                f"The drive is in {payload['hours_to_drive']} hours. {payload.get('message', '')}{timing_text}"
            )
        return str(payload.get("message") or "Withdrawal was not recorded.")
    if name == "raise_ticket" and payload.get("success"):
        return (
            f"Ticket {payload['ticket_id']} is {payload['status']} and assigned to {payload['assigned_to']}. "
            f"Expected response: {payload['expected_response']}."
        )
    if name == "get_ticket_status":
        if not payload.get("found"):
            return str(payload.get("message") or "No matching ticket was found.")
        return (
            f"{payload['ticket_id']} is {payload['status']}. "
            f"It is with {payload['assigned_to']} ({payload['category']}), opened {payload['created_days_ago']} days ago."
        )
    verdict = payload.get("computed_tier_policy_check")
    return str(verdict) if verdict else ""


def _fallback_answer(
    tool_outputs: Dict[str, Any],
    doc_bodies: List[str],
) -> str:
    parts = [_render_tool(name, payload) for name, payload in tool_outputs.items()]
    for payload in tool_outputs.values():
        if isinstance(payload, dict) and payload.get("computed_tier_policy_check"):
            parts.append(str(payload["computed_tier_policy_check"]))
    parts.extend(doc_bodies)
    text = " ".join(part.strip() for part in parts if part and part.strip())
    return re.sub(r"\s+", " ", text).strip()


class PlacementAssistant:
    """Agentic RAG + Tool-Calling Assistant for Atlas Placement Cell."""

    def __init__(self, docs_dir: Optional[str] = None, max_steps: int = 10):
        self.retriever = PolicyRetriever(docs_dir=docs_dir)
        self.figures = PolicyFigures(self.retriever)
        self.llm = LLMClient()
        self.max_steps = max_steps
        self.system_prompt = _build_system_prompt(self.retriever.list_docs())

    def _execute_tool(
        self,
        name: str,
        args: Dict[str, Any],
        query: str,
        retrieved_docs: List[str],
        called_backend_tools: List[str],
        tool_outputs: Dict[str, Any],
    ) -> str:
        try:
            if name == "search_policy_docs":
                q = str(args.get("query", ""))
                top_k = int(args.get("top_k", 3))
                hits = self.retriever.search(q, top_k=top_k)
                for h in hits:
                    if h["file"] not in retrieved_docs:
                        retrieved_docs.append(h["file"])
                return json.dumps(hits, ensure_ascii=False)

            if name == "read_policy_doc":
                res = self.retriever.read_doc(str(args.get("filename", "")))
                if res.get("found") and res.get("file") not in retrieved_docs:
                    retrieved_docs.append(str(res["file"]))
                return json.dumps(res, ensure_ascii=False)

            if name in BACKEND_TOOLS:
                if name in MUTATING_TOOLS and not _is_imperative_action(query, name):
                    return json.dumps({
                        "blocked": True,
                        "message": (
                            f"Blocked mutating call '{name}' because the user asked a question rather than "
                            "issuing an explicit action command. Use check_eligibility / check_drive_status "
                            "and policy documents instead."
                        ),
                    })

                if name in {"check_eligibility", "check_application_status", "register_for_drive", "withdraw_from_drive"}:
                    sid = str(args.get("student_id", "")).strip()
                    if not _id_in_query(sid, query):
                        return json.dumps({
                            "blocked": True,
                            "message": (
                                "No student_id was provided in the user's query. Do NOT guess a student_id. "
                                "If this is a general policy question (rules, resume format, tiers, eligibility rules), "
                                "call `search_policy_docs` or `read_policy_doc` instead. Only return status='ambiguous' "
                                "if the user is asking about their own personal record or action."
                            ),
                        })

                if name in {"check_drive_status", "check_application_status", "register_for_drive", "withdraw_from_drive"}:
                    company = str(args.get("company", "")).strip()
                    resolved = _canonical_company(company)
                    if resolved:
                        company = resolved
                        args["company"] = resolved
                    if not _company_in_query(company, query):
                        return json.dumps({
                            "blocked": True,
                            "message": (
                                "That company was not named in the user's query. Do NOT guess a company. "
                                "Immediately return status='ambiguous' asking which company drive they mean."
                            ),
                        })

                if name == "get_ticket_status":
                    tid = str(args.get("ticket_id", "")).strip()
                    if not _id_in_query(tid, query):
                        return json.dumps({
                            "blocked": True,
                            "message": (
                                "No ticket_id was provided in the user's query. "
                                "Immediately return status='ambiguous' asking the user for their ticket ID."
                            ),
                        })

                fn = getattr(tools_stub, name)
                if name == "check_eligibility":
                    res = fn(str(args.get("student_id", "")))
                elif name == "check_drive_status":
                    res = fn(str(args.get("company", "")))
                elif name == "check_application_status":
                    res = fn(str(args.get("student_id", "")), str(args.get("company", "")))
                elif name == "register_for_drive":
                    res = fn(str(args.get("student_id", "")), str(args.get("company", "")))
                elif name == "withdraw_from_drive":
                    res = fn(str(args.get("student_id", "")), str(args.get("company", "")))
                elif name == "raise_ticket":
                    desc = str(args.get("description", "")).strip()
                    if _missing_ticket_details(query, desc):
                        return json.dumps({
                            "blocked": True,
                            "message": (
                                "Insufficient ticket details in the user's query. Do NOT call search_policy_docs. "
                                "Immediately return status='ambiguous' asking the user for the ticket category and issue description."
                            ),
                        })
                    student_id = args.get("student_id")
                    if student_id and not _id_in_query(str(student_id), query):
                        student_id = None
                    res = fn(
                        str(args.get("category", "General")),
                        desc,
                        student_id,
                    )
                elif name == "get_ticket_status":
                    res = fn(str(args.get("ticket_id", "")))
                else:
                    res = {"error": f"Unhandled tool {name}"}

                if name not in called_backend_tools:
                    called_backend_tools.append(name)
                enriched = _enrich_tool_result(name, res, tool_outputs, self.figures) if isinstance(res, dict) else res
                tool_outputs[name] = enriched
                return json.dumps(enriched, ensure_ascii=False)

            return json.dumps({"error": f"Unknown tool '{name}'."})
        except Exception as exc:
            return json.dumps({"error": f"Tool '{name}' failed: {exc}"})

    def _missing_followup_hint(
        self,
        query: str,
        status_candidate: str,
        retrieved_docs: List[str],
        called_backend_tools: List[str],
        tool_outputs: Dict[str, Any],
    ) -> Optional[str]:
        """Verify multi-step invariants before accepting a final answer."""
        if status_candidate == "ambiguous":
            return None

        q_low = query.lower()

        # If the query provides a student ID (e.g. P3004) for a personal/drive question and check_eligibility hasn't run
        sid_match = re.search(r"\b(p\d{3,})\b", q_low)
        if (
            sid_match
            and "check_eligibility" not in called_backend_tools
            and "check_application_status" not in called_backend_tools
            and "get_ticket_status" not in called_backend_tools
            and "withdraw_from_drive" not in called_backend_tools
            and "register_for_drive" not in called_backend_tools
        ):
            sid = sid_match.group(1).upper()
            return (
                f"The user provided student ID {sid}, and you have not checked their eligibility yet. "
                f"Call `check_eligibility('{sid}')` now before answering."
            )

        # If check_eligibility ran for a drive question ("for/to <company>") and check_drive_status did not run
        elig_out = tool_outputs.get("check_eligibility")
        if (
            isinstance(elig_out, dict)
            and elig_out.get("found")
            and elig_out.get("eligible_for_placement")
            and "check_drive_status" not in called_backend_tools
            and re.search(r"\b(drive|apply|sit|register)\b", q_low)
            and not re.search(r"\bfor placements\b", q_low)
        ):
            if elig_out.get("eligible_for_placement") or elig_out.get("offers"):
                return (
                    "You checked student eligibility, but you did NOT call `check_drive_status` for the company mentioned in the query. "
                    "Call `check_drive_status(company)` now so you know the drive's exact tier, CTC breakup, and registration status."
                )

        # If check_eligibility returned CRP ineligibility and career_readiness_program.txt wasn't read
        if (
            isinstance(elig_out, dict)
            and any("career readiness" in str(r).lower() for r in elig_out.get("ineligible_reasons", []))
            and "career_readiness_program.txt" not in retrieved_docs
        ):
            return (
                "The eligibility check flagged Career Readiness Program (CRP) hours. "
                "Call `read_policy_doc('career_readiness_program.txt')` to inspect and cite the official CRP completion rule."
            )

        # If check_drive_status returned tier=None (unclear CTC breakup) and ctc_definition.txt wasn't read
        drive_out = tool_outputs.get("check_drive_status")
        if (
            isinstance(drive_out, dict)
            and drive_out.get("found")
            and drive_out.get("tier") is None
            and "ctc_definition.txt" not in retrieved_docs
        ):
            return (
                "The drive returned `tier: null` with a CTC breakup (`fixed_lpa`, variable/bonus). "
                "Call `read_policy_doc('ctc_definition.txt')` and `read_policy_doc('one_offer_tier_policy.txt')` "
                "to determine the drive tier strictly from `fixed_lpa`."
            )

        # If student has existing offers and drive status was checked, ensure one_offer_tier_policy.txt is also read
        if (
            isinstance(elig_out, dict)
            and elig_out.get("offers")
            and isinstance(drive_out, dict)
            and drive_out.get("found")
            and "one_offer_tier_policy.txt" not in retrieved_docs
        ):
            return (
                "The student already holds an offer and you checked a drive. "
                "Call `read_policy_doc('one_offer_tier_policy.txt')` so you state and cite the exact One-Offer Tier Policy."
            )

        # If withdraw_from_drive succeeded and drive_withdrawal_rules.txt wasn't read
        wd_out = tool_outputs.get("withdraw_from_drive")
        if (
            isinstance(wd_out, dict)
            and wd_out.get("success")
            and "drive_withdrawal_rules.txt" not in retrieved_docs
            and any(w in q_low for w in ("penalty", "warning", "debar", "consequence", "rule", "fine"))
        ):
            return (
                f"Withdrawal succeeded with `hours_to_drive={wd_out.get('hours_to_drive')}`. "
                "Call `read_policy_doc('drive_withdrawal_rules.txt')` and state the exact penalty rule from `computed_timing_check`."
            )

        return None

    def answer_query(self, query: str) -> Dict[str, str]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": query},
        ]
        retrieved_docs: List[str] = []
        doc_scores: Dict[str, float] = {}
        called_backend_tools: List[str] = []
        tool_outputs: Dict[str, Any] = {}
        nudges_sent = 0
        grounding_nudges = 0
        auto_rag_injected = False
        final_obj: Optional[Dict[str, Any]] = None
        last_text = ""

        for _ in range(self.max_steps):
            resp = self.llm.chat(messages, tools=TOOL_SCHEMAS)
            tool_calls = resp["tool_calls"]
            last_text = resp["content"]

            if tool_calls:
                messages.append(resp["raw_assistant_message"])
                for tc in tool_calls:
                    tool_output = self._execute_tool(
                        tc["name"],
                        tc["arguments"],
                        query,
                        retrieved_docs,
                        called_backend_tools,
                        tool_outputs,
                    )
                    if tc["name"] in {"search_policy_docs", "read_policy_doc"}:
                        try:
                            payload = json.loads(tool_output)
                        except json.JSONDecodeError:
                            payload = None
                        rows = payload if isinstance(payload, list) else [payload] if isinstance(payload, dict) else []
                        for row in rows:
                            if not isinstance(row, dict) or not row.get("file"):
                                continue
                            fname = str(row["file"])
                            if "score" in row:
                                doc_scores[fname] = max(doc_scores.get(fname, 0.0), float(row["score"]))
                            else:
                                doc_scores.setdefault(fname, self.retriever.score(query, fname))
                    tool_msg: Dict[str, Any] = {
                        "role": "tool",
                        "name": tc["name"],
                        "content": tool_output,
                    }
                    if self.llm.provider != "ollama":
                        tool_msg["tool_call_id"] = tc["id"]
                    messages.append(tool_msg)
                continue

            parsed = _extract_json_object(last_text)
            if parsed and "answer" in parsed:
                status_candidate = str(parsed.get("status", "answered")).strip().lower()

                # Auto-inject top BM25 policy docs if the model skipped tools on a non-personal query
                if not retrieved_docs and not called_backend_tools and not auto_rag_injected:
                    is_personal = bool(re.search(r"\b(i|my|me)\b", query.lower()))
                    hits = self.retriever.search(query, top_k=2)
                    should_inject = (
                        status_candidate in {"answered", "unanswerable"}
                        or (status_candidate == "ambiguous" and not is_personal and hits and float(hits[0]["score"]) >= 2.0)
                    )
                    if should_inject:
                        auto_rag_injected = True
                        for h in hits:
                            if h["file"] not in retrieved_docs:
                                retrieved_docs.append(h["file"])
                            doc_scores[str(h["file"])] = max(
                                doc_scores.get(str(h["file"]), 0.0), float(h["score"])
                            )
                        messages.append({"role": "assistant", "content": last_text})
                        messages.append({
                            "role": "user",
                            "content": (
                                "You did not check any policy documents yet. Here are the top retrieved policy documents:\n"
                                f"{json.dumps(hits, ensure_ascii=False)}\n\n"
                                "If these documents answer the question, answer strictly from them with status='answered' and cite the exact filename. "
                                "If the answer is not in these documents, set status='unanswerable' and cited_docs=[]. "
                                "Return ONLY the final JSON object."
                            ),
                        })
                        continue

                hint = self._missing_followup_hint(
                    query, status_candidate, retrieved_docs, called_backend_tools, tool_outputs
                )
                if hint and nudges_sent < 3:
                    nudges_sent += 1
                    messages.append({"role": "assistant", "content": last_text})
                    messages.append({"role": "user", "content": hint})
                    continue

                evidence = self._evidence_text(retrieved_docs, tool_outputs)
                answer_text = str(parsed.get("answer", ""))
                grounding_hint = None
                if status_candidate == "answered":
                    grounding_hint = _unsupported_claim_hint(answer_text, evidence)
                    if grounding_hint is None and not called_backend_tools and retrieved_docs:
                        primary_doc = max(
                            retrieved_docs,
                            key=lambda name: (doc_scores.get(name, 0.0), -retrieved_docs.index(name)),
                        )
                        missing = _uncovered_sentences(answer_text, self._doc_texts([primary_doc]))
                        if missing:
                            grounding_hint = (
                                "The policy text still contains facts that are missing from the answer: "
                                + " ".join(missing)
                                + " Include those facts and return only the JSON object."
                            )
                elif status_candidate == "ambiguous":
                    grounding_hint = _ambiguous_assumption_hint(query, answer_text)
                if grounding_hint and grounding_nudges < 2:
                    grounding_nudges += 1
                    messages.append({"role": "assistant", "content": last_text})
                    messages.append({"role": "user", "content": grounding_hint})
                    continue
                final_obj = parsed
                break

            messages.append({"role": "assistant", "content": last_text})
            messages.append({
                "role": "user",
                "content": (
                    "Return ONLY the final valid JSON object with keys: "
                    "status, answer, cited_docs, cited_tools, confidence_or_reasoning."
                ),
            })

        if not final_obj:
            return {
                "query": query,
                "answer": last_text or "Unable to derive a grounded answer from the documents or tools.",
                "source": self._format_source("unanswerable", [], [], retrieved_docs, called_backend_tools, doc_scores),
                "confidence_or_reasoning": "Model output did not produce structured JSON within step limit.",
            }

        status = str(final_obj.get("status", "answered")).strip().lower()
        answer = str(final_obj.get("answer", "")).strip()
        if status == "answered":
            sole_tool = len(called_backend_tools) == 1 and not retrieved_docs
            answer = _scrub_unsupported(answer, self._evidence_text(retrieved_docs, tool_outputs))
            if not answer or _answer_conflicts(answer, tool_outputs, sole_tool):
                repaired = _fallback_answer(
                    tool_outputs,
                    [_doc_body(txt) for txt in self._doc_texts(retrieved_docs)],
                )
                if repaired:
                    answer = repaired
        reasoning = str(final_obj.get("confidence_or_reasoning", "")).strip()
        raw_cited_docs = final_obj.get("cited_docs") or []
        raw_cited_tools = final_obj.get("cited_tools") or []

        if not isinstance(raw_cited_docs, list):
            raw_cited_docs = []
        if not isinstance(raw_cited_tools, list):
            raw_cited_tools = []

        source = self._format_source(
            status=status,
            cited_docs=[os.path.basename(str(d).strip()) for d in raw_cited_docs],
            cited_tools=[str(t).strip() for t in raw_cited_tools],
            retrieved_docs=retrieved_docs,
            called_backend_tools=called_backend_tools,
            doc_scores=doc_scores,
        )

        return {
            "query": query,
            "answer": answer,
            "source": source,
            "confidence_or_reasoning": reasoning,
        }

    def _doc_texts(self, filenames: List[str]) -> List[str]:
        texts = []
        for name in filenames:
            doc = self.retriever.read_doc(name)
            if doc.get("found") and doc.get("content"):
                texts.append(str(doc["content"]))
        return texts

    def _evidence_text(self, filenames: List[str], tool_outputs: Dict[str, Any]) -> str:
        parts = self._doc_texts(filenames)
        for output in tool_outputs.values():
            parts.append(json.dumps(output, ensure_ascii=False))
        return "\n".join(parts)

    @staticmethod
    def _format_source(
        status: str,
        cited_docs: List[str],
        cited_tools: List[str],
        retrieved_docs: List[str],
        called_backend_tools: List[str],
        doc_scores: Optional[Dict[str, float]] = None,
    ) -> str:
        if status in {"unanswerable", "ambiguous"}:
            return "none"

        scores = doc_scores or {}
        valid_docs: List[str] = []
        for doc_name in cited_docs:
            if doc_name in retrieved_docs and doc_name not in valid_docs:
                valid_docs.append(doc_name)

        cited_valid_tools = []
        for tool_name in cited_tools:
            if tool_name in called_backend_tools and tool_name not in cited_valid_tools:
                cited_valid_tools.append(tool_name)
        # Keep a tool the model did not cite only when it cited no valid tool at all.
        valid_tools = cited_valid_tools or list(called_backend_tools)

        if not called_backend_tools:
            pool = valid_docs or list(retrieved_docs)
            if pool:
                valid_docs = [max(pool, key=lambda name: (scores.get(name, 0.0), -pool.index(name)))]
            else:
                valid_docs = []
        elif not valid_docs and retrieved_docs:
            valid_docs = list(retrieved_docs)

        parts = [f"document: {d}" for d in valid_docs] + [f"tool: {t}" for t in valid_tools]
        return " + ".join(parts) if parts else "none"
