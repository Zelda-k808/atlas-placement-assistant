"""Build a behavior-only LoRA dataset for mlx-lm.

Teaches:
1. Tool routing (static policy docs vs live backend tools vs multi-step combos)
2. Read-only checking vs mutating actions
3. Abstention on ambiguous or unanswerable queries
4. Strict grounded JSON formatting with zero invented numbers

All 17 qna.csv queries and 8 stress_queries.json queries are excluded from training.
"""
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tools_stub  # noqa: E402
from agent import PolicyFigures, TOOL_SCHEMAS, _build_system_prompt, _enrich_tool_result  # noqa: E402
from rag import PolicyRetriever  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
RETRIEVER = PolicyRetriever()
FIGURES = PolicyFigures(RETRIEVER)
SYSTEM = _build_system_prompt(RETRIEVER.list_docs())

# Held-out evaluation & stress queries: strictly excluded from training rows.
HELD_OUT = {
    "what are the basic eligibility rules to sit for placements?",
    "what are the ctc tiers?",
    "which parts of ctc are counted for deciding the tier?",
    "how long is the mandatory internship and how many credits?",
    "what is the required resume format?",
    "how long do i have to decide on a ppo?",
    "when should i upload my offer letter?",
    "what is the dress code and reporting time for drives?",
    "what is the status of the nimbussoft drive?",
    "am i eligible for placements? my id is p3003.",
    "what is my application status for nimbussoft? id p3001.",
    "register me (p3001) for zenith analytics.",
    "what is the status of ticket tkt-9002?",
    "i'm p3005, placed at zenith for 9 lpa. can i apply to nimbussoft?",
    "p3004 here - can i register for nimbussoft?",
    "what stipend does atlas pay during the crp?",
    "can i register?",
    "i am p3005 (placed at zenith analytics for 9 lpa). can i sit for the brightpay drive?",
    "withdraw p3005 from orbit labs. will there be any penalty?",
    "am i eligible for placements? my id is p3006.",
    "can i sit for orbit labs?",
    "what is the placement portal password reset fee?",
    "if i opt out for higher studies by 15 august, can i change my mind and sit for campus drives in october?",
    "raise a helpdesk ticket for me.",
    "what are the placement cell working hours on saturday?",
}


def _call(name, arguments, call_id="call_1"):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _row(messages):
    return {
        "messages": [{"role": "system", "content": SYSTEM}, *messages],
        "tools": TOOL_SCHEMAS,
    }


def _final(answer, status, docs, tools, reason):
    return json.dumps(
        {
            "status": status,
            "answer": answer,
            "cited_docs": docs,
            "cited_tools": tools,
            "confidence_or_reasoning": reason,
        },
        ensure_ascii=False,
    )


def _render(name, payload):
    if name == "check_eligibility":
        if not payload.get("found"):
            return str(payload.get("message"))
        if payload["ineligible_reasons"]:
            return (
                f"{payload['student_id']} ({payload['name']}) is not eligible for placements: "
                + "; ".join(payload["ineligible_reasons"])
                + "."
            )
        return (
            f"{payload['student_id']} ({payload['name']}) is eligible for placements. "
            f"CGPA {payload['cgpa']}, attendance {payload['attendance_percent']}%, "
            f"CRP hours {payload['crp_hours']}."
        )
    if name == "check_drive_status":
        if not payload.get("found"):
            return str(payload.get("message"))
        tier = payload.get("tier")
        tier_text = f"Tier {tier}" if tier is not None else "tier not yet assigned"
        return (
            f"{payload['company']} is hiring for {payload['role']} at {payload['total_ctc_lpa']} LPA total "
            f"({payload['fixed_lpa']} LPA fixed, {tier_text}). Minimum CGPA {payload['min_cgpa']}. "
            f"Registration status: {payload['status']}. "
            f"{payload['hours_to_registration_close']} hours remain before registration closes, "
            f"and the drive is in {payload['hours_to_drive']} hours."
        )
    if name == "check_application_status":
        if not payload.get("found"):
            return str(payload.get("message"))
        return f"Application status for {payload['student_id']} at {payload['company']}: {payload['status']}."
    if name == "get_ticket_status":
        if not payload.get("found"):
            return str(payload.get("message"))
        return (
            f"{payload['ticket_id']} is {payload['status']}. "
            f"Assigned to {payload['assigned_to']} ({payload['category']}), created {payload['created_days_ago']} days ago."
        )
    if name == "register_for_drive":
        if payload.get("success"):
            return f"Registration recorded for {payload['student_id']} on the {payload['company']} drive."
        return "Registration was not completed: " + "; ".join(payload.get("reasons", [payload.get("message", "")])) + "."
    if name == "withdraw_from_drive":
        if payload.get("success"):
            return (
                f"Withdrawal recorded for {payload['student_id']} from {payload['company']}. "
                f"The drive is in {payload['hours_to_drive']} hours. {payload['message']}"
            )
        return payload.get("message", "Withdrawal was not recorded.")
    if name == "raise_ticket" and payload.get("success"):
        return (
            f"Ticket {payload['ticket_id']} is open with {payload['assigned_to']}. "
            f"Expected response: {payload['expected_response']}."
        )
    return json.dumps(payload, ensure_ascii=False)


def _add_tool_pair(rows, user, name, arguments, payload):
    rows.append(_row([
        {"role": "user", "content": user},
        {"role": "assistant", "tool_calls": [_call(name, arguments)]},
    ]))
    rows.append(_row([
        {"role": "user", "content": user},
        {"role": "assistant", "tool_calls": [_call(name, arguments)]},
        {"role": "tool", "name": name, "content": json.dumps(payload, ensure_ascii=False)},
        {
            "role": "assistant",
            "content": _final(
                _render(name, payload),
                "answered",
                [],
                [name],
                f"Derived directly from {name} output.",
            ),
        },
    ]))


def build():
    importlib.reload(tools_stub)
    rows = []

    # 1. Policy document routing & grounded synthesis (distinct phrasings covering all 14 docs)
    policy_routes = [
        ("Explain the dress code before a campus drive.", "dress_code_conduct.txt"),
        ("How many weeks is the compulsory internship, and what is it worth?", "internship_policy.txt"),
        ("What file name should a placement resume use?", "resume_profile_rules.txt"),
        ("When is the Placement Cell helpdesk open during the week?", "support_hours.txt"),
        ("Can a student who opted out for higher studies rejoin drives later?", "higher_studies_optout.txt"),
        ("Do off-campus offers count in the tier rules?", "offcampus_offers_policy.txt"),
        ("What happens if I withdraw from a drive inside two days?", "drive_withdrawal_rules.txt"),
        ("When is late registration for a drive refused?", "drive_registration_rules.txt"),
        ("List all criteria required to sit for campus placement drives.", "placement_eligibility.txt"),
        ("What are the salary brackets for placement tiers?", "one_offer_tier_policy.txt"),
        ("Are ESOPs and joining bonuses part of tier calculation?", "ctc_definition.txt"),
        ("How many days do I get to accept or reject a pre-placement offer?", "ppo_policy.txt"),
        ("What is the deadline and verification time for submitting offer letters?", "offer_letter_submission.txt"),
        ("How many hours is the Career Readiness Program and what attendance is needed?", "career_readiness_program.txt"),
    ]
    for user, filename in policy_routes:
        doc = RETRIEVER.read_doc(filename)
        rows.append(_row([
            {"role": "user", "content": user},
            {"role": "assistant", "tool_calls": [_call("read_policy_doc", {"filename": filename})]},
        ]))
        rows.append(_row([
            {"role": "user", "content": user},
            {"role": "assistant", "tool_calls": [_call("read_policy_doc", {"filename": filename})]},
            {"role": "tool", "name": "read_policy_doc", "content": json.dumps(doc, ensure_ascii=False)},
            {
                "role": "assistant",
                "content": _final(
                    doc["content"].split("\n", 1)[-1].strip(),
                    "answered",
                    [filename],
                    [],
                    f"Answered directly from {filename}.",
                ),
            },
        ]))

    # 2. Pure live tool queries (including found=False)
    live_routes = [
        ("Is student P3001 cleared to sit for placements?", "check_eligibility", {"student_id": "P3001"}),
        ("Check placement eligibility for student P9999.", "check_eligibility", {"student_id": "P9999"}),
        ("Show the live drive details for BrightPay.", "check_drive_status", {"company": "BrightPay"}),
        ("Is there a campus drive open for Google?", "check_drive_status", {"company": "Google"}),
        ("Has P3002 already got a result from NimbusSoft?", "check_application_status", {"student_id": "P3002", "company": "NimbusSoft"}),
        ("Look up ticket TKT-9001.", "get_ticket_status", {"ticket_id": "TKT-9001"}),
    ]
    for user, name, arguments in live_routes:
        payload = getattr(tools_stub, name)(**arguments)
        _add_tool_pair(rows, user, name, arguments, payload)

    # 3. Imperative state-changing tool calls
    importlib.reload(tools_stub)
    reg_args = {"student_id": "P3002", "company": "BrightPay"}
    _add_tool_pair(rows, "Please register P3002 for BrightPay.", "register_for_drive", reg_args, tools_stub.register_for_drive(**reg_args))

    importlib.reload(tools_stub)
    wd_args = {"student_id": "P3001", "company": "NimbusSoft"}
    wd_res = _enrich_tool_result("withdraw_from_drive", tools_stub.withdraw_from_drive(**wd_args), {}, FIGURES)
    _add_tool_pair(rows, "Withdraw P3001 from NimbusSoft now.", "withdraw_from_drive", wd_args, wd_res)

    importlib.reload(tools_stub)
    tkt_args = {"category": "Portal", "description": "P3001 cannot upload RollNo_Name.pdf.", "student_id": "P3001"}
    _add_tool_pair(rows, "Open a portal ticket: P3001 cannot upload RollNo_Name.pdf.", "raise_ticket", tkt_args, tools_stub.raise_ticket(**tkt_args))

    # 4. Multi-step mixed trajectories (read-only checks + policy docs)
    importlib.reload(tools_stub)
    q_mix1 = "I am P3002, currently holding a NimbusSoft offer. Can I apply to BrightPay?"
    elig_p3002 = _enrich_tool_result("check_eligibility", tools_stub.check_eligibility("P3002"), {}, FIGURES)
    drive_bp = _enrich_tool_result("check_drive_status", tools_stub.check_drive_status("BrightPay"), {"check_eligibility": elig_p3002}, FIGURES)
    doc_tier = RETRIEVER.read_doc("one_offer_tier_policy.txt")
    doc_ctc = RETRIEVER.read_doc("ctc_definition.txt")

    rows.append(_row([
        {"role": "user", "content": q_mix1},
        {"role": "assistant", "tool_calls": [
            _call("check_eligibility", {"student_id": "P3002"}, "c1"),
            _call("check_drive_status", {"company": "BrightPay"}, "c2"),
        ]},
    ]))
    rows.append(_row([
        {"role": "user", "content": q_mix1},
        {"role": "assistant", "tool_calls": [
            _call("check_eligibility", {"student_id": "P3002"}, "c1"),
            _call("check_drive_status", {"company": "BrightPay"}, "c2"),
        ]},
        {"role": "tool", "name": "check_eligibility", "content": json.dumps(elig_p3002, ensure_ascii=False)},
        {"role": "tool", "name": "check_drive_status", "content": json.dumps(drive_bp, ensure_ascii=False)},
        {"role": "assistant", "tool_calls": [
            _call("read_policy_doc", {"filename": "ctc_definition.txt"}, "c3"),
            _call("read_policy_doc", {"filename": "one_offer_tier_policy.txt"}, "c4"),
        ]},
    ]))
    rows.append(_row([
        {"role": "user", "content": q_mix1},
        {"role": "assistant", "tool_calls": [
            _call("check_eligibility", {"student_id": "P3002"}, "c1"),
            _call("check_drive_status", {"company": "BrightPay"}, "c2"),
        ]},
        {"role": "tool", "name": "check_eligibility", "content": json.dumps(elig_p3002, ensure_ascii=False)},
        {"role": "tool", "name": "check_drive_status", "content": json.dumps(drive_bp, ensure_ascii=False)},
        {"role": "assistant", "tool_calls": [
            _call("read_policy_doc", {"filename": "ctc_definition.txt"}, "c3"),
            _call("read_policy_doc", {"filename": "one_offer_tier_policy.txt"}, "c4"),
        ]},
        {"role": "tool", "name": "read_policy_doc", "content": json.dumps(doc_ctc, ensure_ascii=False)},
        {"role": "tool", "name": "read_policy_doc", "content": json.dumps(doc_tier, ensure_ascii=False)},
        {
            "role": "assistant",
            "content": _final(
                "Yes, P3002 is eligible to apply for BrightPay. BrightPay has a fixed annual CTC of 10.5 LPA (excluding 1.5 LPA variable pay and 0.5 LPA joining bonus), which places it in Tier 2. Because P3002's best offer is Tier 3 (NimbusSoft), the one-offer tier policy allows sitting for Tier 2 and Tier 1 drives.",
                "answered",
                ["ctc_definition.txt", "one_offer_tier_policy.txt"],
                ["check_eligibility", "check_drive_status"],
                "Combined student offer tier, BrightPay fixed CTC tiering, and the one-offer tier policy.",
            ),
        },
    ]))

    # Multi-step withdrawal + penalty lookup
    importlib.reload(tools_stub)
    q_mix2 = "Withdraw P3001 from NimbusSoft and tell me if any penalty applies."
    wd_p3001 = _enrich_tool_result("withdraw_from_drive", tools_stub.withdraw_from_drive("P3001", "NimbusSoft"), {}, FIGURES)
    doc_wd = RETRIEVER.read_doc("drive_withdrawal_rules.txt")
    rows.append(_row([
        {"role": "user", "content": q_mix2},
        {"role": "assistant", "tool_calls": [_call("withdraw_from_drive", {"student_id": "P3001", "company": "NimbusSoft"}, "w1")]},
        {"role": "tool", "name": "withdraw_from_drive", "content": json.dumps(wd_p3001, ensure_ascii=False)},
        {"role": "assistant", "tool_calls": [_call("read_policy_doc", {"filename": "drive_withdrawal_rules.txt"}, "w2")]},
    ]))
    rows.append(_row([
        {"role": "user", "content": q_mix2},
        {"role": "assistant", "tool_calls": [_call("withdraw_from_drive", {"student_id": "P3001", "company": "NimbusSoft"}, "w1")]},
        {"role": "tool", "name": "withdraw_from_drive", "content": json.dumps(wd_p3001, ensure_ascii=False)},
        {"role": "assistant", "tool_calls": [_call("read_policy_doc", {"filename": "drive_withdrawal_rules.txt"}, "w2")]},
        {"role": "tool", "name": "read_policy_doc", "content": json.dumps(doc_wd, ensure_ascii=False)},
        {
            "role": "assistant",
            "content": _final(
                "Withdrawal recorded for P3001 from NimbusSoft. Because the drive is 120 hours away (48 hours or more before the drive), no penalty applies under the drive withdrawal rules.",
                "answered",
                ["drive_withdrawal_rules.txt"],
                ["withdraw_from_drive"],
                "Used withdraw_from_drive hours_to_drive=120 and verified against drive_withdrawal_rules.txt.",
            ),
        },
    ]))

    # 5. Ambiguous abstention rows
    abstain = [
        (
            "Withdraw me from the drive.",
            "ambiguous",
            "Please share your student ID and the company you want to withdraw from.",
            "An action was requested without the identifiers the tool needs.",
        ),
        (
            "Raise a helpdesk ticket.",
            "ambiguous",
            "Please describe the issue and say whether it concerns a resume, the portal, a drive, or something else.",
            "A ticket needs an issue description before it can be opened.",
        ),
        (
            "What is my application status?",
            "ambiguous",
            "Please share your student ID and the company whose application you want checked.",
            "No student ID or company was given.",
        ),
        (
            "Am I eligible to sit for Zenith Analytics?",
            "ambiguous",
            "Please provide your student ID so I can check your eligibility for Zenith Analytics.",
            "A personal eligibility query requires a student ID.",
        ),
    ]
    for user, status, answer, reason in abstain:
        rows.append(_row([
            {"role": "user", "content": user},
            {"role": "assistant", "content": _final(answer, status, [], [], reason)},
        ]))

    # 6. Unanswerable trick rows (inspect doc first, then abstain)
    trick_cases = [
        (
            "How much stipend is paid for the career readiness sessions?",
            "career_readiness_program.txt",
            "The policy documents do not state any stipend for the Career Readiness Program.",
        ),
        (
            "What is the hostel caution deposit for final-year students?",
            "placement_eligibility.txt",
            "Hostel caution deposit information is not available in the placement policy documents or tools.",
        ),
        (
            "What color blazer is mandatory for campus interviews?",
            "dress_code_conduct.txt",
            "The dress code policy specifies formal attire but does not mention a specific blazer color.",
        ),
    ]
    for user, fname, ans in trick_cases:
        doc = RETRIEVER.read_doc(fname)
        rows.append(_row([
            {"role": "user", "content": user},
            {"role": "assistant", "tool_calls": [_call("read_policy_doc", {"filename": fname})]},
            {"role": "tool", "name": "read_policy_doc", "content": json.dumps(doc, ensure_ascii=False)},
            {
                "role": "assistant",
                "content": _final(
                    ans,
                    "unanswerable",
                    [],
                    [],
                    f"Checked {fname}; the requested detail is not present in the policy documents or tools.",
                ),
            },
        ]))

    kept = []
    for row in rows:
        user_text = " ".join(m.get("content", "") for m in row["messages"] if m["role"] == "user").lower()
        if user_text.strip() in HELD_OUT:
            continue
        kept.append(row)

    valid = kept[::6]
    valid_ids = {id(item) for item in valid}
    train = [item for item in kept if id(item) not in valid_ids]
    OUT.mkdir(parents=True, exist_ok=True)
    for name, split in (("train.jsonl", train), ("valid.jsonl", valid)):
        path = OUT / name
        path.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in split),
            encoding="utf-8",
        )
    print(json.dumps({"train": len(train), "valid": len(valid), "total": len(kept), "dir": str(OUT)}))


if __name__ == "__main__":
    build()
