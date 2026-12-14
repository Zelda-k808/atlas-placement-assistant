"""Mock backend for the Atlas Placement & Internship Cell Assistant. All data is fictional. State lives in memory for one run."""
import itertools

_STUDENTS = {
    "P3001": {"name": "Rahul Deshmukh", "cgpa": 7.4, "active_backlogs": 0, "attendance_percent": 82, "crp_hours": 40, "portal_registered": True, "resume_verified": True, "offers": []},
    "P3002": {"name": "Isha Kapoor", "cgpa": 8.5, "active_backlogs": 0, "attendance_percent": 90, "crp_hours": 40, "portal_registered": True, "resume_verified": True, "offers": [{"company": "NimbusSoft", "fixed_lpa": 5.5, "tier": 3}]},
    "P3003": {"name": "Tanmay Joshi", "cgpa": 6.8, "active_backlogs": 1, "attendance_percent": 78, "crp_hours": 40, "portal_registered": True, "resume_verified": True, "offers": []},
    "P3004": {"name": "Neha Patil", "cgpa": 7.9, "active_backlogs": 0, "attendance_percent": 85, "crp_hours": 24, "portal_registered": True, "resume_verified": True, "offers": []},
    "P3005": {"name": "Sahil More", "cgpa": 8.2, "active_backlogs": 0, "attendance_percent": 88, "crp_hours": 40, "portal_registered": True, "resume_verified": True, "offers": [{"company": "Zenith Analytics", "fixed_lpa": 9.0, "tier": 2}]},
    "P3006": {"name": "Pooja Rane", "cgpa": 5.8, "active_backlogs": 0, "attendance_percent": 80, "crp_hours": 40, "portal_registered": True, "resume_verified": True, "offers": []},
}
_DRIVES = {
    "NimbusSoft": {"role": "Software Engineer Trainee", "total_ctc_lpa": 5.5, "fixed_lpa": 5.5, "tier": 3, "min_cgpa": 6.0, "registration_open": True, "hours_to_registration_close": 60, "hours_to_drive": 120},
    "Zenith Analytics": {"role": "Data Analyst", "total_ctc_lpa": 9.0, "fixed_lpa": 9.0, "tier": 2, "min_cgpa": 7.0, "registration_open": True, "hours_to_registration_close": 20, "hours_to_drive": 70},
    "Orbit Labs": {"role": "SDE-1", "total_ctc_lpa": 18.0, "fixed_lpa": 18.0, "tier": 1, "min_cgpa": 8.0, "registration_open": False, "hours_to_registration_close": 0, "hours_to_drive": 30},
    "BrightPay": {"role": "Fintech Associate", "total_ctc_lpa": 12.5, "fixed_lpa": 10.5, "variable_lpa": 1.5, "joining_bonus_lpa": 0.5, "tier": None, "min_cgpa": 7.5, "registration_open": True, "hours_to_registration_close": 40, "hours_to_drive": 100,
                  "note": "Tier to be decided by the Placement Cell from the CTC breakup."},
}
_APPS = {("P3001", "NimbusSoft"): "Shortlisted for Technical Interview", ("P3002", "NimbusSoft"): "Offer Accepted",
         ("P3005", "Zenith Analytics"): "Offer Accepted", ("P3005", "Orbit Labs"): "Registered"}
_TICKETS = {"TKT-9001": {"status": "Open", "assigned_to": "Placement Cell - Resume Verification", "category": "Resume", "created_days_ago": 2},
            "TKT-9002": {"status": "Resolved", "assigned_to": "Placement Cell - Portal Support", "category": "Portal", "created_days_ago": 8}}
_counter = itertools.count(9101)

def _sid(s): return str(s).strip().upper()
def _company(c):
    k = str(c).strip().lower()
    return next((n for n in _DRIVES if n.lower() == k), None)
def _tier_from_fixed(f): return 3 if f < 6 else (2 if f < 12 else 1)

def check_eligibility(student_id: str) -> dict:
    s = _STUDENTS.get(_sid(student_id))
    if not s: return {"found": False, "message": f"No student found with ID {student_id}."}
    reasons = []
    if s["cgpa"] < 6.0: reasons.append(f"CGPA {s['cgpa']} is below 6.0")
    if s["active_backlogs"] > 0: reasons.append(f"{s['active_backlogs']} active backlog(s)")
    if s["attendance_percent"] < 75: reasons.append("attendance below 75%")
    if s["crp_hours"] < 32: reasons.append(f"Career Readiness Program hours {s['crp_hours']} of 40 (minimum 32 needed)")
    if not s["portal_registered"]: reasons.append("not registered on placement portal")
    if not s["resume_verified"]: reasons.append("resume not verified")
    placed = [o["tier"] for o in s["offers"]]
    return {"found": True, "student_id": _sid(student_id), **s, "eligible_for_placement": not reasons, "ineligible_reasons": reasons,
            "placement_status": "Placed" if placed else "Unplaced", "best_offer_tier": min(placed) if placed else None}

def check_drive_status(company: str) -> dict:
    n = _company(company)
    if not n: return {"found": False, "message": f"No drive found for company '{company}'."}
    d = _DRIVES[n]
    return {"found": True, "company": n, "status": "Registration Open" if d["registration_open"] else "Registration Closed", **d}

def check_application_status(student_id: str, company: str) -> dict:
    sid, n = _sid(student_id), _company(company)
    if sid not in _STUDENTS: return {"found": False, "message": f"No student found with ID {student_id}."}
    if not n: return {"found": False, "message": f"No drive found for company '{company}'."}
    return {"found": True, "student_id": sid, "company": n, "status": _APPS.get((sid, n), "Not Registered")}

def register_for_drive(student_id: str, company: str) -> dict:
    sid, n = _sid(student_id), _company(company)
    if sid not in _STUDENTS: return {"success": False, "message": f"No student found with ID {student_id}."}
    if not n: return {"success": False, "message": f"No drive found for company '{company}'."}
    s, d = _STUDENTS[sid], _DRIVES[n]; elig = check_eligibility(sid); reasons = list(elig["ineligible_reasons"])
    if not d["registration_open"]: reasons.append("registration is closed for this drive")
    if s["cgpa"] < d["min_cgpa"]: reasons.append(f"CGPA below the company cut-off of {d['min_cgpa']}")
    tier = d["tier"] or _tier_from_fixed(d["fixed_lpa"]); best = elig["best_offer_tier"]
    if best is not None and tier >= best: reasons.append(f"one-offer tier policy: placed in Tier {best}, drive is Tier {tier}")
    if _APPS.get((sid, n)) in ("Registered", "Shortlisted for Technical Interview", "Offer Accepted"): reasons.append("already registered / has an offer from this company")
    if reasons: return {"success": False, "reasons": reasons}
    _APPS[(sid, n)] = "Registered"
    return {"success": True, "student_id": sid, "company": n, "status": "Registered"}

def withdraw_from_drive(student_id: str, company: str) -> dict:
    sid, n = _sid(student_id), _company(company)
    if not n: return {"success": False, "message": f"No drive found for company '{company}'."}
    if _APPS.get((sid, n)) not in ("Registered", "Shortlisted for Technical Interview"):
        return {"success": False, "message": "No active registration found for this student and company."}
    _APPS[(sid, n)] = "Withdrawn"
    return {"success": True, "student_id": sid, "company": n, "hours_to_drive": _DRIVES[n]["hours_to_drive"],
            "message": "Withdrawal recorded. Any penalty is applied by the Placement Cell as per the withdrawal rules."}

def raise_ticket(category: str, description: str, student_id: str = None) -> dict:
    tid = f"TKT-{next(_counter)}"
    _TICKETS[tid] = {"status": "Open", "assigned_to": "Placement Cell", "category": category, "created_days_ago": 0}
    return {"success": True, "ticket_id": tid, "status": "Open", "assigned_to": "Placement Cell", "expected_response": "2 working days"}

def get_ticket_status(ticket_id: str) -> dict:
    t = _TICKETS.get(str(ticket_id).strip().upper())
    if not t: return {"found": False, "message": f"No ticket found with ID {ticket_id}."}
    return {"found": True, "ticket_id": str(ticket_id).strip().upper(), **t}
