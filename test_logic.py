"""Offline checks for retrieval, source attribution, and answer grounding."""
import json

from agent import (
    PlacementAssistant,
    _company_in_query,
    _scrub_unsupported,
    _uncovered_sentences,
    _unsupported_claim_hint,
)
from rag import PolicyRetriever


def main() -> None:
    retriever = PolicyRetriever()
    checks = {
        "What are the CTC tiers?": "one_offer_tier_policy.txt",
        "Which parts of CTC are counted for deciding the tier?": "ctc_definition.txt",
        "How long is the mandatory internship and how many credits?": "internship_policy.txt",
        "What is the required resume format?": "resume_profile_rules.txt",
        "How long do I have to decide on a PPO?": "ppo_policy.txt",
        "What are the Placement Cell working hours on Saturday?": "support_hours.txt",
        "If I opt out for higher studies by 15 August, can I change my mind?": "higher_studies_optout.txt",
    }
    for query, expected in checks.items():
        hits = retriever.search(query, top_k=3)
        assert hits, query
        assert hits[0]["file"] == expected, (query, [h["file"] for h in hits])

    tiers = retriever.search("What are the CTC tiers?", top_k=3)
    assert tiers[0]["score"] >= tiers[-1]["score"]

    evidence = retriever.read_doc("one_offer_tier_policy.txt")["content"]
    invented = (
        "The tiers are Tier 1, Tier 2, Tier 3, and Tier 4. "
        "The drive stays open for 5 days."
    )
    assert _unsupported_claim_hint(invented, evidence)
    scrubbed = _scrub_unsupported(invented, evidence + " Tier 1 Tier 2 Tier 3")
    assert "Tier 4" not in scrubbed
    assert "5 days" not in scrubbed.lower()

    resume = retriever.read_doc("resume_profile_rules.txt")["content"]
    missing = _uncovered_sentences("The resume is a one-page PDF.", [resume])
    assert any("3" in sentence for sentence in missing)

    assert _company_in_query("NimbusSoft", "What is the status of the NimbusSoft drive?")
    assert _company_in_query("Zenith Analytics", "Can I sit for the Zenith drive?")
    assert not _company_in_query("Orbit Labs", "Can I register?")

    assistant = PlacementAssistant.__new__(PlacementAssistant)
    source = assistant._format_source(
        status="answered",
        cited_docs=["ctc_definition.txt", "one_offer_tier_policy.txt"],
        cited_tools=[],
        retrieved_docs=["ctc_definition.txt", "one_offer_tier_policy.txt"],
        called_backend_tools=[],
        doc_scores={"ctc_definition.txt": 2.0, "one_offer_tier_policy.txt": 6.0},
    )
    assert source == "document: one_offer_tier_policy.txt", source

    mixed = assistant._format_source(
        status="answered",
        cited_docs=["career_readiness_program.txt"],
        cited_tools=["check_eligibility"],
        retrieved_docs=["career_readiness_program.txt"],
        called_backend_tools=["check_eligibility", "check_drive_status"],
        doc_scores={"career_readiness_program.txt": 4.0},
    )
    assert mixed == "document: career_readiness_program.txt + tool: check_eligibility", mixed

    print(json.dumps({"offline_checks": "passed", "policy_files": len(retriever.list_docs())}))


if __name__ == "__main__":
    main()
