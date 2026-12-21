"""Streamlit frontend for KnowledgeHub motor-insurance RAG and claim review."""

from __future__ import annotations

from datetime import date, datetime
from uuid import uuid4

import pandas as pd
import streamlit as st

from frontend.api_client import DEFAULT_API_URL, ApiResult, KnowledgeHubClient
from frontend.components import load_sample_claim_ids, show_api_error
from frontend.theme import (
    PALETTE,
    badge,
    card,
    esc,
    hero_banner,
    inject_theme_css,
    metric_card,
    section_title,
    timeline_item,
)

SOURCE_TYPES = ["policy", "sop", "historical_claim"]
SEARCH_MODES = ["hybrid", "dense", "bm25"]
ROLES = ["adjuster", "reviewer", "claimant"]
ROLE_LABELS = {
    "adjuster": "Claim Officer",
    "reviewer": "Claim Reviewer",
    "claimant": "Claimant",
}
LOGIN_ACCOUNTS = {
    "adjuster": ("claim_officer", "12345678"),
    "reviewer": ("claim_reviewer", "12345678"),
    "claimant": ("claimant", "12345678"),
}
DECISION_ACTIONS = ["approve", "reject", "override", "request_more_information"]

SOURCE_LABELS = {"policy": "Policies", "sop": "SOPs", "historical_claim": "Past claims"}
FULL_ACCESS_ROLES = ("adjuster", "reviewer", "admin")

# Which tool each workflow step uses: (tool name, badge text, badge tone)
STEP_INFO = {
    "supervisor": ("routes the next step", "LLM routing", "sage"),
    "load_claim": ("get_claim_details", "Deterministic", "green"),
    "policy_specialist": ("lookup_policy_coverage + search_knowledge", "Tool call", "gold"),
    "evidence_specialist": ("search_knowledge", "Tool call", "gold"),
    "calculate_estimate": ("calculate_repair_estimate", "Deterministic", "green"),
    "assessment_coordinator": ("writes the report from tool results", "LLM summary", "sage"),
}


def _parse_ts(value):
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def pretty_time(value) -> str:
    """Turn an ISO timestamp into '17 Dec 2026, 23:46:08' (local time)."""
    parsed = _parse_ts(value)
    return parsed.astimezone().strftime("%d %b %Y, %H:%M:%S") if parsed else str(value or "")


def clean_line_items(items: list) -> pd.DataFrame:
    """Estimate table with blanks instead of None and rupee formatting."""
    df = pd.DataFrame(items)
    money = {"amount", "rate_per_hour"}

    def fmt(col, value):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ""
        if col in money:
            return f"\u20b9{value:,.0f}"
        if isinstance(value, (int, float)):
            return f"{value:g}"
        return str(value)

    for col in df.columns:
        df[col] = [fmt(col, v) for v in df[col]]
    return df.rename(columns=lambda c: c.replace("_", " ").capitalize())


def _new_idempotency_key() -> None:
    st.session_state["idempotency_key"] = uuid4().hex


EXTRA_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp :is(p, h1, h2, h3, h4, label, li, td, th, button, input, textarea) {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.stApp p, .stApp li { line-height: 1.6; }
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3 { color: #1F3D2E; letter-spacing: -0.01em; }
.stApp [data-testid="stCaptionContainer"] { color: #6B6B5E; }
[data-testid="stChatInput"] textarea { font-size: 1rem; }
</style>
"""


SOURCE_BADGE_TONE = {
    "policy": "green",
    "sop": "gold",
    "historical_claim": "sage",
}

COVERAGE_TONE = {
    "covered": "green",
    "not_covered": "red",
    "needs_review": "amber",
}

STATUS_TONE = {
    "ready_for_human_review": "green",
    "needs_review": "amber",
    "needs_information": "blue",
    "report_generated": "info",
    "review_required": "amber",
    "approved_for_progression": "green",
    "recommendation_rejected": "red",
    "recommendation_modified": "amber",
}

st.set_page_config(
    page_title="KnowledgeHub",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_state() -> None:
    """Initialize Streamlit session state defaults."""
    defaults = {
        "api_url": DEFAULT_API_URL,
        "authenticated": False,
        "logged_in_user": "",
        "user_role": "adjuster",
        "workspace": "Knowledge & Policy Search",
        "audit_case_id": "",
        "chat_session_id": uuid4().hex,
        "chat_messages": [],
        "active_claim_id": "CLM-1004",
        "loaded_claim": None,
        "loaded_evidence": [],
        "assessment_result": None,
        "idempotency_key": uuid4().hex,
        "last_decision_status": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _sign_out() -> None:
    """Reset authentication state and clear cached queries."""
    st.session_state["authenticated"] = False
    st.session_state["logged_in_user"] = ""
    st.cache_data.clear()


def render_login() -> None:
    """Render the frontend-only Sign In screen with role selection."""
    _, center, _ = st.columns([1.2, 2.0, 1.2])
    with center:
        section_title("🔐 Sign In to KnowledgeHub", "Select your role and enter your credentials to continue.")
        with st.container(border=True):
            with st.form("login_form"):
                selected_role = st.selectbox(
                    "Role",
                    ROLES,
                    format_func=lambda r: ROLE_LABELS.get(r, r),
                )
                username = st.text_input("Username", placeholder="e.g. claim_officer")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)

            if submitted:
                expected_user, expected_pass = LOGIN_ACCOUNTS[selected_role]
                if username.strip() == expected_user and password == expected_pass:
                    st.session_state["authenticated"] = True
                    st.session_state["user_role"] = selected_role
                    st.session_state["logged_in_user"] = expected_user
                    st.session_state["workspace"] = "Knowledge & Policy Search"
                    st.rerun()
                else:
                    st.error("Invalid username or password for the selected role.")


def _go_to_audit(review_id: str | None) -> None:
    """Switch workspace to Cases & Audit Trail and pre-fill Case ID."""
    st.session_state["workspace"] = "Cases & Audit Trail"
    st.session_state["audit_case_id"] = review_id or ""


def _go_to_review() -> None:
    """Switch workspace to Human Review Queue."""
    st.session_state["workspace"] = "Human Review Queue"


def render_sidebar() -> tuple[KnowledgeHubClient, str]:
    """Render sidebar navigation, signed-in role badge, sign-out, and health badge."""
    role = st.session_state.get("user_role", "claimant")
    with st.sidebar:
        st.markdown("### 🛡️ Northstar")
        st.caption("Motor Claims Knowledge & Review")

        page = st.radio(
            "Workspace",
            [
                "Knowledge & Policy Search",
                "Claims & Assessment",
                "Human Review Queue",
                "Cases & Audit Trail",
            ],
            key="workspace",
        )

        st.divider()
        st.caption(f"Signed in as: **{st.session_state.get('logged_in_user', role)}**")
        st.markdown(badge(f"Role: {ROLE_LABELS.get(role, role)}", "sage"), unsafe_allow_html=True)
        st.button("Sign out", key="sidebar_sign_out", on_click=_sign_out, use_container_width=True)

        api_url = st.text_input("FastAPI Backend URL", key="api_url")
        client = KnowledgeHubClient(
            base_url=(api_url or DEFAULT_API_URL).strip(),
            role=role,
        )

        health = client.health()
        if health.ok and isinstance(health.data, dict) and health.data.get("status") == "ok":
            latency_text = f" ({health.latency_ms} ms)" if health.latency_ms else ""
            st.markdown(badge(f"Online{latency_text}", "green"), unsafe_allow_html=True)
        else:
            st.markdown(badge("Offline", "red"), unsafe_allow_html=True)
            st.caption(
                "Start FastAPI from `KnowledgeHub/`:\n\n"
                "`python -m uvicorn knowledgehub.api.main:app --app-dir src --reload`"
            )

        st.divider()
        st.caption("🌿 Decision support only. Human review is mandatory.")

    return client, page


def _render_answer_and_passages(meta: dict, reply_text: str) -> None:
    """Render a grounded answer card with citation chips and passage cards."""
    citations = meta.get("citations") or []
    chunks = meta.get("retrieved_chunks") or []
    abstained = bool(meta.get("abstained"))
    gen_unavailable = bool(meta.get("generation_unavailable"))
    if meta.get("small_talk"):
        st.markdown(reply_text)
        return
    if meta.get("error"):
        st.warning(reply_text)
        return

    if gen_unavailable or abstained:
        notice_msg = (
            "The AI answer is not available right now. The matching passages are shown below."
            if gen_unavailable
            else "I could not find this in the knowledge base. Try rephrasing, or ask about a specific policy, SOP or claim type."
        )
        st.markdown(
            f'<div class="kh-notice-warm"><strong>Heads up:</strong> {esc(notice_msg)}</div>',
            unsafe_allow_html=True,
        )
    else:
        chips_html = "".join(
            badge(f"{c.get('document_id', 'DOC')} p.{c.get('page', '?')}", "green")
            for c in citations
        )
        body = f"<p style='margin:0 0 0.5rem 0;'>{esc(reply_text)}</p>"
        if chips_html:
            body += f"<div>{chips_html}</div>"
        card("📄 Answer", body)

    if meta.get("rewritten_query") and meta.get("rewritten_query") != meta.get("original_question"):
        st.caption(f"Standalone search query: `{meta['rewritten_query']}`")

    if chunks and (not abstained or gen_unavailable):
        section_title("🔍 Retrieved Passages", f"{len(chunks)} matching chunk(s)")
        with st.expander(f"View chunks ({len(chunks)})", expanded=False):
            for idx, chunk in enumerate(chunks, start=1):
                src_type = chunk.get("source_type", "unknown")
                tone = SOURCE_BADGE_TONE.get(src_type, "neutral")
                doc_id = chunk.get("document_id", "Document")
                page_num = chunk.get("page", "?")
                section_name = chunk.get("section") or chunk.get("source") or ""
                snippet = chunk.get("text", "")
                body_html = (
                    f"<div style='margin-bottom:0.4rem;'>{badge(src_type, tone)}"
                    f"<span style='color:#6B6B5E;font-size:0.84rem;'>Page {esc(page_num)}"
                    f"{(' · ' + esc(section_name)) if section_name else ''}</span></div>"
                    f"<div style='font-size:0.92rem;line-height:1.45;'>{esc(snippet)}</div>"
                )
                card(f"{idx}. {doc_id}", body_html)
                if st.checkbox(
                    f"Metadata — {chunk.get('chunk_id', f'chunk-{idx}')}",
                    value=False,
                    key=f"chunk_meta_{id(meta)}_{idx}_{chunk.get('chunk_id', idx)}",
                ):
                    st.json({k: v for k, v in chunk.items() if k != "text"})


def render_search(client: KnowledgeHubClient) -> None:
    """Workspace 1: Knowledge & Policy Search."""
    section_title("🔍 Knowledge & Policy Search",
                  "Ask about a policy, an SOP or a past claim. Every answer shows the sources it came from.")
    c_left, c_right = st.columns([3, 1])
    c_left.caption(f"Conversation ID: `{st.session_state['chat_session_id']}`")
    if c_right.button("New conversation", width="stretch"):
        st.session_state["chat_session_id"] = uuid4().hex
        st.session_state["chat_messages"] = []
        st.rerun()

    role_sources = SOURCE_TYPES if st.session_state.get("user_role") in FULL_ACCESS_ROLES \
        else ["policy", "sop"]
    f_left, f_right = st.columns([3, 1])
    source_types = f_left.multiselect("Search in", role_sources, default=[],
                                      format_func=lambda x: SOURCE_LABELS.get(x, x),
                                      placeholder="All sources I can access")
    top_k = f_right.slider("Number of sources", min_value=1, max_value=8, value=5)

    with st.expander("Advanced filters", expanded=False):
        c1, c3 = st.columns(2)
        mode = c1.selectbox("How to search", SEARCH_MODES, index=0,
                            help="hybrid combines meaning-based and keyword search.")
        passages_only = c3.checkbox("Show sources only", value=False,
                                    help="Skip the AI answer and show the matching passages directly.")
        f2, f3, f4 = st.columns(3)
        department = f2.text_input("Department", placeholder="e.g. motor_claims")
        version = f3.text_input("Version", placeholder="e.g. 1.0")
        filename = f4.text_input("Filename", placeholder="e.g. POL-001_comprehensive_motor_policy.pdf")
        f5, f6 = st.columns(2)
        use_page = f5.checkbox("Filter by page", value=False)
        page_num = f5.number_input("Page", min_value=1, value=1, step=1, disabled=not use_page)
        use_date = f6.checkbox("Filter by effective date", value=False)
        effective_date = f6.date_input("Effective date", value=date(2026, 1, 1), disabled=not use_date)

    for message in st.session_state["chat_messages"]:
        with st.chat_message(message["role"]):
            if message["role"] == "user":
                st.markdown(message["content"])
            else:
                _render_answer_and_passages(message.get("meta") or {}, message["content"])

    prompt = st.chat_input("Ask about a policy, SOP or past claim...")
    if not prompt:
        return

    st.session_state["chat_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload: dict[str, object] = {
        "question": prompt,
        "mode": mode,
        "top_k": top_k,
        "passages_only": passages_only,
        "session_id": st.session_state["chat_session_id"],
    }
    if source_types:
        payload["source_types"] = source_types
    if department.strip():
        payload["department"] = department.strip()
    if version.strip():
        payload["version"] = version.strip()
    if filename.strip():
        payload["filename"] = filename.strip()
    if use_page:
        payload["page"] = int(page_num)
    if use_date:
        payload["effective_date"] = effective_date.isoformat()

    with st.chat_message("assistant"):
        with st.spinner("Looking through policies and SOPs..."):
            result = client.query_knowledge(payload)
        if not result.ok:
            show_api_error(result)
            st.session_state["chat_messages"].append({
                "role": "assistant",
                "content": "I could not get an answer just now. Please try again in a moment.",
                "meta": {"error": True}})
            return

        data = result.data or {}
        if passages_only:
            chunks = data.get("retrieved_chunks") or []
            reply_text = f"Found {len(chunks)} matching passage(s) using {mode} retrieval."
            meta = {"retrieved_chunks": chunks, "abstained": False, "generation_unavailable": False}
            st.markdown(reply_text)
            _render_answer_and_passages({"retrieved_chunks": chunks, "abstained": True}, reply_text)
        else:
            reply_text = data.get("answer") or "No answer returned."
            meta = {
                "original_question": prompt,
                "rewritten_query": data.get("rewritten_query"),
                "applied_filters": data.get("applied_filters"),
                "abstained": data.get("abstained"),
                "generation_unavailable": data.get("generation_unavailable"),
                "citations": data.get("citations"),
                "retrieved_chunks": data.get("retrieved_chunks"),
                "rankings": data.get("rankings"),
                "small_talk": data.get("small_talk"),
            }
            _render_answer_and_passages(meta, reply_text)

        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": reply_text, "meta": meta}
        )


def _load_claim_and_evidence(client: KnowledgeHubClient, claim_id: str) -> None:
    """Fetch claim record and attached evidence files into session state."""
    claim_res = client.get_claim(claim_id)
    if not claim_res.ok:
        show_api_error(claim_res)
        st.session_state["loaded_claim"] = None
        st.session_state["loaded_evidence"] = []
        return

    st.session_state["loaded_claim"] = claim_res.data
    ev_res = client.list_claim_evidence(claim_id)
    st.session_state["loaded_evidence"] = ev_res.data if ev_res.ok and isinstance(ev_res.data, list) else []


def _render_claim_summary_card(claim: dict) -> None:
    """Render the Claim Summary card."""
    status = str(claim.get("claim_status", "unknown"))
    status_badge = badge(status, STATUS_TONE.get(status, "info"))
    body = (
        f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:0.75rem;'>"
        f"<div><span style='color:#6B6B5E;font-size:0.8rem;'>Policy Number</span><br><strong>{esc(claim.get('policy_number', '—'))}</strong></div>"
        f"<div><span style='color:#6B6B5E;font-size:0.8rem;'>Incident Date</span><br><strong>{esc(claim.get('incident_date', '—'))}</strong></div>"
        f"<div><span style='color:#6B6B5E;font-size:0.8rem;'>Damage Type</span><br><strong>{esc(claim.get('damage_type', '—'))}</strong></div>"
        f"<div><span style='color:#6B6B5E;font-size:0.8rem;'>Status</span><br>{status_badge}</div>"
        f"</div>"
        f"<p style='margin:0.75rem 0 0 0;font-size:0.9rem;'><strong>Description:</strong> {esc(claim.get('reported_description', '—'))}</p>"
    )
    card(f"📄 Claim Summary — {claim.get('claim_id', '')}", body, f"Vehicle: {claim.get('vehicle_type', '—')} · Severity: {claim.get('severity', '—')}")


def render_trace(trace: list[dict], audit_events: list[dict] | None = None) -> None:
    """Render the rich step-by-step orchestration trace and supervisor delegations."""
    delegations: list[str] = []
    for ev in audit_events or []:
        if ev.get("node") == "supervisor" and ev.get("next_agent") and ev.get("task_instruction"):
            delegations.append(f"Supervisor -> {ev['next_agent']}: {ev['task_instruction']}")
    delegation_idx = 0

    previous = None
    for step in trace:
        agent = step.get("agent", "agent")
        tool, label, tone = STEP_INFO.get(agent, ("", step.get("mode", "step"), "neutral"))
        current = _parse_ts(step.get("timestamp"))
        took = ""
        if previous and current:
            took = f" \u00b7 took {(current - previous).total_seconds():.1f}s"
        previous = current or previous
        tool_text = f" \u00b7 {tool}" if tool else ""

        summary_text = str(step.get("summary", ""))
        if agent == "supervisor":
            if delegation_idx < len(delegations):
                summary_text = delegations[delegation_idx]
                delegation_idx += 1
            elif step.get("instruction"):
                summary_text = f"Supervisor -> {summary_text.replace('Dispatched ', '')}: {step['instruction']}"

        st.markdown(badge(label, tone), unsafe_allow_html=True)
        timeline_item(
            pretty_time(step.get("timestamp", "")),
            f"Step {step.get('step', '?')}: {agent}",
            f"{label}{tool_text}",
            f"{summary_text}{took}",
        )


def _render_assessment_report(
    report: dict | None,
    review_id: str | None = None,
    key_prefix: str = "rep",
) -> None:
    """Render Coverage, Estimate, Report cards and link to Cases & Audit Trail."""
    if not report:
        st.info("No preliminary report available yet.")
        return

    policy = report.get("policy") or {}
    evidence = report.get("evidence") or {}
    estimate = report.get("estimate") or {}

    c_cov, c_est = st.columns(2)
    with c_cov:
        cov_val = str(policy.get("coverage", "needs_review"))
        cov_badge = badge(cov_val.upper(), COVERAGE_TONE.get(cov_val, "amber"), large=True)
        clauses = ", ".join(policy.get("clauses") or []) or "None"
        cites = "".join(badge(cid, "green") for cid in (policy.get("citations") or []))
        cov_html = (
            f"<div style='margin-bottom:0.6rem;'>{cov_badge}</div>"
            f"<p style='margin:0 0 0.4rem 0;'><strong>Rule / Clauses:</strong> {esc(clauses)}</p>"
            f"<p style='margin:0 0 0.5rem 0;font-size:0.9rem;'>{esc(policy.get('reason', ''))}</p>"
            f"<div>{cites}</div>"
        )
        card("🛡️ Coverage Assessment", cov_html)

    with c_est:
        total = estimate.get("total")
        currency = estimate.get("currency", "INR")
        symbol = "\u20b9" if currency == "INR" else f"{currency} "
        total_str = f"{symbol}{total:,.2f}" if isinstance(total, (int, float)) else "Unavailable"
        card(
            "🌿 Indicative Estimate",
            f"<div style='font-size:1.7rem;font-weight:700;color:#1F3D2E;'>{esc(total_str)}</div>"
            f"<div style='font-size:0.82rem;color:#6B6B5E;'>{esc(estimate.get('assumptions', 'Calculated from the fixed rate card. Indicative only.'))}</div>",
        )
        line_items = estimate.get("line_items") or []
        if line_items:
            st.dataframe(clean_line_items(line_items), width="stretch", hide_index=True)

    # Report section: summary, citations, missing evidence (amber), uncertainty
    missing = evidence.get("missing") or []
    present = evidence.get("present") or []
    missing_badges = "".join(badge(m, "amber") for m in missing) or badge("None missing", "green")
    sop_cites = "".join(badge(cid, "gold") for cid in (evidence.get("citations") or []))
    rep_html = (
        f"<p><strong>Summary:</strong> {esc(report.get('summary', '—'))}</p>"
        f"<p><strong>Present Evidence:</strong> {esc(', '.join(present) or 'None')}</p>"
        f"<p><strong>Missing Evidence:</strong> {missing_badges}</p>"
        f"<p><strong>SOP Citations:</strong> {sop_cites or 'None'}</p>"
        f"<p style='color:#6B6B5E;'><strong>Uncertainty Notes:</strong> {esc(report.get('uncertainty', '—'))}</p>"
    )
    card("📄 Preliminary Report", rep_html, f"Recommendation: {report.get('recommendation', '—')}")

    c_note, c_btn = st.columns([3, 1])
    c_note.caption("Step-by-step workflow is in Cases & Audit Trail")
    c_btn.button(
        "View how this was built",
        key=f"view_trace_{key_prefix}_{review_id or 'none'}",
        on_click=_go_to_audit,
        args=(review_id,),
        width="stretch",
    )


def render_claims(client: KnowledgeHubClient) -> None:
    """Workspace 2: Claims & Assessment."""
    section_title("📄 Claims & Assessment", "Open a claim, check its evidence and generate a preliminary assessment for the human reviewer.")
    st.markdown(
        '<div class="kh-banner-perm">🛡️ Decision support only. A human reviewer decides.</div>',
        unsafe_allow_html=True,
    )

    sample_ids = load_sample_claim_ids()
    c1, c2, c3 = st.columns([2, 2, 1])
    chosen = c1.selectbox(
        "Choose a claim",
        sample_ids,
        index=sample_ids.index(st.session_state["active_claim_id"])
        if st.session_state["active_claim_id"] in sample_ids
        else 0,
    )
    custom_id = c2.text_input("Or type a claim ID", value="", placeholder="e.g. CLM-1004")
    claim_id = (custom_id.strip() or chosen).upper()
    st.session_state["active_claim_id"] = claim_id

    c3.write("")
    c3.write("")
    if c3.button("Open claim", type="primary", width="stretch"):
        st.session_state["assessment_result"] = None
        _load_claim_and_evidence(client, claim_id)

    loaded_claim = st.session_state.get("loaded_claim")
    if loaded_claim and loaded_claim.get("claim_id") == claim_id:
        _render_claim_summary_card(loaded_claim)
        evidence_items = st.session_state.get("loaded_evidence") or []
        if evidence_items:
            with st.expander(f"Stored Evidence Files ({len(evidence_items)})", expanded=False):
                for idx, item in enumerate(evidence_items):
                    fname = item.get("filename", f"evidence_{idx}")
                    dl1, dl2 = st.columns([3, 1])
                    dl1.write(f"📄 `{fname}`")
                    file_res = client.download_claim_evidence(claim_id, idx)
                    if file_res.ok and file_res.data is not None:
                        dl2.download_button("Download", file_res.data, file_name=fname, key=f"dl_{claim_id}_{idx}")

    st.divider()
    with st.expander("Technical details", expanded=False):
        st.text_input("Idempotency key", key="idempotency_key",
                      help="Running again with the same key returns the saved report. Generate a new key to run a fresh assessment.")
        st.button("New key", on_click=_new_idempotency_key)
    idem_key = st.session_state["idempotency_key"]
    if st.button("Run preliminary assessment", type="primary"):
        with st.status(f"Running preliminary assessment for {claim_id}...", expanded=True) as status_box:
            status_box.write("Supervisor is routing: claim, policy, evidence, estimate, report...")
            res = client.generate_preliminary_assessment(claim_id, idem_key.strip() or None)
            if not res.ok:
                status_box.update(label="Assessment failed", state="error")
                show_api_error(res)
            else:
                st.session_state["assessment_result"] = res.data
                if res.data and res.data.get("claim"):
                    st.session_state["loaded_claim"] = res.data["claim"]
                status_box.update(label="Preliminary assessment complete", state="complete")

    assessment = st.session_state.get("assessment_result")
    if assessment and assessment.get("claim_id") == claim_id:
        with st.expander("Technical details", expanded=False):
            st.caption(f"Review run ID: `{assessment.get('review_id')}`")
        _render_assessment_report(assessment.get("report"), assessment.get("review_id"), "claims")
        if st.button("Submit This Report for Human Review", type="primary"):
            review_id = assessment.get("review_id")
            with st.spinner("Submitting report to Human Review Queue..."):
                sub_res = client.submit_review(review_id)
            if not sub_res.ok:
                show_api_error(sub_res)
            else:
                st.success(f"Report `{review_id}` submitted to the Human Review Queue.")

    # Claim Officer: track status of claims sent for reviewer approval
    rep_res = client.list_generated_reports()
    if rep_res.ok:
        submitted_runs = [
            r for r in (rep_res.data or [])
            if r.get("status") != "report_generated"
        ]
        st.divider()
        s_hdr, s_btn = st.columns([5, 1])
        with s_hdr:
            section_title("📋 Submitted Claims Status", "Check the review status of claims sent for Claim Reviewer approval.")
        with s_btn:
            if st.button("Refresh Status", key="claims_refresh_status", use_container_width=True):
                st.rerun()
        if not submitted_runs:
            st.info("No claims have been submitted for human review yet.")
        else:
            with st.container(border=True):
                rows = []
                for r in submitted_runs:
                    g_label, _, _ = _status_group_info(r.get("status"))
                    rows.append({
                        "Claim ID": r.get("claim_id") or "",
                        "Status": g_label,
                        "Submitted": _short_time(r.get("submitted_at")),
                        "Decided": _short_time(r.get("reviewed_at")),
                        "Reviewer Remarks": r.get("reviewer_reason") or "",
                        "Review ID": (r.get("review_id") or "")[:8],
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_review(client: KnowledgeHubClient) -> None:
    """Workspace 3: Human Review Queue."""
    section_title("🛡️ Human Review Queue", "Inspect pending assessments and record final human decisions.")

    if st.session_state.get("last_decision_status"):
        st_val = st.session_state["last_decision_status"]
        st.markdown(
            f"Last recorded outcome: {badge(st_val, STATUS_TONE.get(st_val, 'info'), large=True)}",
            unsafe_allow_html=True,
        )

    if st.button("Refresh Queues"):
        st.rerun()

    tab_pending, tab_reports = st.tabs(["Pending Reviewer Decision", "Generated Reports (Pre-Submission)"])

    with tab_pending:
        pending_res = client.list_pending_reviews()
        if not pending_res.ok:
            show_api_error(pending_res)
        else:
            pending_items = pending_res.data or []
            if not pending_items:
                st.info("No reviews are currently waiting for human decision.")
            else:
                for idx, item in enumerate(pending_items):
                    rev_id = item["review_id"]
                    rec = (item.get("report") or {}).get("recommendation", "review_required")
                    st_val = item.get("status", "review_required")
                    card(
                        f"Claim {item['claim_id']}",
                        f"{badge(f'Recommendation: {rec}', STATUS_TONE.get(rec, 'info'))} "
                        f"{badge(st_val, STATUS_TONE.get(st_val, 'amber'))}",
                        subtitle=f"review_id: {rev_id}",
                    )
                    with st.expander(f"Review & Decide — {item['claim_id']} ({rev_id[:8]}...)", expanded=(idx == 0)):
                        _render_claim_summary_card(item.get("claim") or {})
                        _render_assessment_report(item.get("report"), rev_id, f"rev_p_{idx}")
                        with st.form(key=f"decision_form_{rev_id}"):
                            f1, f2 = st.columns([1, 2])
                            reviewer_name = f1.text_input("Reviewer Name", value="Reviewer", max_chars=100)
                            action = f2.radio("Decision", DECISION_ACTIONS, horizontal=True)
                            reason = st.text_area(
                                "Reviewer Remarks (Required)",
                                placeholder="Enter rationale, verified policy clauses, or missing evidence notes...",
                                max_chars=1000,
                            )
                            submitted = st.form_submit_button("Submit Decision", type="primary")
                        if submitted:
                            if not reason.strip():
                                st.warning("Add reviewer remarks before recording the decision.")
                            elif not reviewer_name.strip():
                                st.warning("Reviewer name cannot be empty.")
                            else:
                                with st.spinner("Recording decision and resuming checkpoint..."):
                                    dec_res = client.submit_decision(
                                        rev_id, action, reviewer_name.strip(), reason.strip()
                                    )
                                if not dec_res.ok:
                                    show_api_error(dec_res)
                                else:
                                    new_status = (dec_res.data or {}).get("status", "completed")
                                    st.session_state["last_decision_status"] = new_status
                                    st.rerun()

    with tab_reports:
        rep_res = client.list_generated_reports()
        if not rep_res.ok:
            show_api_error(rep_res)
        else:
            reports = rep_res.data or []
            if not reports:
                st.info("No preliminary reports have been generated yet.")
            else:
                for idx_r, item in enumerate(reports):
                    status = item.get("status", "unknown")
                    with st.expander(f"{item['claim_id']} | {status} | {item['review_id'][:10]}...", expanded=(status == "report_generated")):
                        st.markdown(badge(status, STATUS_TONE.get(status, "info")), unsafe_allow_html=True)
                        _render_assessment_report(item.get("report"), item.get("review_id"), f"rev_r_{idx_r}")
                        if status == "report_generated":
                            if st.button("Submit for Human Review", key=f"submit_rep_{item['review_id']}", type="primary"):
                                sub_res = client.submit_review(item["review_id"])
                                if not sub_res.ok:
                                    show_api_error(sub_res)
                                else:
                                    st.success("Submitted to Pending Reviewer Decision queue.")
                                    st.rerun()


FLOW_LABELS = {
    "supervisor": "Supervisor",
    "load_claim": "Load claim",
    "policy_specialist": "Policy specialist",
    "evidence_specialist": "Evidence specialist",
    "calculate_estimate": "Estimate",
    "assessment_coordinator": "Coordinator",
}


def _render_flow_strip(trace: list[dict], case_status: str) -> None:
    """Render an ordered horizontal chip strip of agents + Human review."""
    chips: list[str] = []
    seen_supervisor = False
    for step in trace:
        agent = step.get("agent", "")
        if agent == "supervisor":
            if seen_supervisor:
                continue
            seen_supervisor = True
        label = FLOW_LABELS.get(agent, agent.replace("_", " ").title())
        chips.append(badge(label, "green"))

    human_tone = "amber" if case_status == "review_required" else "green"
    chips.append(badge("Human review", human_tone))
    st.markdown(f"<div style='margin:0.4rem 0 0.7rem 0;'>{' &rarr; '.join(chips)}</div>", unsafe_allow_html=True)


def _render_raw_audit_events(audit_events: list[dict]) -> None:
    """Render raw audit events, highlighting supervisor delegations and human steps."""
    for ev in audit_events:
        actor = ev.get("reviewer") or ev.get("node") or "system"
        event_name = ev.get("event", "event")
        if event_name == "supervisor_routed" and ev.get("next_agent"):
            instr = ev.get("task_instruction") or ""
            outcome = f"Supervisor -> {ev['next_agent']}: {instr}".strip(": ")
        elif event_name == "review_required":
            outcome = "Submitted for human review"
        elif event_name == "completed":
            action = ev.get("action", "decision")
            reviewer = ev.get("reviewer", "Reviewer")
            reason = ev.get("reason", "")
            new_status = ev.get("new_status", "")
            if new_status:
                st.markdown(
                    f"Final Decision ({esc(action)} by {esc(reviewer)}): "
                    f"{badge(new_status, STATUS_TONE.get(new_status, 'info'))}",
                    unsafe_allow_html=True,
                )
            outcome = f"Decision: {action} · Reviewer: {reviewer} · Remarks: {reason}"
        else:
            outcome = (
                ev.get("reason")
                or ev.get("new_status")
                or ev.get("next_agent")
                or ev.get("status")
                or ev.get("message")
                or ""
            )
        if ev.get("duration_ms") is not None:
            outcome = f"{outcome} \u00b7 {ev['duration_ms'] / 1000:.1f}s".strip(" \u00b7")
        timeline_item(pretty_time(ev.get("timestamp", "")), str(actor), str(event_name), str(outcome))


# Status groups: (raw_status, display_label, palette_accent, badge_tone)
DASHBOARD_STATUS_GROUPS = [
    ("review_required", "Pending", "warning", "amber"),
    ("approved_for_progression", "Approved", "success", "green"),
    ("recommendation_rejected", "Rejected", "danger", "red"),
    ("recommendation_modified", "Modified", "gold", "gold"),
    ("needs_information", "Needs info", "info", "blue"),
]
_STATUS_TO_GROUP = {raw: (label, accent, tone) for raw, label, accent, tone in DASHBOARD_STATUS_GROUPS}


def _status_group_info(status: str | None) -> tuple[str, str, str]:
    """Map a raw case status to (group_label, palette_accent, badge_tone)."""
    return _STATUS_TO_GROUP.get(status or "", ("Other", "muted", "neutral"))


def _compute_status_counts(cases: list[dict]) -> dict[str, int]:
    """Compute counts per status group plus Total so the groups always sum to Total."""
    counts = {label: 0 for _, label, _, _ in DASHBOARD_STATUS_GROUPS}
    counts["Other"] = 0
    for c in cases:
        label, _, _ = _status_group_info(c.get("status"))
        counts[label] += 1
    counts["Total"] = len(cases)
    return counts


def _render_kpi_row(cases: list[dict]) -> dict[str, int]:
    """Render the 6 KPI metric cards (plus Other if non-zero) with coloured top borders."""
    counts = _compute_status_counts(cases)
    cards = [
        ("Total", counts["Total"], "green"),
        ("Pending", counts["Pending"], "warning"),
        ("Approved", counts["Approved"], "success"),
        ("Rejected", counts["Rejected"], "danger"),
        ("Modified", counts["Modified"], "gold"),
        ("Needs info", counts["Needs info"], "info"),
    ]
    if counts["Other"] > 0:
        cards.append(("Other", counts["Other"], "muted"))
    cols = st.columns(len(cards))
    for col, (label, val, accent) in zip(cols, cards):
        with col:
            metric_card(label, str(val), accent=accent)
    return counts


def _short_time(value) -> str:
    """Format an ISO timestamp as '18 Dec 2026, 12:28' (local time) or ''."""
    parsed = _parse_ts(value)
    return parsed.astimezone().strftime("%d %b %Y, %H:%M") if parsed else ""


def _case_ts(case: dict) -> float:
    """Numeric timestamp for sorting cases newest/oldest safely."""
    parsed = _parse_ts(case.get("submitted_at")) or _parse_ts(case.get("reviewed_at"))
    return parsed.timestamp() if parsed else 0.0


def _waiting_duration(submitted_at) -> str:
    """Human-readable wait duration since submitted_at."""
    parsed = _parse_ts(submitted_at)
    if not parsed:
        return ""
    now = datetime.now(parsed.tzinfo) if parsed.tzinfo else datetime.now()
    secs = max(0, int((now - parsed).total_seconds()))
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins = rem // 60
    if days > 0:
        return f"{days}d {hours}h"
    if hours > 0:
        return f"{hours}h {mins}m"
    if mins > 0:
        return f"{mins}m"
    return "< 1m"


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_cases_cached(base_url: str, role: str) -> dict:
    """Fetch /reviews/cases cached for 10 seconds."""
    res = KnowledgeHubClient(base_url=base_url, role=role).list_review_cases()
    return {
        "ok": res.ok,
        "status_code": res.status_code,
        "data": res.data,
        "error": res.error,
        "request_id": res.request_id,
    }


def _clear_audit_case() -> None:
    """Clear the selected Case ID filter in Cases & Audit Trail."""
    st.session_state["audit_case_id"] = ""


def render_audit(client: KnowledgeHubClient) -> None:
    """Workspace 4: Cases & Audit Trail (overview dashboard, single table, and case detail)."""
    h_left, h_right = st.columns([5, 1])
    with h_left:
        section_title(
            "🌿 Cases & Audit Trail",
            "Overview of submitted review cases, status breakdown, and full timestamped audit timelines.",
        )
    with h_right:
        if st.button("Refresh", key="audit_refresh", use_container_width=True):
            _fetch_cases_cached.clear()
            st.rerun()

    with st.spinner("Loading cases..."):
        raw = _fetch_cases_cached(client.base_url, client.role)

    if not raw["ok"]:
        if raw["status_code"] == 403:
            st.info("Audit history is available to reviewers and admins")
            return
        show_api_error(
            ApiResult(
                ok=False,
                status_code=raw["status_code"],
                data=raw["data"],
                error=raw["error"],
                request_id=raw["request_id"],
            )
        )
        return

    all_cases = sorted(raw["data"] or [], key=_case_ts, reverse=True)
    if not all_cases:
        st.info("No review cases have been submitted yet. Run a preliminary assessment in Claims & Assessment.")
        sample_ids = load_sample_claim_ids()
        if sample_ids:
            with st.expander(f"Not yet assessed ({len(sample_ids)})", expanded=False):
                st.caption("Run a preliminary assessment in Claims & Assessment")
                st.write(", ".join(sample_ids))
        return

    # Toggle: Latest case per claim (default ON) vs All runs
    latest_only = st.toggle("Latest case per claim", value=True, key="dash_latest_only")
    if latest_only:
        seen_claims: set[str] = set()
        active_cases: list[dict] = []
        for c in all_cases:
            cid = c.get("claim_id") or ""
            if cid and cid in seen_claims:
                continue
            if cid:
                seen_claims.add(cid)
            active_cases.append(c)
        hidden_runs = len(all_cases) - len(active_cases)
        st.caption(f"Showing latest case per claim · {hidden_runs} older run(s) hidden (toggle off for All runs)")
    else:
        active_cases = all_cases
        st.caption(f"Showing All runs ({len(all_cases)} total) · 0 runs hidden")

    # KPI Row
    counts = _render_kpi_row(active_cases)

    # Pending Queue (compact card)
    pending_cases = sorted(
        [c for c in active_cases if c.get("status") == "review_required"],
        key=_case_ts,
    )
    if pending_cases:
        items_html = []
        for pc in pending_cases[:5]:
            wait_str = _waiting_duration(pc.get("submitted_at"))
            items_html.append(
                f'<div style="display:flex;justify-content:space-between;padding:0.28rem 0;'
                f'border-bottom:1px solid #EFE8D8;font-size:0.88rem;">'
                f'<strong>{esc(pc.get("claim_id", ""))}</strong>'
                f'<span style="color:#6B6B5E;">Waiting {esc(wait_str or "—")}</span>'
                f'</div>'
            )
        extra = (
            f'<div style="font-size:0.8rem;color:#6B6B5E;margin-top:0.35rem;">'
            f'+ {len(pending_cases) - 5} more in queue</div>'
            if len(pending_cases) > 5
            else ""
        )
        p_col, b_col = st.columns([4, 1.3])
        with p_col:
            card(f"Pending Queue ({len(pending_cases)})", "".join(items_html) + extra)
        with b_col:
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            st.button(
                "Open Human Review Queue",
                key="dash_open_review_queue",
                on_click=_go_to_review,
                type="primary",
                use_container_width=True,
            )

    # Single Cases Table enclosed in a bordered box
    section_title("Cases Table", "Filter by status or Case ID. Click 'Open case' to inspect its workflow trace and audit trail.")
    with st.container(border=True):
        f_col1, f_col2, f_col3 = st.columns([1.4, 1.2, 0.6])
        status_options = [label for _, label, _, _ in DASHBOARD_STATUS_GROUPS] + (["Other"] if counts["Other"] > 0 else [])
        with f_col1:
            selected_statuses = st.multiselect(
                "Filter by status",
                options=status_options,
                default=[],
                key="dash_status_filter",
            )
        with f_col2:
            case_id_input = st.text_input(
                "Case ID (Claim ID or Review ID)",
                key="audit_case_id",
                placeholder="e.g. CLM-1004",
            ).strip().upper()
        with f_col3:
            st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
            st.button("Clear", key="audit_clear_case", on_click=_clear_audit_case, use_container_width=True)

        filtered_cases = []
        for c in active_cases:
            g_label, _, _ = _status_group_info(c.get("status"))
            if selected_statuses and g_label not in selected_statuses:
                continue
            if case_id_input and (
                case_id_input not in (c.get("claim_id") or "").upper()
                and case_id_input not in (c.get("review_id") or "").upper()
            ):
                continue
            filtered_cases.append(c)

        if not filtered_cases:
            st.info("No cases match the current filters.")
        else:
            col_widths = [1.0, 1.25, 1.05, 1.05, 1.55, 1.35, 1.35, 0.9, 1.05]
            headers = [
                "Claim ID",
                "Status",
                "Coverage",
                "Estimate in ₹",
                "Recommendation",
                "Submitted",
                "Decided",
                "Review ID",
                "",
            ]
            hdr_cols = st.columns(col_widths)
            for h_col, h_text in zip(hdr_cols, headers):
                h_col.markdown(
                    f'<div style="font-size:0.76rem;font-weight:700;color:{PALETTE["muted"]};'
                    f'text-transform:uppercase;letter-spacing:0.04em;padding-bottom:0.25rem;">{esc(h_text)}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown(
                '<hr style="margin:0.15rem 0 0.45rem 0;border:none;border-top:1px solid #E3D9C3;">',
                unsafe_allow_html=True,
            )

            for idx, c in enumerate(filtered_cases):
                rev_id = c.get("review_id") or ""
                report = c.get("report") or {}
                policy = report.get("policy") or {}
                estimate = report.get("estimate") or {}
                total_val = estimate.get("total")
                est_str = f"₹{total_val:,.0f}" if isinstance(total_val, (int, float)) else ""
                g_label, _, g_tone = _status_group_info(c.get("status"))
                coverage_str = str(policy.get("coverage") or "")
                rec_str = str(report.get("recommendation") or "")
                sub_str = _short_time(c.get("submitted_at"))
                dec_str = _short_time(c.get("reviewed_at"))
                short_rev = rev_id[:8]

                r_cols = st.columns(col_widths)
                r_cols[0].markdown(f"**{esc(c.get('claim_id') or '')}**")
                r_cols[1].markdown(badge(g_label, g_tone), unsafe_allow_html=True)
                r_cols[2].write(coverage_str)
                r_cols[3].write(est_str)
                r_cols[4].write(rec_str)
                r_cols[5].write(sub_str)
                r_cols[6].write(dec_str)
                r_cols[7].write(short_rev)
                r_cols[8].button(
                    "Open case",
                    key=f"dash_tbl_open_{rev_id}_{idx}",
                    on_click=_go_to_audit,
                    args=(rev_id,),
                    use_container_width=True,
                )
                if idx < len(filtered_cases) - 1:
                    st.markdown(
                        '<hr style="margin:0.2rem 0 0.35rem 0;border:none;border-top:1px solid #EFE8D8;">',
                        unsafe_allow_html=True,
                    )

    # Workflow Trace & Audit Timeline (selected Case ID, or newest case by default)
    if case_id_input:
        detail_matches = [
            c for c in all_cases
            if case_id_input in (c.get("claim_id") or "").upper()
            or case_id_input in (c.get("review_id") or "").upper()
        ]
    else:
        detail_matches = filtered_cases[:1]

    if detail_matches:
        st.divider()
        for case in detail_matches:
            status = case.get("status", "unknown")
            rev_id = case["review_id"]
            d_hdr, d_act = st.columns([4.5, 1.3])
            with d_hdr:
                st.subheader(f"{case['claim_id']} — {status} — {rev_id[:8]}")
                st.markdown(
                    f"Status Summary: {badge(status, STATUS_TONE.get(status, 'info'), large=True)}",
                    unsafe_allow_html=True,
                )
            with d_act:
                if status in {
                    "approved_for_progression",
                    "recommendation_rejected",
                    "recommendation_modified",
                    "needs_information",
                }:
                    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
                    if st.button("🗑️ Delete case", key=f"del_case_{rev_id}", use_container_width=True):
                        del_res = client.delete_review_case(rev_id)
                        if not del_res.ok:
                            show_api_error(del_res)
                        else:
                            _fetch_cases_cached.clear()
                            if st.session_state.get("audit_case_id") == rev_id:
                                st.session_state["audit_case_id"] = ""
                            st.success(f"Deleted case {case['claim_id']} ({rev_id[:8]}).")
                            st.rerun()
            st.caption(
                f"Review ID: `{case['review_id'][:8]}` | Submitted: {pretty_time(case.get('submitted_at')) or '—'} | "
                f"Reviewed: {pretty_time(case.get('reviewed_at')) if case.get('reviewed_at') else 'Pending'}"
            )
            audit_events = case.get("audit") or []
            trace = (case.get("report") or {}).get("orchestration_trace") or []

            if trace:
                _render_flow_strip(trace, status)
                section_title(
                    "Workflow trace",
                    "Coverage and the estimate come from fixed rules. The AI only routes steps and writes explanations.",
                )
                render_trace(trace, audit_events)
                with st.expander("Raw audit events", expanded=False):
                    _render_raw_audit_events(audit_events)
            else:
                st.caption("Detailed trace not available for this older run")
                _render_raw_audit_events(audit_events)

    # Claims that have no case yet
    assessed_ids = {c.get("claim_id") for c in all_cases if c.get("claim_id")}
    unassessed = [cid for cid in load_sample_claim_ids() if cid not in assessed_ids]
    if unassessed:
        with st.expander(f"Not yet assessed ({len(unassessed)})", expanded=False):
            st.caption("Run a preliminary assessment in Claims & Assessment")
            st.write(", ".join(unassessed))


def main() -> None:
    init_state()
    inject_theme_css()
    st.markdown(EXTRA_CSS, unsafe_allow_html=True)
    hero_banner()

    if not st.session_state.get("authenticated"):
        render_login()
        return

    client, page = render_sidebar()

    if page == "Knowledge & Policy Search":
        render_search(client)
    elif page == "Claims & Assessment":
        render_claims(client)
    elif page == "Human Review Queue":
        render_review(client)
    else:
        render_audit(client)


if __name__ == "__main__":
    main()
