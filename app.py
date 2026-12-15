import asyncio
import uuid
from pathlib import Path
import streamlit as st

from core.models import LearnerProfile
from Agents.tools import (
    login_learner,
    register_learner,
    save_learner_profile,
    list_learner_sessions,
    load_learner_session,
    generate_roadmap_pdf,
)
from main import start_learning_journey

st.set_page_config(page_title="AI Learning Discovery", layout="wide")

# --- Pastel Impressionist Styling, Quote Card & Button Hover Effects ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Caveat:wght@600;700&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

    /* Soft Impressionist Brushstroke Canvas (White, Lavender Purple, Sage Green) */
    .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #fbfaff;
        background-image:
            radial-gradient(ellipse at 12% 18%, rgba(216, 198, 245, 0.55) 0%, transparent 48%),
            radial-gradient(ellipse at 85% 15%, rgba(196, 232, 210, 0.55) 0%, transparent 46%),
            radial-gradient(ellipse at 50% 52%, rgba(255, 255, 255, 0.85) 0%, transparent 60%),
            radial-gradient(ellipse at 20% 85%, rgba(198, 234, 214, 0.50) 0%, transparent 50%),
            radial-gradient(ellipse at 82% 82%, rgba(223, 204, 248, 0.55) 0%, transparent 48%),
            url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='paint'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.04' numOctaves='3' stitchTiles='stitch'/%3E%3CfeColorMatrix type='matrix' values='1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 0.045 0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23paint)'/%3E%3C/svg%3E");
        background-attachment: fixed;
    }

    /* Translucent Frosted Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(246, 241, 255, 0.88) 0%, rgba(238, 249, 242, 0.88) 100%);
        backdrop-filter: blur(10px);
        border-right: 1px solid rgba(186, 164, 224, 0.35);
    }

    /* Profile Card in Sidebar */
    .profile-card {
        background: rgba(255, 255, 255, 0.82);
        border: 1.5px solid rgba(186, 164, 224, 0.45);
        border-radius: 16px;
        padding: 0.9rem 1rem;
        margin: 0.6rem 0;
        font-size: 0.88rem;
        color: #352e4a;
        box-shadow: 0 4px 14px rgba(155, 126, 222, 0.10);
    }
    .profile-card strong {
        color: #6b4fb8;
    }
    .muted-val {
        color: #8c84a3;
        font-style: italic;
    }

    /* Frosted Form Card */
    [data-testid="stForm"] {
        background: rgba(255, 255, 255, 0.78);
        backdrop-filter: blur(12px);
        border: 1.5px solid rgba(196, 178, 232, 0.45);
        border-radius: 20px;
        padding: 1.6rem;
        box-shadow: 0 10px 30px rgba(145, 125, 185, 0.10);
    }

    /* Helen Keller Quote Card with Hand-Drawn Style Quote Marks */
    .quote-banner {
        position: relative;
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.88), rgba(243, 236, 255, 0.78), rgba(235, 249, 240, 0.82));
        border: 1.5px dashed rgba(167, 139, 214, 0.55);
        border-radius: 18px;
        padding: 1.2rem 2.2rem;
        margin: 1.5rem 0 1.2rem 0;
        text-align: center;
        box-shadow: 0 6px 20px rgba(154, 189, 168, 0.14);
    }
    .quote-mark-left {
        font-family: 'Caveat', cursive;
        font-size: 3.4rem;
        line-height: 0.6;
        color: #9b7ede;
        vertical-align: -0.35rem;
        margin-right: 0.35rem;
    }
    .quote-mark-right {
        font-family: 'Caveat', cursive;
        font-size: 3.4rem;
        line-height: 0.6;
        color: #6ab58d;
        vertical-align: -0.55rem;
        margin-left: 0.35rem;
    }
    .quote-text {
        font-size: 1.12rem;
        font-weight: 600;
        color: #3d3552;
        letter-spacing: 0.01em;
    }
    .quote-author {
        display: block;
        margin-top: 0.35rem;
        font-family: 'Caveat', cursive;
        font-size: 1.35rem;
        color: #5d8f75;
    }

    /* Calm & Fun Button Hover Effects */
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button,
    [data-testid="stDownloadButton"] > button {
        background: linear-gradient(135deg, #d8c7f7 0%, #c5ebd6 100%) !important;
        color: #2f2942 !important;
        font-weight: 600 !important;
        border: 1.5px solid rgba(165, 139, 214, 0.45) !important;
        border-radius: 14px !important;
        padding: 0.5rem 1.2rem !important;
        box-shadow: 0 4px 12px rgba(155, 126, 222, 0.16) !important;
        transition: transform 0.22s ease, box-shadow 0.22s ease, background 0.25s ease, border-color 0.22s ease !important;
    }

    .stButton > button:hover,
    [data-testid="stFormSubmitButton"] > button:hover,
    [data-testid="stDownloadButton"] > button:hover {
        transform: translateY(-2.5px) scale(1.015) !important;
        background: linear-gradient(135deg, #cbb3f5 0%, #b0e3c7 100%) !important;
        border-color: #8f6ed5 !important;
        box-shadow: 0 8px 20px rgba(139, 110, 213, 0.28) !important;
        color: #1f1a2e !important;
    }

    .stButton > button:active,
    [data-testid="stFormSubmitButton"] > button:active {
        transform: translateY(0px) scale(0.99) !important;
    }

    /* Soft Pastel Expander Cards */
    [data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.84);
        border: 1px solid rgba(182, 218, 198, 0.65);
        border-radius: 16px;
        margin-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Initialize Default Session State ---
st.session_state.setdefault(
    "profile",
    LearnerProfile(
        learner_id="demo_learner_01",
        goal="Master Machine Learning",
        current_level="beginner",
        hours_per_week=6,
        target_duration_weeks=4,
        preferred_formats=["YouTube", "GitHub", "Web"],
    ),
)
st.session_state.setdefault("username", "Demo Guest")
st.session_state.setdefault("is_registered", False)

# --- 1. Sidebar: Login / Register, Profile Viewer & Saved Sessions ---
with st.sidebar:
    st.header("Learner Account")
    mode = st.radio("Mode", ["Demo Guest", "Login", "Register"], horizontal=True)

    if mode == "Login":
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Sign In", use_container_width=True):
            profile = asyncio.run(login_learner(username, password))
            if profile:
                st.session_state["profile"] = profile
                st.session_state["username"] = username.strip()
                st.session_state["is_registered"] = True
                st.session_state.pop("active_result", None)
                st.session_state.pop("pdf_path", None)
                st.session_state.pop("trace", None)
                st.success(f"Welcome back, {username.strip()}!")
            else:
                st.error("Invalid username or password.")

    elif mode == "Register":
        new_user = st.text_input("New Username")
        new_pass = st.text_input("New Password", type="password")
        if st.button("Create Account", use_container_width=True):
            if not new_user.strip() or not new_pass:
                st.warning("Please enter both a username and a password.")
            else:
                try:
                    # Uses sentinel values that satisfy Pydantic min_length constraints
                    # while keeping the UI profile blank until the user's first roadmap
                    empty_profile = LearnerProfile(
                        learner_id=str(uuid.uuid4()),
                        goal="Not set yet",
                        current_level="beginner",
                        hours_per_week=1,
                        target_duration_weeks=1,
                        preferred_formats=["YouTube"],
                    )
                    profile = asyncio.run(register_learner(new_user, new_pass, empty_profile))
                    st.session_state["profile"] = profile
                    st.session_state["username"] = new_user.strip()
                    st.session_state["is_registered"] = True
                    st.session_state.pop("active_result", None)
                    st.session_state.pop("pdf_path", None)
                    st.session_state.pop("trace", None)
                    st.success(f"Account created for {new_user.strip()}!")
                except ValueError as e:
                    st.error(str(e))
    else:
        if st.session_state.get("is_registered") and st.button("Switch to Demo Guest", use_container_width=True):
            st.session_state["profile"] = LearnerProfile(
                learner_id="demo_learner_01",
                goal="Master Machine Learning",
                current_level="beginner",
                hours_per_week=6,
                target_duration_weeks=4,
                preferred_formats=["YouTube", "GitHub", "Web"],
            )
            st.session_state["username"] = "Demo Guest"
            st.session_state["is_registered"] = False
            st.session_state.pop("active_result", None)
            st.session_state.pop("pdf_path", None)
            st.session_state.pop("trace", None)

    active_profile: LearnerProfile = st.session_state["profile"]
    is_empty_profile = active_profile.goal.strip() in ("", "Not set yet")

    # --- Active Profile Card ---
    st.subheader("My Profile")
    if is_empty_profile:
        st.markdown(
            f"""
            <div class="profile-card">
                <div><strong>User:</strong> {st.session_state["username"]}</div>
                <div><strong>ID:</strong> <code>{active_profile.learner_id[:16]}</code></div>
                <div><strong>Goal:</strong> <span class="muted-val">Not set yet</span></div>
                <div><strong>Level:</strong> <span class="muted-val">Not set yet</span></div>
                <div><strong>Pace:</strong> <span class="muted-val">Not set yet</span></div>
                <div><strong>Platforms:</strong> <span class="muted-val">Not set yet</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        formats_str = ", ".join(active_profile.preferred_formats) if active_profile.preferred_formats else "None"
        st.markdown(
            f"""
            <div class="profile-card">
                <div><strong>User:</strong> {st.session_state["username"]}</div>
                <div><strong>ID:</strong> <code>{active_profile.learner_id[:16]}</code></div>
                <div><strong>Goal:</strong> {active_profile.goal}</div>
                <div><strong>Level:</strong> {active_profile.current_level.capitalize()}</div>
                <div><strong>Pace:</strong> {active_profile.hours_per_week} hrs/wk &bull; {active_profile.target_duration_weeks} wks</div>
                <div><strong>Platforms:</strong> {formats_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("Saved Roadmaps")
    sessions = asyncio.run(list_learner_sessions(active_profile.learner_id))
    if not sessions:
        st.caption("No saved roadmaps yet. Generate one on the right!")
    for s in sessions:
        if st.button(s.topic_title, key=s.thread_id, use_container_width=True):
            loaded = asyncio.run(load_learner_session(s.thread_id))
            if loaded and loaded.result:
                st.session_state["active_result"] = loaded.result
                st.session_state["trace"] = []
                pdf_out = Path("outputs") / f"{s.thread_id[:8]}_roadmap.pdf"
                st.session_state["pdf_path"] = generate_roadmap_pdf(loaded.result, str(pdf_out))

# --- 2. Main Page Quote Banner + Query Form ---
st.markdown(
    """
    <div class="quote-banner">
        <span class="quote-mark-left">&#10077;</span>
        <span class="quote-text">A well-educated mind will always have more questions than answers.</span>
        <span class="quote-mark-right">&#10078;</span>
        <span class="quote-author">— Helen Keller</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("AI Personalized Learning Resource Discovery")

with st.form("roadmap_form"):
    goal = st.text_input(
        "What do you want to learn?",
        value="" if is_empty_profile else active_profile.goal,
        placeholder="e.g., Build RAG Systems with LangGraph",
    )

    col1, col2, col3 = st.columns(3)
    levels = ["beginner", "intermediate", "advanced"]
    current_idx = levels.index(active_profile.current_level) if active_profile.current_level in levels else 0
    level = col1.selectbox("Current Level", levels, index=current_idx)
    hours = col2.number_input("Hours / Week", min_value=1, max_value=40, value=active_profile.hours_per_week)
    weeks = col3.number_input("Target Weeks", min_value=1, max_value=24, value=active_profile.target_duration_weeks)

    st.markdown("**Choose Learning Platforms:**")
    p_col1, p_col2, p_col3, p_col4 = st.columns(4)
    saved_formats = set() if is_empty_profile else set(active_profile.preferred_formats)

    use_youtube = p_col1.checkbox("YouTube", value="YouTube" in saved_formats)
    use_github = p_col2.checkbox("GitHub", value="GitHub" in saved_formats)
    use_web = p_col3.checkbox("Web Docs", value="Web" in saved_formats)
    use_hf = p_col4.checkbox("Hugging Face", value="Hugging Face" in saved_formats)

    submitted = st.form_submit_button("Generate Roadmap")

if submitted:
    selected_formats = []
    if use_youtube:
        selected_formats.append("YouTube")
    if use_github:
        selected_formats.append("GitHub")
    if use_web:
        selected_formats.append("Web")
    if use_hf:
        selected_formats.append("Hugging Face")

    if len(goal.strip()) < 3:
        st.warning("Please enter a topic (at least 3 characters) before generating your roadmap.")
    elif not selected_formats:
        st.warning("Please select at least one platform checkbox before generating your roadmap.")
    else:
        updated_profile = active_profile.model_copy(
            update={
                "goal": goal.strip(),
                "current_level": level,
                "hours_per_week": int(hours),
                "target_duration_weeks": int(weeks),
                "preferred_formats": selected_formats,
            }
        )
        st.session_state["profile"] = updated_profile
        if st.session_state.get("is_registered"):
            asyncio.run(save_learner_profile(updated_profile))

        with st.spinner("Running 5-Agent LangGraph Swarm..."):
            tid, final_state, pdf_path, steps = asyncio.run(
                start_learning_journey(
                    user_message=f"Create a practical {weeks}-week roadmap for: {goal.strip()}",
                    profile=updated_profile,
                )
            )
            result_obj = final_state.get("final_result")
            st.session_state["active_result"] = result_obj
            st.session_state["trace"] = steps

            if pdf_path and Path(pdf_path).exists():
                st.session_state["pdf_path"] = pdf_path
            elif result_obj:
                fallback_pdf = Path("outputs") / f"{tid[:8]}_roadmap.pdf"
                st.session_state["pdf_path"] = generate_roadmap_pdf(result_obj, str(fallback_pdf))

        st.rerun()

# --- 3. Render Roadmap, PDF Download & Agent Trace ---
result = st.session_state.get("active_result")
if result:
    st.divider()
    header_col, btn_col = st.columns([3, 1])
    with header_col:
        st.subheader(result.roadmap.title)
        st.write(result.roadmap.summary)

    with btn_col:
        pdf_path = st.session_state.get("pdf_path")
        if pdf_path and Path(pdf_path).exists():
            st.download_button(
                label="Download Roadmap PDF",
                data=Path(pdf_path).read_bytes(),
                file_name=Path(pdf_path).name,
                mime="application/pdf",
                use_container_width=True,
            )

    resources_by_url = {r.url.rstrip("/"): r for r in result.ranked_resources}

    for stage in result.roadmap.stages:
        with st.expander(
            f"Stage {stage.stage_number}: {stage.stage_title} ({stage.duration_weeks} wks)",
            expanded=True,
        ):
            st.markdown("**Objectives:**")
            for obj in stage.objective_skills:
                st.markdown(f"- {obj}")

            st.markdown("**Curated Resources:**")
            for url in stage.resource_urls:
                res = resources_by_url.get(url.rstrip("/"))
                if res:
                    st.markdown(f"- **[{res.platform}]** [{res.title}]({res.url}) — {res.description}")
                else:
                    st.markdown(f"- [{url}]({url})")

            st.info(f"**Milestone Project:** {stage.milestone_project}")

if st.session_state.get("trace"):
    with st.expander("Swarm Execution Trace"):
        for step in st.session_state["trace"]:
            st.text(step)