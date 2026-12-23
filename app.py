
from pathlib import Path

import joblib
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="OpsLens | AI Ticket Routing",
    page_icon="🎯",
    layout="wide"
)


# --------------------------------------------------
# 2. MODEL CONFIGURATION
# --------------------------------------------------

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "opslens_ticket_classifier.joblib"
)

TEAMS = {
    "application": "Application Support",
    "network": "Network Support",
    "database": "Database Support",
    "access": "Access Support"
}


# --------------------------------------------------
# 3. SAMPLE TICKETS
# --------------------------------------------------

EXAMPLES = {
    "VPN Drops": (
        "My VPN connection drops every time I join a video call."
    ),
    "Sign-in Blocked": (
        "My password reset link expired and I cannot sign in."
    ),
    "Portal Freezes": (
        "The web application freezes when I submit a form."
    ),
    "Query Blocked": (
        "The database query is waiting for a locked table."
    )
}


# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model(model_path, modified_ns):
    artifact = joblib.load(model_path)

    if isinstance(artifact, dict):
        return artifact["pipeline"]

    return artifact


# --------------------------------------------------
# 5. SESSION STATE
# --------------------------------------------------

if "ticket" not in st.session_state:
    st.session_state.ticket = ""

if "category" not in st.session_state:
    st.session_state.category = None


def clear_prediction():
    st.session_state.category = None


def use_example(text):
    st.session_state.ticket = text
    st.session_state.category = None


# --------------------------------------------------
# 6. CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F7F6;
    }

    .ops-heading {
        padding: 20px 0px;
    }

    .ops-kicker {
        color: #00804A;
        font-weight: 700;
        letter-spacing: 3px;
        font-size: 13px;
    }

    .ops-heading h1 {
        color: #013220;
        font-size: 38px;
    }

    .ops-heading p {
        color: #555555;
        font-size: 17px;
    }
    </style>

    <div class="ops-heading">
        <div class="ops-kicker">OPSLENS / IT SUPPORT</div>
        <h1>Which team should handle this ticket?</h1>
        <p>
            Describe the issue to get an AI-powered
            support category recommendation.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 7. CHECK MODEL FILE
# --------------------------------------------------

if not MODEL_PATH.is_file():

    st.error(
        "Trained model not found. "
        "Please upload the model inside the artifacts folder."
    )

    st.stop()


# --------------------------------------------------
# 8. TICKET INPUT
# --------------------------------------------------

st.subheader("Ticket Details")

st.caption(
    "Choose an example or enter your own IT support ticket."
)

columns = st.columns(4)

for column, (label, text) in zip(columns, EXAMPLES.items()):

    column.button(
        label,
        on_click=use_example,
        args=(text,),
        use_container_width=True
    )


description = st.text_area(
    "Ticket Description",
    key="ticket",
    height=150,
    max_chars=2000,
    placeholder=(
        "What happened, and which system was affected?"
    ),
    on_change=clear_prediction
)


# --------------------------------------------------
# 9. PREDICTION
# --------------------------------------------------

if st.button(
    "Suggest Support Team",
    type="primary",
    use_container_width=True
):

    clear_prediction()

    if not description.strip():

        st.warning("Enter a ticket description first.")

    else:

        try:

            model = load_model(
                str(MODEL_PATH),
                MODEL_PATH.stat().st_mtime_ns
            )

            prediction = model.predict(
                [description.strip()]
            )[0]

            st.session_state.category = str(
                prediction
            ).lower()

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# --------------------------------------------------
# 10. DISPLAY ROUTING RESULT
# --------------------------------------------------

st.divider()

st.subheader("Routing Suggestion")

category = st.session_state.category

if category:

    st.success(
        f"Suggested Category: {category.title()}"
    )

    team = TEAMS.get(category, "Review Required")

    st.write(f"**Suggested Team:** {team}")

    st.info(
        "This is an AI-generated recommendation. "
        "Review the suggestion before assigning the ticket."
    )

else:

    st.write(
        "Your suggested support category will appear here."
    )


# --------------------------------------------------
# 11. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "OpsLens | AI-Powered IT Ticket Routing System"
)
