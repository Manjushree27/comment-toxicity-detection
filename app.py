"""Streamlit web application for real-time comment toxicity detection.

Implements Step 3 of the project approach:
    * An interactive UI where a user types a comment and receives a
      toxicity prediction in real time.
    * A dashboard tab showing data insights and model performance
      metrics.
    * A bulk-prediction tab that accepts a CSV upload and returns
      downloadable predictions for every row.

Run with:
    streamlit run app.py
"""

import json
import os
import sys

import pandas as pd
import streamlit as st

SRC_DIR = os.path.join(os.path.dirname(__file__), 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from data_preprocessing import LABEL_COLUMNS  # noqa: E402
from predict import load_artifacts, predict_comments  # noqa: E402
from robustness import ROBUSTNESS_DEMO_EXAMPLES, deobfuscate_text  # noqa: E402

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
ASSETS_DIR = os.path.join(os.path.dirname(__file__), 'assets')

SAMPLE_COMMENTS = [
    "Thanks so much for helping me fix this bug, really appreciate it!",
    "You are a complete idiot and everyone hates your stupid opinions.",
    "I disagree with your point, but I see where you're coming from.",
    "Get lost, nobody wants you here, you disgusting piece of trash.",
    "This article was really well researched, great job to the team.",
]

st.set_page_config(
    page_title="Comment Toxicity Detection",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource(show_spinner=True)
def get_model_and_tokenizer():
    """Load and cache the trained model + tokenizer for the session."""
    return load_artifacts(MODELS_DIR)


@st.cache_data(show_spinner=False)
def get_metrics():
    """Load cached evaluation metrics produced by train.py."""
    metrics_path = os.path.join(MODELS_DIR, 'metrics.json')
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path, 'r', encoding='utf-8') as file_handle:
        return json.load(file_handle)


@st.cache_data(show_spinner=False)
def get_eda_summary():
    """Load cached EDA summary statistics."""
    summary_path = os.path.join(ASSETS_DIR, 'eda_summary.json')
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, 'r', encoding='utf-8') as file_handle:
        return json.load(file_handle)


def render_prediction_badges(row):
    """Render colored badges for each toxicity label of a prediction row."""
    cols = st.columns(len(LABEL_COLUMNS))
    for col, label in zip(cols, LABEL_COLUMNS):
        probability = row[f'{label}_probability']
        flagged = row[f'{label}_flag'] == 1
        color = '#e74c3c' if flagged else '#2ecc71'
        col.markdown(
            f"""
            <div style="border-radius:8px;padding:10px;text-align:center;
            background-color:{color}22;border:1px solid {color};">
                <div style="font-size:0.8rem;color:{color};
                font-weight:600;">{label.replace('_', ' ').title()}</div>
                <div style="font-size:1.1rem;font-weight:700;">
                {probability:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_predict_tab(model, tokenizer):
    """Render the real-time single-comment prediction tab."""
    st.subheader("Check a Single Comment")
    st.caption(
        "Type or paste a comment below to get an instant toxicity "
        "prediction across six categories."
    )

    with st.form("predict_form"):
        comment = st.text_area(
            "Comment text",
            placeholder="Type a comment here...",
            height=120,
        )
        threshold = st.slider(
            "Toxicity flag threshold", 0.1, 0.9, 0.5, 0.05
        )
        robust_mode = st.checkbox(
            "🛡️ Robust mode (decode evasive spelling before scoring)",
            value=False,
            help=(
                "Toxic-comment classifiers are known to miss "
                "deliberately obfuscated text such as 'y0u are an "
                "idi0t' or 'f u c k'. Robust mode decodes leetspeak, "
                "stretched-out letters, and letter-spaced words before "
                "scoring, so evasive comments are still caught."
            ),
        )
        submitted = st.form_submit_button("Analyze comment")

    if submitted:
        if not comment.strip():
            st.warning("Please enter a comment to analyze.")
        else:
            result = predict_comments(
                [comment],
                model,
                tokenizer,
                threshold=threshold,
                robust_mode=robust_mode,
            )
            row = result.iloc[0]
            if row['is_toxic'] == 1:
                st.error("⚠️ This comment was flagged as **toxic**.")
            else:
                st.success("✅ This comment looks **clean**.")
            if robust_mode and row['scored_as'] != comment:
                st.caption(f"🔎 Scored as de-obfuscated: *{row['scored_as']}*")
            render_prediction_badges(row)

    st.divider()
    st.subheader("Sample Test Cases")
    st.caption("Click a comment below to see its toxicity prediction.")

    def _button_label(text, max_chars=40):
        """Truncate a comment for display as a button label."""
        return text if len(text) <= max_chars else text[:max_chars] + "..."

    for idx, sample in enumerate(SAMPLE_COMMENTS):
        if st.button(
            f'"{_button_label(sample)}"',
            key=f"sample_{idx}",
            use_container_width=True,
        ):
            result = predict_comments([sample], model, tokenizer)
            row = result.iloc[0]
            st.markdown(f"> {sample}")
            if row['is_toxic'] == 1:
                st.error("⚠️ Flagged as **toxic**.")
            else:
                st.success("✅ Looks **clean**.")
            render_prediction_badges(row)

    st.divider()
    st.subheader("🛡️ Robustness Demo: Catching Evasive Spelling")
    st.caption(
        "Toxic-comment classifiers are commonly evaded with leetspeak "
        "and letter-spacing tricks. These examples show the model's "
        "score **without** robust mode vs. **with** it enabled."
    )
    for idx, obfuscated in enumerate(ROBUSTNESS_DEMO_EXAMPLES):
        if st.button(
            f'Compare: "{obfuscated}"',
            key=f"robustness_demo_{idx}",
            use_container_width=True,
        ):
            decoded = deobfuscate_text(obfuscated)
            raw_result = predict_comments(
                [obfuscated], model, tokenizer
            ).iloc[0]
            robust_result = predict_comments(
                [obfuscated], model, tokenizer, robust_mode=True
            ).iloc[0]

            st.markdown(f"**Original:** {obfuscated}")
            st.markdown(f"**Decoded:** {decoded}")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Without robust mode**")
                if raw_result['is_toxic'] == 1:
                    st.error(
                        f"⚠️ Toxic "
                        f"({raw_result['toxic_probability']:.1%})"
                    )
                else:
                    st.success(
                        f"✅ Missed! Scored clean "
                        f"({raw_result['toxic_probability']:.1%})"
                    )
            with col2:
                st.markdown("**With robust mode**")
                if robust_result['is_toxic'] == 1:
                    st.error(
                        f"⚠️ Caught! Toxic "
                        f"({robust_result['toxic_probability']:.1%})"
                    )
                else:
                    st.success(
                        f"✅ Scored clean "
                        f"({robust_result['toxic_probability']:.1%})"
                    )


def render_bulk_tab(model, tokenizer):
    """Render the bulk CSV upload / prediction tab."""
    st.subheader("Bulk Predictions from a CSV File")
    st.caption(
        "Upload a CSV with a `comment_text` column to score every row "
        "and download the results."
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    threshold = st.slider(
        "Toxicity flag threshold", 0.1, 0.9, 0.5, 0.05, key="bulk_threshold"
    )
    robust_mode = st.checkbox(
        "🛡️ Robust mode (decode evasive spelling before scoring)",
        value=False,
        key="bulk_robust_mode",
        help=(
            "Decodes leetspeak, stretched letters, and letter-spaced "
            "words (e.g. 'y0u are an idi0t') before scoring, so "
            "obfuscated toxic comments aren't missed."
        ),
    )

    if uploaded_file is not None:
        try:
            bulk_df = pd.read_csv(uploaded_file)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the uploaded file: {exc}")
            return

        if 'comment_text' not in bulk_df.columns:
            st.error(
                "The uploaded CSV must contain a 'comment_text' column."
            )
            return

        max_rows = 5000
        if len(bulk_df) > max_rows:
            st.warning(
                f"File has {len(bulk_df)} rows; only the first "
                f"{max_rows} will be scored for performance reasons."
            )
            bulk_df = bulk_df.head(max_rows)

        with st.spinner(f"Scoring {len(bulk_df)} comments..."):
            predictions = predict_comments(
                bulk_df['comment_text'].fillna(''),
                model,
                tokenizer,
                threshold=threshold,
                robust_mode=robust_mode,
            )

        st.success(f"Scored {len(predictions)} comments.")
        st.metric(
            "Comments flagged toxic",
            int(predictions['is_toxic'].sum()),
            f"{predictions['is_toxic'].mean():.1%} of total",
        )
        st.dataframe(predictions, use_container_width=True, height=350)

        csv_bytes = predictions.to_csv(index=False).encode('utf-8')
        st.download_button(
            "Download predictions as CSV",
            data=csv_bytes,
            file_name="toxicity_predictions.csv",
            mime="text/csv",
        )


def render_dashboard_tab():
    """Render the data insights and model performance dashboard tab."""
    st.subheader("Dataset Insights")
    summary = get_eda_summary()

    if summary is None:
        st.info("Run `python src/eda.py` to generate dataset insights.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total comments", f"{summary['total_comments']:,}")
        col2.metric("Toxic comments", f"{summary['toxic_comments']:,}")
        col3.metric(
            "Avg. comment length",
            f"{summary['avg_comment_length_chars']:.0f} chars",
        )

        img_col1, img_col2, img_col3 = st.columns(3)
        label_img = os.path.join(ASSETS_DIR, 'label_distribution.png')
        pie_img = os.path.join(ASSETS_DIR, 'clean_vs_toxic.png')
        hist_img = os.path.join(ASSETS_DIR, 'length_distribution.png')
        if os.path.exists(label_img):
            img_col1.image(label_img, caption="Label distribution")
        if os.path.exists(pie_img):
            img_col2.image(pie_img, caption="Clean vs. toxic")
        if os.path.exists(hist_img):
            img_col3.image(hist_img, caption="Comment length")

    st.divider()
    st.subheader("Model Performance Metrics")
    metrics = get_metrics()

    if metrics is None:
        st.info("Run `python src/train.py` to generate model metrics.")
        return

    overall = metrics['overall']
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Subset accuracy", f"{overall['subset_accuracy']:.1%}")
    m2.metric("Micro F1-score", f"{overall['micro_f1']:.3f}")
    m3.metric("Macro F1-score", f"{overall['macro_f1']:.3f}")
    m4.metric("Micro ROC-AUC", f"{overall['micro_roc_auc']:.3f}")

    st.markdown("**Per-label performance**")
    per_label_df = pd.DataFrame(metrics['per_label']).T
    per_label_df.index.name = 'label'
    st.dataframe(
        per_label_df.style.format(
            {
                'precision': '{:.3f}',
                'recall': '{:.3f}',
                'f1': '{:.3f}',
                'roc_auc': '{:.3f}',
                'support_positive': '{:.0f}',
            }
        ),
        use_container_width=True,
    )

    training_info = metrics.get('training', {})
    if training_info:
        st.caption(
            f"Trained on {training_info.get('n_train_samples', 'N/A')} "
            f"samples, evaluated on "
            f"{training_info.get('n_test_samples', 'N/A')} samples, "
            f"over {training_info.get('epochs_run', 'N/A')} epochs "
            f"in {training_info.get('training_seconds', 'N/A')}s."
        )


def main():
    """Application entry point."""
    st.title("🛡️ Comment Toxicity Detection")
    st.caption(
        "Deep learning (Bidirectional LSTM) toxicity classifier for "
        "online community management and content moderation."
    )

    model_dir_ready = os.path.exists(
        os.path.join(MODELS_DIR, 'toxicity_model.keras')
    )
    if not model_dir_ready:
        st.error(
            "No trained model found. Please run `python src/train.py` "
            "first to train and save the model."
        )
        st.stop()

    model, tokenizer = get_model_and_tokenizer()

    tab_predict, tab_bulk, tab_dashboard = st.tabs(
        ["🔎 Predict", "📄 Bulk CSV", "📊 Dashboard"]
    )
    with tab_predict:
        render_predict_tab(model, tokenizer)
    with tab_bulk:
        render_bulk_tab(model, tokenizer)
    with tab_dashboard:
        render_dashboard_tab()


if __name__ == '__main__':
    main()
