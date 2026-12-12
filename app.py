import json
import time
import pandas as pd
import streamlit as st
from src.claim_extractor import extract_claims
from src.retriever import EvidenceRetriever
from src.verifier import ClaimVerifier

st.set_page_config(
    page_title="LLM Hallucination Detector & Fact Verifier",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def load_pipeline():
    retriever = EvidenceRetriever("data/knowledge_base.json")
    verifier = ClaimVerifier("cross-encoder/nli-deberta-v3-small")
    return retriever, verifier


retriever, verifier = load_pipeline()

st.title("🔍 AI-Based LLM Hallucination Detection & Fact Verification System")
st.caption("Claim-Level Hallucination Detection Using Retrieval-Augmented Semantic Verification (NLI + Consistency Checks)")

with st.sidebar:
    st.header("⚙️ Verification Settings")
    top_k = st.slider("Top-K Evidence Passages", min_value=1, max_value=5, value=3)
    min_sim = st.slider("Min Retrieval Cosine Similarity", min_value=0.10, max_value=0.70, value=0.28, step=0.02)
    ent_thresh = st.slider("NLI Entailment Threshold", min_value=0.40, max_value=0.90, value=0.65, step=0.05)
    con_thresh = st.slider("NLI Contradiction Threshold", min_value=0.40, max_value=0.90, value=0.65, step=0.05)
    use_consistency = st.checkbox("Enable Numerical Consistency Checks", value=True)

    st.divider()
    st.markdown("**Status Legend**")
    st.success("**SUPPORTED**: Evidence entails claim.")
    st.error("**CONTRADICTED**: Evidence conflicts with claim.")
    st.warning("**UNCERTAIN**: Insufficient or neutral evidence.")

tab1, tab2, tab3 = st.tabs(["🧪 Verify LLM Response", "📚 Knowledge Base", "📊 Baseline Evaluation"])

PRESETS = {
    "Eiffel Tower (Mixed Truth — Guide Example)": (
        "The Eiffel Tower is in Paris. It was completed in 1889. It is 500 metres tall."
    ),
    "Space & Tech (Mixed Hallucination)": (
        "Mars has two moons called Phobos and Deimos. "
        "The Transformer neural network architecture was introduced in 2015 by OpenAI. "
        "Chandrayaan-3 landed near the lunar south pole in August 2023."
    ),
    "Out-of-Scope Claim (Uncertain Handling)": (
        "Python was created by Guido van Rossum in 1991. "
        "The speed of light in a vacuum is 299,792 kilometres per second."
    ),
}

with tab1:
    selected_preset = st.selectbox("Load Sample LLM Response:", ["Custom Input"] + list(PRESETS.keys()))
    default_text = PRESETS[selected_preset] if selected_preset != "Custom Input" else PRESETS["Eiffel Tower (Mixed Truth — Guide Example)"]

    user_input = st.text_area(
        "Paste an LLM-generated response to verify:",
        value=default_text,
        height=120,
    )

    if st.button("Verify Claims", type="primary"):
        if not user_input.strip():
            st.warning("Please enter text to verify.")
        else:
            t0 = time.perf_counter()
            claims = extract_claims(user_input)

            if not claims:
                st.info("No verifiable factual claims were extracted from the input.")
            else:
                results = []
                for claim in claims:
                    passages = retriever.retrieve(claim, top_k=top_k, min_similarity=min_sim)
                    res = verifier.verify_claim(
                        claim=claim,
                        passages=passages,
                        entailment_threshold=ent_thresh,
                        contradiction_threshold=con_thresh,
                        use_consistency=use_consistency,
                    )
                    results.append(res)

                latency_ms = (time.perf_counter() - t0) * 1000

                # Summary Metrics
                sup_count = sum(1 for r in results if r["status"] == "SUPPORTED")
                con_count = sum(1 for r in results if r["status"] == "CONTRADICTED")
                unc_count = sum(1 for r in results if r["status"] == "UNCERTAIN")

                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Total Claims", len(results))
                c2.metric("Supported", sup_count)
                c3.metric("Contradicted", con_count)
                c4.metric("Uncertain", unc_count)
                c5.metric("Latency", f"{latency_ms:.0f} ms")

                st.subheader("Claim-Level Verification Report")

                for idx, r in enumerate(results, start=1):
                    badge = {"SUPPORTED": "✅", "CONTRADICTED": "❌", "UNCERTAIN": "⚠️"}[r["status"]]
                    with st.expander(f"{badge} Claim {idx}: {r['claim']}  —  [{r['status']}]", expanded=True):
                        st.markdown(f"**Status:** `{r['status']}` | **Retrieval Similarity:** `{r['similarity']}` | **NLI Scores:** `{r['nli_scores']}`")
                        st.markdown(f"**Explanation:** {r['explanation']}")
                        st.info(f"**Evidence ({r['source']}, {r['date']}):** {r['evidence']}")

                # Structured Table & Export (FR6 & FR7)
                df_report = pd.DataFrame([
                    {
                        "Claim": r["claim"],
                        "Status": r["status"],
                        "Source": r["source"],
                        "Evidence": r["evidence"],
                        "Explanation": r["explanation"],
                    }
                    for r in results
                ])
                st.dataframe(df_report, use_container_width=True)

                st.download_button(
                    label="📥 Export Verification Report (JSON)",
                    data=json.dumps(results, indent=2),
                    file_name="verification_report.json",
                    mime="application/json",
                )

with tab2:
    st.subheader("Bounded Verification Knowledge Base")
    st.write("The retriever searches over these indexed reference passages:")
    st.dataframe(pd.DataFrame(retriever.documents), use_container_width=True)

with tab3:
    st.subheader("Live Benchmark Comparison (Section 9 Evaluation)")
    st.write("Runs `data/test_claims.json` across all 4 baselines to compute live Accuracy, Macro-F1, and Latency.")
    if st.button("Run Benchmark on Test Set"):
        from tests.evaluate import keyword_baseline, similarity_baseline
        from sklearn.metrics import accuracy_score, f1_score

        with open("data/test_claims.json", "r", encoding="utf-8") as f:
            test_data = json.load(f)

        y_true = [d["label"] for d in test_data]
        eval_methods = {
            "Baseline A: Keyword Overlap": lambda c: keyword_baseline(c, retriever.documents),
            "Baseline B: Similarity Threshold": lambda c: similarity_baseline(c, retriever),
            "Baseline C: Retrieval + NLI": lambda c: verifier.verify_claim(
                c, retriever.retrieve(c, top_k=3), use_consistency=False
            )["status"],
            "Proposed: Retrieval + NLI + Consistency": lambda c: verifier.verify_claim(
                c, retriever.retrieve(c, top_k=3), use_consistency=True
            )["status"],
        }

        bench_rows = []
        for method_name, fn in eval_methods.items():
            t_start = time.perf_counter()
            preds = [fn(item["claim"]) for item in test_data]
            avg_ms = ((time.perf_counter() - t_start) / len(test_data)) * 1000
            bench_rows.append({
                "Method": method_name,
                "Accuracy": f"{accuracy_score(y_true, preds):.2%}",
                "Macro-F1": f"{f1_score(y_true, preds, average='macro', zero_division=0):.3f}",
                "Avg Latency (ms)": f"{avg_ms:.1f}",
            })

        st.table(pd.DataFrame(bench_rows))