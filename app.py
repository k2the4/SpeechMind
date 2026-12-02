"""SpeechMind multilingual speech analysis app. Run with: streamlit run app.py"""
import hashlib
import json
import os
import tempfile
import time

import streamlit as st
from pipeline import SpeechMindPipeline
from models.deployment_checkpoints import ensure_deployment_checkpoints
from conversation_insights import analyze_conversation

st.set_page_config(
    page_title="SpeechMind | Speech Analysis",
    page_icon="S",
    layout="wide",
)

st.markdown("""
<style>
    .block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
    .sm-kicker {font-size:.72rem; letter-spacing:.14em; text-transform:uppercase;
        color:#818cf8; font-weight:700; margin-bottom:.25rem;}
    .sm-subtitle {font-size:1rem; color:var(--text-color); opacity:.72; margin-top:-.45rem;}
    .sm-card {border:1px solid rgba(128,128,128,.20); border-radius:12px;
        padding:1rem 1.1rem; background:rgba(128,128,128,.045); min-height:100px;}
    .sm-label {font-size:.78rem; color:var(--text-color); opacity:.65; margin-bottom:.35rem;}
    .sm-value {font-size:1.35rem; font-weight:650; line-height:1.25;}
    .sm-section-note {color:var(--text-color); opacity:.65; font-size:.88rem;}
    div[data-testid="stMetric"] {background:rgba(128,128,128,.045);
        border:1px solid rgba(128,128,128,.16); padding:12px 14px; border-radius:10px;}
    div[data-testid="stTabs"] button {font-weight:600;}
    div[data-testid="stAlert"] {border-radius:10px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="sm-kicker">SPEECH ANALYSIS</div>', unsafe_allow_html=True)
st.title("SpeechMind")
st.markdown(
    '<div class="sm-subtitle">Understand multilingual speech through its transcript, language, and separate text and voice emotion signals.</div>',
    unsafe_allow_html=True,
)
st.write("")
with st.expander("About this analysis and its limitations"):
    st.caption(
        "SpeechMind transcribes speech and reports language, text-based emotion cues, voice-based "
        "emotion cues, and their combined interpretation where supported. Emotion outputs are "
        "experimental signals, not facts about a person's internal state. Language and model support "
        "varies by component; review the original recording and transcript."
    )


@st.cache_resource(show_spinner="Loading SpeechMind models (first run only)...")
def get_pipeline():
    ensure_deployment_checkpoints()
    return SpeechMindPipeline()


def render_conversation_support_review(insights, detected_language):
    """Render the optional customer-support layer separately from core analysis."""
    with st.expander("Optional customer-support conversation review", expanded=True):
        llm_info = insights.get("llm") or {}
        if llm_info.get("provider") in {"ollama_local", "gemini_api"}:
            st.caption(
                f"Conversation analysis: {'Gemini API' if llm_info.get('provider') == 'gemini_api' else 'local AI'} "
                f"({llm_info.get('model')}) · {llm_info.get('duration_sec', 0)}s"
            )
        else:
            st.warning(
                "AI provider is unavailable; deterministic fallback is being used. "
                + str(llm_info.get("setup_hint", ""))
            )

        language = str(detected_language or "unknown").upper()
        topic_count = len(insights.get("topics", []))
        signal_count = len(insights.get("signals", []))
        metrics = st.columns(3)
        metrics[0].metric("Primary language", language)
        metrics[1].metric("Topics found", topic_count)
        metrics[2].metric("Review cues", signal_count)

        case_review = insights.get("case_review") or {}
        status = str(case_review.get("suggested_status", "review_required")).replace("_", " ").title()
        case_brief = insights.get("case_brief") or {}
        st.markdown("#### Case brief")
        with st.container(border=True):
            st.markdown(f"**Issue category:** {case_brief.get('primary_category', 'Needs classification')}")
            st.markdown("**What the customer reported**")
            st.write(case_brief.get("issue_summary") or "No usable transcript is available.")
            st.caption("Transcript-derived preview. Verify it against the recording.")
            details = case_brief.get("reported_details") or {}
            if details:
                st.markdown("**Details found in the transcript**")
                for label, item in details.items():
                    st.write(f"- {label.replace('_', ' ').title()}: {item.get('value')}")
            st.markdown("**Information to confirm with the customer**")
            for question in case_review.get("suggested_questions", []):
                st.write(f"- {question}")
            st.markdown("**Recommended handling**")
            st.write(case_review.get("suggested_next_step", "Review the transcript and verify the customer's concern."))
            st.caption("Suggested status: " + status + ". This is a review aid, not a verified case outcome.")

        st.markdown("#### Findings")
        if insights.get("topics"):
            topic_cols = st.columns(min(3, len(insights["topics"])))
            for index, topic in enumerate(insights["topics"]):
                with topic_cols[index % len(topic_cols)]:
                    with st.container(border=True):
                        st.markdown(f"**{topic['topic']}**")
                        if topic.get("summary"):
                            st.write(topic["summary"])
                        if topic.get("matched_terms"):
                            st.caption("Matched terms: " + ", ".join(topic.get("matched_terms", [])))
                        st.caption("Evidence source: " + topic.get("evidence_source", "original_transcript").replace("_", " "))
                        for evidence in topic.get("evidence", []):
                            st.write("“" + evidence.get("text", "") + "”")
        else:
            st.caption("No configured topic keywords were detected. This does not mean the call has no issue.")

        if insights.get("signals"):
            for signal in insights["signals"]:
                with st.expander(signal.get("label", "Review signal"), expanded=False):
                    st.write(signal.get("description", ""))
                    if signal.get("evidence_sentences"):
                        st.markdown("**Transcript evidence**")
                        for evidence in signal["evidence_sentences"]:
                            st.write("“" + evidence.get("text", "") + "”")
                    if signal.get("evidence"):
                        st.caption("Matched cues: " + ", ".join(signal["evidence"]))
        else:
            st.info("No configured review cues were detected. This is not proof that the call is resolved or requires no action.")
        st.caption("Verify every support finding against the original audio before recording a case outcome.")


st.subheader("1. Add audio")
st.caption("Upload or record speech. Supported uploads: WAV, MP3 and M4A.")
uploaded_file = st.file_uploader(
    "Audio file", type=["wav", "mp3", "m4a"], label_visibility="collapsed"
)
recorded_audio = st.audio_input("Or record directly")
audio_source = uploaded_file or recorded_audio

if audio_source is not None:
    audio_bytes = audio_source.getvalue()
    audio_digest = hashlib.sha256(audio_bytes).hexdigest()
    if st.session_state.get("speechmind_audio_digest") != audio_digest:
        st.session_state["speechmind_audio_digest"] = audio_digest
        for key in ("speechmind_result", "speechmind_model_init_time", "speechmind_insights", "speechmind_insights_digest"):
            st.session_state.pop(key, None)
    st.audio(audio_source)
    analysis_mode = st.radio(
        "Analysis mode",
        ["Full speech analysis", "Transcription only (fast)"],
        horizontal=True,
        help=(
            "Full mode runs transcription, English meaning where supported, and both emotion "
            "branches. Transcription-only mode skips translation and emotion inference."
        ),
    )
    fast_case_mode = analysis_mode == "Transcription only (fast)"
    support_review_enabled = st.checkbox(
        "Also run optional customer-support conversation review",
        value=False,
        help="Adds transcript-based topics and review cues. This is a separate application layer and is off by default.",
    )
    if st.button("Analyze speech", type="primary", use_container_width=False):
        tmp_path = None
        try:
            with st.spinner("Analyzing the speech. The first run may take longer while models load..."):
                suffix = ".wav"
                if uploaded_file is not None:
                    suffix = "." + uploaded_file.name.rsplit(".", 1)[-1].lower()
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                    tmp.write(audio_bytes)
                    tmp_path = tmp.name
                init_start = time.perf_counter()
                pipeline = get_pipeline()
                model_init_time = round(time.perf_counter() - init_start, 3)
                result = pipeline.run(
                    tmp_path,
                    include_emotion=not fast_case_mode,
                    include_translation=not fast_case_mode,
                )
                result["model_init_time_sec"] = model_init_time
                st.session_state["speechmind_result"] = result
                st.session_state["speechmind_model_init_time"] = model_init_time
        except Exception as error:
            st.error(
                "Speech analysis could not be completed. Check that the recording "
                "is a valid WAV, MP3, or M4A file, then try again."
            )
            with st.expander("Technical error details"):
                st.code(f"{type(error).__name__}: {error}")
            st.session_state.pop("speechmind_result", None)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    result = st.session_state.get("speechmind_result")
    if result is not None:
        insights = None
        if support_review_enabled:
            transcript_key = hashlib.sha256(
                (str(result.get("transcript", "")) + "|" + str(result.get("language", "unknown"))).encode("utf-8")
            ).hexdigest()
            if st.session_state.get("speechmind_insights_digest") == transcript_key:
                insights = st.session_state["speechmind_insights"]
            else:
                with st.spinner("Running optional customer-support review..."):
                    insights = analyze_conversation(
                        result.get("transcript", ""),
                        result.get("meaning_en") if result.get("meaning_en_available") else None,
                        language=result.get("language", "unknown"),
                    )
                st.session_state["speechmind_insights"] = insights
                st.session_state["speechmind_insights_digest"] = transcript_key

        st.divider()
        st.subheader("2. Speech analysis")
        language = str(result.get("language", "unknown")).upper()
        code_switch = "Detected" if result.get("code_switch_detected") else "Not detected"
        quality_label = (
            "Unavailable" if result.get("asr_quality_status") == "unavailable"
            else "Uncalibrated estimate" if result.get("asr_quality_score") is not None
            else "Not assessed"
        )
        metrics = st.columns(3)
        metrics[0].metric("Detected language", language)
        metrics[1].metric("Code-switching", code_switch)
        metrics[2].metric("Transcript quality", quality_label)

        if result.get("asr_error"):
            st.warning("Speech recognition issue: " + str(result["asr_error"]))
        with st.container(border=True):
            st.subheader("Transcript (original speech)")
            st.write(result.get("transcript") or "No transcript was produced.")
            if result.get("asr_quality_status") == "unavailable":
                st.warning(result.get("asr_quality_note") or "Transcript quality is unavailable. Check the original audio.")
            elif result.get("asr_quality_score") is not None:
                st.caption(
                    "Transcript quality estimate: "
                    f"{float(result['asr_quality_score']) * 100:.1f}% "
                    "(uncalibrated heuristic, not a probability of correctness)."
                )
        with st.container(border=True):
            st.markdown("**English meaning**")
            st.write(result.get("meaning_en") or "English meaning is unavailable for this run or language.")
            if result.get("meaning_en_note"):
                st.caption(str(result["meaning_en_note"]))

        st.markdown("#### Emotion signals")
        st.caption(
            "Text and voice are separate observations. These experimental model outputs "
            "are not definitive assessments of a person's emotional state."
        )
        emotion_cols = st.columns(3)
        emotion_cols[0].metric("Text signal", str(result.get("text_emotion", "unavailable")).title())
        emotion_cols[1].metric("Voice signal", str(result.get("voice_emotion", "unavailable")).title())
        emotion_cols[2].metric("Combined interpretation", str(result.get("overall_emotion", "unavailable")).replace("_", " ").title())
        if result.get("branch_comparison"):
            st.info(result["branch_comparison"])
        uncertainty_reasons = result.get("uncertainty_reasons") or []
        if uncertainty_reasons:
            st.caption("Uncertainty: " + "; ".join(str(reason) for reason in uncertainty_reasons))

        if support_review_enabled and insights:
            render_conversation_support_review(insights, result.get("language"))

        with st.expander("Language and code-switch details", expanded=False):
            st.caption("Language spans are transcript character ranges, not audio timestamps.")
            spans = result.get("language_spans") or []
            if spans:
                st.dataframe([
                    {
                        "Text": span.get("text", ""),
                        "Language": span.get("language", "und"),
                        "Script": span.get("script", "Other"),
                        "Character range": f"{span.get('char_start', 0)}–{span.get('char_end', 0)}",
                    }
                    for span in spans
                ], use_container_width=True, hide_index=True)
            else:
                st.caption("No language-bearing spans were detected.")

        with st.expander("Audio quality", expanded=False):
            quality = result.get("audio_quality") or {}
            if quality:
                q1, q2, q3 = st.columns(3)
                q1.metric("Duration", f"{quality.get('duration_seconds', 0):.1f} s")
                q2.metric("Peak level", f"{quality.get('peak_amplitude', 0):.3f}")
                q3.metric("Clipped samples", f"{100 * float(quality.get('clipped_sample_ratio', 0)):.2f}%")
                st.caption(
                    f"Near-silence sample share: {100 * float(quality.get('near_silence_sample_ratio', 0)):.1f}%. "
                    "Measurements only; no trimming, denoising or automatic gain change."
                )
                if quality.get("status") == "unusable":
                    st.error("The recording is effectively silent. Upload or record it again.")
                elif quality.get("flags"):
                    st.warning("Audio needs review: " + ", ".join(quality["flags"]))
            else:
                st.caption("Audio quality measurements are unavailable.")

        with st.expander("Technical diagnostics", expanded=False):
            st.caption(
                f"Model initialization: {result.get('model_init_time_sec', 0)} seconds. "
                f"Total processing: {result.get('processing_time_sec', 0)} seconds."
            )
            st.json({
                "stage_timings_sec": result.get("timings_sec", {}),
                "asr_model": result.get("asr_model"),
                "asr_provider": result.get("asr_provider"),
                "asr_quality_status": result.get("asr_quality_status"),
                "translator_provider": result.get("translator_provider"),
                "meaning_en_method": result.get("meaning_en_method"),
                "torch_runtime": result.get("torch_runtime"),
                "uncertainty_reasons": result.get("uncertainty_reasons"),
                "language_source": result.get("language_source"),
                "audio_quality": result.get("audio_quality"),
            })

        export_payload = {
            "product": "SpeechMind",
            "report_type": (
                "speech_analysis_with_support_review"
                if support_review_enabled else "speech_analysis"
            ),
            "analysis": result,
            "conversation_insights": insights,
            "support_review_status": (
                "pending_human_verification" if support_review_enabled else None
            ),
        }
        st.divider()
        st.download_button(
            "Download complete analysis (JSON)",
            data=json.dumps(export_payload, ensure_ascii=False, indent=2, default=str),
            file_name="speechmind-analysis.json",
            mime="application/json",
            key=f"speechmind_download_{audio_digest}",
        )
else:
    st.info("Add an audio recording above to begin speech analysis.")
    st.markdown("**How it works**")
    st.markdown(
        "1. Add a speech recording.\n"
        "2. SpeechMind transcribes it and identifies its language.\n"
        "3. Review the original transcript, English meaning where supported, and separate text and voice emotion signals.\n"
        "4. Treat model outputs as estimates and check them against the recording."
    )
