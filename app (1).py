
import streamlit as st
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime
from io import BytesIO # Required for in-memory PDF
import time # Import the time module for measuring transcription time

# Whisper for ASR (pinned version for stability)
import whisper

# For audio processing
from pydub import AudioSegment

# For secure temporary file handling
import tempfile

# ReportLab for PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor

# --- Streamlit Page Config (Dark Glassmorphism Theme) ---
st.set_page_config(
    page_title="CallPilot AI - Supervisor Decision Intelligence",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Dark Glassmorphism Theme
def inject_custom_css():
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

            :root {
                --primary-gradient-start: #3B82F6; /* Electric Blue */
                --primary-gradient-end: #06B6D4; /* Cyan */
                --accent-emerald: #10B981;
                --accent-orange: #F97316;
                --accent-red: #EF4444;
                --background-start: #0F172A; /* Dark Slate */
                --background-end: #1E293B;   /* Slightly lighter Slate */
                --card-background: rgba(45, 60, 80, 0.4); /* Darker, more opaque glass */
                --text-color: #E2E8F0;
                --secondary-text-color: #94A3B8;
                --border-color: rgba(71, 85, 105, 0.6);
                --shadow-color: rgba(0, 0, 0, 0.4);
                --glass-blur: blur(10px);
                --glass-border: 1px solid var(--border-color);
                --border-radius: 15px;
            }

            body {
                font-family: 'Poppins', sans-serif;
                color: var(--text-color);
                background: linear-gradient(135deg, var(--background-start), var(--background-end));
                background-attachment: fixed;
            }

            .stApp {
                background: transparent; /* Let body handle the background */
            }

            /* Main container styling for consistent padding */
            .main .block-container {
                padding-top: 2rem;
                padding-right: 2rem;
                padding-left: 2rem;
                padding-bottom: 2rem;
            }

            /* Streamlit header/footer removal */
            #MainMenu, footer, header {
                visibility: hidden;
                height: 0%;
                display: none;
            }

            /* Glassmorphism Cards */
            .glass-card {
                background: var(--card-background);
                border-radius: var(--border-radius);
                border: var(--glass-border);
                box-shadow: 0 8px 32px 0 var(--shadow-color);
                backdrop-filter: var(--glass-blur);
                -webkit-backdrop-filter: var(--glass-blur);
                padding: 1.5rem;
                margin-bottom: 1rem;
                transition: all 0.3s ease-in-out;
            }
            .glass-card:hover {
                transform: translateY(-5px) scale(1.01);
                box-shadow: 0 12px 40px 0 var(--shadow-color);
            }

            /* Titles and Headers */
            h1, h2, h3, h4, h5, h6 {
                color: var(--primary-gradient-start);
                font-weight: 600;
            }

            h1 {
                font-size: 2.5rem;
                text-align: center;
                background: -webkit-linear-gradient(45deg, var(--primary-gradient-start), var(--primary-gradient-end));
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin-bottom: 1.5rem;
            }

            /* Buttons */
            .stButton > button {
                background: linear-gradient(90deg, var(--primary-gradient-start), var(--primary-gradient-end));
                color: white;
                border: none;
                border-radius: 25px;
                padding: 0.75rem 1.5rem;
                font-weight: 600;
                transition: all 0.3s ease;
                box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
            }
            .stButton > button:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(0, 0, 0, 0.3);
                opacity: 0.9;
            }

            /* Text Input / Text Area */
            .stTextInput > div > div > input, .stTextArea > div > div > textarea {
                background-color: rgba(45, 60, 80, 0.6); /* Slightly more opaque for input clarity */
                border: 1px solid var(--border-color);
                border-radius: 10px;
                color: var(--text-color);
                padding: 0.75rem;
                transition: all 0.2s ease;
            }
            .stTextInput > div > div > input:focus, .stTextArea > div > div > textarea:focus {
                border-color: var(--primary-gradient-end);
                box-shadow: 0 0 0 0.1rem var(--primary-gradient-end);
            }

            /* Selectbox */
            .stSelectbox > div > div {
                background-color: rgba(45, 60, 80, 0.6);
                border: 1px solid var(--border-color);
                border-radius: 10px;
                color: var(--text-color);
            }
            .stSelectbox > div > div:focus-within {
                border-color: var(--primary-gradient-end);
                box-shadow: 0 0 0 0.1rem var(--primary-gradient-end);
            }

            /* Sidebar */
            .stSidebar > div:first-child {
                background: linear-gradient(180deg, var(--background-start), var(--background-end));
                border-right: var(--glass-border);
                box-shadow: 5px 0 15px var(--shadow-color);
            }

            /* Metric cards (st.metric) */
            [data-testid="stMetric"] {
                background: var(--card-background);
                border-radius: var(--border-radius);
                border: var(--glass-border);
                box-shadow: 0 4px 20px 0 var(--shadow-color);
                backdrop-filter: var(--glass-blur);
                -webkit-backdrop-filter: var(--glass-blur);
                padding: 1rem;
                margin-bottom: 1rem;
                text-align: center;
            }
            [data-testid="stMetric"] > div > div:first-child {
                color: var(--secondary-text-color);
                font-size: 0.9rem;
            }
            [data-testid="stMetric"] > div > div:nth-child(2) {
                font-size: 1.8rem;
                font-weight: 700;
                color: var(--primary-gradient-end);
            }

            /* Expander */
            .streamlit-expanderHeader {
                background-color: var(--card-background);
                border: var(--glass-border);
                border-radius: var(--border-radius);
                padding: 1rem;
                margin-bottom: 0.5rem;
                transition: all 0.2s ease;
            }
            .streamlit-expanderHeader:hover {
                background-color: rgba(45, 60, 80, 0.5);
            }
            .streamlit-expanderContent {
                background-color: rgba(45, 60, 80, 0.2); /* Lighter inside expander */
                border-left: 2px solid var(--primary-gradient-start);
                border-bottom-left-radius: var(--border-radius);
                border-bottom-right-radius: var(--border-radius);
                padding: 1rem;
                margin-top: -0.5rem;
                margin-left: 0.5rem; /* Indent content slightly */
                margin-right: 0.5rem;
            }

            /* Progress bar */
            .stProgress > div > div > div > div {
                background-color: var(--primary-gradient-end);
            }

            /* General purpose styling */
            p, li {
                color: var(--secondary-text-color);
            }

            /* Custom Logo/Branding */
            .logo-container {
                text-align: center;
                margin-bottom: 2rem;
                padding-top: 1rem;
            }
            .logo-text {
                font-size: 2rem;
                font-weight: 700;
                background: -webkit-linear-gradient(45deg, var(--primary-gradient-start), var(--primary-gradient-end));
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                margin: 0;
            }
            .logo-tagline {
                font-size: 0.9rem;
                color: var(--secondary-text-color);
                margin-top: -5px;
                opacity: 0.8;
            }

        </style>
        """,
        unsafe_allow_html=True
    )

# Inject CSS
inject_custom_css()

# --- Session State Initialization ---
# Persist all data across reruns for stability
if 'transcript' not in st.session_state: st.session_state.transcript = ""
if 'summary' not in st.session_state: st.session_state.summary = {}
if 'sentiment' not in st.session_state: st.session_state.sentiment = {}
if 'escalations' not in st.session_state: st.session_state.escalations = []
if 'recommendations' not in st.session_state: st.session_state.recommendations = []
if 'supervisor_decision' not in st.session_state: st.session_state.supervisor_decision = None
if 'supervisor_notes' not in st.session_state: st.session_state.supervisor_notes = ""
if 'report_generated' not in st.session_state: st.session_state.report_generated = False
if 'audio_info' not in st.session_state: st.session_state.audio_info = None
if 'dashboard_metrics' not in st.session_state:
    st.session_state.dashboard_metrics = {
        "total_calls": 0,
        "positive": 0,
        "negative": 0,
        "escalated": 0,
        "closed": 0,
        "refunded": 0,
        "resolution_rate": 0.0
    }
if 'call_history' not in st.session_state: st.session_state.call_history = [] # To store past call data for dashboard


# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("<div class='logo-container'><h1 class='logo-text'>📞 CallPilot AI</h1><p class='logo-tagline'>Decision Intelligence Platform</p></div>", unsafe_allow_html=True)

    st.markdown("### Navigation")
    page = st.radio(
        "",
        ["Dashboard", "Process New Call", "About"],
        index=0,
        key="navigation_radio"
    )

    st.markdown("---")
    st.markdown("**Developed for Mentor-Demo Readiness**")
    st.markdown("v1.0.0")

# --- Utility Functions (Will be expanded later) ---
@st.cache_resource
def load_whisper_model():
    # Load the Whisper model, 'tiny' is suitable for quick demos
    return whisper.load_model("tiny")

whisper_model = load_whisper_model()

def transcribe_audio(audio_path):
    start_time = time.time() # Start timer
    try:
        audio = whisper.load_audio(audio_path)
        audio_duration_seconds = len(audio) / 1000.0

        # Warn and truncate if audio is too long
        if audio_duration_seconds > 180: # 3 minutes
            st.warning(f"Audio file is {audio_duration_seconds:.2f} seconds long. For faster processing, only the first 180 seconds will be transcribed.")
            audio = audio[:180000] # Truncate to 180 seconds (180 * 1000 ms)

        # The `device` argument is handled automatically by Whisper if a GPU is available
        # fp16=False for CPU compatibility, and language="en" for English models
        result = whisper_model.transcribe(audio, fp16=False, language="en")
        transcription_text = result["text"]

        end_time = time.time() # End timer
        transcription_time = end_time - start_time
        st.info(f"Transcription completed in {transcription_time:.2f} seconds.")

        return transcription_text
    except Exception as e:
        # Specific error handling for transcription issues
        st.error(f"Transcription failed: {e}. Please ensure the audio file is clear and audible.")
        return None

def summarize_call(transcript):
    # Lightweight, rule-based summarization
    # In a real-world scenario, this would be an LLM call or more complex NLU.
    # For demo purposes, we'll extract keywords and phrase patterns.
    summary = {
        "customer_issue": "",
        "agent_actions": "",
        "resolution_status": "Pending",
        "follow_up_required": False
    }

    transcript_lower = transcript.lower()

    # Keywords for Customer Issue
    if "problem with order" in transcript_lower or "issue with my order" in transcript_lower:
        summary["customer_issue"] = "Order issue (e.g., wrong item, delayed delivery)"
    elif "cancel subscription" in transcript_lower or "end my service" in transcript_lower:
        summary["customer_issue"] = "Subscription cancellation request"
    elif "request a refund" in transcript_lower or "money back" in transcript_lower:
        summary["customer_issue"] = "Refund inquiry/request"
    elif "technical issue" in transcript_lower or "not working" in transcript_lower:
        summary["customer_issue"] = "Technical support request"
    elif "bill is incorrect" in transcript_lower or "overcharged" in transcript_lower:
        summary["customer_issue"] = "Billing dispute"
    else:
        summary["customer_issue"] = "General inquiry/unspecified issue"

    # Keywords for Agent Actions
    if "checked the account" in transcript_lower or "looked up your details" in transcript_lower:
        summary["agent_actions"] += "Account checked. "
    if "offered a solution" in transcript_lower or "provided a workaround" in transcript_lower:
        summary["agent_actions"] += "Solution offered. "
    if "processed refund" in transcript_lower or "refund initiated" in transcript_lower:
        summary["agent_actions"] += "Refund processed. "
        summary["resolution_status"] = "Refunded"
    if "escalated to supervisor" in transcript_lower or "transfer to a specialist" in transcript_lower:
        summary["agent_actions"] += "Escalated/Transferred. "
    if "created a ticket" in transcript_lower or "opened a case" in transcript_lower:
        summary["agent_actions"] += "Support ticket created. "
    if not summary["agent_actions"]:
        summary["agent_actions"] = "Standard assistance provided."
    summary["agent_actions"] = summary["agent_actions"].strip()

    # Keywords for Resolution Status
    if "issue resolved" in transcript_lower or "problem fixed" in transcript_lower:
        summary["resolution_status"] = "Resolved"
    elif "refund processed" in transcript_lower or "refund approved" in transcript_lower:
        summary["resolution_status"] = "Refunded"
    elif "case closed" in transcript_lower or "call concluded" in transcript_lower:
        if summary["resolution_status"] == "Pending": # Only if not already set by refund
            summary["resolution_status"] = "Closed"
    elif "will call you back" in transcript_lower or "we'll follow up" in transcript_lower:
        summary["resolution_status"] = "Follow-up Required"
        summary["follow_up_required"] = True

    # Keywords for Follow-up Required
    if "need to investigate" in transcript_lower or "requires further review" in transcript_lower or "get back to you" in transcript_lower:
        summary["follow_up_required"] = True

    return summary

def analyze_sentiment(transcript):
    # Lightweight, rule-based sentiment analysis
    # In a real-world scenario, this would be an LLM or dedicated NLP model.
    # For demo, we'll use keyword spotting.
    positive_keywords = ["great", "happy", "satisfied", "thank you", "excellent", "good", "resolve", "fixed"]
    negative_keywords = ["unhappy", "frustrated", "issue", "problem", "angry", "cancel", "disappointed", "bad", "poor", "wrong"]

    transcript_lower = transcript.lower()
    positive_score = sum(transcript_lower.count(k) for k in positive_keywords)
    negative_score = sum(transcript_lower.count(k) for k in negative_keywords)

    sentiment = {"label": "Neutral", "confidence": 0.5, "reason": "No strong sentiment detected."}

    if positive_score > negative_score * 1.5: # 1.5 factor for a slightly stronger positive bias
        sentiment["label"] = "Positive"
        sentiment["confidence"] = min(0.9, positive_score * 0.1 + 0.5) # Example confidence scoring
        sentiment["reason"] = f"Detected positive keywords: {', '.join([k for k in positive_lower if k in transcript_lower])}"
    elif negative_score > positive_score * 1.5: # 1.5 factor for a slightly stronger negative bias
        sentiment["label"] = "Negative"
        sentiment["confidence"] = min(0.9, negative_score * 0.1 + 0.5)
        sentiment["reason"] = f"Detected negative keywords: {', '.join([k for k in negative_keywords if k in transcript_lower])}"

    return sentiment

def detect_escalation_risks(transcript):
    # Lightweight, rule-based escalation risk detection
    # In a real-world setting, this would be more sophisticated (e.g., ML models).
    risks = []
    transcript_lower = transcript.lower()

    # Define risk keywords/phrases and their corresponding labels
    risk_patterns = {
        "Cancellation Request": ["cancel my service", "terminate my account", "end subscription"],
        "Refund Inquiry/Demand": ["want a refund", "demand my money back", "get my refund"],
        "Legal Threat": ["legal action", "consult my lawyer", "sue you"],
        "VIP Customer Complaint": ["i am a vip customer", "important customer", "long-time customer and this is unacceptable"],
        "High Priority Complaint": ["unacceptable service", "extremely upset", "this is urgent", "major problem"],
        "Supervisor Escalation Mention": ["speak to a manager", "talk to your supervisor", "escalate this"]
    }

    for label, keywords in risk_patterns.items():
        if any(keyword in transcript_lower for keyword in keywords):
            risks.append(label)

    return risks

def recommend_next_best_action(summary, sentiment, escalations):
    # Lightweight, rule-based Next Best Action Engine
    # In a real-world scenario, this would be a more complex decision engine or LLM.
    recommendations = []

    # Prioritize based on escalation risks
    if "Legal Threat" in escalations:
        recommendations.append("Consult Legal Department Immediately")
    if "VIP Customer Complaint" in escalations or "High Priority Complaint" in escalations:
        recommendations.append("Assign Senior Agent for Follow-up")
    if "Supervisor Escalation Mention" in escalations:
        recommendations.append("Direct Supervisor Intervention")

    # Based on summary and sentiment if no critical escalations
    if not recommendations:
        if summary.get("follow_up_required"):
            recommendations.append("Schedule Callback for Further Investigation")

        if summary.get("resolution_status") == "Refunded":
            recommendations.append("Monitor Customer Account for 30 Days")

        if sentiment.get("label") == "Negative" and not escalations:
            if summary.get("customer_issue") == "Order issue (e.g., wrong item, delayed delivery)":
                recommendations.append("Offer Expedited Shipping on Next Order")
            else:
                recommendations.append("Offer Compensation (e.g., discount, credit)")

        if sentiment.get("label") == "Positive" and not recommendations:
            recommendations.append("Send Customer Satisfaction Survey")
            recommendations.append("Close Case")

    if not recommendations:
        recommendations.append("Close Case - No Further Action Required")

    return list(set(recommendations)) # Remove duplicates

def update_dashboard_metrics(summary, sentiment, escalations, supervisor_decision):
    # Increment total calls
    st.session_state.dashboard_metrics["total_calls"] += 1

    # Update sentiment counts
    if sentiment['label'] == 'Positive':
        st.session_state.dashboard_metrics["positive"] += 1
    elif sentiment['label'] == 'Negative':
        st.session_state.dashboard_metrics["negative"] += 1

    # Update escalation count
    if escalations:
        st.session_state.dashboard_metrics["escalated"] += 1

    # Update resolution status counts based on supervisor's decision or AI summary
    if "Resolved" in supervisor_decision or "Closed" in supervisor_decision:
        st.session_state.dashboard_metrics["closed"] += 1
    if "Refund Processed" in supervisor_decision or summary.get("resolution_status") == "Refunded":
        st.session_state.dashboard_metrics["refunded"] += 1

    # Recalculate resolution rate (example logic)
    if st.session_state.dashboard_metrics["total_calls"] > 0:
        resolved_calls = st.session_state.dashboard_metrics["closed"]
        st.session_state.dashboard_metrics["resolution_rate"] = (resolved_calls / st.session_state.dashboard_metrics["total_calls"]) * 100
    else:
        st.session_state.dashboard_metrics["resolution_rate"] = 0.0

    # Store full call data for historical trends
    st.session_state.call_history.append({
        "timestamp": datetime.now().isoformat(),
        "sentiment_label": sentiment['label'],
        "escalation_risks": escalations,
        "supervisor_decision": supervisor_decision,
        "summary": summary,
        "transcript_length": len(st.session_state.transcript.split())
    })

def generate_pdf_report(audio_info, transcript, summary, sentiment, escalations, recommendations, supervisor_decision, supervisor_notes):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Custom Styles
    h1_style = styles['h1']
    h1_style.alignment = TA_CENTER
    h1_style.textColor = HexColor('#3B82F6')

    h2_style = styles['h2']
    h2_style.textColor = HexColor('#06B6D4')

    h3_style = styles['h3']
    h3_style.textColor = HexColor('#06B6D4')

    normal_style = styles['Normal']
    normal_style.fontSize = 10

    bold_style = ParagraphStyle('BoldNormal', parent=normal_style, fontName='Helvetica-Bold')
    alert_style = ParagraphStyle('Alert', parent=normal_style, textColor=HexColor('#EF4444'), fontName='Helvetica-Bold')
    info_style = ParagraphStyle('Info', parent=normal_style, textColor=HexColor('#F97316'), fontName='Helvetica-Bold')

    # Title
    story.append(Paragraph("CallPilot AI - Supervisor Decision Intelligence Report", h1_style))
    story.append(Paragraph(f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("<hr/>", normal_style))
    story.append(Spacer(1, 0.2 * inch))

    # Audio Information
    if audio_info:
        story.append(Paragraph("<h2>Audio Information</h2>", h2_style))
        story.append(Paragraph(f"<b>File Name:</b> {audio_info.get('name', 'N/A')}", bold_style))
        story.append(Paragraph(f"<b>Duration:</b> {audio_info.get('duration_seconds', 0):.2f} seconds", bold_style))
        story.append(Paragraph(f"<b>Sample Rate:</b> {audio_info.get('sample_rate', 'N/A')} Hz", bold_style))
        story.append(Spacer(1, 0.1 * inch))

    # Transcript
    story.append(Paragraph("<h2>Full Call Transcript</h2>", h2_style))
    story.append(Paragraph(transcript or "No transcript available.", normal_style))
    story.append(PageBreak())

    # AI-Powered Insights
    story.append(Paragraph("<h1>AI-Powered Insights</h1>", h1_style))
    story.append(Spacer(1, 0.2 * inch))

    # Call Summary
    story.append(Paragraph("<h3>Call Summary</h3>", h3_style))
    story.append(Paragraph(f"<b>Customer Issue:</b> {summary.get('customer_issue', 'N/A')}", bold_style))
    story.append(Paragraph(f"<b>Agent Actions:</b> {summary.get('agent_actions', 'N/A')}", bold_style))
    story.append(Paragraph(f"<b>Resolution Status:</b> {summary.get('resolution_status', 'N/A')}", bold_style))
    story.append(Paragraph(f"<b>Follow-up Required:</b> {'Yes' if summary.get('follow_up_required') else 'No'}", bold_style))
    story.append(Spacer(1, 0.2 * inch))

    # Sentiment Analysis
    story.append(Paragraph("<h3>Sentiment Analysis</h3>", h3_style))
    story.append(Paragraph(f"<b>Overall Sentiment:</b> {sentiment.get('label', 'N/A')}", bold_style))
    story.append(Paragraph(f"<b>Confidence:</b> {sentiment.get('confidence', 0):.2f}", bold_style))
    story.append(Paragraph(f"<b>Reason:</b> {sentiment.get('reason', 'N/A')}", normal_style))
    story.append(Spacer(1, 0.2 * inch))

    # Escalation Risks
    story.append(Paragraph("<h3>Escalation Risks Detected</h3>", h3_style))
    if escalations:
        for risk in escalations:
            story.append(Paragraph(f"• {risk}", alert_style))
    else:
        story.append(Paragraph("No immediate escalation risks detected.", normal_style))
    story.append(Spacer(1, 0.2 * inch))

    # Next Best Actions
    story.append(Paragraph("<h3>Next Best Actions Recommended</h3>", h3_style))
    if recommendations:
        for action in recommendations:
            story.append(Paragraph(f"• {action}", info_style))
    else:
        story.append(Paragraph("No specific actions recommended at this time.", normal_style))
    story.append(Spacer(1, 0.3 * inch))

    # Supervisor Decision
    story.append(Paragraph("<h1>Supervisor's Final Decision</h1>", h1_style))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph(f"<b>Decision:</b> {supervisor_decision or 'Not recorded'}", bold_style))
    story.append(Paragraph("<b>Notes:</b>", bold_style))
    story.append(Paragraph(supervisor_notes or "No additional notes.", normal_style))
    story.append(Spacer(1, 0.5 * inch))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# --- Main Content Area ---
st.title("📞 CallPilot AI - Supervisor Decision Intelligence")
st.markdown("**Empowering Supervisors with AI-driven Insights for Optimal Decision Making**")

# --- Page Logic ---
if page == "Dashboard":
    st.header("Dashboard")
    st.markdown("Welcome to your CallPilot AI Dashboard! Here you'll find an overview of call center performance and AI-driven insights.")

    # Placeholder for AI Modules Status
    st.markdown("### AI Modules Status")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown("<div class='glass-card' style='text-align: center;'><h4>🎙️ ASR</h4><p style='color:var(--accent-emerald);'>Active</p></div>", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='glass-card' style='text-align: center;'><h4>📝 Summary</h4><p style='color:var(--accent-emerald);'>Active</p></div>", unsafe_allow_html=True)
    with col3:
        st.markdown("<div class='glass-card' style='text-align: center;'><h4>😊 Sentiment</h4><p style='color:var(--accent-emerald);'>Active</p></div>", unsafe_allow_html=True)
    with col4:
        st.markdown("<div class='glass-card' style='text-align: center;'><h4>🚨 Escalation</h4><p style='color:var(--accent-emerald);'>Active</p></div>", unsafe_allow_html=True)
    with col5:
        st.markdown("<div class='glass-card' style='text-align: center;'><h4>🧠 Next Best Action</h4><p style='color:var(--accent-emerald);'>Active</p></div>", unsafe_allow_html=True)

    st.markdown("### Key Performance Indicators (KPIs)")
    metrics = st.session_state.dashboard_metrics
    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5, kpi_col6, kpi_col7 = st.columns(7)

    kpi_col1.metric("Total Calls", metrics["total_calls"])
    kpi_col2.metric("Positive", metrics["positive"])
    kpi_col3.metric("Negative", metrics["negative"])
    kpi_col4.metric("Escalated", metrics["escalated"])
    kpi_col5.metric("Closed", metrics["closed"])
    kpi_col6.metric("Refunded", metrics["refunded"])
    kpi_col7.metric("Resolution Rate", f"{metrics['resolution_rate']:.1f}%")

    st.markdown("### Call Trends & Insights")

    if st.session_state.call_history:
        df_history = pd.DataFrame(st.session_state.call_history)

        # Sentiment Distribution Pie Chart
        st.markdown("#### Sentiment Distribution")
        sentiment_counts = df_history['sentiment_label'].value_counts().reset_index()
        sentiment_counts.columns = ['Sentiment', 'Count']
        fig_sentiment = go.Figure(data=[go.Pie(labels=sentiment_counts['Sentiment'], values=sentiment_counts['Count'], hole=.3)])
        fig_sentiment.update_traces(hoverinfo='label+percent', textinfo='value', textfont_size=15,
                            marker=dict(colors=['#10B981', '#EF4444', '#06B6D4'], line=dict(color='#0F172A', width=2)))
        fig_sentiment.update_layout(title_text='Overall Call Sentiment Distribution', title_x=0.5, template='plotly_dark')
        st.plotly_chart(fig_sentiment, use_container_width=True)

        # Escalation Categories Bar Chart
        st.markdown("#### Escalation Categories")
        all_escalations = [item for sublist in df_history['escalation_risks'] for item in sublist]
        if all_escalations:
            escalation_counts = pd.Series(all_escalations).value_counts().reset_index()
            escalation_counts.columns = ['Risk', 'Count']
            fig_escalation = go.Figure(data=[go.Bar(x=escalation_counts['Risk'], y=escalation_counts['Count'], marker_color='#F97316')])
            fig_escalation.update_layout(title_text='Distribution of Escalation Risks', title_x=0.5, template='plotly_dark',
                                        xaxis_title='Escalation Risk Category', yaxis_title='Number of Occurrences')
            st.plotly_chart(fig_escalation, use_container_width=True)
        else:
            st.info("No escalation risks detected in recorded calls.")

        # Decision Trends Line Chart (Requires more data points over time)
        st.markdown("#### Supervisor Decision Trends")
        df_history['date'] = pd.to_datetime(df_history['timestamp']).dt.date
        decision_trends = df_history.groupby(['date', 'supervisor_decision']).size().unstack(fill_value=0)
        if not decision_trends.empty:
            fig_decisions = go.Figure()
            for col in decision_trends.columns:
                fig_decisions.add_trace(go.Scatter(x=decision_trends.index, y=decision_trends[col], mode='lines+markers', name=col))
            fig_decisions.update_layout(title_text='Supervisor Decision Trends Over Time', title_x=0.5, template='plotly_dark',
                                        xaxis_title='Date', yaxis_title='Number of Decisions', legend_title='Decision')
            st.plotly_chart(fig_decisions, use_container_width=True)
        else:
            st.info("No supervisor decisions recorded yet for trend analysis.")

    else:
        st.info("Process a call to see dashboard insights!")

elif page == "Process New Call":
    st.header("Process New Call")
    st.markdown("Upload an audio file (MP3, WAV, M4A) to analyze a new call and generate insights.")

    uploaded_file = st.file_uploader("Choose an audio file", type=["mp3", "wav", "m4a"])

    if uploaded_file is not None:
        audio_path = None  # Initialize audio_path outside try block for finally access
        try:
            # Use tempfile to handle audio, preventing issues with special characters in filenames
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(uploaded_file.name)[1] # Preserve original extension
            ) as tmp_file:
                tmp_file.write(uploaded_file.read())
                audio_path = tmp_file.name # This is the safe path for ffmpeg/Whisper

            st.audio(uploaded_file, format=uploaded_file.type, start_time=0)

            with st.spinner("Processing audio and transcribing..."):
                audio = AudioSegment.from_file(audio_path, format=uploaded_file.type.split('/')[-1])
                st.session_state.audio_info = {
                    "name": uploaded_file.name, # Use original name for display
                    "duration_seconds": len(audio) / 1000.0,
                    "channels": audio.channels,
                    "sample_rate": audio.frame_rate,
                    "frame_width": audio.frame_width
                }
                st.session_state.transcript = transcribe_audio(audio_path) # Use safe path for transcription

                if st.session_state.transcript:
                    st.success("Transcription complete!")
                    with st.expander("View Audio Information and Raw Transcript"): # Using expander for cleaner UI
                        if st.session_state.audio_info:
                            st.subheader("Audio Information:")
                            st.json(st.session_state.audio_info)
                        st.subheader("Transcript:")
                        st.write(st.session_state.transcript)

                    # Perform summarization
                    st.session_state.summary = summarize_call(st.session_state.transcript)

                    # Perform sentiment analysis
                    st.session_state.sentiment = analyze_sentiment(st.session_state.transcript)

                    # Perform escalation risk detection
                    st.session_state.escalations = detect_escalation_risks(st.session_state.transcript)

                    # Perform Next Best Action recommendation
                    st.session_state.recommendations = recommend_next_best_action(
                        st.session_state.summary,
                        st.session_state.sentiment,
                        st.session_state.escalations
                    )

                    # Display summary and sentiment in a structured way
                    st.markdown("### AI-Powered Insights")
                    col_summary, col_sentiment = st.columns(2)
                    with col_summary:
                        st.markdown("<div class='glass-card'><h4>📝 Call Summary</h4></div>", unsafe_allow_html=True)
                        if st.session_state.summary:
                            st.write(f"**Customer Issue:** {st.session_state.summary['customer_issue']}")
                            st.write(f"**Agent Actions:** {st.session_state.summary['agent_actions']}")
                            st.write(f"**Resolution Status:** {st.session_state.summary['resolution_status']}")
                            st.write(f"**Follow-up Required:** {'Yes' if st.session_state.summary['follow_up_required'] else 'No'}")
                    with col_sentiment:
                        st.markdown("<div classs='glass-card'><h4>😊 Sentiment Analysis</h4></div>", unsafe_allow_html=True)
                        if st.session_state.sentiment:
                            sentiment_label = st.session_state.sentiment['label']
                            sentiment_color = 'var(--accent-emerald)' if sentiment_label == 'Positive' else ('var(--accent-red)' if sentiment_label == 'Negative' else 'var(--primary-gradient-end)')
                            st.markdown(f"**Overall Sentiment:** <span style='color:{sentiment_color}; font-weight:600;'>{sentiment_label}</span>", unsafe_allow_html=True)
                            st.write(f"**Confidence:** {st.session_state.sentiment['confidence']:.2f}")
                            st.write(f"**Reason:** {st.session_state.sentiment['reason']}")

                    # Display escalation risks
                    if st.session_state.escalations:
                        st.markdown("<div class='glass-card' style='margin-top: 1rem;'><h4>🚨 Escalation Risks Detected!</h4></div>", unsafe_allow_html=True)
                        for risk in st.session_state.escalations:
                            st.error(f"**{risk}**")
                    else:
                        st.markdown("<div class='glass-card' style='margin-top: 1rem;'><h4>✅ No immediate Escalation Risks Detected.</h4></div>", unsafe_allow_html=True)

                    # Display Next Best Actions
                    st.markdown("<div class='glass-card' style='margin-top: 1rem;'><h4>🧠 Next Best Actions Recommended:</h4></div>", unsafe_allow_html=True)
                    if st.session_state.recommendations:
                        for action in st.session_state.recommendations:
                            st.info(f"- {action}")
                    else:
                        st.info("No specific actions recommended at this time.")

                    # --- Supervisor Decision Center ---
                    st.markdown("---<div class='glass-card' style='margin-top: 2rem;'><h3>👨‍⚖️ Supervisor Decision Center</h3></div>", unsafe_allow_html=True)
                    st.markdown("Review the AI-generated insights and make your final decision regarding this call.")

                    # Define possible decisions
                    decision_options = [
                        "Select a decision",
                        "Resolved - No Further Action",
                        "Resolved - Follow-up Required (Internal)",
                        "Resolved - Customer Follow-up Scheduled",
                        "Escalated to Tier 2 Support",
                        "Refund Processed - Case Closed",
                        "Compensation Offered - Case Closed",
                        "Legal Review Recommended",
                        "Training Opportunity Identified (Agent)",
                        "Product/Service Improvement Feedback",
                        "Other"
                    ]

                    selected_decision = st.selectbox(
                        "Final Supervisor Decision:",
                        options=decision_options,
                        index=0
                    )

                    supervisor_notes = st.text_area(
                        "Supervisor Notes:",
                        placeholder="Add any additional notes, context, or custom actions here...",
                        height=150,
                        value=st.session_state.supervisor_notes # Retain notes if reruns
                    )

                    if st.button("Submit Final Decision", key="submit_decision_button"):
                        if selected_decision == "Select a decision":
                            st.warning("Please select a valid decision before submitting.")
                        else:
                            st.session_state.supervisor_decision = selected_decision
                            st.session_state.supervisor_notes = supervisor_notes

                            # Update dashboard metrics and call history
                            update_dashboard_metrics(
                                st.session_state.summary,
                                st.session_state.sentiment,
                                st.session_state.escalations,
                                st.session_state.supervisor_decision
                            )

                            st.success(f"Decision '{selected_decision}' submitted successfully! Dashboard updated.")
                            st.info("You can now generate a PDF report based on this decision.")
                            st.balloons() # Visual feedback
                            # No rerun here to allow PDF download button to appear

                    # --- Report Generation ---
                    if st.session_state.supervisor_decision:
                        st.markdown("---<div class='glass-card' style='margin-top: 2rem;'><h3>📄 Generate Report</h3></div>", unsafe_allow_html=True)
                        st.markdown("Generate a comprehensive PDF report of this call's analysis and supervisor's decision.")

                        if st.button("Download PDF Report", key="download_pdf_button"):
                            with st.spinner("Generating PDF report..."):
                                try:
                                    pdf_output = generate_pdf_report(
                                        st.session_state.audio_info,
                                        st.session_state.transcript,
                                        st.session_state.summary,
                                        st.session_state.sentiment,
                                        st.session_state.escalations,
                                        st.session_state.recommendations,
                                        st.session_state.supervisor_decision,
                                        st.session_state.supervisor_notes
                                    )
                                    st.download_button(
                                        label="Click to Download Report",
                                        data=pdf_output,
                                        file_name=f"CallPilot_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                        mime="application/pdf",
                                        key="final_download_button"
                                    )
                                    st.session_state.report_generated = True
                                except Exception as e:
                                    st.error(f"Error generating PDF: {e}")

                else:
                    st.error("Could not generate transcript. Please try another file.")

        except Exception as e:
            st.error(f"Error processing audio file: Unable to process this audio file. Please upload a valid MP3, WAV, or M4A file. Details: {e}")
        finally:
            # Clean up the temporary file if it was created
            if audio_path and os.path.exists(audio_path):
                os.remove(audio_path)

elif page == "About":
    st.header("About CallPilot AI")
    st.markdown("**CallPilot AI** is an advanced Supervisor Decision Intelligence Platform designed to empower call center supervisors with real-time, AI-driven insights from customer interactions. By leveraging cutting-edge speech-to-text, summarization, sentiment analysis, and escalation detection, CallPilot AI helps supervisors make optimal decisions, improve agent performance, and enhance customer satisfaction.")
    st.markdown("This application is built using Streamlit for the frontend, Python for backend logic, Whisper for ASR, and ReportLab for professional report generation, all deployed on Google Colab.")
