import streamlit as st
import requests
import json
import time

# --- Setup Page Config ---
st.set_page_config(
    page_title="DocumentRAG AI Explorer",
    page_icon="🧠",
    layout="wide",
)

# --- Custom Styling for "WOW" Factor ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;600;700&display=swap');

    /* Global Typography */
    html, body, [class*="css"] {
        font-family: 'Space Grotesk', sans-serif;
    }

    /* Animated Background */
    .stApp {
        background: radial-gradient(circle at top right, #1e1b4b, #0f172a);
        background-attachment: fixed;
    }

    /* Keyframe Animations */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes glow {
        0% { box-shadow: 0 0 5px rgba(99, 102, 241, 0.2); }
        50% { box-shadow: 0 0 20px rgba(99, 102, 241, 0.4); }
        100% { box-shadow: 0 0 5px rgba(99, 102, 241, 0.2); }
    }

    @keyframes pulse {
        0% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.2); opacity: 0.7; }
        100% { transform: scale(1); opacity: 1; }
    }

    /* Fade-in for Chat Messages */
    .stChatMessage {
        animation: fadeInUp 0.5s ease-out forwards;
    }

    /* Glassmorphism Sidebar */
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.7) !important;
        backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Chat Input Styling */
    [data-testid="stChatInput"] {
        background: rgba(255, 255, 255, 0.03) !important;
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }

    [data-testid="stChatInput"] input {
        background-color: transparent !important;
        color: #fff !important;
    }

    /* Modern Chat Bubbles */
    .stChatMessage [data-testid="stMarkdownContainer"] p {
        background: rgba(255, 255, 255, 0.03);
        padding: 1.5rem;
        border-radius: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        font-size: 1.05rem;
        line-height: 1.6;
    }

    .stChatMessage:hover [data-testid="stMarkdownContainer"] p {
        background: rgba(255, 255, 255, 0.06);
        border-color: rgba(99, 102, 241, 0.5);
        transform: scale(1.01);
    }

    /* Titles with Animated Gradient */
    h1 {
        background: linear-gradient(90deg, #818cf8, #c084fc, #818cf8);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: textGradient 4s linear infinite;
        font-weight: 800 !important;
        letter-spacing: -1px;
    }

    @keyframes textGradient {
        to { background-position: 200% center; }
    }

    /* Status Pulse */
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 12px;
        box-shadow: 0 0 10px currentColor;
    }
    .status-online { 
        background-color: #10b981; 
        animation: pulse 2s infinite ease-in-out;
    }
    .status-offline { background-color: #ef4444; }

    /* Custom Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(0, 0, 0, 0.2);
    }
    ::-webkit-scrollbar-thumb {
        background: rgba(99, 102, 241, 0.3);
        border-radius: 10px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(99, 102, 241, 0.5);
    }

    /* Card Panels */
    .stAlert {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 16px !important;
        color: #fff !important;
    }
    
    /* Buttons */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
        color: white !important;
        border: none !important;
        padding: 0.6rem 1rem !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: 0.3s !important;
        box-shadow: 0 4px 6px -1px rgba(99, 102, 241, 0.2) !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 15px -3px rgba(99, 102, 241, 0.4) !important;
        filter: brightness(1.1);
    }

    /* Hide User/Assistant Icons for cleaner look */
    [data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
        display: none !important;
    }
    </style>
""", unsafe_allow_html=True)

# --- App Backend Config ---
API_URL = "http://localhost:8000"

# --- Initialization & Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar Content ---
with st.sidebar:
    st.title("⚙️ RAG Engine")
    
    # Backend Health Check
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        if health.get("status") == "healthy":
            st.markdown('<p><span class="status-indicator status-online"></span><b>Pipeline: Ready</b></p>', unsafe_allow_html=True)
        else:
            st.markdown('<p><span class="status-indicator status-offline"></span><b>Pipeline: Initializing</b></p>', unsafe_allow_html=True)
    except:
        st.markdown('<p><span class="status-indicator status-offline"></span><b>Backend: Offline</b></p>', unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("""
    ### Knowledge Sources
    The current RAG engine is indexed with:
    - 📚 **Lilian Weng's Agent Blog**
    - 🎞️ **Diffusion Video Surveys**
    
    *Note: The ReAct agent can also search Wikipedia and Arxiv if it needs extra context.*
    """)
    
    st.divider()

    if st.button("🗑️ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

# --- Main Interface ---
st.title("🧠 DocumentRAG Explorer")
st.caption("A multi-agentic RAG system powered by LangGraph, FAISS & OpenAI.")

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask me something about AI Agents or Video Diffusion..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call FastAPI Backend
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.markdown("🔍 *ReAct Agent is thinking...*")
        
        try:
            response = requests.post(
                f"{API_URL}/ask",
                json={"question": prompt},
                headers={"Content-Type": "application/json"}
            )
            
            if response.status_code == 200:
                answer = response.json().get("answer", "I couldn't generate an answer.")
                # We simulate typing for a better UX experience
                full_response = ""
                for chunk in answer.split():
                    full_response += chunk + " "
                    time.sleep(0.01)
                    message_placeholder.markdown(full_response + "▌")
                message_placeholder.markdown(full_response)
                
                # Add assistant response to history
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                error_msg = f"Error: {response.status_code} - {response.text}"
                message_placeholder.error(error_msg)
                
        except Exception as e:
            message_placeholder.error(f"❌ Failed to reach RAG Server: {e}")

# Footer
st.markdown("---")
st.caption("Senior AI Build Portfolio | Graph-based RAG v1.0")
