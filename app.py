"""Krishi Khoj: farmers ask in their own language, we find answers that Kisan Call Centre experts already gave.
The ONLY AI model used: Param 2 Embedding (one API call per new query, see src/param_client.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np, streamlit as st
import search

st.set_page_config(page_title="Krishi Khoj · कृषि खोज", page_icon="🌾", layout="centered")
try:
    os.environ.setdefault("PARAM_API_KEY", st.secrets["PARAM_API_KEY"])
except Exception:
    pass

LOW = 0.35  # below this cosine score we warn that the match may be weak

@st.cache_resource
def load():
    return search.load_kcc(), search.load_schemes()

kcc, schemes = load()

st.title("🌾 Krishi Khoj · कृषि खोज")
st.caption("अपनी भाषा में सवाल पूछिए — किसान कॉल सेंटर के विशेषज्ञों के 20,000 जवाबों और 1,075 सरकारी योजनाओं में से खोजें।  \n"
           "Ask in Hindi, Hinglish, English or another Indian language. Powered only by **Param 2 Embedding**.")

tab1, tab2 = st.tabs(["🧑‍🌾 सवाल पूछें · Ask", "🏛️ योजनाएं · Schemes"])

EX_ASK = ["गेहूं की पत्तियां पीली पड़ रही हैं क्या करूं", "मिर्च की पत्तियां मुड़ रही हैं", "धान में तना छेदक कीट का इलाज",
          "how to control whitefly in cotton", "ਕਣਕ ਵਿੱਚ ਨਦੀਨਾਂ ਦੀ ਰੋਕਥਾਮ", "भैंस दूध कम दे रही है"]
EX_SCH = ["सोलर पंप पर सब्सिडी", "ड्रिप सिंचाई पर अनुदान", "loan for buying a tractor", "छोटे किसान को पेंशन योजना"]


def examples(lst, key):
    cols = st.columns(3)
    for i, e in enumerate(lst):
        if cols[i % 3].button(e, key=f"{key}{i}", use_container_width=True):
            st.session_state[key] = e


def conf(score):
    return "🟢 strong match" if score >= 0.5 else ("🟡 likely match" if score >= LOW else "🔴 weak match")


with tab1:
    examples(EX_ASK, "q1")
    q = st.text_input("आपका सवाल · Your question", key="q1", placeholder="जैसे: सरसों में माहू कीट लग गया है")
    states = ["All / सभी"] + sorted(kcc.df.StateName.dropna().unique().tolist())
    stt = st.selectbox("राज्य · State (optional)", states)
    if q:
        mask = None if stt.startswith("All") else (kcc.df.StateName == stt).to_numpy()
        try:
            res = kcc.search(q, k=5, mask=mask)
        except Exception as e:
            st.error(f"Could not reach Param 2 Embedding API: {e}"); res = []
        if res and res[0][1] < LOW:
            st.warning("इस सवाल से मिलता-जुलता जवाब कम है। कृपया 1800-180-1551 (किसान कॉल सेंटर) पर कॉल करें। · No close match; call KCC 1800-180-1551.")
        for rank, (i, s) in enumerate(res, 1):
            r = kcc.df.iloc[i]
            with st.container(border=True):
                st.markdown(f"**{rank}. {r.q}**  \n{conf(s)} · score {s:.2f} · {r.Crop} · {str(r.StateName).title()} · {r.year}")
                st.markdown(f"**विशेषज्ञ का जवाब · Expert answer:** {r.a}")

with tab2:
    examples(EX_SCH, "q2")
    q2 = st.text_input("आपको किस चीज़ में मदद चाहिए? · What help do you need?", key="q2")
    if q2:
        try:
            res = schemes.search(q2, k=5)
        except Exception as e:
            st.error(f"Could not reach Param 2 Embedding API: {e}"); res = []
        for rank, (i, s) in enumerate(res, 1):
            r = schemes.df.iloc[i]
            with st.container(border=True):
                st.markdown(f"**{rank}. {r['Scheme Name']}**  \n{conf(s)} · score {s:.2f} · {r['Level']} · {r['State']}")
                st.write(str(r["Details"])[:500] + "…")
                with st.expander("लाभ और पात्रता · Benefits & eligibility"):
                    st.markdown(f"**Benefits:** {r['Benefits']}\n\n**Eligibility:** {r['Eligibility Criteria']}\n\n**How to apply:** {r['Application Process']}")

st.divider()
st.caption("Retrieval only: no chatbot, no translation model. Each query = one Param 2 Embedding API call; documents were embedded once in advance. "
           "Data: Kisan Call Centre transcripts (data.gov.in via Hugging Face), myScheme.gov.in.")
