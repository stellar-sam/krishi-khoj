"""Krishi Khoj: farmers ask in their own language and get answers Kisan Call Centre experts already gave.
The ONLY AI model used: Param 2 Embedding (one API call per new query, see src/param_client.py)."""
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import streamlit as st
import search

st.set_page_config(page_title="Krishi Khoj · कृषि खोज", page_icon="🌾", layout="centered")
try:
    os.environ.setdefault("PARAM_API_KEY", st.secrets["PARAM_API_KEY"])
except Exception:
    pass

# Large, high-contrast, thumb-friendly UI for first-time smartphone users.
st.markdown("""<style>
html, body, [class*="css"], .stMarkdown p, .stTextInput input { font-size: 19px !important; }
.block-container { padding-top: 1.2rem; max-width: 760px; }
.stButton button { min-height: 3rem; font-size: 17px !important; border-radius: 14px; width: 100%; }
.stTextInput input { min-height: 3.4rem; border-radius: 14px; }
.card { border: 2px solid #d9e7d0; background: #f7fbf3; border-radius: 16px; padding: 16px 18px; margin: 10px 0; color: #1d2b17; }
.card.best { border-color: #3f8f2f; background: #eef8e8; }
.tag { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 15px; margin-right: 6px; background: #e3eedb; }
.small { font-size: 15px; color: #5a6b52; }
.help { background: #fff4e0; border: 2px solid #f0c27a; border-radius: 16px; padding: 14px 18px; color: #4a3410; }
.help a { font-size: 22px; font-weight: 700; color: #b35c00; text-decoration: none; }
@media (prefers-color-scheme: dark) {
  .card { background: #1d2a18; border-color: #3c5a30; color: #e8f2e2; } .card.best { background: #243a1c; }
  .tag { background: #2f4526; } .small { color: #b5c4ad; } .help { background: #3a2c14; color: #f6e6c8; }
}
</style>""", unsafe_allow_html=True)

T = {
    "hi": dict(sub="अपनी भाषा में सवाल पूछें। किसान कॉल सेंटर के विशेषज्ञों के 20,000 जवाबों में से सबसे मिलता-जुलता जवाब मिलेगा।",
               crop="🌱 फसल / पशु की समस्या", scheme="🏛️ सरकारी योजना / सब्सिडी",
               ask_crop="अपनी समस्या लिखें", ask_scheme="आपको किस चीज़ में मदद चाहिए?",
               ph_crop="जैसे: गेहूं की पत्तियां पीली हो रही हैं", ph_scheme="जैसे: ट्रैक्टर खरीदने के लिए मदद",
               btn="🔍 खोजें", try_="या इनमें से एक दबाएं:", state="📍 अपना राज्य चुनें (ज़रूरी नहीं)", all="सभी राज्य",
               best="✅ सबसे मिलता-जुलता जवाब", more="और जवाब देखें", farmer_q="किसान का सवाल था",
               strong="बहुत मिलता-जुलता", likely="मिलता-जुलता", weak="कम मिलता-जुलता",
               none="इसका पक्का जवाब नहीं मिला। कृपया किसान कॉल सेंटर पर मुफ़्त कॉल करें:",
               benefits="💰 क्या मिलेगा", elig="👤 कौन ले सकता है", apply="📝 आवेदन कैसे करें",
               err="अभी सेवा से जुड़ नहीं पा रहे। ऊपर दिए उदाहरण दबाकर देखें, या थोड़ी देर बाद कोशिश करें।",
               help="📞 किसान कॉल सेंटर (मुफ़्त, सुबह 6 से रात 10 बजे तक)",
               note="यह जवाब पिछले किसानों को विशेषज्ञों ने दिए थे। दवा डालने से पहले अपने कृषि अधिकारी से पुष्टि करें।",
               langs="हिंदी, English, Hinglish, मराठी, ಕನ್ನಡ, ગુજરાતી… किसी भी भाषा में लिखें"),
    "en": dict(sub="Ask in your own language. Get the closest answer from 20,000 replies by Kisan Call Centre experts.",
               crop="🌱 Crop / animal problem", scheme="🏛️ Government scheme / subsidy",
               ask_crop="Describe your problem", ask_scheme="What help do you need?",
               ph_crop="e.g. my wheat leaves are turning yellow", ph_scheme="e.g. help to buy a tractor",
               btn="🔍 Search", try_="Or tap one of these:", state="📍 Choose your state (optional)", all="All states",
               best="✅ Best matching answer", more="See more answers", farmer_q="A farmer asked",
               strong="Very close match", likely="Close match", weak="Weak match",
               none="No reliable answer found. Please call the Kisan Call Centre for free:",
               benefits="💰 What you get", elig="👤 Who can apply", apply="📝 How to apply",
               err="Can't reach the service right now. Tap an example above, or try again shortly.",
               help="📞 Kisan Call Centre (free, 6 am to 10 pm)",
               note="These answers were given by experts to earlier farmers. Check with your local agriculture officer before spraying.",
               langs="Type in any language: हिंदी, English, Hinglish, मराठी, ಕನ್ನಡ, ગુજરાતી…"),
}
# Examples are also in evaluation/queries.tsv, so their vectors ship in data/query_vectors.npz (demo works offline).
EX = {"crop": ["गेहूं की पत्तियां पीली पड़ रही हैं क्या करूं", "मिर्च की पत्तियां मुड़ रही हैं", "बैंगन में फल छेदक का उपचार",
               "भैंस दूध कम दे रही है", "how to control whitefly in cotton", "कापसावर गुलाबी बोंडअळी आली आहे"],
      "scheme": ["सोलर पंप पर सब्सिडी मिलती है क्या", "ड्रिप सिंचाई पर अनुदान", "किसान क्रेडिट कार्ड कैसे बनवाएं",
                 "छोटे किसान को पेंशन योजना", "loan for buying a tractor"]}
STRONG, LOW = 0.5, 0.35


@st.cache_resource
def load():
    return search.load_kcc(), search.load_schemes()


def clean(x, n=None):
    x = re.sub(r"\s+", " ", str(x or "").replace("\r", " ")).strip()
    x = re.sub(r"(\s*-\s*){2,}", " ", x)
    return x if n is None or len(x) <= n else x[:n].rsplit(" ", 1)[0] + "…"


def esc(x):
    return clean(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def match_tag(s, t):
    word, dot = (t["strong"], "🟢") if s >= STRONG else ((t["likely"], "🟡") if s >= LOW else (t["weak"], "🔴"))
    return f'<span class="tag">{dot} {word}</span>'


def helpline(t):
    st.markdown(f'<div class="help">{t["help"]}<br><a href="tel:18001801551">1800-180-1551</a></div>', unsafe_allow_html=True)


kcc, schemes = load()

top_l, top_r = st.columns([3, 2])
lang = top_r.radio("भाषा / Language", ["हिंदी", "English"], horizontal=True, label_visibility="collapsed", key="lang")
t = T["hi" if lang == "हिंदी" else "en"]
top_l.markdown("## 🌾 कृषि खोज · Krishi Khoj")
st.markdown(f'<p class="small">{t["sub"]}</p>', unsafe_allow_html=True)

mode = st.radio("mode", ["crop", "scheme"], format_func=lambda m: t[m], horizontal=True, label_visibility="collapsed", key="mode")
if st.session_state.get("_mode") != mode:  # switching mode clears the old question
    st.session_state["_mode"] = mode
    st.session_state["query"] = ""


def pick(q):
    st.session_state["query"] = q


st.text_input(t["ask_" + mode], key="query", placeholder=t["ph_" + mode], help=t["langs"])
st.button(t["btn"], type="primary")
st.markdown(f'<p class="small">{t["try_"]}</p>', unsafe_allow_html=True)
cols = st.columns(2)
for i, e in enumerate(EX[mode]):
    cols[i % 2].button(e, key=f"ex_{mode}_{i}", on_click=pick, args=(e,))

state = t["all"]
if mode == "crop":
    with st.expander(t["state"]):
        state = st.selectbox(t["state"], [t["all"]] + sorted(s.title() for s in kcc.df.StateName.dropna().unique()),
                             label_visibility="collapsed")

q = clean(st.session_state.get("query"))
if q:
    idx = kcc if mode == "crop" else schemes
    mask = None
    if mode == "crop" and state != t["all"]:
        mask = (kcc.df.StateName.str.title() == state).to_numpy()
    try:
        with st.spinner("…"):
            res = idx.search(q, k=5, mask=mask)
    except Exception:
        st.error(t["err"])
        res = []

    if res and res[0][1] < LOW:
        st.warning(t["none"])
        helpline(t)

    for rank, (i, s) in enumerate(res):
        r = idx.df.iloc[i]
        if rank == 1:
            more = st.expander(t["more"])
        box = st.container() if rank == 0 else more
        with box:
            if rank == 0:
                st.markdown(f"#### {t['best']}")
            if mode == "crop":
                box.markdown(
                    f'<div class="card{" best" if rank == 0 else ""}">{match_tag(s, t)}'
                    f'<span class="tag">🌱 {esc(r.Crop)}</span><span class="tag">📍 {esc(str(r.StateName).title())}</span>'
                    f'<p style="margin-top:10px">{esc(r.a)}</p>'
                    f'<p class="small">{t["farmer_q"]}: “{esc(r.q)}” · {r.year}</p></div>', unsafe_allow_html=True)
            else:
                lvl = "🇮🇳 Central" if r["Level"] == "Central" else "📍 " + esc(re.sub(r"[\[\]']", "", str(r["State"])))
                box.markdown(
                    f'<div class="card{" best" if rank == 0 else ""}">{match_tag(s, t)}<span class="tag">{lvl}</span>'
                    f'<h4 style="margin:8px 0 4px">{esc(r["Scheme Name"])}</h4>'
                    f'<p>{esc(clean(r["Details"], 320))}</p></div>', unsafe_allow_html=True)
                for lbl, col in (("benefits", "Benefits"), ("elig", "Eligibility Criteria"), ("apply", "Application Process")):
                    txt = clean(r[col])
                    if len(re.sub(r"[\W_]", "", txt)) <= 5:
                        continue
                    if rank == 0:  # Streamlit can't nest expanders, so only the top scheme gets them
                        with st.expander(t[lbl]):
                            st.write(clean(r[col], 1500))
                    else:
                        st.markdown(f"**{t[lbl]}:** {esc(clean(r[col], 200))}")
    if res and mode == "crop":
        st.caption(t["note"])

st.divider()
helpline(t)
st.caption("Krishi Khoj · Search only, no chatbot. Each new question = one Param 2 Embedding call (BharatGen). "
           "Data: Kisan Call Centre (data.gov.in), myScheme.gov.in.")
