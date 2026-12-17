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

# Plain, quiet styling: one accent colour, thin borders, large readable text.
st.markdown("""<style>
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"] { display: none !important; }
.block-container { padding-top: 2.2rem !important; padding-bottom: 2rem; max-width: 680px; }
html, body, .stMarkdown p, .stTextInput input { font-size: 18px; }
h1.kk { font-size: 30px; font-weight: 700; margin: 0; color: #2f6b1f; }
p.sub { color: #6b6b6b; margin: 2px 0 18px; font-size: 16px; }
.stTextInput input { min-height: 3.2rem; border-radius: 10px; }
.stButton button { border-radius: 10px; min-height: 2.8rem; width: 100%; }
.stButton button[kind="secondary"] { font-size: 15px; color: #444; border-color: #e2e2e2; }
.card { border: 1px solid #e4e4e4; border-radius: 12px; padding: 14px 16px; margin: 10px 0; }
.card.best { border-color: #2f6b1f; border-width: 1.5px; }
.meta { font-size: 14px; color: #777; margin-top: 8px; }
.weak { font-size: 14px; color: #a15c00; }
.help { font-size: 15px; color: #555; text-align: center; margin-top: 8px; }
.help a { color: #2f6b1f; font-weight: 700; text-decoration: none; }
@media (prefers-color-scheme: dark) { h1.kk, .help a { color: #8fd17a; } .card { border-color: #3a3a3a; } .card.best { border-color: #8fd17a; } p.sub, .meta, .help { color: #aaa; } }
</style>""", unsafe_allow_html=True)

T = {
    "hi": dict(sub="खेती का कोई भी सवाल, अपनी भाषा में पूछें",
               crop="फसल / पशु", scheme="सरकारी योजना",
               ph_crop="अपनी समस्या लिखें, जैसे: गेहूं की पत्तियां पीली हो रही हैं", ph_scheme="किस चीज़ में मदद चाहिए? जैसे: ट्रैक्टर के लिए लोन",
               btn="खोजें", state="राज्य", all="सभी राज्य",
               best="विशेषज्ञ का जवाब", more="और जवाब", farmer_q="मिलता सवाल",
               weak="यह जवाब शायद पूरी तरह सही न हो",
               none="पक्का जवाब नहीं मिला। किसान कॉल सेंटर पर मुफ़्त कॉल करें: 1800-180-1551",
               benefits="क्या मिलेगा", elig="कौन ले सकता है", apply="आवेदन कैसे करें",
               err="अभी सेवा से जुड़ नहीं पा रहे। थोड़ी देर बाद कोशिश करें।",
               help="मदद चाहिए? किसान कॉल सेंटर (मुफ़्त)", note="दवा डालने से पहले अपने कृषि अधिकारी से पूछ लें।"),
    "en": dict(sub="Ask any farming question, in your own language",
               crop="Crop / animal", scheme="Government scheme",
               ph_crop="Describe your problem, e.g. wheat leaves turning yellow", ph_scheme="What help do you need? e.g. loan for a tractor",
               btn="Search", state="State", all="All states",
               best="Expert answer", more="More answers", farmer_q="Similar question",
               weak="This answer may not fully match",
               none="No reliable answer found. Call the Kisan Call Centre for free: 1800-180-1551",
               benefits="What you get", elig="Who can apply", apply="How to apply",
               err="Can't reach the service right now. Please try again shortly.",
               help="Need help? Kisan Call Centre (free)", note="Check with your local agriculture officer before spraying."),
}
# Examples are also in evaluation/queries.tsv, so their vectors ship in data/query_vectors.npz (demo works offline).
EX = {"crop": ["गेहूं की पत्तियां पीली पड़ रही हैं क्या करूं", "मिर्च की पत्तियां मुड़ रही हैं",
               "भैंस दूध कम दे रही है", "how to control whitefly in cotton"],
      "scheme": ["सोलर पंप पर सब्सिडी मिलती है क्या", "ड्रिप सिंचाई पर अनुदान",
                 "किसान क्रेडिट कार्ड कैसे बनवाएं", "loan for buying a tractor"]}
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


def pick(q):
    st.session_state["query"] = q


kcc, schemes = load()

head_l, head_r = st.columns([3, 2], vertical_alignment="center")
lang = head_r.segmented_control("Language", ["हिंदी", "English"], default="हिंदी", key="lang", label_visibility="collapsed") or "हिंदी"
t = T["hi" if lang == "हिंदी" else "en"]
head_l.markdown('<h1 class="kk">कृषि खोज</h1>', unsafe_allow_html=True)
st.markdown(f'<p class="sub">{t["sub"]}</p>', unsafe_allow_html=True)

mode = st.segmented_control("Mode", ["crop", "scheme"], format_func=lambda m: t[m], default="crop",
                            key="mode", label_visibility="collapsed") or "crop"
if st.session_state.get("_mode") != mode:  # switching mode clears the old question
    st.session_state["_mode"] = mode
    st.session_state["query"] = ""

c1, c2 = st.columns([5, 1], vertical_alignment="bottom")
c1.text_input("q", key="query", placeholder=t["ph_" + mode], label_visibility="collapsed")
c2.button(t["btn"], type="primary")

state = t["all"]
q = clean(st.session_state.get("query"))
if not q:
    cols = st.columns(2)
    for i, e in enumerate(EX[mode]):
        cols[i % 2].button(e, key=f"ex_{mode}_{i}", on_click=pick, args=(e,))
elif mode == "crop":
    states = [t["all"]] + sorted(x.title() for x in kcc.df.StateName.dropna().unique())
    state = st.selectbox(t["state"], states, key="state")

if q:
    idx = kcc if mode == "crop" else schemes
    mask = None
    if mode == "crop" and state != t["all"]:
        mask = (kcc.df.StateName.str.title() == state).to_numpy()
    try:
        with st.spinner(""):
            res = idx.search(q, k=4, mask=mask)
    except Exception:
        st.error(t["err"])
        res = []

    if res and res[0][1] < LOW:
        st.warning(t["none"])

    for rank, (i, s) in enumerate(res):
        r = idx.df.iloc[i]
        if rank == 1:
            more = st.expander(t["more"])
        box = st.container() if rank == 0 else more
        weak = f'<div class="weak">{t["weak"]}</div>' if LOW <= s < STRONG and rank == 0 else ""
        cls = "card best" if rank == 0 else "card"
        if mode == "crop":
            box.markdown(
                f'<div class="{cls}">{weak}<div>{esc(r.a)}</div>'
                f'<div class="meta">{t["farmer_q"]}: {esc(r.q)}<br>{esc(r.Crop)} · {esc(str(r.StateName).title())} · {r.year}</div></div>',
                unsafe_allow_html=True)
        else:
            where = "Central" if r["Level"] == "Central" else esc(re.sub(r"[\[\]']", "", str(r["State"])))
            box.markdown(
                f'<div class="{cls}">{weak}<b>{esc(r["Scheme Name"])}</b>'
                f'<div style="margin-top:6px">{esc(clean(r["Details"], 260))}</div><div class="meta">{where}</div></div>',
                unsafe_allow_html=True)
            if rank == 0:  # details only for the top scheme (Streamlit can't nest expanders)
                for lbl, col in (("benefits", "Benefits"), ("elig", "Eligibility Criteria"), ("apply", "Application Process")):
                    if len(re.sub(r"[\W_]", "", clean(r[col]))) > 5:
                        with st.expander(t[lbl]):
                            st.write(clean(r[col], 1500))
    if res and mode == "crop":
        st.caption(t["note"])

st.markdown(f'<div class="help">{t["help"]}: <a href="tel:18001801551">1800-180-1551</a></div>', unsafe_allow_html=True)
