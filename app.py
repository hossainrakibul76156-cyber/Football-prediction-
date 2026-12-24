import datetime
import math
import re
from urllib.parse import quote_plus
import requests
import streamlit as st

st.set_page_config(page_title="ফুটবল প্রেডিকশন (অল-ইন-ওয়ান)", page_icon="⚽", layout="centered")

API_BASE = "https://v3.football.api-sports.io"
SCORE_PATTERN = re.compile(r"(?<!\d)(\d{1,2})\s*[-:–]\s*(\d{1,2})(?!\d)")
DATE_PATTERN = re.compile(r"\b\d{1,2}[./-]\d{1,2}(?:[./-]\d{2,4})?\b|\b\d{1,2}:\d{2}\b")
NOISE_WORDS = {
    "ft", "aet", "pen", "ht", "live", "finished",
    "w", "d", "l", "win", "draw", "loss", "home", "away", "h2h",
}

TOP_LEAGUES = {
    "সব লিগ": None,
    "Premier League (England)": 39,
    "La Liga (Spain)": 140,
    "Serie A (Italy)": 135,
    "Bundesliga (Germany)": 78,
    "Ligue 1 (France)": 61,
    "UEFA Champions League": 2,
    "UEFA Europa League": 3,
}

PROMPT_LIBRARY = {
    "সাধারণ ম্যাচ ফলাফল সাজানো": (
        "নিচের ওয়েবপেজের এলোমেলো লেখা থেকে শুধু শেষ হওয়া ফুটবল ম্যাচগুলো বের করো।\n"
        "১. সবচেয়ে নতুন ম্যাচ সবার ওপরে ও পুরোনো ম্যাচ নিচে রাখো।\n"
        "২. তারিখ, সময়, FT বা অতিরিক্ত ব্যাখ্যা বাদ দাও।\n"
        "৩. প্রতিটি ম্যাচ আলাদা লাইনে এই ফরম্যাটে দাও: Home Team 2 - 1 Away Team\n\n"
        "লেখা:\n[এখানে পেস্ট করুন]"
    ),
    "Flashscore / AiScore H2H ও ফর্ম আলাদা করা": (
        "নিচের Flashscore বা AiScore-এর কপি করা লেখা থেকে ৩টি আলাদা তালিকা বানাও: "
        "Home Form, Away Form এবং H2H। প্রতিটি ম্যাচ নতুন থেকে পুরোনো ক্রমে "
        "`Team A 2 - 1 Team B` ফরম্যাটে দাও।\n\n"
        "লেখা:\n[এখানে পেস্ট করুন]"
    ),
}

for key in ("home_box", "away_box", "h2h_box", "cleaned_preview"):
    if key not in st.session_state:
        st.session_state[key] = ""


def strip_noise(text: str) -> str:
    text = DATE_PATTERN.sub(" ", text)
    text = re.sub(r"[|•·()\[\]]+", " ", text)
    words = [w for w in text.split() if w.lower() not in NOISE_WORDS]
    return " ".join(words).strip(" -–:,.")


def clean_raw_webpage_text(raw_text: str) -> list[str]:
    lines = [strip_noise(line) for line in raw_text.splitlines()]
    lines = [line for line in lines if line]
    cleaned, used = [], set()

    for i, line in enumerate(lines):
        if i in used:
            continue
        m = SCORE_PATTERN.search(line)
        if m:
            g1, g2 = int(m.group(1)), int(m.group(2))
            if g1 <= 15 and g2 <= 15:
                left = strip_noise(line[: m.start()])
                right = strip_noise(line[m.end() :])
                if left and right:
                    cleaned.append(f"{left} {g1} - {g2} {right}")
                    used.add(i)
                    continue
                if left:
                    cleaned.append(f"{left} {g1} - {g2}")
                    used.add(i)
                    continue

        if i + 3 < len(lines) and lines[i + 1].isdigit() and lines[i + 2].isdigit():
            g1, g2 = int(lines[i + 1]), int(lines[i + 2])
            if g1 <= 15 and g2 <= 15 and not lines[i].isdigit() and not lines[i + 3].isdigit():
                cleaned.append(f"{lines[i]} {g1} - {g2} {lines[i + 3]}")
                used.update({i, i + 1, i + 2, i + 3})
    return cleaned


def parse_manual(raw_text: str, team_name: str):
    gf, ga = [], []
    team_lower = team_name.strip().lower()
    for line in raw_text.splitlines():
        m = SCORE_PATTERN.search(line)
        if not m:
            continue
        g1, g2 = int(m.group(1)), int(m.group(2))
        if g1 > 15 or g2 > 15:
            continue
        if team_lower and team_lower in line[: m.start()].lower():
            gf.append(g1)
            ga.append(g2)
        elif team_lower and team_lower in line[m.end() :].lower():
            gf.append(g2)
            ga.append(g1)
        else:
            gf.append(g1)
            ga.append(g2)
    return gf, ga


def poisson_prob(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam**k) / math.factorial(k)


def dixon_coles_factor(h: int, a: int, lam_h: float, lam_a: float, rho: float = -0.06) -> float:
    if h == 0 and a == 0:
        return max(0.1, 1.0 - (lam_h * lam_a * rho))
    if h == 0 and a == 1:
        return max(0.1, 1.0 + (lam_h * rho))
    if h == 1 and a == 0:
        return max(0.1, 1.0 + (lam_a * rho))
    if h == 1 and a == 1:
        return max(0.1, 1.0 - rho)
    return 1.0


def weighted_mean(values, decay=0.85, prior_mean=1.35, prior_weight=1.5):
    num = prior_mean * prior_weight
    den = prior_weight
    for idx, val in enumerate(values):
        w = decay**idx
        num += val * w
        den += w
    return num / den


def predict_match(home_gf, home_ga, away_gf, away_ga, h2h_gf, h2h_ga, decay=0.85, h2h_weight=0.20, home_adv=1.10):
    league_avg = 1.35
    w_hgf = weighted_mean(home_gf, decay, league_avg)
    w_hga = weighted_mean(home_ga, decay, league_avg)
    w_agf = weighted_mean(away_gf, decay, league_avg)
    w_aga = weighted_mean(away_ga, decay, league_avg)

    form_h = ((w_hgf / league_avg) * (w_aga / league_avg)) * league_avg * home_adv
    form_a = ((w_agf / league_avg) * (w_hga / league_avg)) * league_avg

    if h2h_gf:
        h2h_h = weighted_mean(h2h_gf, 0.90, form_h, prior_weight=1.0)
        h2h_a = weighted_mean(h2h_ga, 0.90, form_a, prior_weight=1.0)
        home_xg = (1.0 - h2h_weight) * form_h + h2h_weight * h2h_h
        away_xg = (1.0 - h2h_weight) * form_a + h2h_weight * h2h_a
    else:
        home_xg, away_xg = form_h, form_a

    home_xg = max(0.20, min(home_xg, 4.50))
    away_xg = max(0.20, min(away_xg, 4.50))

    home_win = draw = away_win = over_25 = btts = 0.0
    scores = []
    for h in range(8):
        p_h = poisson_prob(h, home_xg)
        for a in range(8):
            p = p_h * poisson_prob(a, away_xg) * dixon_coles_factor(h, a, home_xg, away_xg)
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p
            if h + a >= 3:
                over_25 += p
            if h >= 1 and a >= 1:
                btts += p
            scores.append((f"{h} - {a}", p))

    total = home_win + draw + away_win
    scores.sort(key=lambda x: x[1], reverse=True)
    return {
        "home_xg": home_xg,
        "away_xg": away_xg,
        "home_win": (home_win / total) * 100,
        "draw": (draw / total) * 100,
        "away_win": (away_win / total) * 100,
        "over_25": (over_25 / total) * 100,
        "btts": (btts / total) * 100,
        "top_scores": [(s, (p / total) * 100) for s, p in scores[:5]],
    }


def render_prediction(home_name: str, away_name: str, res: dict):
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{home_name} জয়", f"{res['home_win']:.1f}%")
    m2.metric("ড্র", f"{res['draw']:.1f}%")
    m3.metric(f"{away_name} জয়", f"{res['away_win']:.1f}%")
    st.write(f"**সম্ভাব্য গড় গোল:** {home_name} `{res['home_xg']:.2f}` — `{res['away_xg']:.2f}` {away_name}")
    st.write(f"**Over 2.5 গোল:** `{res['over_25']:.1f}%` | **উভয় দলের গোল (BTTS):** `{res['btts']:.1f}%`")
    st.subheader("সবচেয়ে সম্ভাব্য ৫টি স্কোরলাইন")
    for score, prob in res["top_scores"]:
        st.write(f"- **{score}** : {prob:.1f}%")


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fixtures_by_date(date_str: str, api_key: str) -> list:
    r = requests.get(
        f"{API_BASE}/fixtures",
        headers={"x-apisports-key": api_key},
        params={"date": date_str},
        timeout=15,
    )
    r.raise_for_status()
    return r.json().get("response", [])


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_team_last(team_id: int, api_key: str, last: int = 10) -> list:
    r = requests.get(
        f"{API_BASE}/fixtures",
        headers={"x-apisports-key": api_key},
        params={"team": team_id, "last": last},
        timeout=15,
    )
    r.raise_for_status()
    return r.json().get("response", [])


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_h2h(home_id: int, away_id: int, api_key: str, last: int = 6) -> list:
    r = requests.get(
        f"{API_BASE}/fixtures/headtohead",
        headers={"x-apisports-key": api_key},
        params={"h2h": f"{home_id}-{away_id}", "last": last},
        timeout=15,
    )
    r.raise_for_status()
    return r.json().get("response", [])


def extract_goals(fixtures: list, team_id: int):
    gf, ga = [], []
    for fx in fixtures:
        goals = fx.get("goals", {})
        hg, ag = goals.get("home"), goals.get("away")
        if hg is None or ag is None:
            continue
        if fx["teams"]["home"]["id"] == team_id:
            gf.append(int(hg))
            ga.append(int(ag))
        else:
            gf.append(int(ag))
            ga.append(int(hg))
    return gf, ga


st.title("⚽ ফুটবল ম্যাচ প্রেডিকশন (অল-ইন-ওয়ান)")
api_key = st.secrets.get("APISPORTS_KEY", "") or st.text_input(
    "API-Sports ফ্রি কী (ঐচ্ছিক — দিলে আজকের ম্যাচ সরাসরি লোড হবে)",
    type="password",
)

with st.expander("মডেলের সূক্ষ্ম সেটিংস"):
    decay = st.slider("সাম্প্রতিক ম্যাচের গুরুত্ব (Decay)", 0.65, 1.00, 0.85, 0.01)
    h2h_weight = st.slider("H2H ম্যাচের প্রভাব", 0.00, 0.35, 0.20, 0.05)
    home_adv = st.slider("হোম অ্যাডভান্টেজ গুণিতক", 1.00, 1.25, 1.10, 0.01)

selected_home, selected_away = "Arsenal", "Chelsea"
home_id = away_id = None

if api_key:
    c_date, c_league = st.columns(2)
    match_date = c_date.date_input("ম্যাচের তারিখ", value=datetime.date.today())
    league_label = c_league.selectbox("লিগ ফিল্টার", list(TOP_LEAGUES.keys()))
    league_id = TOP_LEAGUES[league_label]

    try:
        all_fixtures = fetch_fixtures_by_date(match_date.isoformat(), api_key)
        filtered = (
            [f for f in all_fixtures if f["league"]["id"] == league_id]
            if league_id is not None
            else all_fixtures
        )
        if filtered:
            options = {
                f"{f['league']['name']} — {f['teams']['home']['name']} vs {f['teams']['away']['name']}": f
                for f in filtered
            }
            pick = st.selectbox("ম্যাচ নির্বাচন করুন (ক্যাশড)", list(options.keys()))
            fx = options[pick]
            selected_home = fx["teams"]["home"]["name"]
            selected_away = fx["teams"]["away"]["name"]
            home_id = fx["teams"]["home"]["id"]
            away_id = fx["teams"]["away"]["id"]
        else:
            st.info("নির্বাচিত লিগ বা তারিখে কোনো ম্যাচ পাওয়া যায়নি।")
    except Exception as exc:
        st.error(f"ম্যাচ তালিকা আনতে সমস্যা হয়েছে: {exc}")

search_q = quote_plus(f"{selected_home} vs {selected_away}")
b1, b2 = st.columns(2)
b1.link_button("Flashscore-এ খুঁজুন", f"https://www.flashscore.com/search/?q={search_q}", use_container_width=True)
b2.link_button("AiScore-এ খুঁজুন", f"https://www.aiscore.com/search?q={search_q}", use_container_width=True)

if api_key and home_id and away_id:
    if st.button("ফলাফল দেখুন (অটো ও ক্যাশড)", type="primary", use_container_width=True):
        with st.spinner("দুই দলের ফর্ম ও H2H আনা হচ্ছে..."):
            h_gf, h_ga = extract_goals(fetch_team_last(home_id, api_key), home_id)
            a_gf, a_ga = extract_goals(fetch_team_last(away_id, api_key), away_id)
            h2h_gf, h2h_ga = extract_goals(fetch_h2h(home_id, away_id, api_key), home_id)
        if len(h_gf) < 2 or len(a_gf) < 2:
            st.warning("পর্যাপ্ত সাম্প্রতিক ম্যাচ পাওয়া যায়নি; নিচের কপি-পেস্ট বক্স ব্যবহার করুন।")
        else:
            res = predict_match(h_gf, h_ga, a_gf, a_ga, h2h_gf, h2h_ga, decay, h2h_weight, home_adv)
            st.success(f"ব্যবহৃত ম্যাচ: {selected_home} ({len(h_gf)}টি), {selected_away} ({len(a_gf)}টি), H2H ({len(h2h_gf)}টি)।")
            render_prediction(selected_home, selected_away, res)

st.divider()
with st.expander("Flashscore / AiScore লেখা পরিষ্কার ও সাজানো প্রম্পট", expanded=not bool(api_key)):
    raw_dump = st.text_area("এলোমেলো কপি করা লেখা পেস্ট করুন", height=110)
    target = st.radio("কোন বক্সে পাঠাবেন?", ["হোম টিম", "অ্যাওয়ে টিম", "H2H"], horizontal=True)
    x1, x2 = st.columns(2)
    if x1.button("লেখা পরিষ্কার করুন", use_container_width=True):
        rows = clean_raw_webpage_text(raw_dump)
        st.session_state["cleaned_preview"] = "\n".join(rows) if rows else ""
        if not rows:
            st.warning("স্কোরলাইন শনাক্ত করা যায়নি; নিচের প্রম্পট ব্যবহার করুন।")
    if x2.button("নির্বাচিত বক্সে বসান", use_container_width=True):
        if st.session_state["cleaned_preview"].strip():
            box_map = {"হোম টিম": "home_box", "অ্যাওয়ে টিম": "away_box", "H2H": "h2h_box"}
            st.session_state[box_map[target]] = st.session_state["cleaned_preview"]
            st.success(f"'{target}' বক্সে বসানো হয়েছে।")
    st.text_area("সাজানো প্রিভিউ", key="cleaned_preview", height=90)

    prompt_choice = st.selectbox("সাজানো প্রম্পট বেছে নিন", list(PROMPT_LIBRARY.keys()))
    st.text_area("কপি করার প্রম্পট", value=PROMPT_LIBRARY[prompt_choice], height=130)

c1, c2 = st.columns(2)
h_name = c1.text_input("হোম টিমের নাম", value=selected_home)
a_name = c2.text_input("অ্যাওয়ে টিমের নাম", value=selected_away)
h_txt = c1.text_area("হোম টিমের ম্যাচ (নতুন → পুরোনো)", key="home_box", height=120)
a_txt = c2.text_area("অ্যাওয়ে টিমের ম্যাচ (নতুন → পুরোনো)", key="away_box", height=120)
h2h_txt = st.text_area("H2H ম্যাচ — ঐচ্ছিক (নতুন → পুরোনো)", key="h2h_box", height=80)

if st.button("পেস্ট করা ডেটায় ফলাফল দেখুন", use_container_width=True):
    h_gf, h_ga = parse_manual(h_txt, h_name)
    a_gf, a_ga = parse_manual(a_txt, a_name)
    h2h_gf, h2h_ga = parse_manual(h2h_txt, h_name)
    if len(h_gf) < 3 or len(a_gf) < 3:
        st.error("বাস্তবসম্মত হিসাবের জন্য প্রতি দলের অন্তত ৩টি ম্যাচের স্কোর দিন।")
    else:
        res = predict_match(h_gf, h_ga, a_gf, a_ga, h2h_gf, h2h_ga, decay, h2h_weight, home_adv)
        render_prediction(h_name, a_name, res)
