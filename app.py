"""
SafePicks Pro — Flask Backend v4.0

New in v4:
  1. Historical results storage  — every prediction saved; actual scores
     recorded after each refresh; builds calibration dataset over time.
  2. H2H analysis                — derived from our own stored history;
     H2H record, avg goals, last-5 outcomes injected into each prediction.
  3. League home-advantage factor — computed from stored results per league;
     adjusts Poisson xG before computing markets.
  4. Recency weighting            — exponential decay (λ=0.85) over last-20
     stored results per team; recent form weighted more than older games.
  5. Smart market sorting         — value markets first, then by probability
     with a 95% ceiling (AH clutter suppressed).
  6. Dark mode toggle             — handled in index.html; backend unchanged.
"""

import os, json, math, logging, sqlite3, requests
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
from dotenv import load_dotenv
from flask import Flask, jsonify, request, render_template, abort
from flask_cors import CORS
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

load_dotenv()

# ── Config ─────────────────────────────────────────────────────────────────
BSD_API_KEY   = os.getenv("BSD_API_KEY",   "65b5fe9e962258b2f761fc7a3fdadf6429b6e4b1")
BSD_BASE_URL  = os.getenv("BSD_BASE_URL",  "https://sports.bzzoiro.com/api/")
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SECRET_KEY    = os.getenv("SECRET_KEY",    "dev-secret-change-in-prod")
PORT          = int(os.getenv("PORT", 5000))
DATA_DIR      = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH       = DATA_DIR / "safepicks.db"
PREDS_FILE    = DATA_DIR / "predictions.json"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("safepicks")

app = Flask(__name__)
app.secret_key = SECRET_KEY
CORS(app)

_cache = {"predictions": [], "last_fetched": None, "fetch_count": 0, "errors": []}


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE  — SQLite, three tables
# ══════════════════════════════════════════════════════════════════════════════

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY,   -- BSD event id
    event_date    TEXT,
    home_team     TEXT,
    away_team     TEXT,
    league        TEXT,
    country       TEXT,
    home_team_id  INTEGER,
    away_team_id  INTEGER,
    pred_home_win REAL,
    pred_draw     REAL,
    pred_away_win REAL,
    pred_over25   REAL,
    pred_btts     REAL,
    home_xg       REAL,
    away_xg       REAL,
    pred_score    TEXT,
    confidence    REAL,
    stored_at     TEXT
);

CREATE TABLE IF NOT EXISTS results (
    id            INTEGER PRIMARY KEY,   -- BSD event id
    event_date    TEXT,
    home_team     TEXT,
    away_team     TEXT,
    league        TEXT,
    country       TEXT,
    home_team_id  INTEGER,
    away_team_id  INTEGER,
    home_score    INTEGER,
    away_score    INTEGER,
    ht_home       INTEGER,
    ht_away       INTEGER,
    actual_home_xg REAL,
    actual_away_xg REAL,
    result        TEXT,                  -- 'H', 'D', 'A'
    total_goals   INTEGER,
    btts          INTEGER,               -- 1/0
    recorded_at   TEXT
);

CREATE TABLE IF NOT EXISTS league_stats (
    league        TEXT PRIMARY KEY,
    country       TEXT,
    home_win_pct  REAL DEFAULT 0.45,
    draw_pct      REAL DEFAULT 0.26,
    away_win_pct  REAL DEFAULT 0.29,
    avg_home_goals REAL DEFAULT 1.5,
    avg_away_goals REAL DEFAULT 1.1,
    home_advantage REAL DEFAULT 1.0,     -- multiplier applied to home xG
    total_games   INTEGER DEFAULT 0,
    updated_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_results_home  ON results(home_team_id);
CREATE INDEX IF NOT EXISTS idx_results_away  ON results(away_team_id);
CREATE INDEX IF NOT EXISTS idx_results_date  ON results(event_date);
CREATE INDEX IF NOT EXISTS idx_results_league ON results(league);
"""

@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db():
    with get_db() as db:
        db.executescript(SCHEMA)
    log.info("Database initialised.")


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS RECORDING
# ══════════════════════════════════════════════════════════════════════════════

def record_predictions(predictions):
    """
    Store every fetched prediction so we can later match actual scores.
    Uses INSERT OR IGNORE so we never overwrite existing rows.
    """
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        for p in predictions:
            e = p.get("event", {})
            try:
                db.execute("""
                    INSERT OR IGNORE INTO predictions
                    (id, event_date, home_team, away_team, league, country,
                     home_team_id, away_team_id,
                     pred_home_win, pred_draw, pred_away_win,
                     pred_over25, pred_btts, home_xg, away_xg,
                     pred_score, confidence, stored_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    e.get("id"),
                    e.get("event_date"),
                    e.get("home_team"),
                    e.get("away_team"),
                    (e.get("league") or {}).get("name"),
                    (e.get("league") or {}).get("country"),
                    (e.get("home_team_obj") or {}).get("id"),
                    (e.get("away_team_obj") or {}).get("id"),
                    p.get("prob_home_win"),
                    p.get("prob_draw"),
                    p.get("prob_away_win"),
                    p.get("prob_over_25"),
                    p.get("prob_btts_yes"),
                    p.get("expected_home_goals"),
                    p.get("expected_away_goals"),
                    p.get("most_likely_score"),
                    p.get("confidence"),
                    now,
                ))
            except Exception as ex:
                log.warning(f"record_predictions: {ex}")


def record_results(predictions):
    """
    For any prediction where the BSD API now has actual scores,
    write the result into the results table and update league stats.
    """
    now = datetime.now(timezone.utc).isoformat()
    new_results = []
    with get_db() as db:
        for p in predictions:
            e = p.get("event", {})
            hs = e.get("home_score")
            as_ = e.get("away_score")
            if hs is None or as_ is None:
                continue
            eid = e.get("id")
            # Skip if already recorded
            existing = db.execute("SELECT id FROM results WHERE id=?", (eid,)).fetchone()
            if existing:
                continue
            result = "H" if hs > as_ else ("A" if as_ > hs else "D")
            btts   = 1 if hs > 0 and as_ > 0 else 0
            try:
                db.execute("""
                    INSERT OR IGNORE INTO results
                    (id, event_date, home_team, away_team, league, country,
                     home_team_id, away_team_id,
                     home_score, away_score, ht_home, ht_away,
                     actual_home_xg, actual_away_xg,
                     result, total_goals, btts, recorded_at)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    eid,
                    e.get("event_date"),
                    e.get("home_team"),
                    e.get("away_team"),
                    (e.get("league") or {}).get("name"),
                    (e.get("league") or {}).get("country"),
                    (e.get("home_team_obj") or {}).get("id"),
                    (e.get("away_team_obj") or {}).get("id"),
                    hs, as_,
                    e.get("home_score_ht"),
                    e.get("away_score_ht"),
                    e.get("actual_home_xg"),
                    e.get("actual_away_xg"),
                    result,
                    hs + as_,
                    btts,
                    now,
                ))
                new_results.append({
                    "league": (e.get("league") or {}).get("name"),
                    "result": result,
                    "home_goals": hs,
                    "away_goals": as_,
                })
            except Exception as ex:
                log.warning(f"record_results: {ex}")

    if new_results:
        log.info(f"Recorded {len(new_results)} new results.")
        update_league_stats()


def update_league_stats():
    """
    Recompute league home-advantage factors and goal averages
    from all stored results. Called after new results are recorded.
    """
    now = datetime.now(timezone.utc).isoformat()
    with get_db() as db:
        leagues = db.execute("SELECT DISTINCT league, country FROM results WHERE league IS NOT NULL").fetchall()
        for row in leagues:
            lg = row["league"]
            rows = db.execute("""
                SELECT result, home_score, away_score
                FROM results WHERE league=? AND home_score IS NOT NULL
            """, (lg,)).fetchall()
            if len(rows) < 5:
                continue
            total   = len(rows)
            hw      = sum(1 for r in rows if r["result"] == "H") / total
            dw      = sum(1 for r in rows if r["result"] == "D") / total
            aw      = sum(1 for r in rows if r["result"] == "A") / total
            avg_hg  = sum(r["home_score"] for r in rows) / total
            avg_ag  = sum(r["away_score"] for r in rows) / total
            # Home advantage = ratio of actual home win% to "neutral" 33.3%
            # Capped between 0.85 and 1.30 to prevent extreme values
            ha      = min(max(hw / 0.333, 0.85), 1.30) if hw > 0 else 1.0
            db.execute("""
                INSERT INTO league_stats
                    (league, country, home_win_pct, draw_pct, away_win_pct,
                     avg_home_goals, avg_away_goals, home_advantage,
                     total_games, updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(league) DO UPDATE SET
                    home_win_pct=excluded.home_win_pct,
                    draw_pct=excluded.draw_pct,
                    away_win_pct=excluded.away_win_pct,
                    avg_home_goals=excluded.avg_home_goals,
                    avg_away_goals=excluded.avg_away_goals,
                    home_advantage=excluded.home_advantage,
                    total_games=excluded.total_games,
                    updated_at=excluded.updated_at
            """, (lg, row["country"], hw, dw, aw, avg_hg, avg_ag, ha, total, now))
    log.info("League stats updated.")


# ══════════════════════════════════════════════════════════════════════════════
# H2H & FORM  — derived from stored results history
# ══════════════════════════════════════════════════════════════════════════════

def get_h2h(home_team_id, away_team_id, limit=10):
    """
    Returns H2H record between two teams from stored results.
    home_team_id is always the current home side for perspective.
    """
    if not home_team_id or not away_team_id:
        return None
    with get_db() as db:
        rows = db.execute("""
            SELECT home_team, away_team, home_score, away_score,
                   result, event_date, home_team_id, away_team_id
            FROM results
            WHERE (home_team_id=? AND away_team_id=?)
               OR (home_team_id=? AND away_team_id=?)
            ORDER BY event_date DESC
            LIMIT ?
        """, (home_team_id, away_team_id,
              away_team_id, home_team_id, limit)).fetchall()

    if not rows:
        return None

    total = len(rows)
    # Normalise perspective: wins/draws/losses from current home team's view
    wins = draws = losses = 0
    goals_for = goals_against = 0
    meetings = []
    for r in rows:
        if r["home_team_id"] == home_team_id:
            # Normal direction
            outcome = r["result"]
            gf, ga = r["home_score"], r["away_score"]
        else:
            # Reversed: away became home in this stored game
            outcome = {"H": "A", "A": "H", "D": "D"}[r["result"]]
            gf, ga = r["away_score"], r["home_score"]
        if outcome == "H": wins += 1
        elif outcome == "D": draws += 1
        else: losses += 1
        goals_for     += gf
        goals_against += ga
        meetings.append({
            "date":  r["event_date"][:10] if r["event_date"] else "",
            "home":  r["home_team"],
            "away":  r["away_team"],
            "score": f"{r['home_score']}-{r['away_score']}",
            "result": outcome,
        })

    return {
        "total":   total,
        "wins":    wins,
        "draws":   draws,
        "losses":  losses,
        "avg_gf":  round(goals_for / total, 2),
        "avg_ga":  round(goals_against / total, 2),
        "meetings": meetings[:6],
        # H2H xG adjustment: if home team dominates H2H, nudge their xG up
        "home_h2h_factor": round(min(max((wins - losses) / total * 0.15 + 1.0, 0.85), 1.20), 3),
    }


def get_team_form(team_id, limit=15):
    """
    Returns recent form for a team using exponential decay weighting (λ=0.85).
    More recent games count more. Returns form stats and weighted xG.
    """
    if not team_id:
        return None
    with get_db() as db:
        rows = db.execute("""
            SELECT home_team_id, away_team_id,
                   home_score, away_score,
                   actual_home_xg, actual_away_xg,
                   result, event_date
            FROM results
            WHERE (home_team_id=? OR away_team_id=?)
              AND home_score IS NOT NULL
            ORDER BY event_date DESC
            LIMIT ?
        """, (team_id, team_id, limit)).fetchall()

    if not rows:
        return None

    LAMBDA = 0.85  # decay factor — 0.85^5 ≈ 44% weight for game played 5 ago
    w_pts = w_gf = w_ga = w_xgf = w_xga = total_w = 0.0
    form_str = []

    for i, r in enumerate(rows):
        weight = LAMBDA ** i          # most recent = weight 1.0
        is_home = r["home_team_id"] == team_id

        gf = r["home_score"]  if is_home else r["away_score"]
        ga = r["away_score"]  if is_home else r["home_score"]
        xgf = (r["actual_home_xg"] or 0) if is_home else (r["actual_away_xg"] or 0)
        xga = (r["actual_away_xg"] or 0) if is_home else (r["actual_home_xg"] or 0)

        if is_home:
            outcome = r["result"]
        else:
            outcome = {"H": "A", "A": "H", "D": "D"}[r["result"]]

        pts = 3 if outcome == "H" else (1 if outcome == "D" else 0)
        w_pts  += pts  * weight
        w_gf   += gf   * weight
        w_ga   += ga   * weight
        w_xgf  += xgf  * weight
        w_xga  += xga  * weight
        total_w += weight
        form_str.append(outcome)

    if total_w == 0:
        return None

    # Weighted averages
    avg_pts = w_pts  / total_w
    avg_gf  = w_gf   / total_w
    avg_ga  = w_ga   / total_w
    avg_xgf = w_xgf  / total_w
    avg_xga = w_xga  / total_w

    # Form factor: how good is weighted pts/game relative to league average (1.33 pts/game)
    LEAGUE_AVG_PTS = 1.33
    form_factor = min(max(avg_pts / LEAGUE_AVG_PTS, 0.70), 1.40)

    return {
        "games":       len(rows),
        "form":        form_str[:5],          # last 5 outcomes
        "avg_pts":     round(avg_pts, 2),
        "avg_gf":      round(avg_gf,  2),
        "avg_ga":      round(avg_ga,  2),
        "avg_xgf":     round(avg_xgf, 2),
        "avg_xga":     round(avg_xga, 2),
        "form_factor": round(form_factor, 3), # xG multiplier for predictions
    }


LEAGUE_META = {
    # ── UEFA ──────────────────────────────────────────────────────────────────
    "Premier League":           {"country": "England",      "flag": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "confederation": "UEFA"},
    "Championship":             {"country": "England",      "flag": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "confederation": "UEFA"},
    "League One":               {"country": "England",      "flag": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "confederation": "UEFA"},
    "League Two":               {"country": "England",      "flag": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "confederation": "UEFA"},
    "Bundesliga":               {"country": "Germany",      "flag": "🇩🇪", "confederation": "UEFA"},
    "2. Bundesliga":            {"country": "Germany",      "flag": "🇩🇪", "confederation": "UEFA"},
    "La Liga":                  {"country": "Spain",        "flag": "🇪🇸", "confederation": "UEFA"},
    "Liga F":                   {"country": "Spain",        "flag": "🇪🇸", "confederation": "UEFA"},
    "Segunda División":         {"country": "Spain",        "flag": "🇪🇸", "confederation": "UEFA"},
    "Serie A":                  {"country": "Italy",        "flag": "🇮🇹", "confederation": "UEFA"},
    "Serie B":                  {"country": "Italy",        "flag": "🇮🇹", "confederation": "UEFA"},
    "Ligue 1":                  {"country": "France",       "flag": "🇫🇷", "confederation": "UEFA"},
    "Ligue 2":                  {"country": "France",       "flag": "🇫🇷", "confederation": "UEFA"},
    "Eredivisie":               {"country": "Netherlands",  "flag": "🇳🇱", "confederation": "UEFA"},
    "Pro League":               {"country": "Belgium",      "flag": "🇧🇪", "confederation": "UEFA"},
    "Liga Portugal Betclic":    {"country": "Portugal",     "flag": "🇵🇹", "confederation": "UEFA"},
    "Primeira Liga":            {"country": "Portugal",     "flag": "🇵🇹", "confederation": "UEFA"},
    "Ekstraklasa":              {"country": "Poland",       "flag": "🇵🇱", "confederation": "UEFA"},
    "Trendyol Super Lig":       {"country": "Turkey",       "flag": "🇹🇷", "confederation": "UEFA"},
    "Parva Liga":               {"country": "Bulgaria",     "flag": "🇧🇬", "confederation": "UEFA"},
    "Scottish Premiership":     {"country": "Scotland",     "flag": "🏴󠁧󠁢󠁳󠁣󠁴󠁿", "confederation": "UEFA"},
    "Süper Lig":                {"country": "Turkey",       "flag": "🇹🇷", "confederation": "UEFA"},
    "Champions League":         {"country": "Europe",       "flag": "🇪🇺", "confederation": "UEFA", "continental": True},
    "UEFA Champions League":    {"country": "Europe",       "flag": "🇪🇺", "confederation": "UEFA", "continental": True},
    "Europa League":            {"country": "Europe",       "flag": "🇪🇺", "confederation": "UEFA", "continental": True},
    "UEFA Europa League":       {"country": "Europe",       "flag": "🇪🇺", "confederation": "UEFA", "continental": True},
    "UEFA Conference League":   {"country": "Europe",       "flag": "🇪🇺", "confederation": "UEFA", "continental": True},
    # ── CONMEBOL ──────────────────────────────────────────────────────────────
    "Brasileirão Serie A":      {"country": "Brazil",       "flag": "🇧🇷", "confederation": "CONMEBOL"},
    "Brasileirão Serie B":      {"country": "Brazil",       "flag": "🇧🇷", "confederation": "CONMEBOL"},
    "Liga Profesional":         {"country": "Argentina",    "flag": "🇦🇷", "confederation": "CONMEBOL"},
    "Copa Libertadores":        {"country": "South America","flag": "🌎", "confederation": "CONMEBOL", "continental": True},
    "Copa Sudamericana":        {"country": "South America","flag": "🌎", "confederation": "CONMEBOL", "continental": True},
    # ── CONCACAF ──────────────────────────────────────────────────────────────
    "Liga MX Clausura":         {"country": "Mexico",       "flag": "🇲🇽", "confederation": "CONCACAF"},
    "Liga MX Apertura":         {"country": "Mexico",       "flag": "🇲🇽", "confederation": "CONCACAF"},
    "MLS":                      {"country": "USA",          "flag": "🇺🇸", "confederation": "CONCACAF"},
    "CONCACAF Champions Cup":   {"country": "N. America",   "flag": "🌎", "confederation": "CONCACAF", "continental": True},
    # ── AFC ───────────────────────────────────────────────────────────────────
    "J1 League":                {"country": "Japan",        "flag": "🇯🇵", "confederation": "AFC"},
    "J2 League":                {"country": "Japan",        "flag": "🇯🇵", "confederation": "AFC"},
    "K League 1":               {"country": "South Korea",  "flag": "🇰🇷", "confederation": "AFC"},
    "K League 2":               {"country": "South Korea",  "flag": "🇰🇷", "confederation": "AFC"},
    "Saudi Pro League":         {"country": "Saudi Arabia", "flag": "🇸🇦", "confederation": "AFC"},
    "Chinese Super League":     {"country": "China",        "flag": "🇨🇳", "confederation": "AFC"},
    "AFC Champions League":     {"country": "Asia",         "flag": "🌏", "confederation": "AFC", "continental": True},
    # ── CAF ───────────────────────────────────────────────────────────────────
    "AFCON":                    {"country": "Africa",       "flag": "🌍", "confederation": "CAF", "continental": True},
    "CAF Champions League":     {"country": "Africa",       "flag": "🌍", "confederation": "CAF", "continental": True},
}

CONFEDERATION_COLORS = {
    "UEFA":     "#003399",
    "CONMEBOL": "#009b3a",
    "CONCACAF": "#c8102e",
    "AFC":      "#e40012",
    "CAF":      "#f4bc00",
}

def get_league_meta(league_name, country_from_api=None):
    """
    Return flag, country, confederation for a league.
    Falls back to API-provided country if not in LEAGUE_META.
    """
    meta = LEAGUE_META.get(league_name)
    if meta:
        return meta
    # Fallback: derive flag from API country
    country = country_from_api or "Unknown"
    COUNTRY_FLAGS = {
        "England": "🏴󠁧󠁢󠁥󠁮󠁧󠁿", "Germany": "🇩🇪", "Spain": "🇪🇸", "France": "🇫🇷",
        "Italy": "🇮🇹", "Portugal": "🇵🇹", "Netherlands": "🇳🇱", "Belgium": "🇧🇪",
        "Poland": "🇵🇱", "Turkey": "🇹🇷", "Bulgaria": "🇧🇬", "Scotland": "🏴󠁧󠁢󠁳󠁣󠁴󠁿",
        "Brazil": "🇧🇷", "Argentina": "🇦🇷", "Mexico": "🇲🇽", "USA": "🇺🇸",
        "Japan": "🇯🇵", "South Korea": "🇰🇷", "Saudi Arabia": "🇸🇦", "China": "🇨🇳",
    }
    flag = COUNTRY_FLAGS.get(country, "🌐")
    # Guess confederation from country
    uefa = {"England","Germany","Spain","France","Italy","Portugal","Netherlands",
            "Belgium","Poland","Turkey","Bulgaria","Scotland","Greece","Croatia",
            "Russia","Ukraine","Switzerland","Austria","Denmark","Sweden","Norway"}
    conmebol = {"Brazil","Argentina","Chile","Colombia","Uruguay","Peru","Ecuador","Paraguay"}
    afc = {"Japan","South Korea","Saudi Arabia","China","Iran","Australia","UAE","Qatar"}
    caf = {"Egypt","Morocco","Nigeria","Ghana","Senegal","Cameroon","South Africa"}
    concacaf = {"Mexico","USA","Canada","Costa Rica","Honduras","Panama"}
    if country in uefa:        conf = "UEFA"
    elif country in conmebol:  conf = "CONMEBOL"
    elif country in afc:       conf = "AFC"
    elif country in caf:       conf = "CAF"
    elif country in concacaf:  conf = "CONCACAF"
    else:                      conf = "OTHER"
    return {"country": country, "flag": flag, "confederation": conf, "continental": False}


def get_league_home_advantage(league_name):
    """
    Returns the stored home-advantage multiplier for a league.
    Defaults to 1.0 (neutral) until we have enough data.
    Known empirical defaults are seeded for major leagues.
    """
    EMPIRICAL_DEFAULTS = {
        "Premier League":        1.14,
        "Championship":          1.12,
        "Bundesliga":            1.10,
        "La Liga":               1.08,
        "Serie A":               1.09,
        "Ligue 1":               1.07,
        "Liga Portugal Betclic": 1.11,
        "Trendyol Super Lig":    1.13,
        "Ekstraklasa":           1.10,
        "J1 League":             1.08,
        "K League 1":            1.07,
        "Saudi Pro League":      1.12,
    }
    with get_db() as db:
        row = db.execute(
            "SELECT home_advantage, total_games FROM league_stats WHERE league=?",
            (league_name,)
        ).fetchone()
    # Use DB value only if we have enough games to trust it (≥20)
    if row and row["total_games"] >= 20:
        return row["home_advantage"]
    return EMPIRICAL_DEFAULTS.get(league_name, 1.08)


# ══════════════════════════════════════════════════════════════════════════════
# MATHS ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def _fact(n):
    r = 1
    for i in range(2, n + 1): r *= i
    return r

def _poisson(lam, k):
    if lam <= 0: return 1.0 if k == 0 else 0.0
    return (lam ** k * math.exp(-lam)) / _fact(k)

def _dc_tau(x, y, mu, nu, rho=-0.11):
    """Dixon-Coles correction for low-scoring outcomes."""
    if   x == 0 and y == 0: return max(0.0, 1 - mu * nu * rho)
    elif x == 0 and y == 1: return max(0.0, 1 + mu * rho)
    elif x == 1 and y == 0: return max(0.0, 1 + nu * rho)
    elif x == 1 and y == 1: return max(0.0, 1 - rho)
    return 1.0

def build_grid(hxg, axg, max_g=8, rho=-0.11):
    """Poisson + Dixon-Coles score grid, normalised to sum=1."""
    raw, total = {}, 0.0
    for h in range(max_g + 1):
        for a in range(max_g + 1):
            p = _poisson(hxg, h) * _poisson(axg, a) * _dc_tau(h, a, hxg, axg, rho)
            p = max(p, 0.0)
            raw[(h, a)] = p
            total += p
    return {k: v / total for k, v in raw.items()} if total > 0 else raw

def build_ht_grid(hxg, axg):
    return build_grid(hxg * 0.44, axg * 0.44, max_g=5, rho=-0.08)

def _ah_key(ball):
    if ball < 0:
        a = abs(ball)
        return f"m{int(a)}" if a == int(a) else f"m{int(a)}h5"
    else:
        return f"{int(ball)}" if ball == int(ball) else f"{int(ball)}h5"

def kelly_fraction(prob, odds, frac=0.25):
    if not odds or odds <= 1.0: return None
    b = odds - 1.0
    q = 1.0 - prob
    full = (b * prob - q) / b
    if full <= 0: return None
    return round(min(full * frac, 0.15), 4)

def value_edge(prob, odds):
    if not odds or odds <= 1.0: return None
    return round((prob - 1.0 / odds) * 100, 2)


# ══════════════════════════════════════════════════════════════════════════════
# ADJUSTED xG  — applies home advantage + form + H2H
# ══════════════════════════════════════════════════════════════════════════════

def adjusted_xg(pred, event, h2h, home_form, away_form, league_ha):
    """
    Take the model's raw xG and apply three adjustments:
      1. League home-advantage factor (from stored results or empirical default)
      2. Team recency form factor (exponential-decay weighted pts/game)
      3. H2H dominance factor (if one team consistently wins the fixture)
    Returns (adj_hxg, adj_axg, adjustment_log).
    """
    base_hxg = max(pred.get("expected_home_goals") or 0.0, 0.01)
    base_axg = max(pred.get("expected_away_goals") or 0.0, 0.01)

    adj_log = []

    # 1. League home advantage
    ha_factor = league_ha
    adj_hxg = base_hxg * ha_factor
    adj_log.append(f"Home advantage ({event.get('league',{}).get('name','?')}): ×{ha_factor:.3f}")

    # 2. Form factors
    if home_form and home_form.get("games", 0) >= 5:
        hff = home_form["form_factor"]
        adj_hxg *= hff
        adj_log.append(f"Home form factor: ×{hff:.3f} ({home_form['games']} games)")
    if away_form and away_form.get("games", 0) >= 5:
        aff = away_form["form_factor"]
        adj_axg = base_axg * aff
        adj_log.append(f"Away form factor: ×{aff:.3f} ({away_form['games']} games)")
    else:
        adj_axg = base_axg

    # 3. H2H factor
    if h2h and h2h.get("total", 0) >= 3:
        hh2h = h2h["home_h2h_factor"]
        adj_hxg *= hh2h
        adj_log.append(f"H2H factor: ×{hh2h:.3f} ({h2h['total']} meetings, {h2h['wins']}W-{h2h['draws']}D-{h2h['losses']}L)")

    # Clamp to reasonable range (don't let adjustments go wild)
    adj_hxg = min(max(adj_hxg, 0.10), 5.0)
    adj_axg = min(max(adj_axg, 0.10), 5.0)

    return round(adj_hxg, 3), round(adj_axg, 3), adj_log


# ══════════════════════════════════════════════════════════════════════════════
# MARKET COMPUTATION  (109 markets)
# ══════════════════════════════════════════════════════════════════════════════

def compute_all_markets(pred, event, adj_hxg, adj_axg):
    """
    Compute all markets using adjusted xG.
    Core 1X2/Goals/BTTS blended 60% CatBoost / 40% Poisson.
    """
    # CatBoost model probabilities
    m_hw   = (pred.get("prob_home_win",  0) or 0) / 100
    m_dw   = (pred.get("prob_draw",      0) or 0) / 100
    m_aw   = (pred.get("prob_away_win",  0) or 0) / 100
    m_o15  = (pred.get("prob_over_15",   0) or 0) / 100
    m_o25  = (pred.get("prob_over_25",   0) or 0) / 100
    m_o35  = (pred.get("prob_over_35",   0) or 0) / 100
    m_btts = (pred.get("prob_btts_yes",  0) or 0) / 100

    grid    = build_grid(adj_hxg, adj_axg)
    ht_grid = build_ht_grid(adj_hxg, adj_axg)

    def g(cond):  return sum(p for (h, a), p in grid.items()    if cond(h, a))
    def ht(cond): return sum(p for (h, a), p in ht_grid.items() if cond(h, a))

    p_hw   = g(lambda h, a: h > a)
    p_dw   = g(lambda h, a: h == a)
    p_aw   = g(lambda h, a: h < a)
    p_o15  = g(lambda h, a: h + a > 1)
    p_o25  = g(lambda h, a: h + a > 2)
    p_o35  = g(lambda h, a: h + a > 3)
    p_btts = g(lambda h, a: h > 0 and a > 0)

    W_M, W_P = 0.60, 0.40
    hw   = W_M * m_hw   + W_P * p_hw
    dw   = W_M * m_dw   + W_P * p_dw
    aw   = W_M * m_aw   + W_P * p_aw
    o15  = W_M * m_o15  + W_P * p_o15
    o25  = W_M * m_o25  + W_P * p_o25
    o35  = W_M * m_o35  + W_P * p_o35
    btts = W_M * m_btts + W_P * p_btts

    o05 = g(lambda h,a: h+a>0); o45=g(lambda h,a: h+a>4); o55=g(lambda h,a: h+a>5)
    u15=1-o15; u25=1-o25; u35=1-o35; u45=1-o45

    h_o05=g(lambda h,a: h>0); h_o15=g(lambda h,a: h>1); h_o25=g(lambda h,a: h>2)
    h_u05=1-h_o05; h_u15=1-h_o15; h_u25=1-h_o25
    a_o05=g(lambda h,a: a>0); a_o15=g(lambda h,a: a>1); a_o25=g(lambda h,a: a>2)
    a_u05=1-a_o05; a_u15=1-a_o15; a_u25=1-a_o25

    dc_1x=hw+dw; dc_x2=aw+dw; dc_12=hw+aw
    dnb_d=hw+aw if (hw+aw)>0 else 1.0
    dnb_h=hw/dnb_d; dnb_a=aw/dnb_d

    h_cs=g(lambda h,a: a==0); a_cs=g(lambda h,a: h==0)
    h_wtn=g(lambda h,a: h>a and a==0); a_wtn=g(lambda h,a: a>h and h==0)

    home_lead=1-_poisson(adj_hxg,0); away_lead=1-_poisson(adj_axg,0)
    any_lead=1-(_poisson(adj_hxg,0)*_poisson(adj_axg,0))

    exact={n:g(lambda h,a,n=n: h+a==n) for n in range(7)}
    exact[7]=g(lambda h,a: h+a>=7)
    odd_goals=g(lambda h,a: (h+a)%2==1); even_goals=g(lambda h,a: (h+a)%2==0)

    hw_btts=g(lambda h,a: h>a and h>0 and a>0)
    dw_btts=g(lambda h,a: h==a and h>0)
    aw_btts=g(lambda h,a: a>h and h>0 and a>0)
    hw_ng=g(lambda h,a: h>a and (h==0 or a==0))
    aw_ng=g(lambda h,a: a>h and (h==0 or a==0))

    hw_o25=g(lambda h,a: h>a and h+a>2); dw_o25=g(lambda h,a: h==a and h+a>2)
    aw_o25=g(lambda h,a: a>h and h+a>2); hw_u25=g(lambda h,a: h>a and h+a<3)
    dw_u25=g(lambda h,a: h==a and h+a<3); aw_u25=g(lambda h,a: a>h and h+a<3)

    wm={f"h{m}":g(lambda h,a,m=m: h-a==m) for m in range(1,4)}
    wm.update({f"a{m}":g(lambda h,a,m=m: a-h==m) for m in range(1,4)})
    wm["h3p"]=g(lambda h,a: h-a>=3); wm["a3p"]=g(lambda h,a: a-h>=3)

    ah={}
    for ball in [-2.5,-2.0,-1.5,-1.0,-0.5,0.0,0.5,1.0,1.5,2.0,2.5]:
        k=_ah_key(ball)
        ah[f"ah_h_{k}"]=g(lambda h,a,b=ball: (h-a)>b)
        ah[f"ah_a_{k}"]=g(lambda h,a,b=ball: (a-h)>b)

    ht_hw=ht(lambda h,a: h>a); ht_dw=ht(lambda h,a: h==a); ht_aw=ht(lambda h,a: h<a)
    ht_o05=ht(lambda h,a: h+a>0); ht_o15=ht(lambda h,a: h+a>1)
    ht_btts=ht(lambda h,a: h>0 and a>0)
    ht_dc1x=ht_hw+ht_dw; ht_dcx2=ht_aw+ht_dw; ht_dc12=ht_hw+ht_aw
    ht_hg=ht(lambda h,a: h>0); ht_ag=ht(lambda h,a: a>0)
    ht_hcs=ht(lambda h,a: a==0); ht_acs=ht(lambda h,a: h==0)

    ht_ft={}
    for hr,hp in [("H",ht_hw),("D",ht_dw),("A",ht_aw)]:
        for fr,fp in [("H",hw),("D",dw),("A",aw)]:
            ht_ft[f"{hr}{fr}"]=hp*fp

    e = event
    hn = e.get("home_team", "Home")
    an = e.get("away_team", "Away")

    def mkt(mid, label, prob, odds, is_rec, group):
        prob = min(max(float(prob), 0.0), 1.0)
        odds_val = odds if (odds and float(odds) > 1.0) else None
        edge = value_edge(prob, odds_val)
        kf   = kelly_fraction(prob, odds_val) if (edge and edge > 3.0) else None
        return {
            "id": mid, "label": label, "prob": round(prob*100, 2),
            "odds": odds_val, "is_rec": bool(is_rec),
            "edge": edge, "is_value": bool(edge and edge > 5.0),
            "kelly": kf, "group": group,
        }

    r_hw=pred.get("winner_recommend") and pred.get("favorite")=="H"
    r_aw=pred.get("winner_recommend") and pred.get("favorite")=="A"

    markets = [
        mkt("home_win",  "Home Win",        hw,   e.get("odds_home"),  r_hw,  "1X2"),
        mkt("draw",      "Draw",            dw,   e.get("odds_draw"),  False, "1X2"),
        mkt("away_win",  "Away Win",        aw,   e.get("odds_away"),  r_aw,  "1X2"),
        mkt("dc_1x",     "Double Chance 1X",dc_1x,None,               False, "Double Chance"),
        mkt("dc_x2",     "Double Chance X2",dc_x2,None,               False, "Double Chance"),
        mkt("dc_12",     "Double Chance 12",dc_12,e.get("odds_dc_12"),False, "Double Chance"),
        mkt("dnb_home",  "DNB — Home",      dnb_h,None,               False, "Draw No Bet"),
        mkt("dnb_away",  "DNB — Away",      dnb_a,None,               False, "Draw No Bet"),
        mkt("over_05",   "Over 0.5 Goals",  o05,  None,               False, "Goals Over/Under"),
        mkt("over_15",   "Over 1.5 Goals",  o15,  e.get("odds_over_15"),  pred.get("over_15_recommend"), "Goals Over/Under"),
        mkt("over_25",   "Over 2.5 Goals",  o25,  e.get("odds_over_25"),  pred.get("over_25_recommend"), "Goals Over/Under"),
        mkt("over_35",   "Over 3.5 Goals",  o35,  e.get("odds_over_35"),  pred.get("over_35_recommend"), "Goals Over/Under"),
        mkt("over_45",   "Over 4.5 Goals",  o45,  None,               False, "Goals Over/Under"),
        mkt("over_55",   "Over 5.5 Goals",  o55,  None,               False, "Goals Over/Under"),
        mkt("under_15",  "Under 1.5 Goals", u15,  e.get("odds_under_15"), False, "Goals Over/Under"),
        mkt("under_25",  "Under 2.5 Goals", u25,  e.get("odds_under_25"), False, "Goals Over/Under"),
        mkt("under_35",  "Under 3.5 Goals", u35,  e.get("odds_under_35"), False, "Goals Over/Under"),
        mkt("under_45",  "Under 4.5 Goals", u45,  None,               False, "Goals Over/Under"),
        mkt("btts_yes",  "BTTS — Yes",      btts, e.get("odds_btts_yes"), pred.get("btts_recommend"), "Both Teams to Score"),
        mkt("btts_no",   "BTTS — No",       1-btts,e.get("odds_btts_no"),False,"Both Teams to Score"),
        mkt("hw_btts",   "Home Win & BTTS",      hw_btts, None, False, "Result + BTTS"),
        mkt("dw_btts",   "Draw & BTTS",          dw_btts, None, False, "Result + BTTS"),
        mkt("aw_btts",   "Away Win & BTTS",      aw_btts, None, False, "Result + BTTS"),
        mkt("hw_ng",     "Home Win & No Goal",   hw_ng,   None, False, "Result + BTTS"),
        mkt("aw_ng",     "Away Win & No Goal",   aw_ng,   None, False, "Result + BTTS"),
        mkt("hw_o25",    "Home Win & Over 2.5",  hw_o25, None, False, "Result + Goals"),
        mkt("dw_o25",    "Draw & Over 2.5",      dw_o25, None, False, "Result + Goals"),
        mkt("aw_o25",    "Away Win & Over 2.5",  aw_o25, None, False, "Result + Goals"),
        mkt("hw_u25",    "Home Win & Under 2.5", hw_u25, None, False, "Result + Goals"),
        mkt("dw_u25",    "Draw & Under 2.5",     dw_u25, None, False, "Result + Goals"),
        mkt("aw_u25",    "Away Win & Under 2.5", aw_u25, None, False, "Result + Goals"),
        mkt("h_over_05", f"{hn} Over 0.5",  h_o05, None, False, "Home Team Goals"),
        mkt("h_over_15", f"{hn} Over 1.5",  h_o15, None, False, "Home Team Goals"),
        mkt("h_over_25", f"{hn} Over 2.5",  h_o25, None, False, "Home Team Goals"),
        mkt("h_under_05",f"{hn} Under 0.5", h_u05, None, False, "Home Team Goals"),
        mkt("h_under_15",f"{hn} Under 1.5", h_u15, None, False, "Home Team Goals"),
        mkt("h_under_25",f"{hn} Under 2.5", h_u25, None, False, "Home Team Goals"),
        mkt("a_over_05", f"{an} Over 0.5",  a_o05, None, False, "Away Team Goals"),
        mkt("a_over_15", f"{an} Over 1.5",  a_o15, None, False, "Away Team Goals"),
        mkt("a_over_25", f"{an} Over 2.5",  a_o25, None, False, "Away Team Goals"),
        mkt("a_under_05",f"{an} Under 0.5", a_u05, None, False, "Away Team Goals"),
        mkt("a_under_15",f"{an} Under 1.5", a_u15, None, False, "Away Team Goals"),
        mkt("a_under_25",f"{an} Under 2.5", a_u25, None, False, "Away Team Goals"),
        mkt("h_cs",   f"{hn} Clean Sheet",  h_cs,  None, False, "Clean Sheet"),
        mkt("a_cs",   f"{an} Clean Sheet",  a_cs,  None, False, "Clean Sheet"),
        mkt("h_wtn",  f"{hn} Win to Nil",   h_wtn, None, False, "Clean Sheet"),
        mkt("a_wtn",  f"{an} Win to Nil",   a_wtn, None, False, "Clean Sheet"),
        mkt("home_lead",f"{hn} to Lead Anytime",  home_lead, None, False, "Lead At Any Time"),
        mkt("away_lead",f"{an} to Lead Anytime",  away_lead, None, False, "Lead At Any Time"),
        mkt("any_lead", "Any Team to Lead by 1+", any_lead,  None, False, "Lead At Any Time"),
        mkt("exact_0",  "Exactly 0 Goals",  exact[0], None, False, "Exact Goals"),
        mkt("exact_1",  "Exactly 1 Goal",   exact[1], None, False, "Exact Goals"),
        mkt("exact_2",  "Exactly 2 Goals",  exact[2], None, False, "Exact Goals"),
        mkt("exact_3",  "Exactly 3 Goals",  exact[3], None, False, "Exact Goals"),
        mkt("exact_4",  "Exactly 4 Goals",  exact[4], None, False, "Exact Goals"),
        mkt("exact_5",  "Exactly 5 Goals",  exact[5], None, False, "Exact Goals"),
        mkt("exact_6p", "6+ Goals",         exact[7], None, False, "Exact Goals"),
        mkt("odd_goals",  "Odd Goals Total",  odd_goals,  None, False, "Odd/Even Goals"),
        mkt("even_goals", "Even Goals Total", even_goals, None, False, "Odd/Even Goals"),
        mkt("wm_h1",  f"{hn} Win by 1",  wm["h1"],  None, False, "Winning Margin"),
        mkt("wm_h2",  f"{hn} Win by 2",  wm["h2"],  None, False, "Winning Margin"),
        mkt("wm_h3p", f"{hn} Win by 3+", wm["h3p"], None, False, "Winning Margin"),
        mkt("wm_a1",  f"{an} Win by 1",  wm["a1"],  None, False, "Winning Margin"),
        mkt("wm_a2",  f"{an} Win by 2",  wm["a2"],  None, False, "Winning Margin"),
        mkt("wm_a3p", f"{an} Win by 3+", wm["a3p"], None, False, "Winning Margin"),
        mkt("ah_h_m25","Home -2.5 AH", ah.get("ah_h_m2h5",0),None,False,"Asian Handicap"),
        mkt("ah_h_m20","Home -2.0 AH", ah.get("ah_h_m2",  0),None,False,"Asian Handicap"),
        mkt("ah_h_m15","Home -1.5 AH", ah.get("ah_h_m1h5",0),None,False,"Asian Handicap"),
        mkt("ah_h_m10","Home -1.0 AH", ah.get("ah_h_m1",  0),None,False,"Asian Handicap"),
        mkt("ah_h_m05","Home -0.5 AH", ah.get("ah_h_m0h5",0),None,False,"Asian Handicap"),
        mkt("ah_h_0",  "Home 0 AH",    ah.get("ah_h_0",   0),None,False,"Asian Handicap"),
        mkt("ah_h_p05","Home +0.5 AH", ah.get("ah_h_0h5", 0),None,False,"Asian Handicap"),
        mkt("ah_h_p10","Home +1.0 AH", ah.get("ah_h_1",   0),None,False,"Asian Handicap"),
        mkt("ah_h_p15","Home +1.5 AH", ah.get("ah_h_1h5", 0),None,False,"Asian Handicap"),
        mkt("ah_h_p20","Home +2.0 AH", ah.get("ah_h_2",   0),None,False,"Asian Handicap"),
        mkt("ah_h_p25","Home +2.5 AH", ah.get("ah_h_2h5", 0),None,False,"Asian Handicap"),
        mkt("ah_a_m25","Away -2.5 AH", ah.get("ah_a_m2h5",0),None,False,"Asian Handicap"),
        mkt("ah_a_m20","Away -2.0 AH", ah.get("ah_a_m2",  0),None,False,"Asian Handicap"),
        mkt("ah_a_m15","Away -1.5 AH", ah.get("ah_a_m1h5",0),None,False,"Asian Handicap"),
        mkt("ah_a_m10","Away -1.0 AH", ah.get("ah_a_m1",  0),None,False,"Asian Handicap"),
        mkt("ah_a_m05","Away -0.5 AH", ah.get("ah_a_m0h5",0),None,False,"Asian Handicap"),
        mkt("ah_a_0",  "Away 0 AH",    ah.get("ah_a_0",   0),None,False,"Asian Handicap"),
        mkt("ah_a_p05","Away +0.5 AH", ah.get("ah_a_0h5", 0),None,False,"Asian Handicap"),
        mkt("ah_a_p10","Away +1.0 AH", ah.get("ah_a_1",   0),None,False,"Asian Handicap"),
        mkt("ah_a_p15","Away +1.5 AH", ah.get("ah_a_1h5", 0),None,False,"Asian Handicap"),
        mkt("ht_hw",   "HT Home Win",         ht_hw,   None, False, "1st Half"),
        mkt("ht_dw",   "HT Draw",             ht_dw,   None, False, "1st Half"),
        mkt("ht_aw",   "HT Away Win",         ht_aw,   None, False, "1st Half"),
        mkt("ht_dc1x", "HT Double Chance 1X", ht_dc1x, None, False, "1st Half"),
        mkt("ht_dcx2", "HT Double Chance X2", ht_dcx2, None, False, "1st Half"),
        mkt("ht_dc12", "HT Double Chance 12", ht_dc12, None, False, "1st Half"),
        mkt("ht_o05",  "HT Over 0.5",         ht_o05,  None, False, "1st Half"),
        mkt("ht_o15",  "HT Over 1.5",         ht_o15,  None, False, "1st Half"),
        mkt("ht_u05",  "HT Under 0.5",        1-ht_o05,None, False, "1st Half"),
        mkt("ht_u15",  "HT Under 1.5",        1-ht_o15,None, False, "1st Half"),
        mkt("ht_btts", "HT Both Teams Score",  ht_btts, None, False, "1st Half"),
        mkt("ht_hg",   f"HT {hn} to Score",   ht_hg,   None, False, "1st Half"),
        mkt("ht_ag",   f"HT {an} to Score",   ht_ag,   None, False, "1st Half"),
        mkt("ht_hcs",  f"HT {hn} Clean Sheet",ht_hcs,  None, False, "1st Half"),
        mkt("ht_acs",  f"HT {an} Clean Sheet",ht_acs,  None, False, "1st Half"),
        mkt("htft_hh","HT Home / FT Home", ht_ft.get("HH",0),None,False,"HT / FT"),
        mkt("htft_hd","HT Home / FT Draw", ht_ft.get("HD",0),None,False,"HT / FT"),
        mkt("htft_ha","HT Home / FT Away", ht_ft.get("HA",0),None,False,"HT / FT"),
        mkt("htft_dh","HT Draw / FT Home", ht_ft.get("DH",0),None,False,"HT / FT"),
        mkt("htft_dd","HT Draw / FT Draw", ht_ft.get("DD",0),None,False,"HT / FT"),
        mkt("htft_da","HT Draw / FT Away", ht_ft.get("DA",0),None,False,"HT / FT"),
        mkt("htft_ah","HT Away / FT Home", ht_ft.get("AH",0),None,False,"HT / FT"),
        mkt("htft_ad","HT Away / FT Draw", ht_ft.get("AD",0),None,False,"HT / FT"),
        mkt("htft_aa","HT Away / FT Away", ht_ft.get("AA",0),None,False,"HT / FT"),
    ]

    # ── SMART SORT ────────────────────────────────────────────────────────────
    AH_IDS   = {x["id"] for x in markets if x["group"] == "Asian Handicap"}
    TRIVIAL   = {"over_05", "any_lead"}

    def smart_sort_key(m):
        mid     = m["id"]
        prob    = m["prob"]
        has_odds = bool(m["odds"])
        is_ah   = mid in AH_IDS
        trivial = mid in TRIVIAL or prob >= 93.0

        if is_ah:                                         return (6, -prob)
        if trivial and not m["is_value"]:                 return (5, -prob)
        if m["is_value"] and m["kelly"] and has_odds:     return (0, -(m["edge"] or 0))
        if m["is_value"] and has_odds:                    return (1, -(m["edge"] or 0))
        if m["is_rec"]   and has_odds:                    return (2, -prob)
        if has_odds and 45.0 <= prob <= 88.0:             return (3, -prob)
        if has_odds:                                      return (4, -prob)
        return (5, -prob)

    return sorted(markets, key=smart_sort_key)


def top_scorelines(grid, n=12):
    return sorted(
        [{"score":f"{h}-{a}","prob":round(p*100,2),"h":h,"a":a,
          "result":"H" if h>a else ("A" if a>h else "D")}
         for (h,a),p in grid.items()],
        key=lambda x: -x["prob"]
    )[:n]


# ══════════════════════════════════════════════════════════════════════════════
# ENRICHMENT
# ══════════════════════════════════════════════════════════════════════════════

def enrich(pred):
    event   = pred.get("event", {})
    lg_obj  = event.get("league") or {}
    league  = lg_obj.get("name", "")
    country = lg_obj.get("country", "")
    htid    = (event.get("home_team_obj") or {}).get("id")
    atid    = (event.get("away_team_obj") or {}).get("id")

    # League metadata — flag, confederation, country
    pred["_league_meta"] = get_league_meta(league, country)

    # Contextual lookups
    h2h        = get_h2h(htid, atid)
    home_form  = get_team_form(htid)
    away_form  = get_team_form(atid)
    league_ha  = get_league_home_advantage(league)

    # Adjusted xG
    adj_hxg, adj_axg, adj_log = adjusted_xg(
        pred, event, h2h, home_form, away_form, league_ha
    )

    grid = build_grid(adj_hxg, adj_axg)

    pred["_adj_hxg"]      = adj_hxg
    pred["_adj_axg"]      = adj_axg
    pred["_adj_log"]      = adj_log
    pred["_league_ha"]    = league_ha
    pred["_h2h"]          = h2h
    pred["_home_form"]    = home_form
    pred["_away_form"]    = away_form
    pred["_markets"]      = compute_all_markets(pred, event, adj_hxg, adj_axg)
    pred["_scorelines"]   = top_scorelines(grid)
    pred["_total_xg"]     = round(adj_hxg + adj_axg, 3)
    pred["_xg_gap"]       = round(abs(adj_hxg - adj_axg), 3)

    pred["_value_markets"]= [m for m in pred["_markets"] if m["is_value"]]
    pred["_rec_markets"]  = [m for m in pred["_markets"] if m["is_rec"]]
    pred["_kelly_markets"]= [m for m in pred["_markets"] if m.get("kelly")]
    pred["_best_market"]  = pred["_markets"][0] if pred["_markets"] else None

    with_odds = [m for m in pred["_markets"] if m["odds"]]
    val_odds  = [m for m in with_odds if m["is_value"]]
    pred["_best_value_pick"] = (
        max(val_odds,  key=lambda m: m["prob"]) if val_odds else
        max(with_odds, key=lambda m: m["prob"]) if with_odds else
        pred["_best_market"]
    )

    inj = event.get("unavailable_players") or {}
    pred["_home_missing"]  = len(inj.get("home") or [])
    pred["_away_missing"]  = len(inj.get("away") or [])
    pred["_total_missing"] = pred["_home_missing"] + pred["_away_missing"]

    conf = pred.get("confidence") or 0
    pred["_safety"] = "HIGH" if conf >= 65 else ("MEDIUM" if conf >= 50 else "LOW")
    pred["_groups"] = list(dict.fromkeys(m["group"] for m in pred["_markets"]))

    return pred


# ══════════════════════════════════════════════════════════════════════════════
# FETCH
# ══════════════════════════════════════════════════════════════════════════════

def fetch_predictions():
    log.info("Fetching from BSD API…")
    headers = {"Authorization": f"Token {BSD_API_KEY}", "Content-Type": "application/json"}
    try:
        res = requests.get(f"{BSD_BASE_URL}predictions/", headers=headers, timeout=25)
        res.raise_for_status()
        raw = res.json().get("results", [])

        # Save predictions to DB before enrichment (raw data)
        record_predictions(raw)
        # Record any actual results that have come in
        record_results(raw)

        enriched = [enrich(p) for p in raw]
        _cache.update({
            "predictions":  enriched,
            "last_fetched": datetime.now(timezone.utc).isoformat(),
            "fetch_count":  _cache.get("fetch_count", 0) + 1,
            "errors":       [],
        })
        PREDS_FILE.write_text(
            json.dumps({"results": enriched, "fetched_at": _cache["last_fetched"]},
                       indent=2, default=str),
            encoding="utf-8",
        )
        log.info(f"Loaded {len(enriched)} predictions.")
        return enriched

    except Exception as exc:
        err = str(exc)
        log.error(f"BSD API error: {err}")
        _cache.setdefault("errors", []).append(
            {"time": datetime.now(timezone.utc).isoformat(), "error": err}
        )
        if PREDS_FILE.exists():
            log.info("Using disk cache.")
            saved = json.loads(PREDS_FILE.read_text(encoding="utf-8"))
            _cache["predictions"] = saved.get("results", [])
            _cache["last_fetched"] = saved.get("fetched_at", "cached")
        return _cache["predictions"]


# ══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index(): return render_template("index.html")


@app.route("/api/predictions")
def api_predictions():
    preds      = _cache["predictions"]
    league     = request.args.get("league",     "All")
    market     = request.args.get("market",     "All")
    safety     = request.args.get("safety",     "All")
    group      = request.args.get("group",      "All")
    min_conf   = float(request.args.get("min_conf", 0))
    sort_by    = request.args.get("sort",       "confidence")
    value_only = request.args.get("value_only", "0") == "1"

    def passes(p):
        e = p.get("event", {})
        if league != "All" and (e.get("league") or {}).get("name") != league: return False
        conf = p.get("confidence") or 0
        if conf < min_conf: return False
        if safety == "High"   and conf < 65: return False
        if safety == "Medium" and (conf < 50 or conf >= 65): return False
        if value_only and not p.get("_value_markets"): return False
        if group != "All" and group not in p.get("_groups", []): return False
        if market != "All":
            m = next((x for x in p.get("_markets", []) if x["id"] == market), None)
            if not m or m["prob"] < 55: return False
        return True

    filtered = [p for p in preds if passes(p)]

    def sort_key(p):
        if sort_by == "confidence": return -(p.get("confidence") or 0)
        if sort_by == "over25":     return -(p.get("prob_over_25") or 0)
        if sort_by == "btts":       return -(p.get("prob_btts_yes") or 0)
        if sort_by == "xg":         return -(p.get("_total_xg") or 0)
        if sort_by == "time":       return  (p.get("event", {}).get("event_date") or "")
        if sort_by == "value":
            vals = [m["edge"] for m in p.get("_value_markets", []) if m["edge"]]
            return -(max(vals) if vals else 0)
        return 0

    filtered.sort(key=sort_key)
    return jsonify({"results": filtered, "meta": {"total": len(filtered), "last_fetched": _cache["last_fetched"]}})


@app.route("/api/leagues")
def api_leagues():
    seen, out = set(), []
    for p in _cache["predictions"]:
        lg   = (p.get("event", {}).get("league") or {})
        name = lg.get("name", "")
        if not name or name in seen:
            continue
        seen.add(name)
        meta     = p.get("_league_meta") or get_league_meta(name, lg.get("country", ""))
        is_women = lg.get("is_women", False)
        out.append({
            "name":          name,
            "country":       meta["country"],
            "flag":          meta["flag"],
            "confederation": meta["confederation"],
            "continental":   meta.get("continental", False),
            "is_women":      is_women,
            "display":       f"{meta['flag']} {name} · {meta['country']}",
        })
    out.sort(key=lambda x: (0 if x["continental"] else 1, x["confederation"], x["country"], x["name"]))
    return jsonify([{
        "name": "All", "country": "", "flag": "🌐",
        "confederation": "All", "continental": False,
        "is_women": False, "display": "🌐 All Leagues",
    }] + out)

@app.route("/api/groups")
def api_groups():
    seen, out = set(), []
    for p in _cache["predictions"]:
        for g in p.get("_groups", []):
            if g not in seen: seen.add(g); out.append(g)
    return jsonify(["All"] + out)


@app.route("/api/stats")
def api_stats():
    preds = _cache["predictions"]
    confs = [p.get("confidence") or 0 for p in preds]
    with get_db() as db:
        total_results = db.execute("SELECT COUNT(*) as c FROM results").fetchone()["c"]
        total_stored  = db.execute("SELECT COUNT(*) as c FROM predictions").fetchone()["c"]
        league_rows   = db.execute("SELECT league, home_advantage, total_games FROM league_stats ORDER BY total_games DESC LIMIT 10").fetchall()
        league_stats  = [dict(r) for r in league_rows]
    return jsonify({
        "total":          len(preds),
        "high_conf":      sum(1 for c in confs if c >= 65),
        "value_bets":     sum(1 for p in preds if p.get("_value_markets")),
        "model_recs":     sum(1 for p in preds if p.get("_rec_markets")),
        "kelly_picks":    sum(1 for p in preds if p.get("_kelly_markets")),
        "avg_conf":       round(sum(confs)/len(confs), 1) if confs else 0,
        "last_fetched":   _cache["last_fetched"],
        "db_predictions": total_stored,
        "db_results":     total_results,
        "league_stats":   league_stats,
        "errors":         (_cache.get("errors") or [])[-3:],
    })


@app.route("/api/history")
def api_history():
    """Recent results + calibration stats — how accurate have our predictions been?"""
    with get_db() as db:
        recent = db.execute("""
            SELECT r.*, p.pred_home_win, p.pred_draw, p.pred_away_win,
                   p.pred_over25, p.pred_btts, p.pred_score, p.confidence
            FROM results r
            LEFT JOIN predictions p ON r.id = p.id
            ORDER BY r.event_date DESC LIMIT 100
        """).fetchall()

        # Calibration: when we said X%, how often did it actually happen?
        cal = db.execute("""
            SELECT
                CASE
                    WHEN pred_home_win >= 70 THEN 'home_win_70+'
                    WHEN pred_home_win >= 55 THEN 'home_win_55-70'
                    WHEN pred_over25 >= 65   THEN 'over25_65+'
                    WHEN pred_btts >= 60     THEN 'btts_60+'
                    ELSE 'other'
                END as bucket,
                COUNT(*) as total,
                SUM(CASE WHEN result='H' AND pred_home_win>=55 THEN 1
                         WHEN total_goals>2 AND pred_over25>=55 THEN 1
                         WHEN btts=1 AND pred_btts>=55 THEN 1
                         ELSE 0 END) as hits
            FROM results r
            LEFT JOIN predictions p ON r.id = p.id
            WHERE p.id IS NOT NULL
            GROUP BY bucket
        """).fetchall()

    return jsonify({
        "recent":      [dict(r) for r in recent],
        "calibration": [dict(r) for r in cal],
    })


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    results = fetch_predictions()
    return jsonify({"ok": True, "count": len(results), "fetched_at": _cache["last_fetched"]})


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    if not ANTHROPIC_KEY:
        return jsonify({"error": "ANTHROPIC_API_KEY not set on server."}), 503

    body    = request.get_json(silent=True) or {}
    pred_id = body.get("prediction_id")
    pred    = next((p for p in _cache["predictions"] if p.get("id") == pred_id), None)
    if not pred: abort(404)

    p, e   = pred, pred.get("event", {})
    inj    = e.get("unavailable_players") or {}
    hi     = ", ".join(f"{x['name']}({x['status']})" for x in (inj.get("home") or [])) or "None"
    ai_inj = ", ".join(f"{x['name']}({x['status']})" for x in (inj.get("away") or [])) or "None"
    hc     = e.get("home_coach") or {}
    ac     = e.get("away_coach") or {}
    h2h    = p.get("_h2h") or {}
    hform  = p.get("_home_form") or {}
    aform  = p.get("_away_form") or {}
    val_m  = p.get("_value_markets", [])
    kel_m  = p.get("_kelly_markets", [])
    top_s  = p.get("_scorelines", [])[:6]
    adj_log = p.get("_adj_log", [])

    # H2H summary
    h2h_str = "No H2H data yet (building history over time)"
    if h2h and h2h.get("total", 0) > 0:
        h2h_str = (f"{h2h['total']} meetings: {h2h['wins']}W {h2h['draws']}D {h2h['losses']}L | "
                   f"avg goals {h2h['avg_gf']}-{h2h['avg_ga']} | H2H factor: {h2h['home_h2h_factor']}")

    # Form summary
    def form_str(f, name):
        if not f: return f"{name}: No form data yet"
        return (f"{name}: {' '.join(f['form'][:5])} | "
                f"pts/game {f['avg_pts']:.2f} | xGF {f['avg_xgf']:.2f} xGA {f['avg_xga']:.2f} | "
                f"form_factor ×{f['form_factor']:.3f}")

    val_lines = "\n".join(
        f"• {m['label']}: {m['prob']:.1f}% vs implied {100/m['odds']:.1f}% | +{m['edge']:.1f}% edge | Kelly {(m['kelly'] or 0)*100:.1f}%"
        for m in val_m if m.get("odds")
    ) or "• None with bookmaker odds available"

    prompt = f"""You are a professional football betting analyst with access to a full statistical model.

MATCH: {e.get('home_team')} vs {e.get('away_team')}
COMPETITION: {(e.get('league') or {}).get('name')} · Round {e.get('round_number')} · {(e.get('event_date',''))[:10]}
VENUE: {(e.get('venue') or {}).get('name','N/A')}, {(e.get('venue') or {}).get('city','N/A')}

MODEL (CatBoost v{p.get('model_version','5.0')} + Dixon-Coles + Adjusted xG):
• Raw xG: {p.get('expected_home_goals',0):.2f}–{p.get('expected_away_goals',0):.2f}
• Adjusted xG: {p.get('_adj_hxg',0):.2f}–{p.get('_adj_axg',0):.2f}
• Adjustments: {' | '.join(adj_log) or 'None'}
• 1X2: {p.get('prob_home_win',0):.1f}% / {p.get('prob_draw',0):.1f}% / {p.get('prob_away_win',0):.1f}%
• Over 1.5: {p.get('prob_over_15',0):.1f}% | Over 2.5: {p.get('prob_over_25',0):.1f}% | BTTS: {p.get('prob_btts_yes',0):.1f}%
• Likely score: {p.get('most_likely_score')} | League home advantage: ×{p.get('_league_ha',1.0):.3f}

ODDS: 1X2 {e.get('odds_home')}/{e.get('odds_draw')}/{e.get('odds_away')} | O/U2.5 {e.get('odds_over_25')}/{e.get('odds_under_25')} | BTTS {e.get('odds_btts_yes')}/{e.get('odds_btts_no')}

H2H: {h2h_str}
FORM: {form_str(hform, e.get('home_team','Home'))}
FORM: {form_str(aform, e.get('away_team','Away'))}

TACTICS: {hc.get('name','?')} [{hc.get('preferred_formation','?')}] {hc.get('profile','?')} vs {ac.get('name','?')} [{ac.get('preferred_formation','?')}] {ac.get('profile','?')}
ABSENCES: {e.get('home_team')}: {hi} | {e.get('away_team')}: {ai_inj}

TOP SCORELINES: {', '.join(f"{s['score']}({s['prob']:.1f}%)" for s in top_s)}

VALUE BETS:
{val_lines}

KELLY PICKS: {', '.join(f"{m['label']} K:{(m['kelly'] or 0)*100:.1f}%" for m in kel_m[:4]) or 'None'}

Give this exact structure:

1. MATCH CONTEXT [2 sentences: league position, rivalry, stakes]
2. TACTICAL BREAKDOWN [2 sentences: formation clash, expected tempo]
3. MODEL READING [What do the adjusted xG and probability split tell us? Note any significant H2H or form adjustments]
4. INJURY IMPACT [Key absences and which markets they affect]
5. BEST BETS — exactly 3, ranked by conviction
▶ [Market] @[odds] — [sharp reason] [Kelly: X%]
▶ ...
▶ ...
6. SPECULATIVE BET [1 pick from HT/FT, exact score, or AH]
▶ [Market] — [reason]
7. CAUTION FLAGS [brief — only real red flags]
8. VERDICT
BEST PICK: [Market] @[odds] — [≤10 words]"""

    try:
        res = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": "claude-sonnet-4-20250514", "max_tokens": 1400,
                  "tools": [{"type": "web_search_20250305", "name": "web_search"}],
                  "messages": [{"role": "user", "content": prompt}]},
            timeout=90,
        )
        res.raise_for_status()
        data = res.json()
        text = "\n".join(c["text"] for c in data.get("content", []) if c.get("type") == "text")
        return jsonify({"analysis": text, "prediction_id": pred_id})
    except Exception as exc:
        log.error(f"Anthropic error: {exc}")
        return jsonify({"error": str(exc)}), 500


@app.route("/api/health")
def health():
    with get_db() as db:
        db_results = db.execute("SELECT COUNT(*) as c FROM results").fetchone()["c"]
    return jsonify({
        "status": "ok",
        "predictions": len(_cache["predictions"]),
        "db_results": db_results,
        "last_fetched": _cache["last_fetched"],
        "time": datetime.now(timezone.utc).isoformat(),
    })


# ══════════════════════════════════════════════════════════════════════════════
# SCHEDULER
# ══════════════════════════════════════════════════════════════════════════════

def start_scheduler():
    sched = BackgroundScheduler(timezone="UTC")
    for hour, minute, jid in [(6,0,"dawn"),(12,0,"midday"),(18,30,"evening")]:
        sched.add_job(fetch_predictions, CronTrigger(hour=hour, minute=minute),
                      id=jid, replace_existing=True, misfire_grace_time=300)
    sched.start()
    log.info("Scheduler: 06:00, 12:00, 18:30 UTC.")
    return sched


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    log.info("SafePicks Pro v4.0 starting…")
    init_db()
    fetch_predictions()
    start_scheduler()
    app.run(host="0.0.0.0", port=PORT, debug=False)
