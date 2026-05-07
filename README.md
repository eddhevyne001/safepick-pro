# SafePicks Pro ⚽

AI-powered football betting intelligence. Flask backend + HTML frontend.  
Pulls live predictions from BSD API · Auto-refreshes daily · Full market analysis · Anthropic AI deep-dive.

---

## Project Structure

```
safepicks/
├── app.py                ← Flask server (all routes + scheduler)
├── templates/
│   └── index.html        ← Full frontend dashboard
├── data/                 ← Auto-created; stores predictions.json backup
├── requirements.txt
├── Procfile              ← For Railway/Heroku
├── railway.toml          ← Railway config
├── runtime.txt           ← Python version
├── .env.example          ← Copy to .env and fill in keys
└── .gitignore
```

---

## Local Setup (Run on Your Machine)

### 1. Clone / download the project
```bash
cd safepicks
```

### 2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set environment variables
```bash
cp .env.example .env
# Open .env and fill in:
#   BSD_API_KEY=65b5fe9e962258b2f761fc7a3fdadf6429b6e4b1
#   ANTHROPIC_API_KEY=sk-ant-...   ← from console.anthropic.com
#   SECRET_KEY=any-random-string
```

### 5. Run
```bash
python app.py
```

Open **http://localhost:5000** in your browser. That's it.

---

## Deploy to Railway (Free Tier Works)

### Step 1 — Create a GitHub repo
```bash
git init
git add .
git commit -m "SafePicks Pro initial commit"
git remote add origin https://github.com/YOUR_USERNAME/safepicks.git
git push -u origin main
```

### Step 2 — Deploy on Railway
1. Go to **https://railway.app** → New Project → Deploy from GitHub repo
2. Select your `safepicks` repo
3. Railway auto-detects Python and runs the Procfile

### Step 3 — Set environment variables on Railway
In your Railway project → **Variables** tab, add:
```
BSD_API_KEY       = 65b5fe9e962258b2f761fc7a3fdadf6429b6e4b1
ANTHROPIC_API_KEY = sk-ant-your-key-here
SECRET_KEY        = pick-any-random-string
```

### Step 4 — Done
Railway gives you a public URL like `https://safepicks-production.up.railway.app`

---

## Deploy to Heroku (Alternative)

```bash
heroku create your-app-name
heroku config:set BSD_API_KEY=65b5fe9e962258b2f761fc7a3fdadf6429b6e4b1
heroku config:set ANTHROPIC_API_KEY=sk-ant-your-key-here
heroku config:set SECRET_KEY=random-string
git push heroku main
```

---

## How It Works

| Layer | What it does |
|-------|-------------|
| **BSD API** | Provides match predictions, xG, odds, injuries, coaches |
| **Flask app** | Fetches data, enriches it (Poisson matrix, markets, value edge), serves JSON |
| **APScheduler** | Refreshes data at 06:00 UTC and 12:00 UTC every day automatically |
| **Frontend** | Pure HTML/JS — no React needed; calls Flask API endpoints |
| **Anthropic API** | AI analysis per match using web search + CatBoost model data |

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Dashboard UI |
| `/api/predictions` | GET | Filtered predictions (query params: league, market, safety, min_conf, sort) |
| `/api/leagues` | GET | List of available leagues |
| `/api/stats` | GET | Summary stats (totals, averages, last fetch time) |
| `/api/refresh` | POST | Manually trigger a BSD data refresh |
| `/api/analyze` | POST | AI analysis for a specific prediction `{prediction_id: N}` |
| `/api/health` | GET | Health check (used by Railway) |

---

## Auto-Refresh Schedule

The app automatically fetches fresh predictions at:
- **06:00 UTC** (morning — covers most overnight European publications)  
- **12:00 UTC** (midday — picks up afternoon additions)

You can also hit **↻ Refresh** in the dashboard to pull immediately.

---

## Getting an Anthropic API Key

1. Go to **https://console.anthropic.com**
2. Sign up / log in
3. API Keys → Create Key
4. Add it as `ANTHROPIC_API_KEY` in your `.env` or Railway variables

The AI analysis uses `claude-sonnet-4-20250514` with web search enabled to find current team form.
