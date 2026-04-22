"""
Student Expense Tracker - Flask Backend
========================================
A full-featured expense tracking application with:
- User authentication (login/register with password hashing)
- CRUD operations for expenses/income
- Analytics & reporting API endpoints
- ML-based expense prediction (Linear Regression)
- AI chatbot with keyword-based NLP
- Auto-loading CSV dataset into SQLite
"""

import os
import csv
import hashlib
import secrets
from datetime import datetime, timedelta
from functools import wraps

from flask import (
    Flask, render_template, request, redirect, url_for,
    session, flash, jsonify, g
)

import sqlite3
import numpy as np

# ---------------------------------------------------------------------------
# App Configuration
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = secrets.token_hex(32)
DATABASE = os.path.join(os.path.dirname(__file__), "expenses.db")
DATASET_CSV = os.path.join(os.path.dirname(__file__), "dataset.csv")

# ---------------------------------------------------------------------------
# Database Helpers
# ---------------------------------------------------------------------------

def get_db():
    """Get a database connection, stored on Flask's `g` object."""
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception):
    """Close database connection at end of request."""
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create tables if they don't exist."""
    db = get_db()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS expenses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            amount REAL NOT NULL,
            category TEXT NOT NULL,
            type TEXT NOT NULL CHECK(type IN ('income', 'expense')),
            date TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS budgets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            category TEXT NOT NULL,
            monthly_limit REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
    """)
    db.commit()


def load_csv_if_empty(user_id):
    """Load CSV dataset into database if user has no data yet."""
    db = get_db()
    count = db.execute(
        "SELECT COUNT(*) FROM expenses WHERE user_id = ?", (user_id,)
    ).fetchone()[0]

    if count == 0 and os.path.exists(DATASET_CSV):
        with open(DATASET_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = []
            for row in reader:
                rows.append((
                    user_id,
                    float(row["amount"]),
                    row["category"],
                    row["type"],
                    row["date"],
                ))
            db.executemany(
                "INSERT INTO expenses (user_id, amount, category, type, date) VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            db.commit()


# ---------------------------------------------------------------------------
# Authentication Helpers
# ---------------------------------------------------------------------------

def hash_password(password):
    """Hash a password with a random salt using SHA-256."""
    salt = secrets.token_hex(16)
    hashed = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}${hashed}"


def verify_password(stored, password):
    """Verify a password against the stored salt₹hash."""
    salt, hashed = stored.split("₹")
    return hashlib.sha256((salt + password).encode()).hexdigest() == hashed


def login_required(f):
    """Decorator to require login for a route."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ---------------------------------------------------------------------------
# Auth Routes
# ---------------------------------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            flash("Username and password are required.", "error")
            return redirect(url_for("register"))

        if len(password) < 4:
            flash("Password must be at least 4 characters.", "error")
            return redirect(url_for("register"))

        db = get_db()
        existing = db.execute(
            "SELECT id FROM users WHERE username = ?", (username,)
        ).fetchone()

        if existing:
            flash("Username already exists.", "error")
            return redirect(url_for("register"))

        db.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, hash_password(password)),
        )
        db.commit()
        flash("Account created! Please login.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        db = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()

        if user and verify_password(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            load_csv_if_empty(user["id"])
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password.", "error")
            return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# Main Pages
# ---------------------------------------------------------------------------

@app.route("/")
@login_required
def dashboard():
    return render_template("dashboard.html")


@app.route("/analytics")
@login_required
def analytics():
    return render_template("analytics.html")


@app.route("/reports")
@login_required
def reports():
    return render_template("reports.html")


# ---------------------------------------------------------------------------
# API: Expenses CRUD
# ---------------------------------------------------------------------------

@app.route("/api/expenses", methods=["GET"])
@login_required
def api_get_expenses():
    """Get expenses with optional search/filter."""
    db = get_db()
    user_id = session["user_id"]

    category = request.args.get("category", "")
    date_from = request.args.get("date_from", "")
    date_to = request.args.get("date_to", "")
    search = request.args.get("search", "")
    limit = request.args.get("limit", 50, type=int)
    offset = request.args.get("offset", 0, type=int)

    query = "SELECT * FROM expenses WHERE user_id = ?"
    params = [user_id]

    if category:
        query += " AND category = ?"
        params.append(category)

    if date_from:
        query += " AND date >= ?"
        params.append(date_from)

    if date_to:
        query += " AND date <= ?"
        params.append(date_to)

    if search:
        query += " AND (category LIKE ? OR type LIKE ?)"
        params.extend([f"%{search}%", f"%{search}%"])

    query += " ORDER BY date DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    rows = db.execute(query, params).fetchall()
    expenses = [dict(r) for r in rows]

    return jsonify(expenses)


@app.route("/api/expenses", methods=["POST"])
@login_required
def api_add_expense():
    """Add a new expense/income entry."""
    data = request.get_json()
    db = get_db()

    amount = float(data.get("amount", 0))
    category = data.get("category", "").strip()
    txn_type = data.get("type", "expense")
    date = data.get("date", datetime.now().strftime("%Y-%m-%d"))

    if amount <= 0 or not category:
        return jsonify({"error": "Invalid data"}), 400

    db.execute(
        "INSERT INTO expenses (user_id, amount, category, type, date) VALUES (?, ?, ?, ?, ?)",
        (session["user_id"], amount, category, txn_type, date),
    )
    db.commit()

    return jsonify({"success": True, "message": "Entry added successfully"})


@app.route("/api/expenses/<int:expense_id>", methods=["PUT"])
@login_required
def api_update_expense(expense_id):
    """Update an existing expense/income entry."""
    data = request.json
    db = get_db()
    
    # Verify the expense belongs to the user
    count = db.execute("SELECT COUNT(*) FROM expenses WHERE id = ? AND user_id = ?", (expense_id, session["user_id"])).fetchone()[0]
    if count == 0:
        return jsonify({"success": False, "error": "Transaction not found."}), 404

    try:
        db.execute(
            "UPDATE expenses SET amount = ?, category = ?, type = ?, date = ? WHERE id = ? AND user_id = ?",
            (
                float(data["amount"]),
                data["category"],
                data["type"],
                data["date"],
                expense_id,
                session["user_id"],
            ),
        )
        db.commit()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/api/expenses/<int:expense_id>", methods=["DELETE"])
@login_required
def api_delete_expense(expense_id):
    """Delete an expense entry."""
    db = get_db()
    db.execute(
        "DELETE FROM expenses WHERE id = ? AND user_id = ?",
        (expense_id, session["user_id"]),
    )
    db.commit()
    return jsonify({"success": True})


# ---------------------------------------------------------------------------
# API: Summary & Analytics
# ---------------------------------------------------------------------------

@app.route("/api/summary")
@login_required
def api_summary():
    """Get financial summary for the current user."""
    db = get_db()
    uid = session["user_id"]

    income = db.execute(
        "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'income'",
        (uid,),
    ).fetchone()["total"]

    expense = db.execute(
        "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'expense'",
        (uid,),
    ).fetchone()["total"]

    # Category breakdown
    categories = db.execute(
        "SELECT category, SUM(amount) as total FROM expenses WHERE user_id = ? AND type = 'expense' GROUP BY category ORDER BY total DESC",
        (uid,),
    ).fetchall()

    # Monthly trends (last 12 months)
    monthly = db.execute(
        """SELECT strftime('%Y-%m', date) as month,
                  SUM(CASE WHEN type='income' THEN amount ELSE 0 END) as income,
                  SUM(CASE WHEN type='expense' THEN amount ELSE 0 END) as expense
           FROM expenses WHERE user_id = ?
           GROUP BY month ORDER BY month""",
        (uid,),
    ).fetchall()

    # Top spending category
    top_category = categories[0]["category"] if categories else "N/A"

    # Recent transactions
    recent = db.execute(
        "SELECT * FROM expenses WHERE user_id = ? ORDER BY date DESC LIMIT 10",
        (uid,),
    ).fetchall()

    return jsonify({
        "income": round(income, 2),
        "expense": round(expense, 2),
        "balance": round(income - expense, 2),
        "categories": [dict(c) for c in categories],
        "monthly": [dict(m) for m in monthly],
        "top_category": top_category,
        "recent": [dict(r) for r in recent],
        "total_transactions": db.execute(
            "SELECT COUNT(*) as cnt FROM expenses WHERE user_id = ?", (uid,)
        ).fetchone()["cnt"],
    })


@app.route("/api/monthly-report")
@login_required
def api_monthly_report():
    """Generate a monthly financial report."""
    db = get_db()
    uid = session["user_id"]
    month = request.args.get("month", datetime.now().strftime("%Y-%m"))

    income = db.execute(
        "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'income' AND strftime('%Y-%m', date) = ?",
        (uid, month),
    ).fetchone()["total"]

    expense = db.execute(
        "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'expense' AND strftime('%Y-%m', date) = ?",
        (uid, month),
    ).fetchone()["total"]

    categories = db.execute(
        "SELECT category, SUM(amount) as total, COUNT(*) as count FROM expenses WHERE user_id = ? AND type = 'expense' AND strftime('%Y-%m', date) = ? GROUP BY category ORDER BY total DESC",
        (uid, month),
    ).fetchall()

    daily = db.execute(
        """SELECT date, 
                  SUM(CASE WHEN type='income' THEN amount ELSE 0 END) as income,
                  SUM(CASE WHEN type='expense' THEN amount ELSE 0 END) as expense
           FROM expenses WHERE user_id = ? AND strftime('%Y-%m', date) = ?
           GROUP BY date ORDER BY date""",
        (uid, month),
    ).fetchall()

    return jsonify({
        "month": month,
        "income": round(income, 2),
        "expense": round(expense, 2),
        "balance": round(income - expense, 2),
        "savings_rate": round((income - expense) / income * 100, 1) if income > 0 else 0,
        "categories": [dict(c) for c in categories],
        "daily": [dict(d) for d in daily],
    })


# ---------------------------------------------------------------------------
# API: Budget Alerts
# ---------------------------------------------------------------------------

@app.route("/api/budgets", methods=["GET"])
@login_required
def api_get_budgets():
    db = get_db()
    uid = session["user_id"]
    budgets = db.execute(
        "SELECT * FROM budgets WHERE user_id = ?", (uid,)
    ).fetchall()
    return jsonify([dict(b) for b in budgets])


@app.route("/api/budgets", methods=["POST"])
@login_required
def api_set_budget():
    data = request.get_json()
    db = get_db()
    uid = session["user_id"]

    category = data.get("category", "").strip()
    limit_amt = float(data.get("monthly_limit", 0))

    if not category or limit_amt <= 0:
        return jsonify({"error": "Invalid data"}), 400

    existing = db.execute(
        "SELECT id FROM budgets WHERE user_id = ? AND category = ?",
        (uid, category),
    ).fetchone()

    if existing:
        db.execute(
            "UPDATE budgets SET monthly_limit = ? WHERE id = ?",
            (limit_amt, existing["id"]),
        )
    else:
        db.execute(
            "INSERT INTO budgets (user_id, category, monthly_limit) VALUES (?, ?, ?)",
            (uid, category, limit_amt),
        )
    db.commit()
    return jsonify({"success": True})


@app.route("/api/budget-alerts")
@login_required
def api_budget_alerts():
    """Check for budget overruns this month."""
    db = get_db()
    uid = session["user_id"]
    current_month = datetime.now().strftime("%Y-%m")

    budgets = db.execute(
        "SELECT * FROM budgets WHERE user_id = ?", (uid,)
    ).fetchall()

    alerts = []
    for b in budgets:
        spent = db.execute(
            "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'expense' AND category = ? AND strftime('%Y-%m', date) = ?",
            (uid, b["category"], current_month),
        ).fetchone()["total"]

        pct = round(spent / b["monthly_limit"] * 100, 1) if b["monthly_limit"] > 0 else 0
        if pct >= 80:
            alerts.append({
                "category": b["category"],
                "limit": b["monthly_limit"],
                "spent": round(spent, 2),
                "percentage": pct,
                "status": "exceeded" if pct >= 100 else "warning",
            })

    return jsonify(alerts)


# ---------------------------------------------------------------------------
# API: ML Prediction
# ---------------------------------------------------------------------------

@app.route("/api/predict")
@login_required
def api_predict():
    """Predict next expense using Linear Regression on historical data."""
    db = get_db()
    uid = session["user_id"]

    rows = db.execute(
        "SELECT date, SUM(amount) as daily_total FROM expenses WHERE user_id = ? AND type = 'expense' GROUP BY date ORDER BY date",
        (uid,),
    ).fetchall()

    if len(rows) < 5:
        return jsonify({"prediction": None, "message": "Not enough data for prediction (need at least 5 days)."})

    # Simple feature engineering for predictability
    dates = []
    amounts = []
    for r in rows:
        dt = datetime.strptime(r["date"], "%Y-%m-%d")
        # Features: [day_of_week, day_of_month, month]
        dates.append([dt.weekday(), dt.day, dt.month])
        amounts.append(r["daily_total"])

    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    
    X = np.array(dates)
    y = np.array(amounts)

    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    
    # Predict for tomorrow
    tmr = datetime.now() + timedelta(days=1)
    predicted = max(0, model.predict([[tmr.weekday(), tmr.day, tmr.month]])[0])

    # R-squared score as Accuracy
    score = model.score(X, y)
    accuracy = max(0, score * 100)
    
    # Calculate general trend based on last 7 days vs previous 7 days
    if len(y) >= 14:
        recent_avg = np.mean(y[-7:])
        old_avg = np.mean(y[-14:-7])
        trend_status = "increasing" if recent_avg > old_avg * 1.05 else ("decreasing" if recent_avg < old_avg * 0.95 else "stable")
    else:
        trend_status = "stable"

    # Category prediction (most likely category based on frequency)
    cat_rows = db.execute(
        "SELECT category, COUNT(*) as cnt FROM expenses WHERE user_id = ? AND type = 'expense' GROUP BY category ORDER BY cnt DESC LIMIT 1",
        (uid,),
    ).fetchone()

    return jsonify({
        "prediction": round(predicted, 2),
        "confidence": round(accuracy, 1),
        "likely_category": cat_rows["category"] if cat_rows else "Unknown",
        "trend": trend_status,
        "message": f"Based on your spending patterns, you may spend around ₹{predicted:.2f} tomorrow.",
    })


# ---------------------------------------------------------------------------
# API: AI Chatbot
# ---------------------------------------------------------------------------

@app.route("/api/chat", methods=["POST"])
@login_required
def api_chat():
    """AI Chatbot that responds to natural language queries about finances."""
    data = request.get_json()
    message = data.get("message", "").strip().lower()

    if not message:
        return jsonify({"reply": "Please type a message!"})

    db = get_db()
    uid = session["user_id"]

    # Fetch financial data for context
    income = db.execute(
        "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'income'",
        (uid,),
    ).fetchone()["total"]

    expense = db.execute(
        "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'expense'",
        (uid,),
    ).fetchone()["total"]

    balance = income - expense

    categories = db.execute(
        "SELECT category, SUM(amount) as total FROM expenses WHERE user_id = ? AND type = 'expense' GROUP BY category ORDER BY total DESC",
        (uid,),
    ).fetchall()

    top_cat = categories[0] if categories else None

    # Current month data
    current_month = datetime.now().strftime("%Y-%m")
    month_expense = db.execute(
        "SELECT COALESCE(SUM(amount), 0) as total FROM expenses WHERE user_id = ? AND type = 'expense' AND strftime('%Y-%m', date) = ?",
        (uid, current_month),
    ).fetchone()["total"]

    # Keyword-based NLP response system
    reply = ""

    if any(w in message for w in ["total expense", "how much spent", "spending", "total spend"]):
        reply = f"Your total expenses so far are ${expense:,.2f}. "
        if top_cat:
            reply += f"Your highest spending category is {top_cat['category']} at ${top_cat['total']:,.2f}."

    elif any(w in message for w in ["income", "earning", "earned", "total income"]):
        reply = f"Your total income is ${income:,.2f}. Your current balance is ${balance:,.2f}."

    elif any(w in message for w in ["balance", "savings", "saved", "how much left"]):
        if balance > 0:
            reply = f"Great news! Your balance is ${balance:,.2f}. You're in positive territory! Keep it up."
        else:
            reply = f"Your balance is ${balance:,.2f}. You might want to cut back on some expenses."

    elif any(w in message for w in ["highest", "most", "top category", "where do i spend"]):
        if top_cat:
            reply = f"You spend the most on {top_cat['category']} (${top_cat['total']:,.2f}). "
            cat_list = ", ".join([f"{c['category']}: ${c['total']:,.2f}" for c in categories[:4]])
            reply += f"Full breakdown: {cat_list}."
        else:
            reply = "No expense data available yet."

    elif any(w in message for w in ["predict", "forecast", "next expense", "future"]):
        # Get prediction
        rows = db.execute(
            "SELECT date, SUM(amount) as daily_total FROM expenses WHERE user_id = ? AND type = 'expense' GROUP BY date ORDER BY date",
            (uid,),
        ).fetchall()
        if len(rows) >= 5:
            x_flat = np.array([datetime.strptime(r["date"], "%Y-%m-%d").toordinal() for r in rows])
            y = np.array([r["daily_total"] for r in rows])
            x_mean, y_mean = np.mean(x_flat), np.mean(y)
            m = np.sum((x_flat - x_mean) * (y - y_mean)) / np.sum((x_flat - x_mean) ** 2)
            b = y_mean - m * x_mean
            tomorrow = (datetime.now() + timedelta(days=1)).toordinal()
            pred = max(0, m * tomorrow + b)
            reply = f"Based on your spending trends, I predict you'll spend around ${pred:,.2f} tomorrow. "
            reply += "Your spending trend is " + ("increasing" if m > 0.5 else ("decreasing" if m < -0.5 else "stable")) + "."
        else:
            reply = "I need more data to make predictions. Keep tracking your expenses!"

    elif any(w in message for w in ["tip", "advice", "save", "saving tip", "help me save", "budget"]):
        tips = [
            f"Your biggest expense category is {top_cat['category'] if top_cat else 'unknown'}. Try setting a monthly budget for it!",
            "Try the 50/30/20 rule: 50% needs, 30% wants, 20% savings.",
            "Consider meal prepping to reduce food expenses - it can save up to 40%!",
            "Use student discounts wherever possible - many services offer them.",
            f"This month you've spent ${month_expense:,.2f}. Setting a daily spending limit could help.",
            "Track every small purchase - they add up quickly!",
            "Consider free entertainment options like parks, libraries, and campus events.",
        ]
        import random
        reply = random.choice(tips)

    elif any(w in message for w in ["this month", "monthly", "month expense"]):
        reply = f"This month ({current_month}), you've spent ${month_expense:,.2f}. "
        if month_expense > expense / 12:
            reply += "That's above your monthly average. Consider cutting back!"
        else:
            reply += "You're doing well - below your monthly average!"

    elif any(w in message for w in ["hello", "hi", "hey", "greetings"]):
        reply = f"Hello {session.get('username', 'there')}! I'm your AI financial assistant. Ask me about your expenses, income, savings tips, or predictions!"

    elif any(w in message for w in ["thank", "thanks"]):
        reply = "You're welcome! I'm always here to help with your finances. Keep tracking those expenses!"

    elif any(w in message for w in ["category", "categories", "breakdown"]):
        if categories:
            cat_list = "\n".join([f"  - {c['category']}: ${c['total']:,.2f}" for c in categories])
            reply = f"Here's your expense breakdown:\n{cat_list}"
        else:
            reply = "No expense categories found yet."

    else:
        reply = (
            "I can help you with:\n"
            "- Total expenses or income\n"
            "- Your balance and savings\n"
            "- Spending predictions\n"
            "- Saving tips and advice\n"
            "- Category breakdown\n"
            "- Monthly reports\n"
            "Try asking something like 'What's my total expense?' or 'Give me a saving tip!'"
        )

    return jsonify({"reply": reply})


# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------

@app.before_request
def before_request():
    """Initialize database before first request."""
    init_db()


if __name__ == "__main__":
    app.run(debug=True, port=8080)
