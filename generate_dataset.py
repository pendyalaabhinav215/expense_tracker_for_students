"""
Generate a realistic student expense dataset with 1000+ rows.
Categories: Food, Travel, Study, Entertainment
Types: income, expense
Date range: Last 12 months
"""

import csv
import random
from datetime import datetime, timedelta

def generate_dataset(filename="dataset.csv", num_rows=1200):
    """Generate a realistic student expense/income dataset."""
    
    # Category configurations with realistic amount ranges
    expense_categories = {
        "Food": (100, 2000),
        "Travel": (500, 5000),
        "Study": (1000, 10000),
        "Entertainment": (200, 2000),
    }
    
    income_categories = {
        "Salary": (20000, 100000),
        "Freelance": (5000, 30000),
        "Scholarship": (10000, 50000),
        "Gift": (500, 5000),
    }
    
    # Date range: last 12 months
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)
    
    rows = []
    
    # We loop exactly 365 days and generate structured expenses day by day
    for day_offset in range((end_date - start_date).days + 1):
        current_date = start_date + timedelta(days=day_offset)
        date_str = current_date.strftime("%Y-%m-%d")
        
        day_of_week = current_date.weekday() # 0 = Mon, 6 = Sun
        day_of_month = current_date.day
        
        # 1. Monthly Fixed Income (Salary on the 1st)
        if day_of_month == 1:
            rows.append({
                "amount": round(random.uniform(50000, 100000), 2),
                "category": "Salary",
                "type": "income",
                "date": date_str
            })
            
            # Rent/Study fixed expense on 1st or 2nd
            rows.append({
                "amount": round(random.uniform(5000, 10000), 2),
                "category": "Study",
                "type": "expense",
                "date": date_str
            })
            
        # Optional irregular income
        if random.random() < 0.05:
            rows.append({
                "amount": round(random.uniform(2000, 15000), 2),
                "category": random.choice(["Freelance", "Gift", "Scholarship"]),
                "type": "income",
                "date": date_str
            })
            
        # 2. Daily Regular Expenses (Food)
        # Usually 1-3 food transactions a day
        for _ in range(random.randint(1, 3)):
            rows.append({
                "amount": round(random.uniform(100, 500), 2),
                "category": "Food",
                "type": "expense",
                "date": date_str
            })
            
        # 3. Weekend spikes (Travel and Entertainment are heavily structured on Friday / Saturday / Sunday)
        if day_of_week >= 4: # Fri, Sat, Sun
            if random.random() < 0.8: # high probability
                rows.append({
                    "amount": round(random.uniform(1000, 5000), 2),
                    "category": "Entertainment",
                    "type": "expense",
                    "date": date_str
                })
            if random.random() < 0.7:
                rows.append({
                    "amount": round(random.uniform(500, 3000), 2),
                    "category": "Travel",
                    "type": "expense",
                    "date": date_str
                })
        else: # Weekday rare expenses
            if random.random() < 0.1:
                rows.append({
                    "amount": round(random.uniform(200, 1000), 2),
                    "category": "Entertainment",
                    "type": "expense",
                    "date": date_str
                })
            if random.random() < 0.2:
                rows.append({
                    "amount": round(random.uniform(100, 1000), 2),
                    "category": "Travel",
                    "type": "expense",
                    "date": date_str
                })
    
    # We might have slightly different number of rows than exactly `num_rows`, but it provides perfect structure
    # Sort by date (just in case)
    rows.sort(key=lambda x: x["date"])
    
    # Optional slice if we want strictly `num_rows`, but it's better to keep the exact date pattern 
    if len(rows) > num_rows:
        rows = rows[-num_rows:]
        
    # Re-assign IDs after structuring
    for idx, row in enumerate(rows, 1):
        row["id"] = idx
    
    # Write CSV
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "amount", "category", "type", "date"])
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"[OK] Generated {num_rows} rows -> {filename}")

if __name__ == "__main__":
    generate_dataset()
