import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

# Try to import OpenAI client (the new openai package uses OpenAI() wrapper)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

def load_data(path="financial_data.csv"):
    df = pd.read_csv(path)
    # Ensure Amount column numeric (in case of stray spaces)
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0)
    return df

def compute_summary(df):
    # Convert category names to lowercase for safety
    df["Category"] = df["Category"].str.lower()

    total_income = df[df["Category"] == "income"]["Amount"].sum()
    total_expense = df[df["Category"] == "expense"]["Amount"].sum()
    total_tax = df[df["Category"] == "tax"]["Amount"].sum()
    net_profit = total_income - total_expense - total_tax

    return {
        "total_income": int(total_income),
        "total_expense": int(total_expense),
        "total_tax": int(total_tax),
        "net_profit": int(net_profit)
    }


def save_chart(summary, out_path="financial_summary_chart.png"):
    categories = ["Income", "Expense", "Tax", "Profit"]
    values = [summary["total_income"], summary["total_expense"], summary["total_tax"], summary["net_profit"]]
    plt.figure(figsize=(6,4))
    plt.bar(categories, values)
    plt.title("Weekly Financial Summary")
    plt.xlabel("Category")
    plt.ylabel("Amount")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def generate_ai_report(summary, max_words=120):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return None  # caller will fallback to manual text
    client = OpenAI(api_key=api_key)
    prompt = (
        "You are a helpful financial analyst. "
        f"Given the summary {summary}, write a concise professional weekly financial report (<= {max_words} words). "
    )
    # Using Chat Completions in the OpenAI python client
    resp = client.chat.completions.create(
        model="gpt-4o-mini",  # or "gpt-4-turbo" depending on availability
        messages=[{"role":"user","content":prompt}],
        max_tokens=300
    )
    # The exact path to text may differ by SDK version:
    try:
        text = resp.choices[0].message.content
    except Exception:
        text = resp.choices[0].message["content"]
    return text.strip()

def main():
    df = load_data()
    summary = compute_summary(df)
    print("Computed summary:", summary)

    save_chart(summary)
    print("Saved chart: financial_summary_chart.png")

    ai_text = generate_ai_report(summary)
    if ai_text:
        report_text = ai_text
    else:
        report_text = (
            f"Weekly Financial Summary:\n"
            f"Total Income: ₹{summary['total_income']}\n"
            f"Total Expenses: ₹{summary['total_expense']}\n"
            f"Total Tax: ₹{summary['total_tax']}\n"
            f"Net Profit: ₹{summary['net_profit']}\n\n"
            f"Performance: {'Profitable' if summary['net_profit'] > 0 else 'In Loss'} week."
        )

    filename = f"financial_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report_text)

    print("✅ Report generated:", filename)
    print(report_text)

if __name__ == "__main__":
    main()
