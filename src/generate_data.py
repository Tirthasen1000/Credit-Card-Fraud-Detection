import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# =========================
# CONFIG
# =========================
NUM_SAMPLES = 50000
FRAUD_RATIO = 0.02  # 2% fraud


# =========================
# HELPER FUNCTIONS
# =========================

def random_time():
    start = datetime.now() - timedelta(days=30)
    return start + timedelta(seconds=random.randint(0, 30 * 24 * 3600))


def generate_location():
    return random.choice(["Kolkata", "Delhi", "Mumbai", "Bangalore", "Chennai"])


# =========================
# GENERATE DATA
# =========================

data = []

for i in range(NUM_SAMPLES):

    time = random_time()
    hour = time.hour

    amount = np.round(np.random.exponential(scale=2000), 2)
    location = generate_location()

    # Base flags
    is_night = 1 if hour < 6 else 0
    is_high_amount = 1 if amount > 5000 else 0

    # Simulate location change
    location_change = np.random.choice([0, 1], p=[0.9, 0.1])

    # Transaction velocity (transactions in short time)
    transaction_velocity = np.random.poisson(2)

    # =========================
    # FRAUD LOGIC
    # =========================

    fraud_probability = 0.01

    # Increase probability based on patterns
    if is_night:
        fraud_probability += 0.02
    if is_high_amount:
        fraud_probability += 0.03
    if location_change:
        fraud_probability += 0.04
    if transaction_velocity > 5:
        fraud_probability += 0.05

    is_fraud = 1 if np.random.rand() < fraud_probability else 0

    data.append([
        time,
        hour,
        amount,
        location,
        is_night,
        is_high_amount,
        location_change,
        transaction_velocity,
        is_fraud
    ])

# =========================
# CREATE DATAFRAME
# =========================

columns = [
    "timestamp",
    "hour",
    "amount",
    "location",
    "is_night",
    "is_high_amount",
    "location_change",
    "transaction_velocity",
    "Class"
]

df = pd.DataFrame(data, columns=columns)

# =========================
# SAVE DATA
# =========================

df.to_csv("data/synthetic_fraud_data.csv", index=False)

print("✅ Synthetic dataset created successfully!")
print(df.head())
print("\nClass distribution:\n", df['Class'].value_counts())