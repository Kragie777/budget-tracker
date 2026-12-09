import datetime
import numpy as np
import matplotlib.pyplot as plt
import spline

transactions = []
dates = []

with open("prova.txt", "r") as file:
    for line in file:
        parts = line.split(",")
        transactions.append(float(parts[0]))
        dateStr = parts[2]

        dates.append(datetime.datetime.strptime(dateStr.strip(), "%Y-%m-%d"))

movements = {}

for transaction, date in zip(transactions, dates):
    key = (date.year, date.month)
    movements[key] = movements.get(key, 0) + transaction

x = []
y = []
labels = []

for index, ((year, month), value) in enumerate(sorted(movements.items())):
    x.append(index)
    y.append(value)
    labels.append(f"{year}-{month:02d}")

lo, di, up, b = spline.sn_system(x,y)
lam, m, piv = spline.gauss(lo, di, up, b)

x_dense = np.linspace(x[0],x[-1],3000)

s_values = spline.sn_evaluate(x, y, lam, x_dense)

plt.plot(x, y, 'o', label="Monthly totals")
positive = np.where(s_values >= 0, s_values, np.nan)
negative = np.where(s_values < 0, s_values, np.nan)

plt.plot(x_dense, positive, color="green", label="Positive balance")
plt.plot(x_dense, negative, color="red", label="Negative balance")
plt.axhline(0, color="black", linewidth=1)
plt.xticks(x, labels, rotation=45)
plt.title("Monthly transactions")
plt.xlabel("Month")
plt.ylabel("Amount (€)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


