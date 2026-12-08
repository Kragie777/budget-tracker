import datetime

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

for (year, month), value in sorted(movements.items()):
    print(f"{year}-{month:02d}: {value:.2f}")