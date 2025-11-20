import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

COST_PER_KWH = 0.80
CO2_PER_KWH = 0.233
WORK_START = 8
WORK_END = 18

df = pd.read_csv("data/consumo_energia.csv", parse_dates=["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

df["hour"] = df["timestamp"].dt.hour
df["date"] = df["timestamp"].dt.date
df["weekday"] = df["timestamp"].dt.weekday
df["consumo_liquido_kwh"] = df["consumo_kwh"] - df["geracao_solar_kwh"].fillna(0)

consumo_hora = df.groupby("hour")["consumo_liquido_kwh"].mean()
print(consumo_hora)

plt.plot(consumo_hora.index, consumo_hora.values)
plt.title("Consumo médio por hora")
plt.xlabel("Hora")
plt.ylabel("kWh")
plt.grid()
plt.savefig("outputs/consumo_hora.png")

df["is_work_hours"] = df["hour"].between(WORK_START, WORK_END-1)
outside = df[~df["is_work_hours"]]
outside_energy = outside["consumo_liquido_kwh"].sum()
total_energy = df["consumo_liquido_kwh"].sum()
pct_outside = 100 * outside_energy / total_energy

features = df[["consumo_liquido_kwh","hour","ocupacao","iluminacao_on","ar_cond_on"]].fillna(0)
iso = IsolationForest(contamination=0.01, random_state=42)
df["anomaly"] = iso.fit_predict(features)

mask_outside_without_occup = (~df["is_work_hours"]) & (df["ocupacao"]==0)
df["est_saving_kwh"] = 0
df.loc[mask_outside_without_occup & (df["iluminacao_on"]==1), "est_saving_kwh"] = 0.25 * df["consumo_liquido_kwh"]
df.loc[mask_outside_without_occup & (df["ar_cond_on"]==1), "est_saving_kwh"] += 0.30 * df["consumo_liquido_kwh"]

saved_kwh = df["est_saving_kwh"].sum()
saved_money = saved_kwh * COST_PER_KWH
saved_co2 = saved_kwh * CO2_PER_KWH

summary = pd.DataFrame({
    "total_energy_kwh":[total_energy],
    "outside_hours_kwh":[outside_energy],
    "pct_outside":[pct_outside],
    "saved_kwh":[saved_kwh],
    "saved_money_R$":[saved_money],
    "saved_co2_kg":[saved_co2]
})

summary.to_csv("outputs/relatorio_resumo.csv", index=False)

print("Relatório salvo em outputs/relatorio_resumo.csv")
