#install libary algoritma prophet

!pip install prophet requests pandas matplotlib seaborn scikit-learn

#jalankan code dibawah ini

import pandas as pd
import requests
from prophet import Prophet
import matplotlib.pyplot as plt
# ==== Ambil data cuaca di daerah menggunakan latitude dan longitude ===
url = "https://api.open-meteo.com/v1/forecast"
params = {
"latitude": -7.9839,
"longitude": 112.6214,
"daily": "temperature_2m_max,precipitation_sum",
"timezone": "Asia/Jakarta",
"past_days": 90
}
response = requests.get(url, params=params)
data = response.json()
# ==== Buat DataFrame ====
df = pd.DataFrame({
"ds": data["daily"]["time"],
"y": data["daily"]["temperature_2m_max"],
"precipitation": data["daily"]["precipitation_sum"]
})
df["ds"] = pd.to_datetime(df["ds"])
def label_cuaca(row):
 if row['precipitation'] > 5:
  return "Hujan"
 elif row['y'] > 30:
  return "Panas"
 else:
  return "Sedang"
df["cuaca"] = df.apply(label_cuaca, axis=1)
# ==== Forecast pakai Prophet ====
model = Prophet(daily_seasonality=True)
model.fit(df[['ds', 'y']])
future = model.make_future_dataframe(periods=14)
forecast = model.predict(future)
# ==== Plot hasil ====
fig, ax = plt.subplots(figsize=(12, 6))
# Garis prediksi Prophet
ax.plot(forecast['ds'], forecast['yhat'], color='blue', label='Prediksi')
ax.fill_between(forecast['ds'], forecast['yhat_lower'], forecast['yhat_upper'],
color='skyblue', alpha=0.4)
# Titik data historis dengan warna sesuai kategori
colors = {'Panas': 'red', 'Hujan': 'blue', 'Sedang': 'orange'}
for kondisi, group in df.groupby('cuaca'):
 ax.scatter(group['ds'], group['y'], label=kondisi, color=colors[kondisi])
 ax.set_title("Prediksi Suhu Maksimum Malang dan Ketgori Cuaca",
fontsize=14)
ax.set_xlabel("Tanggal")
ax.set_ylabel("Suhu Maksimum (°C)")
ax.legend()
plt.show()

