import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os

# ─────────────────────────────────────────────
# Synthetic Crop Recommendation Dataset
# Features: N, P, K, temperature, humidity, ph, rainfall
# ─────────────────────────────────────────────
np.random.seed(42)

crops_data = {
    'rice':        {'N':(60,120),'P':(30,60), 'K':(30,60), 'temp':(20,35),'hum':(60,90),'ph':(5.5,7.0),'rain':(150,300)},
    'wheat':       {'N':(80,120),'P':(40,60), 'K':(40,60), 'temp':(12,25),'hum':(50,80),'ph':(6.0,7.5),'rain':(50,150)},
    'maize':       {'N':(70,120),'P':(35,60), 'K':(40,70), 'temp':(18,35),'hum':(55,80),'ph':(5.8,7.5),'rain':(50,200)},
    'chickpea':    {'N':(15,40), 'P':(50,80), 'K':(60,100),'temp':(15,30),'hum':(40,70),'ph':(6.0,8.0),'rain':(60,150)},
    'kidneybeans': {'N':(15,40), 'P':(60,90), 'K':(70,110),'temp':(18,27),'hum':(50,75),'ph':(5.5,7.0),'rain':(100,200)},
    'pigeonpeas':  {'N':(15,35), 'P':(50,80), 'K':(40,70), 'temp':(20,32),'hum':(50,75),'ph':(5.5,7.5),'rain':(100,250)},
    'mothbeans':   {'N':(15,35), 'P':(40,70), 'K':(15,35), 'temp':(24,35),'hum':(30,60),'ph':(5.5,7.5),'rain':(30,80)},
    'mungbean':    {'N':(15,35), 'P':(30,60), 'K':(20,50), 'temp':(25,35),'hum':(50,80),'ph':(6.0,7.5),'rain':(60,150)},
    'blackgram':   {'N':(15,35), 'P':(40,70), 'K':(20,50), 'temp':(25,35),'hum':(60,85),'ph':(6.0,7.5),'rain':(60,150)},
    'lentil':      {'N':(15,30), 'P':(40,70), 'K':(15,40), 'temp':(15,25),'hum':(60,80),'ph':(6.0,7.5),'rain':(50,120)},
    'pomegranate': {'N':(15,45), 'P':(10,30), 'K':(15,40), 'temp':(25,38),'hum':(40,75),'ph':(5.5,7.5),'rain':(50,150)},
    'banana':      {'N':(80,120),'P':(50,80), 'K':(200,260),'temp':(22,35),'hum':(60,90),'ph':(5.5,7.0),'rain':(150,300)},
    'mango':       {'N':(15,45), 'P':(10,30), 'K':(20,50), 'temp':(24,38),'hum':(50,80),'ph':(5.5,7.5),'rain':(100,200)},
    'grapes':      {'N':(15,45), 'P':(10,30), 'K':(15,40), 'temp':(15,35),'hum':(55,80),'ph':(6.0,7.5),'rain':(50,150)},
    'watermelon':  {'N':(80,120),'P':(50,80), 'K':(40,70), 'temp':(24,38),'hum':(65,85),'ph':(6.0,7.5),'rain':(60,120)},
    'muskmelon':   {'N':(80,120),'P':(50,80), 'K':(40,70), 'temp':(25,38),'hum':(60,80),'ph':(6.0,7.5),'rain':(50,100)},
    'apple':       {'N':(10,40), 'P':(10,30), 'K':(10,40), 'temp':(5,20), 'hum':(50,80),'ph':(5.5,6.5),'rain':(100,250)},
    'orange':      {'N':(15,40), 'P':(10,30), 'K':(10,35), 'temp':(15,35),'hum':(60,80),'ph':(6.0,7.5),'rain':(100,200)},
    'papaya':      {'N':(40,80), 'P':(10,30), 'K':(50,80), 'temp':(25,35),'hum':(70,90),'ph':(6.0,7.5),'rain':(100,200)},
    'coconut':     {'N':(15,40), 'P':(10,30), 'K':(15,40), 'temp':(25,38),'hum':(70,90),'ph':(5.0,8.0),'rain':(150,300)},
    'cotton':      {'N':(90,120),'P':(30,50), 'K':(30,50), 'temp':(25,35),'hum':(60,85),'ph':(6.0,8.0),'rain':(60,150)},
    'jute':        {'N':(60,80), 'P':(30,50), 'K':(30,50), 'temp':(24,35),'hum':(70,90),'ph':(6.0,7.5),'rain':(150,300)},
    'coffee':      {'N':(80,120),'P':(60,100),'K':[100,160],'temp':(16,28),'hum':(70,90),'ph':(6.0,6.5),'rain':(200,300)},
}

rows = []
n_per_crop = 120

for crop, ranges in crops_data.items():
    for _ in range(n_per_crop):
        row = {
            'N':           np.random.uniform(*ranges['N']),
            'P':           np.random.uniform(*ranges['P']),
            'K':           np.random.uniform(*ranges['K']),
            'temperature': np.random.uniform(*ranges['temp']),
            'humidity':    np.random.uniform(*ranges['hum']),
            'ph':          np.random.uniform(*ranges['ph']),
            'rainfall':    np.random.uniform(*ranges['rain']),
            'label':       crop
        }
        rows.append(row)

df = pd.DataFrame(rows)

X = df[['N','P','K','temperature','humidity','ph','rainfall']]
y = df['label']

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=200, random_state=42, max_depth=15)
model.fit(X_train_s, y_train)

acc = accuracy_score(y_test, model.predict(X_test_s))
print(f"Model Accuracy: {acc*100:.2f}%")

base = os.path.dirname(__file__)
joblib.dump(model,  os.path.join(base, 'crop_model.pkl'))
joblib.dump(scaler, os.path.join(base, 'scaler.pkl'))
joblib.dump(le,     os.path.join(base, 'label_encoder.pkl'))

print("Models saved: crop_model.pkl, scaler.pkl, label_encoder.pkl")
