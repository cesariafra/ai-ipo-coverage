import requests
import pandas as pd
import trafilatura
from time import sleep

# Carica il dataset
df = pd.read_csv('data/gdelt_news_2025_2026_us_deep_dedup.csv')

# Prendi 10 URL di Forbes
forbes_urls = df[df['news_url'].str.contains('forbes.com', na=False)]['news_url'].head(10).tolist()

success = 0
print(f"Testando {len(forbes_urls)} URL di Forbes con Wayback Machine...\n")

for url in forbes_urls:
    print(f"Testando: {url[:70]}...")
    
    # 1. Chiedi a Wayback Machine se esiste uno snapshot
    api_url = f"http://archive.org/wayback/available?url={url}"
    try:
        response = requests.get(api_url, timeout=10)
        data = response.json()
        
        snapshot = data.get("archived_snapshots", {}).get("closest", {})
        snapshot_url = snapshot.get("url")
        
        if snapshot_url:
            # 2. Scarica lo snapshot
            snap_response = requests.get(snapshot_url, timeout=15)
            if snap_response.status_code == 200:
                # 3. Estrai il testo con trafilatura
                text = trafilatura.extract(snap_response.text)
                if text and len(text) > 300:
                    success += 1
                    print(f"  ✅ SUCCESSO! ({len(text)} caratteri estratti da {snapshot_url[:50]}...)")
                else:
                    print(f"  ❌ FALLITO (snapshot trovato ma testo vuoto/corto)")
            else:
                print(f"  ❌ FALLITO (snapshot non raggiungibile)")
        else:
            print(f"  ❌ FALLITO (nessuno snapshot disponibile)")
            
    except Exception as e:
        print(f"  ❌ ERRORE: {e}")
    
    sleep(1)  # Rispetta il server

print(f"\nTasso di successo: {success}/{len(forbes_urls)} ({(success/len(forbes_urls))*100:.0f}%)")
