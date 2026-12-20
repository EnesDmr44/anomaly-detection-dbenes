# Veritabanı ve Makine Öğrenmesi Entegrasyonu: İşlem Kayıtlarında Anomali Tespiti

PostgreSQL'de tutulan kart işlemlerinde anormal (şüpheli) davranışı tespit eden bir uygulama.
Model verisini **doğrudan veritabanından SQL ile çeker** ve sonuçlarını **tekrar veritabanına yazar**.
Sistem iki yönlü çalışır: `PostgreSQL → model → PostgreSQL`.

## Mimari

```
┌────────────────────┐   SQL (features.sql)   ┌──────────────────────────┐
│    PostgreSQL 16   │ ─────────────────────▶ │  Python (pandas)         │
│                    │                        │  ön işleme + scikit-learn│
│  customers         │                        │  Isolation Forest /      │
│  merchants         │ ◀───────────────────── │  Random Forest           │
│  transactions      │   INSERT (sonuçlar)    └──────────────────────────┘
│  model_runs        │
│  anomaly_predictions│ ◀── SELECT ──┐
│  transactions_json │               │        ┌──────────────────────────┐
└────────────────────┘               └─────── │  Flask dashboard (:5050) │ ◀── Tarayıcı
                                              └──────────────────────────┘
```
Sistem tek makinede çalışır. PostgreSQL Docker'da (TCP 5432) çalışır. Python, veritabanına psycopg2 (PostgreSQL wire protocol) ile bağlanır. Dashboard'a tarayıcıdan HTTP ile erişilir.

## Proje adımları ve ilgili dosyalar

| Hocanın istediği adım | Dosya |
|---|---|
| 1. Verinin DB'de saklanması (tablo yapısı) | `sql/schema.sql` |
| Veri kaynağı oluşturma ve DB'ye yükleme | `src/generate_data.py` |
| 2. Verinin modele SQL ile çekilmesi | `sql/features.sql`, `src/train_detect.py` → `load_features` |
| 3. Ön işleme (temizleme, log dönüşümü, one-hot, normalizasyon) | `src/train_detect.py` → `preprocess` |
| 4. Algoritma (Isolation Forest + karşılaştırma için Random Forest) | `src/train_detect.py` |
| 5. Eğitim / test (%70 / %30, stratified) ve metrikler | `src/train_detect.py` |
| 6. Çıktıların DB'ye yazılıp sistemde gösterilmesi | `model_runs`, `anomaly_predictions` tabloları, `src/app.py` |
| JSON (doküman) ve ilişkisel yapı karşılaştırması | `sql/features_json.sql`, `src/benchmark_structure.py` |

## Veri seti

Kaggle'a bağlı kalmamak için veri `generate_data.py` ile üretilir. Bu yöntem, hocanın "kendi veri kaynağınızı oluşturun" seçeneğine uyar. Üretilen veri:
600 müşteri, 61 işyeri ve ~86.000 işlem (90 gün). Bunların ~%0,6'sı dört türde enjekte edilmiş anomalidir:

- **amount_spike**: müşterinin normal harcamasının 8–25 katı tutar
- **foreign_night**: gece saatlerinde yurt dışından online alışveriş
- **burst**: birkaç dakika içinde art arda 5–8 işlem
- **new_device_atm**: hiç görülmemiş bir cihazdan gece yüksek tutarlı ATM çekimi

`is_fraud` sütunu yalnızca **değerlendirme** (precision/recall/F1) için kullanılır. Isolation Forest bu etiketi görmez.

## Özellikler (SQL içinde, window function'larla hesaplanır)

`amount_ratio` (müşteri ortalamasına oran), `amount_zscore`, `is_night`, `is_foreign`,
`secs_since_prev` (aynı müşterinin bir önceki işleminden bu yana geçen süre, `LAG`),
`tx_last_10min` (son 10 dakikadaki işlem sayısı, `RANGE BETWEEN INTERVAL '10 minutes'`),
`device_usage` (bu cihazın kaç kez kullanıldığı), `channel`, `category`.

## Örnek sonuçlar (test seti, 25.864 işlem)

| Model | Accuracy | Precision | Recall | F1 | Error rate |
|---|---|---|---|---|---|
| Isolation Forest (denetimsiz) | 0.996 | 0.712 | 0.677 | 0.694 | 0.004 |
| Random Forest (denetimli) | 0.9998 | 1.000 | 0.975 | 0.987 | 0.0002 |

Not: Veri dengesiz olduğu için (%0,6 anomali) accuracy yanıltıcıdır. Her şeye "normal" diyen bir model bile %99,4 accuracy alır. Bu yüzden asıl bakılması gereken precision, recall ve F1'dir.

| Yapı | Sorgu süresi (medyan) | Depolama | F1 |
|---|---|---|---|
| İlişkisel (3 tablo + JOIN) | ~1.9 s | 14.2 MB | 0.694 |
| JSONB doküman (gömülü müşteri/işyeri) | ~1.9–2.3 s | 32.5 MB | 0.694 |

JSONB yapısı JOIN gerektirmez, ama her alanın JSON'dan çıkarılıp tipinin dönüştürülmesi gerekir. Müşteri ve işyeri bilgisi her dokümanda tekrarlandığı için depolama ~2,3 kat büyür. Modele aynı özellikler gittiği için F1 değişmez. Yani veri yapısı model doğruluğunu değil, **işlem süresini ve depolamayı** etkiler. (Süreler bilgisayara göre değişir.)

---

## Kurulum ve çalıştırma (macOS)

### Gerekenler
- **Docker Desktop**: https://www.docker.com/products/docker-desktop/
- **Python 3.10+**: Terminal'de `python3 --version` ile kontrol edebilirsin.

### 1. Proje klasörüne gir
```bash
cd anomaly-detection-db
```

### 2. PostgreSQL'i başlat (Docker)
```bash
docker compose up -d
```
`docker ps` çıktısında `anomaly_postgres` görünüyorsa çalışıyor demektir.

### 3. Python ortamını kur
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4. Veriyi oluştur ve veritabanına yükle
```bash
python src/generate_data.py
```

### 5. Modeli eğit, test et, sonuçları DB'ye yaz
```bash
python src/train_detect.py --model both
```

### 6. İlişkisel ve JSONB yapı karşılaştırması
```bash
python src/benchmark_structure.py
```

### 7. Dashboard'u aç
```bash
python src/app.py
```
Tarayıcıda **http://localhost:5050** adresini aç. Sayfadaki metrikler ve şüpheli işlemler doğrudan veritabanından okunur. "Confirm" ve "Dismiss" butonlarıyla verilen kararlar da `alert_reviews` tablosuna yazılır.

### Sonuçları SQL ile kontrol etmek (isteğe bağlı)
```bash
docker exec -it anomaly_postgres psql -U postgres -d anomaly_db
```
```sql
SELECT run_id, model_name, precision_, recall, f1 FROM model_runs;
SELECT * FROM v_flagged_transactions WHERE run_id = 1 AND is_anomaly ORDER BY anomaly_score DESC LIMIT 10;
```

### Docker yerine Homebrew ile PostgreSQL
```bash
brew install postgresql@16 && brew services start postgresql@16
createdb anomaly_db
export PGUSER=$(whoami) PGPASSWORD=""
```
Bağlantı ayarları ortam değişkenlerinden okunur: `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`, `PGDATABASE`.

## Kullanılan yazılımlar
PostgreSQL 16, Python 3.10+, psycopg2 2.9, pandas, NumPy, scikit-learn 1.3+, Flask 3, Docker Compose.
