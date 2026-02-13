Структура:
- `run.py` — точка входа
- `src/` — исходный код:
  - `config.py` — константы и классы конфигурации
  - `data.py` — генерация синтетических точек по Москве
  - `geo.py` — геометрические преобразования: проекция, буферы, упрощение полигонов
  - `clustering.py` — HDBSCAN/DBSCAN/KMeans, подсчёт кластеров
  - `zones.py` — построение полигонов зон по точкам
  - `geojson_export.py` — экспорт зон в GeoJSON
  - `pipeline.py` — пайплайн: проекция → кластеризация → зоны → GeoJSON
  - `map_render.py` — отрисовка карты

```
cd clustering
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m run
open map.html
```