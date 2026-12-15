# Calculate IPL Certainty Deltas

Computes delivery-by-delivery win probability deltas from IPL ball-by-ball data stored in a DuckDB database and exports the resulting datasets as `.csv` files.

## Data & Outputs

- **`ipl.duckdb`**: DuckDB database containing IPL ball-by-ball match data.
- **Main calculation function** (`get_certainty_deltas` in `calculate_certainty_deltas.py`): Accepts a DuckDB connection and a season filter/subset to compute win probability deltas and write `.csv` output files.
- **`wp_deltas_*.csv`**: Sample generated output files containing win probability delta calculations.

## Quick Start

1. Ensure `ipl.duckdb` is available locally (or update the path to match your local environment).
2. Install required dependencies 
3. Open a connection to `ipl.duckdb`, select or pass your target season(s), and call the main calculation function:

```python
from calculate_certainty_deltas import get_certainty_deltas
import duckdb

get_certainty_deltas(['2025', '2026'], duckdb.connect("ipl.duckdb"), False)
