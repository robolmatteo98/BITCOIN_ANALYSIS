import math

SATOSHIS_PER_BTC = 100_000_000.0

def value_weight(edge):
    transactions = edge.get("transactions") or []
    if not transactions:
        return 0.0

    raw_value_sat = sum(float(transaction.get("value") or 0.0) for transaction in transactions)
    value_btc = max(raw_value_sat / SATOSHIS_PER_BTC, 0.0)
    amount_score = math.log1p(value_btc)
    # Mantiene separati volume economico e frequenza della relazione: due nodi
    # con lo stesso volume ma un numero diverso di transazioni non ricevono lo
    # stesso peso.
    frequency_score = math.log1p(float(edge.get("tx_count") or len(transactions)))
    return amount_score * frequency_score

def get_edge_timestamp(edge):
    transactions = edge.get("transactions") or []
    if not transactions:
        return None

    timestamps = [
        float(transaction["timestamp"])
        for transaction in transactions
        if transaction.get("timestamp") is not None
    ]
    if not timestamps:
        return None
    return sum(timestamps) / len(timestamps)

def normalize_timestamp(timestamp, min_ts, max_ts):
    if timestamp is None or min_ts is None or max_ts is None:
        return None
    if max_ts <= min_ts:
        return 1.0
    value = (float(timestamp) - float(min_ts)) / (float(max_ts) - float(min_ts))
    return max(0.0, min(1.0, value))

def time_weight(edge, get_timestamp, time_bounds):
    timestamp = get_timestamp(edge)
    if timestamp is None or time_bounds is None:
        return 1.0
    min_ts, max_ts = time_bounds
    recency = normalize_timestamp(timestamp, min_ts, max_ts)
    return float(recency) if recency is not None else 1.0

def edge_weight(edge, mode, time_bounds=None):
    if mode == "basic":
        return 1.0
    if mode == "combined":
        return value_weight(edge) * time_weight(edge, get_edge_timestamp, time_bounds)
    raise ValueError(f"Unsupported mode: {mode}")
