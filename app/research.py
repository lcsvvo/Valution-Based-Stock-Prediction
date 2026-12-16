"""Read the published fixed-strategy metrics supplied by an authorized snapshot."""
import json

from data_source import verified_data

def load_research():
    data = json.loads(verified_data("research.json"))
    return data["period"], data["strategies"], data["risk"]


def cumulative_returns():
    data = json.loads(verified_data("cumulative_returns.json"))
    return data["dates"], data["vqm_equal"], data["kospi"]
