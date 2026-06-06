import json

import streamlit as st

from real_estate_inference import predict_batch_prices, predict_price


@st.cache_data(show_spinner=False)
def cached_predict(payload_json: str) -> dict:
    return predict_price(json.loads(payload_json), include_weights=True)


@st.cache_data(show_spinner=False)
def cached_batch_prices(base_payload_json: str, overrides_json: str) -> list[int]:
    base = json.loads(base_payload_json)
    overrides_list = json.loads(overrides_json)
    payloads = [{**base, **override} for override in overrides_list]
    return predict_batch_prices(payloads)
