"""Read optional API configuration from the environment or Streamlit Secrets."""
import os

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError


def service_settings(names):
    values = tuple(os.getenv(name, "") for name in names)
    if all(values):
        return values
    try:
        return tuple(value or st.secrets.get(name, "") for name, value in zip(names, values))
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return values


def gemini_settings():
    return service_settings(("GEMINI_API_KEY", "GEMINI_MODEL"))


def naver_settings():
    return service_settings(("NAVER_ID", "NAVER_SECRET"))
