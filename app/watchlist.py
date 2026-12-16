"""Keep saved company identifiers in the current browser."""
import streamlit as st

_STORAGE = st.components.v2.component(
    "value_quest_watchlist",
    js="""
    export default function ({ data, setStateValue }) {
        const key = "value-quest-watchlist-v1";
        if (data.ids === null) {
            let saved = [];
            try {
                const value = JSON.parse(localStorage.getItem(key) || "[]");
                if (Array.isArray(value)) saved = value.filter(id => typeof id === "string");
            } catch { /* An unavailable browser store starts as an empty watchlist. */ }
            setStateValue("saved", saved);
        } else {
            try {
                const value = JSON.stringify(data.ids);
                if (localStorage.getItem(key) !== value) localStorage.setItem(key, value);
            } catch { /* The watchlist remains usable in the active session. */ }
        }
    }
    """,
)


def _restore():
    current = st.session_state.get("watchlist_bridge", {}).get("saved", [])
    st.session_state.watchlist_ids = list(dict.fromkeys(item for item in current if isinstance(item, str)))


def sync_watchlist():
    saved = st.session_state.get("watchlist_ids")
    _STORAGE(key="watchlist_bridge", data={"ids": saved}, on_saved_change=_restore)
    return saved


def toggle_watchlist(company_id):
    saved = st.session_state.get("watchlist_ids", [])
    st.session_state.watchlist_ids = ([item for item in saved if item != company_id]
                                      if company_id in saved else [*saved, company_id])
