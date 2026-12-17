import streamlit as st

def navigate_to(page_name: str):
    st.session_state.active_page = page_name

def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-mark">🚘</div>
                <div class="sidebar-brand-name">SHOWROOM INTELLIGENCE</div>
                <div class="sidebar-brand-tagline">Estimation • Décision • IA</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_options = [
            ("Dashboard", "🏁  Accueil showroom"),
            ("Car Price Prediction", "🚘  Estimation véhicule"),
            ("Flower Classification", "📷  Démo vision IA"),
            ("Spam Detection", "✉️  Démo texte anglais"),
            ("Arabic Sentiment Analysis", "💬  Démo sentiment arabe"),
            ("About", "ⓘ  À propos du projet"),
        ]

        current_key = st.session_state.active_page
        labels_only = [lbl for _, lbl in nav_options]
        keys_only = [k for k, _ in nav_options]
        default_idx = keys_only.index(current_key) if current_key in keys_only else 0

        selected_label = st.radio(
            "Navigation",
            options=labels_only,
            index=default_idx,
            label_visibility="collapsed",
        )
        selected_key = keys_only[labels_only.index(selected_label)]
        if selected_key != st.session_state.active_page:
            st.session_state.active_page = selected_key
            st.rerun()

        st.markdown("---")
        st.caption("● Démonstration interactive")
    return selected_key
