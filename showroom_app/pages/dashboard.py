import streamlit as st

from showroom_app.components.navigation import navigate_to


def render() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Showroom Intelligence • Outil d’aide à la décision</div>
            <h1 class="hero-title">Valorisez chaque véhicule avec plus de clarté.</h1>
            <p class="hero-subtitle">Comparez plusieurs estimations et préparez vos échanges de reprise avec vos clients.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="showroom-intro">
            <h2>Une estimation pensée pour le quotidien d’un showroom</h2>
            <p>
                Renseignez les caractéristiques d’un véhicule pour obtenir une estimation indicative
                et comparer les résultats de plusieurs modèles dans une seule interface.
            </p>
            <div class="showroom-benefits">
                <div class="showroom-benefit"><strong>🚘 Saisie guidée</strong><span>Marque, modèle, kilométrage et caractéristiques du véhicule.</span></div>
                <div class="showroom-benefit"><strong>📊 Comparaison claire</strong><span>Trois modèles présentés côte à côte pour éclairer l’analyse.</span></div>
                <div class="showroom-benefit"><strong>🤝 Appui à l’échange client</strong><span>Un point de départ pour discuter d’une reprise ou d’un prix de vente.</span></div>
            </div>
            <div class="showroom-disclaimer">
                Démonstration basée sur un jeu de données indien, avec des montants en Lakhs ₹.
                Les estimations sont indicatives et ne remplacent ni l’inspection du véhicule ni une
                calibration sur les données et le marché de votre showroom.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Ouvrir l’estimation véhicule  →", key="btn_dash_car_primary", type="primary", width="stretch"):
        navigate_to("Car Price Prediction")
        st.rerun()

    st.markdown("#### Autres démonstrations IA")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="dash-card">
                <span class="card-badge">Vision par ordinateur</span>
                <h3 class="card-title">📷 Classification d’images</h3>
                <p class="card-desc">
                    Chargez une image de fleur pour la comparer à plusieurs modèles de classification
                    et de regroupement d’images.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Découvrir la démo vision →", key="btn_dash_flower", width="stretch"):
            navigate_to("Flower Classification")
            st.rerun()

        st.write("")

        st.markdown(
            """
            <div class="dash-card">
                <span class="card-badge">Traitement du langage</span>
                <h3 class="card-title">✉️ Détection de messages indésirables</h3>
                <p class="card-desc">
                    Analysez un message en anglais et comparez les résultats de plusieurs modèles de traitement du texte.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Découvrir la démo texte →", key="btn_dash_spam", width="stretch"):
            navigate_to("Spam Detection")
            st.rerun()

    with col2:
        st.markdown(
            """
            <div class="dash-card">
                <span class="card-badge">Analyse de texte multilingue</span>
                <h3 class="card-title">💬 Analyse de sentiment arabe</h3>
                <p class="card-desc">
                    Évaluez le sentiment d’un avis rédigé en arabe grâce à une interface adaptée à l’écriture de droite à gauche.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Découvrir l’analyse de sentiment →", key="btn_dash_arabic", width="stretch"):
            navigate_to("Arabic Sentiment Analysis")
            st.rerun()
