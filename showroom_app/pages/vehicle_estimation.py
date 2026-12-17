import streamlit as st
import plotly.graph_objects as go

from showroom_app.utils.artifacts import load_car_artifacts
from showroom_app.utils.vehicle import _get_car_meta, predict_car_all_models


def render() -> None:
    st.markdown(
        """
        <div class="section-header">
            <h2 style="margin:0;">🚘 Estimation véhicule</h2>
            <p style="margin:4px 0 0 0; color:#627285;">
                Complétez les informations du véhicule pour comparer les estimations de trois modèles.
                Démonstration basée sur des données indiennes ; montants exprimés en Lakhs ₹.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    car_art = load_car_artifacts()
    for err in car_art["errors"]:
        st.warning(err)

    meta = _get_car_meta(car_art)
    max_year = int(meta.get("max_year", 2019))
    brand_opts = meta.get("brand_options") or ["Maruti", "Hyundai", "Honda", "Audi", "BMW", "Toyota", "Mahindra"]
    model_opts = meta.get("model_options") or ["Swift VDI", "Creta 1.6", "City 1.5", "A4 New", "XUV500 W8"]
    loc_opts = meta.get("location_options") or ["Mumbai", "Pune", "Chennai", "Delhi", "Bangalore"]
    fuel_opts = meta.get("fuel_options") or ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
    trans_opts = meta.get("transmission_options") or ["Manual", "Automatic"]
    owner_opts = meta.get("owner_options") or ["First", "Second", "Third", "Fourth & Above"]

    st.markdown("#### Informations du véhicule")
    with st.form("car_price_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            brand = st.selectbox("Marque", options=brand_opts)
            model_val = st.selectbox("Modèle", options=model_opts)
            location = st.selectbox("Ville / marché", options=loc_opts)
            year = st.number_input("Année", min_value=1990, max_value=max_year, value=min(2015, max_year), step=1)
        with c2:
            km_driven = st.number_input("Kilométrage (km)", min_value=0, max_value=10000000, value=45000, step=1000)
            fuel_type = st.selectbox("Carburant", options=fuel_opts)
            transmission = st.selectbox("Transmission", options=trans_opts)
            owner_type = st.selectbox("Nombre de propriétaires", options=owner_opts)
        with c3:
            mileage = st.number_input("Consommation (km/l ou km/kg)", min_value=0.1, max_value=60.0, value=18.5, step=0.1, format="%.2f")
            engine = st.number_input("Cylindrée (cc)", min_value=200.0, max_value=8000.0, value=1498.0, step=10.0, format="%.1f")
            power = st.number_input("Puissance (ch)", min_value=10.0, max_value=1000.0, value=110.0, step=1.0, format="%.2f")

        submitted = st.form_submit_button("Comparer les estimations", width="stretch")

    if submitted:
        user_payload = {
            "Brand": brand,
            "Model": model_val,
            "Location": location,
            "Year": year,
            "Kilometers_Driven": km_driven,
            "Fuel_Type": fuel_type,
            "Transmission": transmission,
            "Owner_Type": owner_type,
            "Mileage": mileage,
            "Engine": engine,
            "Power": power,
        }
        car_res = predict_car_all_models(user_payload, car_art)

        for note in car_res["prep_notes"]:
            st.info(note)

        card_cols = st.columns(3)
        chart_names = []
        chart_prices = []
        chart_colors = ["#3b82f6", "#a855f7", "#06b6d4"]

        for m_key, col_container in zip(["knn_sklearn", "lr_scratch", "lr_sklearn"], card_cols):
            m_info = car_res["models"].get(m_key)
            with col_container:
                if m_info and m_info["status"] == "ok":
                    price_val = m_info["price_lakhs"]
                    chart_names.append(m_info["title"])
                    chart_prices.append(price_val)
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-model-name">{m_info['title']}</div>
                            <div class="result-value">₹ {price_val:,.2f} Lakhs</div>
                            <div class="result-meta">Estimation indicative • modèle de démonstration</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif m_info:
                    st.error(f"**{m_info['title']}**: {m_info['message']}")

        if len(chart_prices) >= 2:
            spread = max(chart_prices) - min(chart_prices)
            st.markdown(
                f"""
                <div class="info-callout">
                    <b>Écart entre les modèles :</b> estimation basse <b>₹ {min(chart_prices):,.2f} Lakhs</b>,
                    estimation haute <b>₹ {max(chart_prices):,.2f} Lakhs</b>
                    (écart : <b>₹ {spread:,.2f} Lakhs</b>).
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.write("")
            fig_car = go.Figure(
                data=[
                    go.Bar(
                        x=chart_names,
                        y=chart_prices,
                        marker_color=chart_colors[: len(chart_prices)],
                        text=[f"₹ {p:,.2f} L" for p in chart_prices],
                        textposition="outside",
                    )
                ]
            )
            max_y = max(chart_prices) * 1.18 if max(chart_prices) > 0 else 10.0
            fig_car.update_layout(
                title="Comparaison des estimations (₹ Lakhs)",
                xaxis_title="Modèle d’estimation",
                yaxis_title="Prix estimé (₹ Lakhs)",
                yaxis=dict(range=[0, max_y]),
                template="plotly_white",
                paper_bgcolor="#ffffff",
                plot_bgcolor="#ffffff",
                height=390,
            )
            st.plotly_chart(fig_car, width="stretch")
