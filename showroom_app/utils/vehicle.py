import numpy as np
import pandas as pd

def _get_car_meta(car_artifacts: dict) -> dict:
    for b in car_artifacts["models"].values():
        if isinstance(b, dict) and isinstance(b.get("meta"), dict):
            return b["meta"]
    return {}


def preprocess_car_input(user_input: dict, meta: dict) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    max_year = int(meta.get("max_year", 2019))
    car_year = int(user_input["Year"])
    car_age = float((max_year + 1) - car_year)

    km_raw = float(user_input["Kilometers_Driven"])
    km_bounds = meta.get("km_bounds")
    if isinstance(km_bounds, (list, tuple)) and len(km_bounds) == 2:
        low_b, high_b = float(km_bounds[0]), float(km_bounds[1])
        km_clipped = float(np.clip(km_raw, low_b, high_b))
        if km_clipped != km_raw:
            notes.append(
                f"Kilometers_Driven clipped from {km_raw:,.0f} to training IQR bounds [{low_b:,.0f}, {high_b:,.0f}]."
            )
    else:
        km_clipped = km_raw

    km_per_year = float(km_clipped / (car_age + 1.0))

    brand = str(user_input["Brand"]).strip()
    model_name = str(user_input["Model"]).strip()
    location = str(user_input["Location"]).strip()
    fuel_type = str(user_input["Fuel_Type"]).strip()
    transmission = str(user_input["Transmission"]).strip()
    owner_str = str(user_input["Owner_Type"]).strip()

    owner_map = meta.get("owner_map", {"First": 1, "Second": 2, "Third": 3, "Fourth & Above": 4})
    owner_val = owner_map.get(owner_str, 1)

    row_dict = {
        "Location": location,
        "Kilometers_Driven": km_clipped,
        "Fuel_Type": fuel_type,
        "Transmission": transmission,
        "Owner_Type": owner_val,
        "Mileage": float(user_input["Mileage"]),
        "Engine": float(user_input["Engine"]),
        "Power": float(user_input["Power"]),
        "Brand": brand,
        "Model": model_name,
        "Car_Age": car_age,
        "Km_per_Year": km_per_year,
    }
    df_row = pd.DataFrame([row_dict])

    ohe_cols = meta.get("ohe_cols", ["Transmission", "Fuel_Type"])
    encoder = meta.get("encoder")
    if encoder is not None and all(c in df_row.columns for c in ohe_cols):
        encoded_arr = encoder.transform(df_row[ohe_cols])
        encoded_df = pd.DataFrame(
            encoded_arr, columns=encoder.get_feature_names_out(ohe_cols), index=df_row.index
        )
        df_row = pd.concat([df_row.drop(columns=ohe_cols), encoded_df], axis=1)

    target_encoders = meta.get("target_encoders", {})
    global_mean = float(target_encoders.get("global_mean", 2.0))
    brand_fallback = target_encoders.get("brand_fallback", {})
    loc_map = target_encoders.get("Location", {})
    brand_map = target_encoders.get("Brand", {})
    model_map = target_encoders.get("Model", {})

    if "Location" in df_row.columns:
        df_row["Location"] = float(loc_map.get(location, global_mean))
    if "Brand" in df_row.columns:
        df_row["Brand"] = float(brand_map.get(brand, global_mean))
    if "Model" in df_row.columns:
        if model_name in model_map:
            df_row["Model"] = float(model_map[model_name])
        elif brand in brand_fallback:
            df_row["Model"] = float(brand_fallback[brand])
        elif brand in brand_map:
            df_row["Model"] = float(brand_map[brand])
        else:
            df_row["Model"] = global_mean

    encoded_cols = meta.get("encoded_cols")
    if encoded_cols:
        for col in encoded_cols:
            if col not in df_row.columns:
                df_row[col] = 0.0
        df_row = df_row[encoded_cols]

    return df_row.astype(float), notes


def predict_car_all_models(user_input: dict, car_artifacts: dict) -> dict:
    meta = _get_car_meta(car_artifacts)
    x_encoded, prep_notes = preprocess_car_input(user_input, meta)
    results = {"prep_notes": prep_notes, "encoded_shape": x_encoded.shape, "models": {}}

    order = [
        ("knn_sklearn", "KNN Regressor (scikit-learn)"),
        ("lr_scratch", "Linear Regression (From Scratch)"),
        ("lr_sklearn", "Linear Regression (scikit-learn)"),
    ]

    for key, fallback_title in order:
        bundle = car_artifacts["models"].get(key)
        if bundle is None:
            results["models"][key] = {
                "status": "error",
                "title": fallback_title,
                "message": f"Artifact `{key}` is not loaded.",
            }
            continue
        try:
            model_name = bundle.get("model_name", fallback_title) if isinstance(bundle, dict) else fallback_title
            model = bundle["model"] if isinstance(bundle, dict) else bundle
            scaler = bundle.get("scaler") if isinstance(bundle, dict) else None
            poly = bundle.get("poly") if isinstance(bundle, dict) else None
            use_poly = bool(bundle.get("use_poly", False)) if isinstance(bundle, dict) else False

            if use_poly and poly is not None:
                x_step = poly.transform(x_encoded)
            else:
                x_step = x_encoded.to_numpy(dtype=float) if key == "knn_sklearn" else x_encoded

            x_scaled = scaler.transform(x_step) if scaler is not None else x_step
            log_pred = float(np.asarray(model.predict(x_scaled)).reshape(-1)[0])
            price_lakhs = float(np.expm1(log_pred))

            results["models"][key] = {
                "status": "ok",
                "title": model_name,
                "price_lakhs": price_lakhs,
                "log_pred": log_pred,
                "input_dims": x_scaled.shape[1],
            }
        except Exception as exc:
            results["models"][key] = {
                "status": "error",
                "title": fallback_title,
                "message": f"Prediction failed: {exc}",
            }

    return results
