import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import numpy as np

__all__ = ["build_features"]

# features derived
def build_features(
    df,                 
    aircraft_df=None,    # optional table of plane attributes (age, seats, engine type) joined on tail_num
    cutoff_hours=2,      # prediction time: how many hours before scheduled departure the forecast is made
):
        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        df["full_date"] = pd.to_datetime(df["full_date"])
        df["scheduled_dep_ts"] = pd.to_datetime(df["scheduled_dep_ts"])
        df["prediction_cutoff_ts"] = df["scheduled_dep_ts"] - pd.Timedelta(hours=cutoff_hours)

        #past 24h airport delay rate and flight volume before the cutoff time (no leakage)
        def airport_24h_stats(data, airport_col, prefix):
            data = data.sort_values([airport_col, "prediction_cutoff_ts", "flight_id"]).reset_index(drop=True)
            rolled = (
                data.set_index("prediction_cutoff_ts")
                .groupby(airport_col, sort=False)["is_delayed_15"]
                .rolling("24h", closed="left")
            )
            data[f"{prefix}_24h_delay_rate"] = rolled.mean().to_numpy()
            data[f"{prefix}_24h_flight_count"] = rolled.count().to_numpy()
            return data

        df = airport_24h_stats(df, "origin_airport_id", "origin_airport")
        df = airport_24h_stats(df, "dest_airport_id", "dest_airport")

        # past daily delay rates: airline (7D), route (14D), and plane (7D)
        def add_trailing_rate(data, group_cols, window, col_name):
            daily = (
                data.groupby(group_cols + ["full_date"], as_index=False, observed=True)
                .agg(n=("is_delayed_15", "count"), delayed=("is_delayed_15", "sum"))
                .sort_values(group_cols + ["full_date"])
                .reset_index(drop=True)
            )
            rolled = (
                daily.set_index("full_date")
                .groupby(group_cols, sort=False, observed=True)[["delayed", "n"]]
                .rolling(window, closed="left")
                .sum()
            )
            n_arr = rolled["n"].to_numpy(dtype=float)
            d_arr = rolled["delayed"].to_numpy(dtype=float)
            daily[col_name] = np.divide(d_arr, n_arr, out=np.full_like(d_arr, np.nan), where=n_arr > 0)

            return data.merge(daily[group_cols + ["full_date", col_name]], on=group_cols + ["full_date"], how="left")

        df = add_trailing_rate(df, ["airline_id"], "7D", "airline_7d_delay_rate")
        df = add_trailing_rate(df, ["origin_airport_id", "dest_airport_id"], "14D", "route_14d_delay_rate")
        df = add_trailing_rate(df, ["plane_id"], "7D", "plane_7d_delay_rate")

        # US federal holidays & distance to nearest holiday
        cal = USFederalHolidayCalendar()
        holidays = pd.DataFrame({
            "holiday_date": cal.holidays(
                start=df["full_date"].min() - pd.Timedelta(days=30),
                end=df["full_date"].max() + pd.Timedelta(days=30),
            )
        })

        dates = df[["full_date"]].drop_duplicates().sort_values("full_date")
        hol_df = pd.merge_asof(dates, holidays, left_on="full_date", right_on="holiday_date", direction="nearest")
        hol_df["days_to_nearest_holiday"] = (hol_df["full_date"] - hol_df["holiday_date"]).abs().dt.days
        hol_df["is_holiday"] = (hol_df["days_to_nearest_holiday"] == 0).astype(int)

        df = df.merge(hol_df[["full_date", "is_holiday", "days_to_nearest_holiday"]], on="full_date", how="left")

        if aircraft_df is not None:
            df = df.merge(aircraft_df, on="plane_id", how="left")

        return df.drop(columns=["prediction_cutoff_ts"])