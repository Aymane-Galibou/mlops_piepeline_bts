import pandas as pd

CATEGORICAL_COLS = [
    "origin_airport_id",
    "dest_airport_id",
    "airline_id",
    "dep_part_of_day",
]

NUMERIC_COLS = [
    "month",
    "quarter",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "days_to_nearest_holiday",
    "dep_hour",
    # "dep_hour_sin",
    # "dep_hour_cos",
    "distance",
    "crs_elapsed_time",
    "aircraft_daily_leg_num",
    "scheduled_turnaround_mins",
    "origin_hourly_scheduled_departures",
    "origin_airport_7d_delay_rate",
    "origin_airport_30d_delay_rate",
    "origin_airport_7d_avg_taxi_out",
    "airline_7d_delay_rate",
    "route_14d_delay_rate",
]
TARGET_COL = "is_delayed_15"

DATE_COL = "full_date"

FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

model_name= "lightgbm_model"


# it represent all the dataframe columns which are 25
SELECT_COLUMNS = FEATURE_COLS + [TARGET_COL] + [DATE_COL] + ['plane_id']


def get_query(start_date:pd.Timestamp,end_date:pd.Timestamp):
    cols_sql = ",\n".join(SELECT_COLUMNS)
    query = f"""
        SELECT
            {cols_sql}
        FROM bts_analytics.marts.mart_ml_flight_delay_features
        WHERE full_date >= '{start_date.strftime("%Y-%m-%d")}'
          AND full_date < '{end_date.strftime("%Y-%m-%d")}'
    """
    return query



