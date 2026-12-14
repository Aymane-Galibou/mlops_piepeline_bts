from pydantic import BaseModel,ConfigDict,Field
from typing import Literal

class LightGbmInput(BaseModel):
  model_config=ConfigDict(arbitrary_types_allowed=True)
  origin_airport_id: float
  dest_airport_id: float
  airline_id: float
  dep_part_of_day: str
  month: int
  quarter: int
  day_of_week: int
  is_weekend: Literal[0,1]
  is_holiday: Literal[0,1]
  days_to_nearest_holiday: int
  dep_hour: float
  distance: float
  crs_elapsed_time: float
  aircraft_daily_leg_num: int
  scheduled_turnaround_mins: float
  origin_hourly_scheduled_departures: float
  origin_airport_7d_delay_rate: float
  origin_airport_30d_delay_rate: float
  origin_airport_7d_avg_taxi_out: float
  airline_7d_delay_rate: float
  route_14d_delay_rate: float
