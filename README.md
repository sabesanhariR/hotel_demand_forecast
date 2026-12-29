# Hotel Demand Forecast

*Disclaimer: A personal weekend project on public data. Treat the numbers as indicative, not definitive* 

This repo builds a LightGBM model that forecasts rooms sold per stay date for two hotels at 7, 30 and 60 days before arrival, and benchmarks it against simple baselines with a rolling time-based backtest.

## Data
This project uses the Kaggle "Hotel booking demand" dataset ([Jesse Mostipak's upload](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)): two hotels in Portugal (a resort hotel and a city hotel), with arrivals from July 2015 to August 2017.

The data originates from Antonio, N., Almeida, A. and Nunes, L. (2019), "Hotel Booking Demand Datasets", *Data in Brief*, Volume 22. The Kaggle copy was downloaded and cleaned by Thomas Mock and Antoine Bichat for #TidyTuesday (February 2020), so it may differ from the original published files. All figures in this repo use the Kaggle version (119,390 rows).

Licence: CC BY 4.0. No changes were made to the source file; all processing happens in the pipeline.
The data is not included in this repo. Download `hotel_bookings.csv` from the link above and save it as `input_files/hotel_bookings.csv`.

## Problem definition
- Target: room-nights occupied on a stay date, from bookings that were not cancelled and stayed at least one night. One booking is treated as one room.
- Forecast origin: 7, 30 or 60 days before the stay date.
- This is rooms sold, which is capped by capacity. It is not unconstrained demand.

## Method
1. Ingest and validate the raw file.
2. Build the daily demand table and a bookings table.
3. Rebuild rooms on the books at each forecast origin from booking and cancellation dates, so no future information is used.
4. Features: net rooms on the books, 7-day pickup, cancellation share, 28-day trailing level, lead, hotel, calendar and holiday flags.
5. Select features on a development set that excludes the test period.
6. LightGBM trained on remaining pickup (final rooms minus rooms on the books), compared with a direct model and three baselines.
7. Evaluate with 8 monthly folds (Jan to Aug 2017), training only on stay dates more than 60 days before each fold.
8. Bundle the final model with metadata into a pickle.

## Results (2017 backtest, 1,458 forecasts)
| Lead | Pickup model MAE | Pickup-ratio | Same-weekday mean | Last year | Reduction vs best baseline |
|---|---|---|---|---|---|
| 7 days | 5.77 | 8.82 | 17.08 | 21.55 | 35% |
| 30 days | 9.61 | 18.26 | 21.86 | 21.55 | 47% |
| 60 days | 13.32 | 27.96 | 34.63 | 21.55 | 38% |

Overall WAPE for the pickup model is 5.4%. 95% block-bootstrap intervals (7-day blocks) for the improvement over each baseline exclude zero at every lead. The direct and pickup variants are not distinguishable (all intervals include zero).

![30-day lead](docs/backtest_lead30.png)

## Limitations
- Two hotels, one country, eight test months, three lead times.
- The model under-forecasts on average by 3 to 6 rooms. The City hotel at 60 days is the weakest case (MAE 17.5).
- The pickup-ratio baseline is not seasonal, so a stronger baseline would narrow the gap.
- Stay length is the final recorded value, and capacity is the observed maximum.
- Interval offsets are residual percentiles from the backtest, not independently validated.
- The pickup-versus-direct choice was made on the backtest; hyperparameters are untuned.

## Run
Place the dataset at `input_files/hotel_bookings.csv`, then:
```bash
# Create a virtual environment
python -m venv .venv

# Activate it (choose based on your OS - and delete the other two)
    .venv\Scripts\activate # Windows (cmd)
    .venv\Scripts\Activate.ps1 # Windows (PowerShell)
    source .venv/bin/activate # macOS / Linux

# Install dependencies and run the full pipeline
pip install -r requirements.txt
python main.py
```

## Dashboard
After running `python main.py`, start the interactive viewer by running this command:

```bash
python app.py
```

Open http://127.0.0.1:8050. The Historical tab shows rooms occupied per night, with a date range slider and hotel filter. The Forecast tab shows out-of-sample backtest predictions (January to August 2017), with a nominal 90% band, an error panel and a data table. The band's coverage is in-sample and hasn't been tested. The dashboard's colours are an estimate from a website that I really liked ([RevOpt](https://www.getrevopt.com)) - these are not official brand values.

![Historical Trend tab](docs/app_historical.png)
![Forecast tab](docs/app_forecast.png)

## About this project
A weekend project to test how well an LLM assistant can build a demand-forecasting pipeline from dictated instructions. I dictated each step and the assistant (Perplexity - Claude Sonnet 5.5) wrote the code. I ran it, committed and pushed it, and pasted the console output back for review. Modelling decisions, such as what counts as demand, which rows to keep and how to split the data, were discussed and settled step by step. My own ML background probably made my instructions more precise than a beginner's, so this may overstate what a first-time user would get. I'd welcome a comparison with a repo built by someone without that experience.

*— Sabesh Rajamanikam, 27 Dec 2026*