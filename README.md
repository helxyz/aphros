# Aphros: Mapping Surf from Space

*Aphros* is Greek for sea foam. This project reads breaking-wave foam in satellite imagery to
measure, forecast and find surf along the Southern California coast.

Surf forecasts rate a spot using a global wave model at the nearest offshore grid node, often
20–50 km out to sea. This project checks those forecasts against what actually happened at the
beach, measured from space. It turns nine years of Sentinel-2 imagery (2017–2025, 10 m pixels,
a pass every few days) into a record of breaking-wave foam at five Southern California breaks,
then grades the forecast against it and trains a model that does better.

**Breaks:** Rincon, Malibu (Surfrider), Huntington Beach Pier, Lower Trestles, Black's Beach
**Data:** Sentinel-2 L2A + Cloud Score+ (Google Earth Engine), ERA5 reanalysis (Copernicus),
CDIP wave buoys, NOAA tides, airport wind (IEM ASOS), Open-Meteo wave and wind forecasts
**Methods:** remote-sensing foam detection, rank correlation with bootstrap intervals,
per-break ridge and gradient-boosted models scored on held-out years, hand labelling and
label-based calibration, analog forecasting, coast-wide breaking-frequency mapping

## Results

About 2,200 clear-sky passes after removing cloud, smoke, fog and haze.

**1. The satellite measurement matches visual judgement.** 52 scenes were hand-labelled as
flat, small or good-size. Labelled size tracks measured surf-zone width closely (Spearman
ρ = 0.81–0.94 by break), and per-break width cutoffs fitted to the labels classify held-out
scenes correctly 80–91% of the time at four of the five breaks.

**2. A learned model beats the raw forecast at every break, and the nearest buoy at four of
five.** Inputs are forecast-only (ERA5 swell and wind, tide, time of year, swell and wind
angle relative to each beach). Each year is scored by a model trained on the other years.

| Break | Raw forecast | Nearby buoy | Learned (ridge) |
|---|---|---|---|
| Rincon | 0.66 | 0.71 | **0.76** |
| Malibu | 0.48 | 0.50 | **0.54** |
| Huntington | 0.64 | 0.62 | **0.75** |
| Lower Trestles | 0.65 | 0.65 | **0.72** |
| Black's | 0.48 | 0.69 | **0.81** |

*Spearman ρ between predicted and satellite-observed surf-zone width, held-out years.*
Deeper trees, random forests and a small neural net all scored lower than ridge: with a few
hundred passes per break, the extra flexibility overfits.

![Held-out scores](docs/figures/01_scores_heldout_years.png)

**3. It learns how each break is sheltered.** Without being told any geography, the model
picks up that Rincon is blocked from south swell, Malibu from west swell, and that Black's
(fed by the Scripps submarine canyon) favours west swell, which helps explain why the raw
forecast does worst there. Tide matters most at Huntington, which breaks bigger at low tide.

![Learned shelter map](docs/figures/02_learned_shelter_map.png)

**4. Hand-tuned forecast rules can make things worse.** Applying textbook swell windows
(only counting swell from directions each break is open to) lowered the forecast's accuracy
at four of the five breaks. The windows were too crude for how swell actually wraps into
each spot; letting the model learn the response from data worked better.

**5. Run on every morning in the forecast record**, not just cloud-free ones, the trained
model gives a daily surf history for each break.

![Reconstructed seasonality](docs/figures/03_reconstructed_seasonality.png)

## Live forecast (`python run.py forecast`)

Satellite imagery is only needed for training; predictions use forecast inputs alone. For each
of the next 7 days (`--days N`) and each break, `forecast` pulls the ECMWF wave forecast at the
model's training point offshore, wind at the beach, and NOAA tide predictions, and runs the
trained model at six times of day. The terminal shows the late-morning forecast (the hour the
model was trained and verified on) and the best time of day:

```
Sat 02 Jan  (11 am; best time from 7 am-5 pm)
  Black's Beach          small      ~  30 m surf zone  bigger than 48% of mornings    swell 1.5 m @ 13 s from 265°, tide 0.5 m, glassy 1 m/s  best 7 am
```

Size (flat / small / good-size) comes from the hand-label cutoffs; "bigger than X% of
mornings" compares against the model's predictions for every morning since 2017. Forecast
inputs are free from Open-Meteo (no key). Each run is saved to `data/forecasts/`, so future
Sentinel-2 passes can be used to score the live forecast. It also writes
`outputs/forecast_map.html`: pick a day and a time (7 am to 5 pm) and each break shows flat,
small or good-size, with the swell, tide, wind, the day's tide curve, the best time of day, and
how reliable the model is at that spot. Sentinel-2 passes in late morning, so 11 am is the only
time verified against imagery; other times apply the same model to that hour's swell, wind and
tide and are marked as estimates (dashed outline). Tide is learned across its full range, since
the late-morning pass samples every stage of the tide over the years; the afternoon sea breeze
is not, so afternoon estimates are the least certain. Run `python run.py analogs
--project P` once and each popup also shows "a past day like this": the Sentinel-2 photo from
that break's history whose whitewater best matches the forecast (analog forecasting).

Limitations: the model was trained on ERA5 reanalysis, and live forecasts from the same ECMWF
wave model can differ from it slightly; skill falls off with lead time as the forecast itself
does; Malibu is the least reliable break (see Limitations).

## Coast scan: finding surf from space (`python run.py coastscan --project P`)

Instead of five known breaks, scan the whole Southern California coast (Point Conception to the
border) with Sentinel-2 alone: no forecast, no buoys, no local knowledge. Waves break where the
seafloor makes them (reefs, points, sandbars), so those places show foam again and again.

1. The coastline is found from a Sentinel-2 water mask and cut into ~500 m cells.
2. For every 10 m pixel 30–700 m offshore, the same foam detector gives the share of clear passes
   (2022–2024) with breaking waves. Fixed bright objects are masked.
3. Each cell gets a surf score (how often its busiest spot breaks), winter vs summer, how far out
   it breaks, and whether breaking is concentrated (reef/point-like) or spread along a beach.
4. **Check:** the five known breaks should rank near the top. If they do, high-scoring unknown
   spots are worth a look.

Output: `data/coastscan.csv` and `outputs/coastscan_map.html`. The run takes one to two hours of
Earth Engine time and caches each chunk in `data/coastscan/`, so it can be stopped and resumed.
Offshore islands are skipped by default (`skip_boxes` in the config).

## Limitations and next steps

- **Point breaks.** At a point break, size shows up as how far out waves start breaking and
  how long the line peels, more than as foam width. An alternative breaking-zone measure
  (distance from the waterline to the outer break × share of the point covered by the foam
  line, ignoring shorebreak within 20 m of the waterline) is implemented as
  `size_measure: point`, but against the hand labels it scored below plain foam width
  (Malibu rank agreement 0.63 vs 0.78; Rincon 0.91 vs 0.94), so it is off by default. At
  Malibu the outer-break distance locked onto a fixed bright object ~159 m out near the pier.
  The detector now masks **fixed bright objects**: any pixel that reads as foam on at least
  80% of a reference year's clear passes (piers, moorings, rocks) is removed before measuring
  and shown in magenta on foam-overlay images. Malibu remains the weakest break: at 10 m
  resolution small and good days differ by a few pixels of foam, and its cutoffs rest on 11
  labels.
- **Wave quality.** Automatic clean/OK/messy labels from airport wind and buoy spectra agree
  with the hand labels only 48% of the time, while guessing from the break alone agrees 80%. At
  10 m resolution the imagery shows the *shape* of the foam (one connected band at a point
  break, broken sections at a beach break), not wind texture on the water. Next: a targeted
  labelling batch (windy days, more beach-break scenes) to separate the two.
- **Time of day.** Sentinel-2 passes at about 10:30–11 am local time, so "observed" means
  late-morning surf, usually before the afternoon sea breeze.
- **Detector failures.** Strong sun glint can hide foam, and haze or marine layer over the
  water can make a scene unreadable. Smoke, fog and land-haze scenes are filtered
  automatically; glint is not yet.

## Quick start

```bash
pip install -r requirements.txt
python run.py demo          # synthetic data, no accounts, ~5 s -> outputs/demo_synthetic/
python -m pytest -q
```

The demo runs on synthetic data and only shows that the code works end to end.

## Real run

| Step | Command | Needs |
|---|---|---|
| 1. Satellite foam | `python run.py whitewater --project YOUR_GCP_PROJECT` | Earth Engine account (free for academic use), `earthengine authenticate` |
| 2. Offshore model | `python run.py era5` | Copernicus CDS account + `~/.cdsapirc` (slow to queue; start this first) |
| 3. Buoys + tides | `python run.py insitu` | nothing |
| 4. Analysis | `python run.py analyze` | outputs from 1–3 in `data/` |
| 5. Learned model | `python run.py train` | same as step 4; writes to `outputs/train/` |

### Hand labels, calibration and quality

```bash
python run.py label --project P   # labelling page -> data/labels/label.html; save labels_<name>.csv into data/labels/
python run.py calibrate           # per-break size cutoffs + haze check -> data/labels/cutoffs.json
python run.py quality             # automatic clean/ok/messy labels -> data/quality_auto.csv
```

- **Cutoffs:** for each break, the surf-zone widths that best separate the flat / small /
  good-size labels, with leave-one-out accuracy. `analyze` and `train` use them automatically.
- **Haze test:** the whitewater step records land texture behind each beach; haze washes it
  out, so scenes below `haze_sharpness_min` (60% of the break's usual) are dropped.
- **Automatic quality:** wind at the nearest airport plus the buoy's wave spectrum at each
  pass. Fresh onshore or cross wind, or real wind chop (wave height at periods ≤ 8 s) with
  onshore wind, is messy; glassy, or offshore with groundswell, is clean; everything else is
  OK. Thresholds are under `quality:` in `config/breaks.yaml`.

## Layout

```
config/breaks.yaml          study sites, thresholds, buoy and airport choices
src/surfbreak/
  whitewater_gee.py         Sentinel-2 + Cloud Score+ foam metrics (Earth Engine)
  era5.py                   ERA5 swell + wind at the nearest ocean grid node
  insitu.py                 CDIP buoys (OPeNDAP), NOAA tides, interpolation
  rating.py                 forecast-style rating: breaker height, swell window, wind class
  join.py                   one row per pass: observed + model + buoy + tide, quality filters
  analysis.py               metrics + figures
  learn.py                  learned models, held-out-year scores, shelter map, daily record
  labeling.py               scene sampling + browser labelling page
  calibrate.py              label-fitted cutoffs, haze check
  quality.py                airport wind + buoy spectra -> automatic quality labels
  forecast.py               live forecast: trained model on ECMWF wave + wind and NOAA tides
  coastscan.py              find surf along the whole coast from Sentinel-2 alone
  webmap.py                 Leaflet map
  config.py, synthetic.py   config loading, demo data
run.py                      command line
```
