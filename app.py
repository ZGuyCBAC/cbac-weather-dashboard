import re
from html import unescape
import math
from io import StringIO
from datetime import datetime, timedelta, time, date
import time as time_module
from zoneinfo import ZoneInfo

import pandas as pd
import numpy as np
import requests
import streamlit as st
import plotly.graph_objects as go

MT = ZoneInfo('America/Denver')
UTC = ZoneInfo('UTC')
CAIC_TABLE = 'https://stations.avalanche.state.co.us/tabular.php'
CAIC_IDS = {'Irwin Guides': 'CAIRW', 'Elkton': 'CAELT', 'Scarp Ridge': 'CASCP',
            'Cinnamon': 'CACNM', 'Carbonate Hill': 'CACBH', 'CBMR': 'CACB1'}
USGS_IV_BASE = 'https://waterservices.usgs.gov/nwis/iv/'
USGS_SITES = {'Lake Irwin USGS': '385303107060301', 'Taylor Pass': '390012106455401'}

# Raw observation pages provided by the forecast team. These are reference
# links only; they do not change the API sources used by the dashboard.
STATION_RAW_URLS = {
    'Lake Irwin USGS': 'https://waterdata.usgs.gov/monitoring-location/USGS-385303107060301/#period=P7D&showMedian=true&dataTypeId=continuous-72189-0&showFieldMeasurements=true',
    'Irwin Guides': 'https://stations.avalanche.state.co.us/station.php?plot=hourly&st=CAIRW&unit=e&area=caic&title=Irwin+Guides+StudyPlot+%28IrwinGuide%29+10423+ft',
    'Schofield Pass': 'https://wcc.sc.egov.usda.gov/reportGenerator/view/customSingleStationReport/hourly/737:co:SNTL/-167,0/WTEQ::value,SNWD::value,PREC::value,TOBS::value',
    'Elkton': 'https://stations.avalanche.state.co.us/station.php?plot=hourly&st=CAELT&unit=e&area=caic&title=Dan+K+-+Elkton+%28DanK%29+11147+ft',
    'Scarp Ridge': 'https://stations.avalanche.state.co.us/station.php?plot=hourly&st=CASCP&unit=e&area=caic&title=Irwin+Guides+RidgeTop+%28IrwinGuide%29+11985+ft',
    'Cinnamon': 'https://stations.avalanche.state.co.us/station.php?plot=hourly&st=CACNM&unit=e&area=caic&title=Cinnamon+Mtn+%28RMBL%29+12301+ft',
    'Castle Peak': 'https://wcc.sc.egov.usda.gov/reportGenerator/view/customSingleStationReport/hourly/1326:co:SNTL/-167,0/WTEQ::value,SNWD::value,PREC::value,TOBS::value',
    'Butte': 'https://wcc.sc.egov.usda.gov/reportGenerator/view/customSingleStationReport/hourly/380:co:SNTL/-167,0/WTEQ::value,SNWD::value,PREC::value,TOBS::value',
    'Upper Taylor': 'https://wcc.sc.egov.usda.gov/reportGenerator/view/customSingleStationReport/hourly/1141:co:SNTL/-167,0/WTEQ::value,SNWD::value,PREC::value,TOBS::value',
    'Carbonate Hill': 'https://stations.avalanche.state.co.us/station.php?plot=hourly&st=CACBH&unit=e&area=caic&title=Jan+P-Carbonate+Hill+%28CBAC%29+12703+ft',
    'Taylor Pass': 'https://waterdata.usgs.gov/monitoring-location/USGS-390012106455401/#period=P7D&showMedian=true&dataTypeId=continuous-00020-0&showFieldMeasurements=true',
    'CBMR': 'https://stations.avalanche.state.co.us/station.php?plot=hourly&st=CACB1&unit=e&area=caic',
}


def station_link(name):
    """Append a harmless fragment label for Streamlit's LinkColumn regex.

    LinkColumn displays a regex capture from the URL rather than a separate
    label field. Adding a fragment label lets us display the actual station
    name, while retaining the raw data page's original query and fragment.
    """
    url = STATION_RAW_URLS.get(name)
    if not url:
        return ''
    separator = '&' if '#' in url else '#'
    return f'{url}{separator}cbac_station={name}'


st.set_page_config(page_title='CBAC Weather Dashboard', layout='wide')
st.title('CBAC Weather Dashboard')
st.caption('Northwest & Southeast Mountains · Mountain Time')


def analysis_end(mode, chosen_date=None):
    now = datetime.now(MT)
    if mode == 'Current':
        return now
    if mode == 'Historical':
        return datetime.combine(chosen_date, time(5, 0), tzinfo=MT)
    hour = 17 if mode == '5 PM' else 5
    anchor = datetime.combine(now.date(), time(hour, 0), tzinfo=MT)
    if now < anchor:
        anchor -= timedelta(days=1)
    return anchor


# CAIC authorized access to its public hourly observation tables. The table
# lists local Mountain Time and English units. Only original readings are used:
# Sno24 and Pcp24 are rolling values, NOT cumulative gauge measurements.
CAIC_FIELDS = {
    'Temp': 'air_temp_set_1',
    'Spd': 'wind_speed_set_1',
    'Dir': 'wind_direction_set_1',
    'Gst': 'wind_gust_set_1',
    'SnoHt': 'snow_depth_set_1',
    'SWE': 'snow_water_equiv_set_1',
    'PcpAc': 'precip_accumulated_set_1',
    'Pcp1': 'precip_intervals_set_1',
}


def parse_caic_table(html):
    """Parse the fixed-column preformatted table, preserving missing fields."""
    header = re.search(r'<font[^>]*>\s*Date\s+Time\s*([^<]*)</font>', html, re.I)
    if not header:
        raise ValueError('CAIC observation table not recognized')
    fields = unescape(header.group(1)).split()
    selected = {i: CAIC_FIELDS[k] for i, k in enumerate(fields) if k in CAIC_FIELDS}
    if not selected:
        return pd.DataFrame()
    rows = []
    for line in re.findall(r'<span[^>]*>(.*?)</span>', html, re.I | re.S):
        parts = unescape(line).split()
        # Date is YYYY Mon DD hh:mm am/pm, then one token per column.
        # An unrecognized row is skipped rather than shifting its measurements.
        if len(parts) != 5 + len(fields):
            continue
        try:
            local = datetime.strptime(' '.join(parts[:5]), '%Y %b %d %I:%M %p')
        except ValueError:
            continue
        row = {'time': local}
        for i, col in selected.items():
            try:
                value = float(parts[5+i])
                row[col] = value if np.isfinite(value) and value > -9999 else np.nan
            except ValueError:
                row[col] = np.nan
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    # CAIC has no offset in its display. Drop the ambiguous fall-back hour
    # rather than assign an incorrect UTC time to an observation.
    frame['time'] = pd.to_datetime(frame['time']).dt.tz_localize(
        MT, ambiguous='NaT', nonexistent='NaT').dt.tz_convert(UTC)
    if 'wind_direction_set_1' in frame:
        frame.loc[~frame['wind_direction_set_1'].between(0, 360), 'wind_direction_set_1'] = np.nan
    return (frame.dropna(subset=['time']).dropna(how='all', subset=list(selected.values()))
            .drop_duplicates('time', keep='first').sort_values('time').reset_index(drop=True))


def temperature_windows(mode):
    """Return (low hours, high hours) for the selected analysis mode."""
    if mode in ('5 AM', 'Historical'):
        return 12, 24
    if mode == '5 PM':
        return 24, 12
    return 24, 24


@st.cache_data(ttl=900, show_spinner=False)
def caic_timeseries(station_id, end_hour):
    # 72 hours covers the 48-hour snow-estimator baseline and QC lookback.
    # None of these CAIC stations currently reports SWE, so there is no need
    # to download months of gauge history for the PWL or storm-SWE products.
    # The hour-rounded cache key avoids a new request on every Current rerun.
    try:
        response = requests.get(CAIC_TABLE, params={
            'st': station_id, 'date': end_hour.astimezone(MT).strftime('%Y-%m-%d %H'),
            'unit': 'e', 'area': 'caic', 'range': 72,
        }, headers={'User-Agent': 'CBAC-Weather-Dashboard/1.0 (approved weather data retrieval)'}, timeout=30)
        response.raise_for_status()
        return parse_caic_table(response.text)
    except Exception as exc:
        # Do not surface raw URLs, parameters, response bodies, or credentials.
        st.warning(f'CAIC {station_id}: observation retrieval failed ({type(exc).__name__}).')
        return pd.DataFrame()


@st.cache_data(ttl=900, show_spinner=False)
def _snotel_csv_success(station_id, start_offset, end_offset):
    """Fetch one NRCS hourly-report segment; cache successful responses only."""
    url = (
        'https://wcc.sc.egov.usda.gov/reportGenerator/'
        'view_csv/customSingleStationReport/hourly/'
        f'{station_id}:co:SNTL/{start_offset},{end_offset}/'
        'WTEQ::value,SNWD::value,PREC::value,TOBS::value'
    )
    headers = {
        'User-Agent': 'CBAC-Weather-Dashboard/1.0 (SNOTEL observation retrieval)',
        'Accept': 'text/csv,text/plain,*/*',
    }
    retryable_statuses = {429, 500, 502, 503, 504}
    last_error = None
    for attempt in range(3):
        try:
            # Fail quickly when the NRCS host cannot be reached. A connection
            # timeout is not helped by retrying every remaining history chunk.
            response = requests.get(url, headers=headers, timeout=(5, 30))
            if response.status_code in retryable_statuses:
                response.raise_for_status()
            response.raise_for_status()
            return response.text
        except requests.exceptions.HTTPError as exc:
            last_error = exc
            status = exc.response.status_code if exc.response is not None else None
            if status not in retryable_statuses or attempt == 2:
                raise
        except requests.exceptions.ConnectTimeout:
            # Let the wrapper cache this failure briefly, then stop this
            # station's remaining chunks in snotel_timeseries.
            raise
        except requests.exceptions.ReadTimeout as exc:
            last_error = exc
            if attempt == 2:
                raise
        except requests.exceptions.ConnectionError:
            # DNS/socket failures are also unlikely to improve by requesting
            # every subsequent segment. Treat them like a connection timeout.
            raise
        time_module.sleep(2 ** attempt)
    raise last_error


def _snotel_csv(station_id, start_offset, end_offset):
    """Return CSV, or None when this session recently failed to connect."""
    failure_key = f'{station_id}:{start_offset}:{end_offset}'
    failures = st.session_state.setdefault('_snotel_connection_failures', {})
    if failures.get(failure_key, 0) > time_module.time():
        return None
    try:
        return _snotel_csv_success(station_id, start_offset, end_offset)
    except (requests.exceptions.ConnectTimeout, requests.exceptions.ConnectionError):
        # Suppress repeat attempts for this segment for one minute on reruns.
        failures[failure_key] = time_module.time() + 60
        return None


def snotel_timeseries(station_id, hours_back):
    """Retrieve SNOTEL history in 72-hour segments to limit NRCS report load.

    Failed segments are retried by _snotel_csv. If a segment still fails, keep
    the other successful segments and report the gap rather than discarding
    the station's entire history.
    """
    chunk_hours = 72
    frames = []
    failed_segments = []
    start_offset = -int(hours_back)
    segments_attempted = 0

    while start_offset < 0:
        end_offset = min(start_offset + chunk_hours, 0)
        segments_attempted += 1
        try:
            csv_text = _snotel_csv(station_id, start_offset, end_offset)
            if csv_text is None:
                failed_segments.append(
                    f'{start_offset} to {end_offset}h: NRCS connection unavailable; '
                    'skipped remaining history segments'
                )
                break
            raw = pd.read_csv(StringIO(csv_text), comment='#')
            if raw.empty or len(raw.columns) < 5:
                raise ValueError('No usable hourly data in NRCS report segment')
            frame = raw.iloc[:, :5].copy()
            frame.columns = ['time', 'swe', 'snow_depth', 'precip_accum', 'air_temp']
            timestamps = pd.to_datetime(frame['time'], errors='coerce')
            frame['time'] = timestamps.dt.tz_localize(
                MT, ambiguous='NaT', nonexistent='NaT'
            ).dt.tz_convert(UTC)
            for col in ['swe', 'snow_depth', 'precip_accum', 'air_temp']:
                frame[col] = pd.to_numeric(frame[col], errors='coerce')
            frame = frame.dropna(subset=['time'])
            if not frame.empty:
                frames.append(frame)
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else 'unknown'
            detail = ''
            if exc.response is not None:
                detail = re.sub(r'\s+', ' ', exc.response.text[:180]).strip()
            failed_segments.append(f'{start_offset} to {end_offset}h: HTTP {status}' + (f' ({detail})' if detail else ''))
        except Exception as exc:
            failed_segments.append(
                f'{start_offset} to {end_offset}h: {type(exc).__name__}: {exc}'
            )
        start_offset = end_offset

    if failed_segments:
        total_segments = math.ceil(hours_back / chunk_hours)
        connection_stopped = any('skipped remaining history segments' in item for item in failed_segments)
        if connection_stopped:
            summary = (
                f'NRCS SNOTEL {station_id}: connection unavailable; stopped after '
                f'{segments_attempted} of {total_segments} history segments to avoid '
                'repeated long timeouts. '
            )
        else:
            summary = (
                f'NRCS SNOTEL {station_id}: {len(failed_segments)} of '
                f'{total_segments} history segments failed after retries. '
            )
        st.warning(summary + '; '.join(failed_segments[:3]))
    if not frames:
        return pd.DataFrame(columns=['time', 'swe', 'snow_depth', 'precip_accum', 'air_temp'])

    combined = pd.concat(frames, ignore_index=True)
    return (combined.drop_duplicates('time', keep='last')
            .sort_values('time').reset_index(drop=True))


@st.cache_data(ttl=900, show_spinner=False)
def usgs_timeseries(site_id, start, end):
    """Retrieve USGS instantaneous values and normalize to Synoptic-like columns.

    USGS snow depth is meters, SWE is millimeters, air temperature is Celsius;
    the dashboard uses inches, inches, Fahrenheit, and mph respectively.
    Hourly last-valid readings avoid treating subhourly samples as hourly
    increments or overweighting high-frequency wind stations.
    """
    codes = {
        '00020': ('air_temp_set_1', 'temperature'),
        '00035': ('wind_speed_set_1', 'wind'),
        '00036': ('wind_direction_set_1', 'direction'),
        '72189': ('snow_depth_set_1', 'depth'),
        '72341': ('snow_water_equiv_set_1', 'swe'),
    }
    params = {
        'format': 'json', 'sites': site_id,
        'parameterCd': ','.join(codes),
        'startDT': start.astimezone(UTC).strftime('%Y-%m-%dT%H:%MZ'),
        'endDT': end.astimezone(UTC).strftime('%Y-%m-%dT%H:%MZ'),
    }
    try:
        response = requests.get(USGS_IV_BASE, params=params, timeout=50)
        response.raise_for_status()
        series = response.json().get('value', {}).get('timeSeries', [])
        columns = {}
        for entry in series:
            variable = entry.get('variable', {})
            code_items = variable.get('variableCode', [])
            code = str(code_items[0].get('value', '')) if code_items else ''
            if code not in codes:
                continue
            column, kind = codes[code]
            unit = str(variable.get('unit', {}).get('unitCode', '')).lower().strip()
            observations = []
            for group in entry.get('values', []):
                for item in group.get('value', []):
                    try:
                        value = float(item['value'])
                        stamp = pd.to_datetime(item['dateTime'], utc=True)
                        if not np.isfinite(value) or pd.isna(stamp) or value <= -9999:
                            continue
                        if kind == 'temperature':
                            value = value * 9 / 5 + 32 if unit not in ('deg f', 'degf', 'fahrenheit') else value
                        elif kind == 'depth':
                            value *= 39.3700787 if unit in ('m', 'meter', 'meters') else (1 / 25.4 if unit == 'mm' else 1)
                        elif kind == 'swe':
                            value *= 1 / 25.4 if unit in ('mm', 'millimeter', 'millimeters') else (39.3700787 if unit == 'm' else 1)
                        elif kind == 'wind':
                            if unit in ('m/s', 'mps'):
                                value *= 2.2369363
                            elif unit in ('km/h', 'km/hr'):
                                value *= 0.621371
                            elif unit in ('knots', 'knot', 'kt'):
                                value *= 1.15078
                        observations.append((stamp, value))
                    except (ValueError, TypeError, KeyError):
                        continue
            if not observations:
                continue
            part = pd.DataFrame(observations, columns=['time', column])
            part = part.drop_duplicates('time', keep='last').set_index('time')[column]
            if column in columns:
                columns[column] = columns[column].combine_first(part)
            else:
                columns[column] = part
        if not columns:
            return pd.DataFrame()
        frame = pd.concat(columns.values(), axis=1)
        frame.columns = list(columns)
        # USGS samples can be subhourly; align to one value per UTC hour.
        frame = frame.sort_index().resample('1h').last().dropna(how='all')
        return frame.reset_index().rename(columns={'index': 'time'})
    except Exception as exc:
        st.warning(f'USGS {site_id}: observation retrieval failed ({type(exc).__name__}).')
        return pd.DataFrame()


def numeric_window(df, col, start, end):
    if col not in df.columns:
        return pd.Series(dtype=float)
    return df.loc[(df['time'] > start) & (df['time'] <= end), col].dropna()


def boundary_value(df, col, target):
    if col not in df.columns:
        return None
    valid = df.loc[df['time'] <= target + timedelta(hours=1), ['time', col]].dropna().copy()
    if valid.empty:
        return None
    differences = (valid['time'] - target).abs()
    idx = differences.idxmin()
    if differences.loc[idx] > pd.Timedelta(hours=2):
        return None
    return float(valid.loc[idx, col])


def change_over_window(df, col, start, end):
    a, b = boundary_value(df, col, start), boundary_value(df, col, end)
    return None if a is None or b is None else b - a


def average_wind_direction(df, start, end):
    cols = ['time', 'wind_direction_set_1', 'wind_speed_set_1']
    if not all(c in df.columns for c in cols):
        return None
    wind = df.loc[(df['time'] > start) & (df['time'] <= end), cols].dropna()
    wind = wind.loc[
        wind['wind_direction_set_1'].between(0, 360)
        & (wind['wind_speed_set_1'] > 0)
    ]
    if wind.empty:
        return None
    angles = wind['wind_direction_set_1'] * math.pi / 180
    speeds = wind['wind_speed_set_1']
    x = (speeds * angles.map(math.sin)).sum()
    y = (speeds * angles.map(math.cos)).sum()
    if speeds.sum() <= 0 or math.hypot(x, y) / speeds.sum() < 0.1:
        return None
    return (math.degrees(math.atan2(x, y)) + 360) % 360


COMPASS_16 = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
              'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']


def compass_direction(degrees):
    if degrees is None or pd.isna(degrees):
        return None
    return COMPASS_16[int((degrees % 360 + 11.25) // 22.5) % 16]


def whole(value):
    return None if value is None or pd.isna(value) else int(math.floor(float(value) + 0.5))


def wind_mean(value):
    """Preserve light nonzero winds that would otherwise round to 0 mph."""
    if value is None or pd.isna(value):
        return None
    speed = float(value)
    return round(speed, 1) if 0 < speed < 1 else whole(speed)


def tenth(value):
    return None if value is None or pd.isna(value) else round(float(value), 1)


def synoptic_column(df, prefixes):
    """Choose a populated Synoptic sensor set, preferring set_1."""
    for prefix in prefixes:
        candidates = [c for c in df.columns if c == prefix or c.startswith(prefix + '_set_')]
        candidates.sort(key=lambda c: (c != prefix + '_set_1', c))
        for col in candidates:
            if df[col].notna().any():
                return col
    return None


def synoptic_precip(df, start, end):
    """Use cumulative precipitation if available; otherwise sum interval totals."""
    cumulative = synoptic_column(df, ['precip_accumulated', 'precip_accum'])
    if cumulative:
        delta = change_over_window(df, cumulative, start, end)
        if delta is not None and delta >= 0:
            return delta
    # Derived intervals are non-overlapping consecutive increments. Sum only
    # intervals wholly inside the analysis window, when boundaries are covered.
    intervals = synoptic_column(df, ['precip_intervals'])
    if intervals:
        end_hour = pd.Timestamp(end).floor('h')
        hours = int(round((end - start).total_seconds() / 3600))
        targets = pd.date_range(end=end_hour, periods=hours, freq='h')
        series = hourly_observations(df, intervals, targets)
        # CAIC Pcp1 is a one-hour total, not a running gauge amount.
        # Missing hourly totals are unknown, never silently assumed zero.
        if len(series) == hours and series.notna().all():
            return max(0.0, float(series.sum()))
    return None


def qc_sensor_columns(df, source):
    """Return columns and rules for available measurements."""
    rules = {}
    if source == 'NRCS SNOTEL':
        rules = {'snow_depth': ('Snow depth', 4.0),
                 'swe': ('SWE', 0.4),
                 'air_temp': ('Temperature', 25.0),
                 'precip_accum': ('Precipitation', 0.4)}
    else:
        for prefixes, label, limit in [
            (['snow_depth'], 'Snow depth', 4.0),
            (['snow_water_equiv', 'snow_water_equivalent'], 'SWE', 0.4),
            (['air_temp'], 'Temperature', 25.0),
            (['precip_accumulated', 'precip_accum'], 'Precipitation', 0.4),
            (['precip_intervals'], 'Hourly precipitation', None),
            (['wind_speed'], 'Wind speed', None),
            (['wind_gust'], 'Wind gust', None),
        ]:
            col = synoptic_column(df, prefixes)
            if col:
                rules[col] = (label, limit)
    return rules


def quality_control(df, source, end):
    """Flag bad raw observations; don't invent replacement measurements.

    Rate tests apply to consecutive readings separated by <= 90 minutes.
    Suspect readings become NaN. A suspicious step persists as flagged until
    the sensor returns near the last accepted observation. Flagged windows
    are withheld, not silently recomputed using a different endpoint.
    """
    if df.empty:
        return df, [], {}
    clean = df.copy().sort_values('time').reset_index(drop=True)
    clean['time'] = pd.to_datetime(clean['time'], utc=True)
    cutoff = end.astimezone(UTC)
    clean = clean.loc[clean['time'] <= cutoff].copy().reset_index(drop=True)
    flags = []
    bad_times = {}
    rules = qc_sensor_columns(clean, source)

    for col, (label, limit) in rules.items():
        if col not in clean:
            continue
        vals = pd.to_numeric(clean[col], errors='coerce')
        rejected = set()
        last_good_idx = None
        for i in range(len(clean)):
            value = vals.iloc[i]
            if pd.isna(value):
                continue
            reason = None
            if label == 'Hourly precipitation' and abs(value) > 0.4 + 1e-8:
                reason = 'hourly precipitation outside ±0.4 in'
            elif label == 'Wind speed' and (value < 0 or value > 90):
                reason = 'outside 0–90 mph'
            elif label == 'Wind gust' and (value < 0 or value > 140):
                reason = 'outside 0–140 mph'
            elif label == 'Wind speed' and i > 0:
                # Compare consecutive raw hourly readings; a rejected spike must
                # not make subsequent ordinary readings appear to be new spikes.
                previous_idx = i - 1
                stamp = clean['time'].iloc[i]
                elapsed = (stamp - clean['time'].iloc[previous_idx]).total_seconds() / 3600
                subhourly = elapsed < 0.75
                if subhourly:
                    # Some CAIC stations report every 15 minutes. Compare with
                    # the reading one hour earlier instead of extrapolating a
                    # short-term fluctuation into an hourly speed increase.
                    target = stamp - pd.Timedelta(hours=1)
                    j = clean['time'].searchsorted(target)
                    candidates = [k for k in (j-1, j) if 0 <= k < i]
                    if candidates:
                        previous_idx = min(candidates, key=lambda k: abs(clean['time'].iloc[k] - target))
                        elapsed = (stamp - clean['time'].iloc[previous_idx]).total_seconds() / 3600
                previous = vals.iloc[previous_idx]
                if pd.notna(previous) and 0.75 <= elapsed <= 1.5 and (value - previous) > (50 if subhourly else 50 * elapsed):
                    reason = f'+{value - previous:.1f} mph in {elapsed:.2f} h (limit +50 mph per hourly comparison)'
            elif label == 'Precipitation' and last_good_idx is not None:
                elapsed = (clean['time'].iloc[i] - clean['time'].iloc[last_good_idx]).total_seconds() / 3600
                delta = value - vals.iloc[last_good_idx]
                if 0 < elapsed <= 1.5 and abs(delta) > 0.4 * elapsed + 1e-8:
                    reason = f'{delta:+.2f} in {elapsed:.2f} h (limit ±0.4 in/h)'
            elif limit is not None and last_good_idx is not None:
                elapsed = (clean['time'].iloc[i] - clean['time'].iloc[last_good_idx]).total_seconds() / 3600
                # Compare consecutive samples, not arbitrary multi-hour gaps.
                if 0 < elapsed <= 1.5:
                    delta = value - vals.iloc[last_good_idx]
                    if abs(delta) > limit * elapsed + 1e-8:
                        unit = '°F' if label == 'Temperature' else 'in'
                        reason = f'{delta:+.2f} {unit} in {elapsed:.2f} h (limit ±{limit:g} {unit}/h)'
            if reason:
                rejected.add(i)
                stamp = clean['time'].iloc[i]
                flags.append({'time': stamp, 'variable': label, 'station_column': col,
                              'value': float(value), 'reason': reason})
            else:
                last_good_idx = i
        # A continuous run of zero wind lasting strictly longer than 12 hours
        # is treated as a potentially stuck anemometer. Require adjacent
        # readings no more than 90 minutes apart so gaps cannot bridge a run.
        # Flag the entire qualifying run, not just its last observation.
        if label == 'Wind speed':
            run = []
            def flag_zero_run(indices):
                if len(indices) < 2:
                    return
                duration = (clean['time'].iloc[indices[-1]] -
                            clean['time'].iloc[indices[0]]).total_seconds() / 3600
                if duration <= 12:
                    return
                for j in indices:
                    if j in rejected:
                        continue
                    rejected.add(j)
                    flags.append({'time': clean['time'].iloc[j], 'variable': label,
                                  'station_column': col, 'value': 0.0,
                                  'reason': f'0 mph for {duration:.1f} continuous hours (possible stuck sensor)'})
            for i in range(len(clean)):
                value = vals.iloc[i]
                continuous = (run and
                              (clean['time'].iloc[i] - clean['time'].iloc[run[-1]]).total_seconds() <= 5400)
                if pd.notna(value) and value == 0 and (not run or continuous):
                    run.append(i)
                else:
                    flag_zero_run(run)
                    run = [i] if pd.notna(value) and value == 0 else []
            flag_zero_run(run)
        if rejected:
            bad_times[col] = {clean['time'].iloc[i] for i in rejected}
            clean.loc[list(rejected), col] = float('nan')
    # Stage 2: correct only an isolated one-sample spike. The readings
    # immediately before and after must agree within the QC rate limit.
    # A persistent step, a run of bad readings, or a large time gap is NOT
    # interpolated. Corrections remain visible in QC Details.
    for col, (label, limit) in rules.items():
        if limit is None or col not in bad_times:
            continue
        raw = pd.to_numeric(df.sort_values('time').loc[
            lambda x: pd.to_datetime(x['time'], utc=True) <= cutoff, col
        ], errors='coerce').reset_index(drop=True)
        # Align with clean's sorted and cutoff-filtered rows.
        for i in range(1, len(clean) - 1):
            stamp = clean['time'].iloc[i]
            if stamp not in bad_times[col]:
                continue
            before, spike, after = raw.iloc[i - 1], raw.iloc[i], raw.iloc[i + 1]
            if any(pd.isna(v) for v in (before, spike, after)):
                continue
            t0, t1, t2 = (clean['time'].iloc[j] for j in (i - 1, i, i + 1))
            h1 = (t1 - t0).total_seconds() / 3600
            h2 = (t2 - t1).total_seconds() / 3600
            if not (0 < h1 <= 1.5 and 0 < h2 <= 1.5):
                continue
            if t0 in bad_times[col] or t2 in bad_times[col]:
                continue
            if abs(after - before) > limit * (h1 + h2) + 1e-8:
                continue
            if not (abs(spike - before) > limit * h1
                    and abs(after - spike) > limit * h2):
                continue
            replacement = float(before + (after - before) * h1 / (h1 + h2))
            clean.at[i, col] = replacement
            bad_times[col].remove(stamp)
            for flag in flags:
                if flag['station_column'] == col and flag['time'] == stamp:
                    flag['reason'] += f' · isolated spike smoothed to {replacement:.2f}'
                    flag['smoothed'] = True
                    break
    return clean, flags, bad_times


def window_has_flags(bad_times, col, start, end):
    return bool(col and any(start <= t <= end for t in bad_times.get(col, ())))


def mask_flagged_summaries(result, bad_times, source, df, end):
    """Suppress summaries whose raw source contains suspect readings."""
    end_utc = end.astimezone(UTC)
    temp_col = 'air_temp' if source == 'NRCS SNOTEL' else synoptic_column(df, ['air_temp'])
    depth_col = 'snow_depth' if source == 'NRCS SNOTEL' else synoptic_column(df, ['snow_depth'])
    swe_col = 'swe' if source == 'NRCS SNOTEL' else synoptic_column(df, ['snow_water_equiv', 'snow_water_equivalent'])
    precip_col = 'precip_accum' if source == 'NRCS SNOTEL' else synoptic_column(df, ['precip_accumulated', 'precip_accum', 'precip_intervals'])
    wind_col = synoptic_column(df, ['wind_speed']) if source != 'NRCS SNOTEL' else None
    for hours in (12, 24):
        start = end_utc - timedelta(hours=hours)
        for col, key in [(depth_col, f'{hours}h Depth Δ (in)'),
                         (swe_col, f'{hours}h SWE Δ (in)'),
                         (precip_col, f'{hours}h Precip (in)'),
                         (wind_col, f'{hours}h Wind (mph)')]:
            if window_has_flags(bad_times, col, start, end_utc):
                result[key] = None
        if window_has_flags(bad_times, temp_col, start, end_utc):
            result[f'{hours}h Low °F'] = None
            result[f'{hours}h High °F'] = None
        if window_has_flags(bad_times, wind_col, start, end_utc):
            result[f'{hours}h Wind Dir'] = None
    for col, key in [(depth_col, 'Snow Depth (in)'), (swe_col, 'SWE (in)')]:
        if window_has_flags(bad_times, col, end_utc - timedelta(hours=2), end_utc):
            result[key] = None
    return result


def last_observation_age(df, end):
    """Age of the latest valid measurement of any type, relative to analysis end."""
    if df.empty or 'time' not in df.columns:
        return ''
    end_utc = end.astimezone(UTC)
    valid = df.loc[pd.to_datetime(df['time'], utc=True) <= end_utc].copy()
    cols = [col for col in valid.columns if col != 'time']
    if not cols:
        return ''
    measurements = valid[cols].apply(pd.to_numeric, errors='coerce')
    valid = valid.loc[measurements.notna().any(axis=1)]
    if valid.empty:
        return ''
    latest = pd.to_datetime(valid['time'], utc=True).max()
    minutes = max(0, int((pd.Timestamp(end_utc) - latest).total_seconds() // 60))
    age = f'{round(minutes / 60)}h'
    indicator = '🟢' if minutes <= 120 else ('🟡' if minutes <= 360 else '🔴')
    return f'{indicator} {age}'


def summarize(df, end, source):
    if df.empty:
        return {}
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df = df.loc[df['time'] <= end.astimezone(UTC)].sort_values('time')
    if df.empty:
        return {}
    end_utc = end.astimezone(UTC)
    start12, start24 = end_utc - timedelta(hours=12), end_utc - timedelta(hours=24)
    temp = 'air_temp' if source == 'NRCS SNOTEL' else 'air_temp_set_1'
    overnight = numeric_window(df, temp, start12, end_utc)
    day = numeric_window(df, temp, start24, end_utc)
    result = {
        '12h Low °F': whole(overnight.min()) if not overnight.empty else None,
        '12h High °F': whole(overnight.max()) if not overnight.empty else None,
        '24h Low °F': whole(day.min()) if not day.empty else None,
        '24h High °F': whole(day.max()) if not day.empty else None,
        'Last Report': df['time'].max().tz_convert(MT).strftime('%m/%d %I:%M %p'),
    }
    if source == 'NRCS SNOTEL':
        for hours, start in [(12, start12), (24, start24)]:
            result[f'{hours}h SWE Δ (in)'] = tenth(change_over_window(df, 'swe', start, end_utc))
            result[f'{hours}h Depth Δ (in)'] = whole(change_over_window(df, 'snow_depth', start, end_utc))
            precip = change_over_window(df, 'precip_accum', start, end_utc)
            result[f'{hours}h Precip (in)'] = tenth(precip) if precip is not None and precip >= 0 else None
        result['Snow Depth (in)'] = whole(boundary_value(df, 'snow_depth', end_utc))
        result['SWE (in)'] = tenth(boundary_value(df, 'swe', end_utc))
    else:
        for hours, start in [(12, start12), (24, start24)]:
            wind = numeric_window(df, 'wind_speed_set_1', start, end_utc)
            gust = numeric_window(df, 'wind_gust_set_1', start, end_utc)
            result[f'{hours}h Wind (mph)'] = wind_mean(wind.mean()) if not wind.empty else None
            result[f'{hours}h Gust (mph)'] = whole(gust.max()) if not gust.empty else None
        result['12h Wind Dir'] = compass_direction(average_wind_direction(df, start12, end_utc))
        result['24h Wind Dir'] = compass_direction(average_wind_direction(df, start24, end_utc))
        depth_col = synoptic_column(df, ['snow_depth'])
        swe_col = synoptic_column(df, ['snow_water_equiv', 'snow_water_equivalent'])
        for hours, start in [(12, start12), (24, start24)]:
            result[f'{hours}h Depth Δ (in)'] = (
                whole(change_over_window(df, depth_col, start, end_utc))
                if depth_col else None
            )
            result[f'{hours}h SWE Δ (in)'] = (
                tenth(change_over_window(df, swe_col, start, end_utc))
                if swe_col else None
            )
            result[f'{hours}h Precip (in)'] = tenth(synoptic_precip(df, start, end_utc))
        result['Snow Depth (in)'] = (
            whole(boundary_value(df, depth_col, end_utc)) if depth_col else None
        )
        result['SWE (in)'] = (
            tenth(boundary_value(df, swe_col, end_utc)) if swe_col else None
        )
    return result


# Experimental surface-observation snowfall estimator. These are deliberately
# adjustable assumptions, NOT published Veals et al. coefficients.
SLR_TEMP_POINTS = [(-10, 14), (0, 17), (5, 18), (10, 17),
                   (15, 15), (20, 12), (25, 9), (32, 6)]


def estimated_slr(temp_f, wind_mph):
    if pd.isna(temp_f) or temp_f > 35:
        return None  # above the warm-snow cutoff
    if temp_f >= 32:
        # Forecaster-selected warm-snow ratio, inclusive of 32–35°F.
        base = 5.0
    else:
        # Preserve the original temperature interpolation below freezing.
        t = max(-10, float(temp_f))
        base = SLR_TEMP_POINTS[-1][1]
        for (t0, r0), (t1, r1) in zip(SLR_TEMP_POINTS[:-1], SLR_TEMP_POINTS[1:]):
            if t <= t1:
                base = r0 + (r1 - r0) * (t - t0) / (t1 - t0)
                break
    if wind_mph is None or pd.isna(wind_mph):
        factor = 1.0
    elif wind_mph < 10:
        factor = 1.0
    elif wind_mph < 20:
        factor = 0.95
    elif wind_mph < 30:
        factor = 0.85
    elif wind_mph < 40:
        factor = 0.75
    else:
        factor = 0.65
    return base * factor


def hourly_observations(df, col, hour_index):
    """Match actual observations to hour marks within 35 minutes; no interpolation."""
    if df.empty or col is None or col not in df:
        return pd.Series(index=hour_index, dtype=float)
    readings = df[['time', col]].dropna().copy()
    if readings.empty:
        return pd.Series(index=hour_index, dtype=float)
    readings['time'] = pd.to_datetime(readings['time'], utc=True)
    readings = readings.sort_values('time').drop_duplicates('time', keep='last')
    if col.startswith('precip_intervals'):
        return readings.set_index('time')[col].reindex(hour_index).astype(float)
    # Subhourly CAIC wind readings: use all observations in the preceding
    # hour, not just one 15-minute reading. Regular hourly stations are unchanged.
    if col in ('wind_speed_set_1', 'wind_direction_set_1') and len(readings) > 1:
        if readings['time'].diff().median() < pd.Timedelta(minutes=35):
            if col == 'wind_speed_set_1':
                return readings.set_index('time')[col].resample('h', closed='right', label='right').mean().reindex(hour_index)
            if 'wind_speed_set_1' not in df.columns:
                return pd.Series(index=hour_index, dtype=float)
            pair = df[['time', col, 'wind_speed_set_1']].dropna().copy()
            pair = pair.loc[pair[col].between(0, 360) & (pair['wind_speed_set_1'] > 0)]
            if pair.empty:
                return pd.Series(index=hour_index, dtype=float)
            radians = np.deg2rad(pair[col])
            pair['x'] = np.sin(radians) * pair['wind_speed_set_1']
            pair['y'] = np.cos(radians) * pair['wind_speed_set_1']
            vector = pair.set_index('time')[['x', 'y']].resample('h', closed='right', label='right').sum(min_count=1)
            direction = np.degrees(np.arctan2(vector['x'], vector['y'])) % 360
            return direction.where(np.hypot(vector['x'], vector['y']) > 1e-8).reindex(hour_index)
    target = pd.DataFrame({'time': hour_index})
    matched = pd.merge_asof(target, readings, on='time', direction='nearest',
                            tolerance=pd.Timedelta(minutes=35))
    return pd.Series(matched[col].to_numpy(), index=hour_index, dtype=float)


def estimate_zone_snowfall(station_records, end_time):
    """Hourly station SWE + temperature, maximum zone hourly mean wind.

    Missing/flagged intervals are never silently treated as zero snowfall.
    Each analysis period uses its own net SWE change as the liquid budget.
    Hourly gains distribute that budget for temperature and wind adjustments.
    """
    end_hour = end_time.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    hours = pd.date_range(end=end_hour, periods=25, freq='h', tz='UTC')
    zone_winds = []
    for record in station_records:
        df = record['clean']
        wind_col = synoptic_column(df, ['wind_speed']) if not df.empty else None
        if wind_col:
            zone_winds.append(hourly_observations(df, wind_col, hours))
    if zone_winds:
        strongest = pd.concat(zone_winds, axis=1).max(axis=1, skipna=True)
    else:
        strongest = pd.Series(index=hours, dtype=float)

    for record in station_records:
        df, source = record['clean'], record['source']
        if df.empty:
            continue
        temp_col = 'air_temp' if source == 'NRCS SNOTEL' else synoptic_column(df, ['air_temp'])
        swe_col = 'swe' if source == 'NRCS SNOTEL' else synoptic_column(df, ['snow_water_equiv', 'snow_water_equivalent'])
        # Only fall back to cumulative precip when SWE isn't available at all.
        liquid_col = swe_col or ('precip_accum' if source == 'NRCS SNOTEL'
                                 else synoptic_column(df, ['precip_accumulated', 'precip_accum']))
        interval_col = None if liquid_col else synoptic_column(df, ['precip_intervals'])
        liquid_col = liquid_col or interval_col
        if not liquid_col or not temp_col:
            continue
        liquid = hourly_observations(df, liquid_col, hours)
        temp = hourly_observations(df, temp_col, hours)
        if interval_col:
            # The source already reports non-overlapping hourly liquid totals.
            increment = liquid.clip(lower=0)
        else:
            # Hourly positive differences provide the timing of accumulation.
            # Normalize them to the period's NET gain below so sensor dips and
            # rebounds do not inflate the overall liquid budget.
            increment = liquid.diff().clip(lower=0)
        # Exclude unresolved QC-flagged endpoints.
        bad_times = record['bad_times'].get(liquid_col, set())
        bad_hours = set(pd.to_datetime(list(bad_times), utc=True).round('h'))
        if bad_hours:
            for i, stamp in enumerate(hours):
                if stamp in bad_hours or (not interval_col and i > 0 and hours[i-1] in bad_hours):
                    increment.iloc[i] = float('nan')
        snow = []
        for stamp in hours:
            inc = increment.loc[stamp]
            t = temp.loc[stamp]
            w = strongest.loc[stamp]
            if pd.isna(inc):
                snow.append(float('nan'))
            elif inc <= 0:
                # A valid, unchanged SWE reading establishes zero accumulation,
                # even when temperature is missing or above freezing.
                snow.append(0.0)
            elif pd.isna(t):
                snow.append(float('nan'))
            elif t > 35:
                # Treat liquid above 35°F as rain for this estimator.
                # This is a phase assumption, not a mixed-phase model.
                snow.append(0.0)
            else:
                slr = estimated_slr(t, w)
                snow.append(float(inc) * slr if slr is not None else float('nan'))
        snowfall = pd.Series(snow, index=hours)
        for period in (12, 24):
            segment = snowfall.iloc[-period:]
            n_valid = int(segment.notna().sum())
            n_required = math.ceil(period * 0.8)
            total = None
            note = ''
            if n_valid < n_required:
                note = 'insufficient hourly coverage'
            elif interval_col:
                # Elkton reports direct one-hour precipitation totals.
                total = float(segment.sum())
            else:
                start = hours[-period-1]
                finish = hours[-1]
                first, last = liquid.loc[start], liquid.loc[finish]
                if (pd.isna(first) or pd.isna(last)
                        or start in bad_hours or finish in bad_hours):
                    note = 'missing or QC-rejected SWE/precip boundary'
                else:
                    net_gain = max(0.0, float(last - first))
                    gross_gain = float(increment.iloc[-period:].sum())
                    if net_gain <= 1e-8:
                        total = 0.0
                    elif gross_gain + 1e-8 < net_gain:
                        # Some net increase happened during missing or rejected
                        # intervals; don't assign it an invented hourly SLR.
                        note = 'net liquid gain exceeds observed hourly gains'
                    else:
                        # Scale the hourly snowfall contributions by the ratio of
                        # net liquid gain to gross positive hourly increments.
                        # This preserves relative timing and avoids counting
                        # a drop and recovery as extra total SWE.
                        total = float(segment.sum()) * min(1.0, net_gain / gross_gain)
            record['stats'][f'{period}h Est. Snow (in)'] = whole(total)
            record['stats'][f'{period}h Snow Coverage'] = f'{n_valid}/{period}' + (f' ({note})' if note else '')


# SWE accumulation products. The 0.25-inch threshold deliberately exceeds
# the few-tenths fluctuations commonly seen in unattended SWE instruments.
STORM_THRESHOLD_IN = 0.25
STORM_DRY_HOURS = 24


def swe_accumulations(df, source, end_time, burial_date, bad_times):
    """Storm SWE since last 24h dry spell; net SWE since burial-day midnight.

    Storm detection uses 0.25-inch *confirmed increases above the previously
    accepted SWE high-water mark*, not each noisy positive hourly difference.
    Only near-hourly valid measurements are considered for detecting new snow.
    Missing data spanning a potential dry spell make the storm total unknown.
    """
    result = {'Storm SWE (in)': None, 'SWE on PWL (in)': None}
    if df.empty:
        return result
    col = 'swe' if source == 'NRCS SNOTEL' else synoptic_column(df, ['snow_water_equiv', 'snow_water_equivalent'])
    if not col or col not in df:
        return result
    end_utc = end_time.astimezone(UTC)
    midnight = datetime.combine(burial_date, time.min, tzinfo=MT).astimezone(UTC)
    data = df.loc[df['time'] <= end_utc, ['time', col]].dropna().copy().sort_values('time')
    data = data.loc[~data['time'].isin(bad_times.get(col, set()))]
    if data.empty:
        return result
    # The PWL value is a NET loading change, not the sum of positive noisy steps.
    if midnight <= end_utc:
        baseline = boundary_value(data, col, midnight)
        latest = boundary_value(data, col, end_utc)
        if baseline is not None and latest is not None:
            result['SWE on PWL (in)'] = tenth(max(0.0, latest - baseline))

    # Determine the most recent storm onset using a 24-hour dry-spell reset.
    # A new accumulation event requires a >=0.25-inch increase above the
    # prior high-water mark. A smaller wobble does not restart the dry clock.
    # At least 14 days of history is requested; if storm extends beyond that,
    # we avoid displaying a misleading partial storm total.
    history_start = end_utc - timedelta(days=14)
    recent = data.loc[data['time'] >= history_start].copy()
    if recent.empty or recent['time'].min() > history_start + timedelta(hours=2):
        return result
    values = recent[col].to_numpy(dtype=float)
    stamps = list(recent['time'])
    peak = values[0]
    storm_base = values[0]
    last_event = None
    storm_started = False
    dry_confirmed = False
    for i in range(1, len(values)):
        elapsed = (stamps[i] - stamps[i-1]).total_seconds() / 3600
        if elapsed > 2:
            # Missing hours prevent reliable identification of a 24-hour dry spell.
            peak = values[i]
            storm_base = values[i]
            last_event = None
            storm_started = False
            dry_confirmed = False
            continue
        if last_event is None:
            # Before a storm, track falling SWE so a new event can be detected.
            peak = min(peak, values[i-1])
        if values[i] >= peak + STORM_THRESHOLD_IN - 1e-9:
            if last_event is None or (stamps[i] - last_event).total_seconds() >= STORM_DRY_HOURS * 3600:
                storm_base = peak
                storm_started = True
            peak = values[i]
            last_event = stamps[i]
        elif last_event is not None and (stamps[i] - last_event).total_seconds() >= STORM_DRY_HOURS * 3600:
            # A full 24 hours without meaningful accumulation ends the storm.
            dry_confirmed = True
            last_event = None
            storm_started = False
            peak = values[i]
            storm_base = values[i]
    if last_event is None:
        if dry_confirmed or (stamps[-1] - stamps[0]).total_seconds() >= STORM_DRY_HOURS * 3600:
            result['Storm SWE (in)'] = 0.0
    elif storm_started and (end_utc - stamps[-1]).total_seconds() <= 2 * 3600:
        result['Storm SWE (in)'] = tenth(max(0.0, values[-1] - storm_base))
    return result


stations = pd.read_csv('stations.csv', dtype={'synoptic_id': str})
# CAIC table identifiers are independent of the old Synoptic IDs.

mode = st.radio('Analysis window', ['5 AM', '5 PM', 'Current', 'Historical'], horizontal=True)
chosen_date = None
if mode == 'Historical':
    chosen_date = st.date_input(
        'Historical briefing date (5:00 AM Mountain Time)',
        value=datetime.now(MT).date() - timedelta(days=3),
        min_value=datetime.now(MT).date() - timedelta(days=365),
        max_value=datetime.now(MT).date(),
    )
end = analysis_end(mode, chosen_date)
low_hours, high_hours = temperature_windows(mode)
temp_low_col = f'{low_hours}h Low °F'
temp_high_col = f'{high_hours}h High °F'
st.info('Analysis ending: ' + end.strftime('%a %b %d, %Y · %I:%M %p %Z'))

COLUMN_ORDER = [
    'Station', 'Elev (ft)', 'Status', 'Last Obs', 'Last Report', temp_low_col, temp_high_col,
    '12h SWE Δ (in)', '24h SWE Δ (in)', 'Storm SWE (in)', 'SWE on PWL (in)', '12h Est. Snow (in)', '24h Est. Snow (in)', '12h Precip (in)', '24h Precip (in)',
    '12h Depth Δ (in)', '24h Depth Δ (in)', '12h Wind (mph)', '12h Wind Dir',
    '12h Gust (mph)', '24h Wind (mph)', '24h Wind Dir', '24h Gust (mph)', 'Snow Depth (in)', 'SWE (in)',
]

# A compact default view preserves access to every measurement in All Data.
VIEW_COLUMNS = {
    'Briefing': [
        'Station', 'Status', 'Last Obs', '12h Depth Δ (in)', '12h Est. Snow (in)', '12h SWE Δ (in)',
        '12h Precip (in)', '12h Wind (mph)', '12h Wind Dir',
        '12h Gust (mph)', temp_low_col, temp_high_col,
    ],
    'Snow': [
        'Station', 'Status', 'Last Obs', '12h Depth Δ (in)', '24h Depth Δ (in)',
        '12h Est. Snow (in)', '24h Est. Snow (in)', 'Snow Depth (in)',
    ],
    'SWE': [
        'Station', 'Status', 'Last Obs', '12h SWE Δ (in)', '24h SWE Δ (in)',
        'Storm SWE (in)', 'SWE on PWL (in)', 'SWE (in)',
        '12h Precip (in)', '24h Precip (in)',
    ],
    'Wind': [
        'Station', 'Status', 'Last Obs', '12h Wind (mph)', '12h Wind Dir',
        '12h Gust (mph)', '24h Wind (mph)', '24h Wind Dir', '24h Gust (mph)',
    ],
    'Temp': [
        'Station', 'Status', 'Last Obs', temp_low_col, temp_high_col,
    ],
    'All Data': COLUMN_ORDER,
    'Cams': ['Station'],  # Camera view is rendered separately from station tables.
}
view = st.radio('Dashboard view', list(VIEW_COLUMNS), horizontal=True)

# Keep the burial date available for calculations in every view, but only
# display its selector directly beneath the SWE view control.
if 'pwl_burial_date' not in st.session_state:
    st.session_state['pwl_burial_date'] = end.date() - timedelta(days=7)
minimum_pwl_date = end.date() - timedelta(days=120)
maximum_pwl_date = end.date()
if not minimum_pwl_date <= st.session_state['pwl_burial_date'] <= maximum_pwl_date:
    st.session_state['pwl_burial_date'] = max(
        minimum_pwl_date, min(st.session_state['pwl_burial_date'], maximum_pwl_date)
    )
if view == 'SWE':
    st.date_input(
        'SWE on a buried PWL — burial date (starts at 12:00 a.m. MT)',
        min_value=minimum_pwl_date,
        max_value=maximum_pwl_date,
        help='SWE on PWL is the net increase since the start of the selected day (12:00 a.m. Mountain Time).',
        key='pwl_burial_date',
    )
pwl_date = st.session_state['pwl_burial_date']


st.markdown("""
<style>
.cbac-summary-grid {
  display: grid;
  grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 7px;
  margin: 0.2rem 0 0.75rem;
}
.cbac-summary-item {
  background: var(--summary-bg, rgba(128, 128, 128, 0.085));
  border: 1px solid var(--summary-border, rgba(128, 128, 128, 0.16));
  color: #17202a;
  border-radius: 7px;
  padding: 8px 9px;
  min-width: 0;
}
.cbac-summary-heading {
  font-size: 0.78rem;
  font-weight: 700;
  margin-bottom: 6px;
  line-height: 1.2;
}
.cbac-summary-metric + .cbac-summary-metric {
  border-top: 1px solid rgba(128, 128, 128, 0.30);
  margin-top: 7px;
  padding-top: 7px;
}
.cbac-summary-label {
  font-size: 0.68rem;
  opacity: 0.78;
  line-height: 1.25;
}
.cbac-summary-value {
  font-size: 0.9rem;
  font-weight: 650;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
@media (max-width: 1200px) {
  .cbac-summary-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 650px) {
  .cbac-summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
</style>
""", unsafe_allow_html=True)



def zone_range(frame, col, decimals=0, suffix='″'):
    """Range across reporting stations; QC-masked values are already missing."""
    values = pd.to_numeric(frame[col], errors='coerce').dropna()
    if values.empty:
        return '—'
    fmt = f'{{:.{decimals}f}}'
    low, high = float(values.min()), float(values.max())
    return f'{fmt.format(low)}{suffix} to {fmt.format(high)}{suffix}'


def zone_max(frame, col, suffix=' mph'):
    values = pd.to_numeric(frame[col], errors='coerce').dropna()
    return '—' if values.empty else f'{values.max():.0f}{suffix}'


def wind_direction_label(speeds, directions):
    """Speed-weighted meteorological direction for the same observation hours."""
    pairs = pd.DataFrame({'speed': speeds, 'direction': directions}).dropna()
    pairs = pairs.loc[(pairs['speed'] > 0) & pairs['direction'].between(0, 360)]
    if pairs.empty:
        return None
    radians = np.deg2rad(pairs['direction'])
    x = float((pairs['speed'] * np.sin(radians)).sum())
    y = float((pairs['speed'] * np.cos(radians)).sum())
    if math.hypot(x, y) / float(pairs['speed'].sum()) < 0.1:
        return None
    return compass_direction((math.degrees(math.atan2(x, y)) + 360) % 360)


def rolling_trend(rolling):
    """Compare all rolling 3h means with the first valid 3h mean.

    Crossing >=15 mph above/below baseline counts in either direction.
    If both occur, display both arrows in chronological order of the
    most recent opposite threshold crossings (last arrow = latest event).
    """
    if len(rolling) < 2:
        return None
    values = rolling.to_numpy(dtype=float)
    baseline = values[0]
    crossings = []
    for value in values[1:]:
        if value >= baseline + 15:
            direction = '↑'
        elif value <= baseline - 15:
            direction = '↓'
        else:
            continue
        if not crossings or crossings[-1] != direction:
            crossings.append(direction)
    if not crossings:
        return '→'
    if len(set(crossings)) == 1:
        return crossings[-1]
    return ('↓↑' if crossings[-1] == '↑' else '↑↓')


def zone_wind_extremes(station_records, end_time):
    """Zone maxima with directions from the SAME station and time window.

    12h: largest station 12h mean, with speed-weighted 12h direction.
    3h: largest complete rolling 3h mean, with direction from those 3 hours.
    Hourly: strongest hourly mean, with that hour's direction.
    Gust: strongest observed gust, with direction at its timestamp (if available).
    """
    end_utc = end_time.astimezone(UTC)
    end_hour = end_utc.replace(minute=0, second=0, microsecond=0)
    hours = pd.date_range(end=end_hour, periods=14, freq='h', tz='UTC')
    winners = {key: {'speed': None, 'direction': None} for key in ('12h', '3h', 'hourly', 'gust')}

    def consider(key, speed, direction):
        if speed is not None and pd.notna(speed):
            if winners[key]['speed'] is None or float(speed) > winners[key]['speed']:
                winners[key] = {'speed': float(speed), 'direction': direction}

    for record in station_records:
        df = record['clean']
        if df.empty:
            continue
        wind_col = synoptic_column(df, ['wind_speed'])
        gust_col = synoptic_column(df, ['wind_gust'])
        dir_col = synoptic_column(df, ['wind_direction'])
        direction = hourly_observations(df, dir_col, hours)
        if wind_col:
            wind = hourly_observations(df, wind_col, hours)
            last12 = wind.iloc[-12:]
            dir12 = direction.iloc[-12:]
            if last12.notna().any():
                consider('12h', last12.mean(), wind_direction_label(last12, dir12))
                peak_time = last12.idxmax()
                peak_dir = dir12.loc[peak_time]
                consider('hourly', last12.max(), compass_direction(peak_dir))
            rolling = last12.rolling(window=3, min_periods=3).mean().dropna()
            if not rolling.empty:
                peak_end = rolling.idxmax()
                peak_pos = last12.index.get_loc(peak_end)
                if (winners['3h']['speed'] is None or
                        float(rolling.loc[peak_end]) > winners['3h']['speed']):
                    consider('3h', rolling.loc[peak_end],
                             wind_direction_label(last12.iloc[peak_pos-2:peak_pos+1],
                                                  dir12.iloc[peak_pos-2:peak_pos+1]))
                    winners['3h']['trend'] = rolling_trend(rolling)
        if gust_col:
            gusts = df.loc[(df['time'] > end_utc - timedelta(hours=12)) &
                           (df['time'] <= end_utc), ['time', gust_col]].dropna()
            if not gusts.empty:
                peak = gusts.loc[gusts[gust_col].idxmax()]
                gust_dir = None
                if dir_col:
                    valid_dirs = df[['time', dir_col]].dropna().sort_values('time')
                    if not valid_dirs.empty:
                        nearby = pd.merge_asof(
                            pd.DataFrame({'time': [peak['time']]}), valid_dirs,
                            on='time', direction='nearest',
                            tolerance=pd.Timedelta(minutes=35))
                        gust_dir = compass_direction(nearby[dir_col].iloc[0])
                consider('gust', peak[gust_col], gust_dir)
    return winners


def show_zone_summary(frame, station_records, end_time, low_hours, high_hours):
    """Six always-visible summary cards, calculated within each forecast zone."""
    wind = zone_wind_extremes(station_records, end_time)
    def mph_with_dir(metric):
        if metric['speed'] is None:
            return '—'
        direction = metric['direction']
        return f"{metric['speed']:.0f} mph" + (f' {direction}' if direction else '')

    # Explicit station roster for the mid-elevation temperature tile.
    # Castle Peak (11,510 ft) is intentionally included per forecaster selection.
    temperature_stations = {
        'Irwin Guides', 'Lake Irwin USGS', 'Schofield Pass', 'Elkton',
        'Butte', 'Upper Taylor', 'Castle Peak', 'CBMR',
    }
    temperature_frame = frame[frame['Station'].isin(temperature_stations)]

    panels = [
        ('Δ Snow', [
            ('12 hr', zone_range(frame, '12h Depth Δ (in)')),
            ('24 hr', zone_range(frame, '24h Depth Δ (in)')),
        ]),
        ('Estimated Snow', [
            ('12 hr', zone_range(frame, '12h Est. Snow (in)')),
            ('24 hr', zone_range(frame, '24h Est. Snow (in)')),
        ]),
        ('SWE', [
            ('12 hr', zone_range(frame, '12h SWE Δ (in)', 1)),
            ('24 hr', zone_range(frame, '24h SWE Δ (in)', 1)),
        ]),
        ('Avg Wind', [
            ('Max 12h average', mph_with_dir(wind['12h'])),
            ('Max rolling 3h average', mph_with_dir(wind['3h']) + (' ' + wind['3h']['trend'] if wind['3h'].get('trend') else '')),
        ]),
        ('Peak Wind', [
            ('Max hourly wind · 12h', mph_with_dir(wind['hourly'])),
            ('Max gust · 12h', mph_with_dir(wind['gust'])),
        ]),
        ("Temperature: 10k' to 11.5k'", [
            (f'{low_hours}h low range', zone_range(temperature_frame, f'{low_hours}h Low °F', suffix='°F')),
            (f'{high_hours}h high range', zone_range(temperature_frame, f'{high_hours}h High °F', suffix='°F')),
        ]),
    ]
    from html import escape
    palette = {
        'Δ Snow': ('#e8f6f3', '#b5ded5'),
        'Estimated Snow': ('#e4f5ee', '#b3dfcc'),
        'SWE': ('#f1edff', '#d3c8f6'),
        'Avg Wind': ('#f4f0e9', '#ded1bf'),
        'Peak Wind': ('#f4f0e9', '#ded1bf'),
        "Temperature: 10k' to 11.5k'": ('#eaf3ff', '#c5dbf5'),
    }
    cards = ''.join(
        '<div class="cbac-summary-item" style="--summary-bg:' + palette[name][0] + ';--summary-border:' + palette[name][1] + '">'
        '<div class="cbac-summary-heading">' + escape(name) + '</div>'
        + ''.join(
            '<div class="cbac-summary-metric">'
            '<div class="cbac-summary-label">' + escape(label) + '</div>'
            '<div class="cbac-summary-value">' + escape(str(value)) + '</div>'
            '</div>'
            for label, value in metrics
        ) + '</div>'
        for name, metrics in panels
    )
    st.markdown('<div class="cbac-summary-grid">' + cards + '</div>',
                unsafe_allow_html=True)


def column_group(col):
    if col in ('12h Low °F', '12h High °F', '24h Low °F', '24h High °F'):
        return '#eaf3ff'
    if 'Est. Snow' in col:
        return '#e4f5ee'
    if 'Depth' in col:
        return '#e8f6f3'
    if 'SWE' in col:
        return '#f1edff'
    if 'Precip' in col:
        return '#fff5e7'
    if 'Wind' in col or 'Gust' in col:
        return '#f4f0e9'
    return None


def color_group_table(frame):
    # Subtle background groups; no hazard severity implied by color.
    # Pandas Styler colors are supported by Streamlit's dataframe renderer.
    def style_col(series):
        bg = column_group(series.name)
        return [f'background-color: {bg}; color: #17202a' if bg else '' for _ in series]
    # Styler's na_rep handles missing values in numeric AND text columns.
    # Mapping only object columns misses NaN in float columns.
    return frame.style.apply(style_col, axis=0).format(na_rep='')


# Wind rose speed bins are in mph. Percentages use valid wind samples.
ROSE_DIRECTIONS = [
    'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
    'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW',
]
ROSE_SPEED_BINS = [0, 10, 20, 30, 40, float('inf')]
ROSE_SPEED_LABELS = ['0–10', '10–20', '20–30', '30–40', '40+']
ROSE_COLORS = ['#9ac8dd', '#5b9fbf', '#4cbaa2', '#e5a85a', '#bd695b']


def make_wind_rose(frame, station_name, analysis_end_time, hours):
    """A meteorological wind rose: direction FROM which the wind blows."""
    speed_col = synoptic_column(frame, ['wind_speed'])
    direction_col = synoptic_column(frame, ['wind_direction'])
    if not speed_col or not direction_col or frame.empty:
        return None

    end_utc = analysis_end_time.astimezone(UTC)
    start_utc = end_utc - timedelta(hours=hours)
    sample = frame.loc[
        (frame['time'] > start_utc) & (frame['time'] <= end_utc),
        [speed_col, direction_col],
    ].copy()
    sample.columns = ['speed', 'direction']
    sample = sample.dropna()
    sample = sample.loc[
        sample['speed'].between(0, 90)
        & sample['direction'].between(0, 360)
    ].copy()
    if sample.empty:
        return None

    # Map 360° to north, and assign 22.5° compass sectors.
    sample['sector'] = (((sample['direction'] % 360 + 11.25) // 22.5).astype(int) % 16)
    sample['speed_bin'] = pd.cut(
        sample['speed'], bins=ROSE_SPEED_BINS,
        labels=ROSE_SPEED_LABELS, include_lowest=True, right=False,
    )
    frequency = sample.groupby(['sector', 'speed_bin'], observed=False).size()
    n = len(sample)
    fig = go.Figure()
    for bin_name, color in zip(ROSE_SPEED_LABELS, ROSE_COLORS):
        values = [100 * frequency.get((sector, bin_name), 0) / n for sector in range(16)]
        fig.add_trace(go.Barpolar(
            r=values,
            theta=[i * 22.5 for i in range(16)],
            width=[21.5] * 16,
            name=f'{bin_name} mph',
            marker_color=color,
            marker_line_color='rgba(255,255,255,0.3)',
            marker_line_width=0.4,
            hovertemplate='%{theta}° from N<br>%{r:.1f}% of readings<extra>' + bin_name + ' mph</extra>',
        ))
    fig.update_layout(
        title=dict(text=f'{station_name}  ·  {n} observations', x=0.5, font_size=14),
        barmode='stack',
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            angularaxis=dict(
                direction='clockwise', rotation=90,
                tickmode='array',
                tickvals=[i * 22.5 for i in range(16)],
                ticktext=ROSE_DIRECTIONS,
                tickfont=dict(size=10),
            ),
            radialaxis=dict(ticksuffix='%', angle=67.5, tickfont=dict(size=9)),
        ),
        legend=dict(orientation='h', y=-0.12, x=0.5, xanchor='center', font_size=10),
        margin=dict(l=32, r=32, t=48, b=70),
        height=385,
    )
    return fig


# Powder cameras (still images and YouTube streams) grouped by forecast zone.
POW_CAMS = {
    'Northwest Mountains': [
        ('Upper East River', 'https://www.youtube.com/embed/gsq6eUddqTE?autoplay=1&mute=1&playsinline=1',
         'Current camera feed'),
        ('Irwin Snow Stake', 'https://www.youtube.com/embed/Uj1ugWrfv3c?autoplay=1&mute=1&playsinline=1',
         'Current camera feed'),
    ],
    'Southeast Mountains': [
        ('CBMR Pow Cam', 'https://live9.brownrice.com/cam-images/crestedbuttepow.jpg',
         'Cleared daily at 4 p.m. Mountain Time'),
        ('CBMR Snow Stake', 'https://live9.brownrice.com/cam-images/crestedbuttesnowstake.jpg',
         'Cleared daily at 5:45 a.m. Mountain Time'),
    ],
}


def show_pow_cams(zone, snow_view=False):
    cameras = POW_CAMS.get(zone, [])
    if snow_view:
        cameras = [cam for cam in cameras if cam[0] != 'Upper East River']
    if not cameras:
        return
    for index in range(0, len(cameras), 2):
        columns = st.columns(2)
        for col, (name, url, caption) in zip(columns, cameras[index:index + 2]):
            with col:
                st.subheader(name)
                if url.startswith('https://www.youtube.com/embed/'):
                    import streamlit.components.v1 as components
                    components.iframe(url, height=360, scrolling=False)
                    st.caption(caption)
                else:
                    st.image(url, caption=caption, use_container_width=True)


# Camera-only view: avoid unnecessary station API requests when watching webcams.
if view == 'Cams':
    import streamlit.components.v1 as components

    st.info('Camera feeds show current conditions only, regardless of the selected analysis window. Historical camera footage is not available through these embeds.')

    st.header('Northwest Mountains')
    st.subheader('Robinson Basin')
    components.iframe('https://www.youtube.com/embed/XmLtwsTWUfI?autoplay=1&mute=1&playsinline=1', height=420, scrolling=False)
    show_pow_cams('Northwest Mountains')

    st.header('Southeast Mountains')
    st.subheader('Gothic')
    components.iframe('https://www.youtube.com/embed/qiWEvBqVDps?autoplay=1&mute=1&playsinline=1', height=420, scrolling=False)
    show_pow_cams('Southeast Mountains')
    st.caption('Videos request muted autoplay; your browser or YouTube may still require a click to start. Unmute using the player controls. Availability and live status depend on the source.')
    st.stop()


# NRCS hourly report offsets are HOURS. Include the full historical
# interval plus at least 48 hours before the analysis endpoint.
history_start = min(end - timedelta(days=15), datetime.combine(pwl_date, time.min, tzinfo=MT) - timedelta(hours=3))
lookback_hours = max(96, math.ceil((datetime.now(MT) - history_start).total_seconds() / 3600) + 2)

for zone in ['Northwest Mountains', 'Southeast Mountains']:
    st.header(zone)
    rows = []
    zone_qc = []
    rose_data = []
    station_records = []
    with st.spinner(f'Loading {zone} observations...'):
        for _, station in stations.loc[stations['zone'] == zone].sort_values('elevation_ft', key=lambda values: pd.to_numeric(values, errors='coerce'), na_position='last', kind='stable').iterrows():
            name = station['station']
            source = str(station['source'])
            sid = str(station['synoptic_id']).strip()
            if source == 'NRCS SNOTEL':
                data = snotel_timeseries(sid, lookback_hours)
            elif name in USGS_SITES:
                data = usgs_timeseries(USGS_SITES[name], history_start, end)
            elif name in CAIC_IDS:
                source = 'CAIC'
                # Query through the next local hour; the analysis itself never
                # includes readings after the actual selected endpoint.
                query_end = end.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
                if end.astimezone(UTC) > query_end:
                    query_end += timedelta(hours=1)
                data = caic_timeseries(CAIC_IDS[name], query_end)
            else:
                data = pd.DataFrame()
            if not data.empty:
                data = data.loc[data['time'] <= end.astimezone(UTC)].copy()
            clean_data, qc_flags, bad_times = quality_control(data, source, end)
            stats = summarize(clean_data, end, source)
            if view == 'Wind' and source != 'NRCS SNOTEL' and not clean_data.empty:
                rose_data.append((name, clean_data))
            stats = mask_flagged_summaries(stats, bad_times, source, data, end)
            stats.update(swe_accumulations(clean_data, source, end, pwl_date, bad_times))
            # Show QC warnings only for the 24-hour period represented by the
            # current dashboard, not the longer history fetched for storm SWE/PWL.
            qc_window_start = end.astimezone(UTC) - timedelta(hours=24)
            visible_qc_flags = [flag for flag in qc_flags
                                if qc_window_start < flag['time'] <= end.astimezone(UTC)]
            for flag in visible_qc_flags:
                zone_qc.append({'Station': name, 'Time (MT)': flag['time'].tz_convert(MT).strftime('%m/%d %I:%M %p'), 'Variable': flag['variable'], 'Reading': f"{flag['value']:.2f} {'°F' if flag['variable'] == 'Temperature' else 'mph' if flag['variable'] in ('Wind speed', 'Wind gust') else 'in'}", 'QC reason': flag['reason']})
            station_records.append({'clean': clean_data, 'source': source,
                                    'bad_times': bad_times, 'stats': stats})
            # A station passes only if it has a valid measurement within the
            # most recent 24 hours, not merely a populated stats dictionary.
            recent = clean_data.loc[
                clean_data['time'] > end.astimezone(UTC) - timedelta(hours=24)
            ] if not clean_data.empty else clean_data
            measurement_cols = [c for c in recent.columns if c != 'time']
            has_valid_data = bool(measurement_cols) and bool(
                recent[measurement_cols].notna().any().any()
            )
            rows.append({
                'Station': name,
                'Elev (ft)': station['elevation_ft'],
                'Status': '⚠️' if visible_qc_flags else ('✅' if has_valid_data else '❌'),
                'Last Obs': last_observation_age(clean_data, end),
                **stats,
            })
    estimate_zone_snowfall(station_records, end)
    for row, record in zip(rows, station_records):
        row.update({k: v for k, v in record['stats'].items() if 'Est. Snow' in k})
    missing_snow = [
        f"{row['Station']}: 12h {record['stats'].get('12h Snow Coverage', '0/12')}, "
        f"24h {record['stats'].get('24h Snow Coverage', '0/24')}"
        for row, record in zip(rows, station_records)
        if (record['stats'].get('24h Est. Snow (in)') is None
            or record['stats'].get('12h Est. Snow (in)') is None)
        and (('swe' in record['clean'].columns) or
             ('precip_accum' in record['clean'].columns) or
             synoptic_column(record['clean'], ['snow_water_equiv', 'snow_water_equivalent',
                                                 'precip_accumulated', 'precip_accum', 'precip_intervals']))
    ]
    if missing_snow and view in ('Briefing', 'Snow', 'All Data'):
        with st.expander('Estimated snowfall: missing-data diagnostics'):
            st.write('Valid hourly intervals (at least 10/12 or 20/24 required). '
                     'Net SWE estimates also require valid readings at both period boundaries. '
                     'Hours with unchanged SWE count as zero snowfall; gaps and QC-rejected '
                     'measurements do not.')
            for item in missing_snow:
                st.write(item)
    display = pd.DataFrame(rows).reindex(columns=COLUMN_ORDER)
    show_zone_summary(display, station_records, end, low_hours, high_hours)
    shown = display[VIEW_COLUMNS[view]].copy()
    # Combine each mean wind speed with the matching period's vector direction.
    # Preserve numeric columns in display for summaries and QC.
    if view in ('Briefing', 'Wind', 'All Data'):
        for hours in (12, 24):
            speed_col = f'{hours}h Wind (mph)'
            dir_col = f'{hours}h Wind Dir'
            if speed_col not in shown.columns:
                continue
            def wind_speed_and_direction(row, speed_col=speed_col, dir_col=dir_col):
                speed = row.get(speed_col)
                if pd.isna(speed):
                    return ''
                direction = row.get(dir_col)
                speed_text = f"{float(speed):.1f}" if 0 < float(speed) < 1 else f"{float(speed):.0f}"
                return f"{speed_text} mph" + (f" {direction}" if pd.notna(direction) and str(direction).strip() else "")
            shown[speed_col] = display.apply(wind_speed_and_direction, axis=1)
            shown = shown.drop(columns=[dir_col], errors='ignore')
    # Render every table cell as display text. Streamlit's Arrow dataframe
    # renderer does not reliably honor Styler.format(na_rep='') for nullable
    # numeric columns, and can display Python None as the literal "None".
    # Formatting to strings before st.dataframe eliminates that problem.
    # Keep the numeric `display` dataframe untouched for calculations/QC.
    def display_cell(value, column):
        if value is None or value is pd.NA:
            return ''
        try:
            if pd.isna(value):
                return ''
        except (TypeError, ValueError):
            pass
        if isinstance(value, str):
            if value.strip().lower() in ('none', 'nan', 'nat', '<na>', 'null'):
                return ''
            return value
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
            if column == 'Elev (ft)' or ('SWE' not in column and 'Precip' not in column):
                return f'{value:.0f}'
            return f'{value:.1f}'
        return str(value)

    shown = pd.DataFrame({
        col: shown[col].map(lambda val, name=col: display_cell(val, name)).astype(str)
        for col in shown.columns
    }, index=shown.index)
    # Streamlit LinkColumn makes station names clickable while preserving the
    # existing dataframe styling and all other columns.
    shown['Station'] = shown['Station'].map(station_link)
    st.dataframe(
        color_group_table(shown),
        hide_index=True,
        use_container_width=True,
        column_config={
            'Station': st.column_config.LinkColumn(
                'Station', display_text=r'cbac_station=([^&#]+)$',
                help='Open the station’s original raw data page', pinned=True
            ),
            'Last Obs': st.column_config.TextColumn(
                'Last Obs', help='Most recent valid observation of any type, relative to the selected analysis time. 🟢 ≤2h · 🟡 2–6h · 🔴 >6h', width='small'
            ),
            'Status': st.column_config.TextColumn(
                'Status', help='✅ Good · ⚠️ QC flagged · ❌ No data', width='small'
            ),
        },
    )

    if view == 'Snow' and POW_CAMS.get(zone):
        if mode == 'Historical':
            st.caption('Powder cameras show current conditions only and are hidden in Historical mode.')
        else:
            st.caption('Powder cameras show current conditions, independent of the selected analysis time.')
            show_pow_cams(zone, snow_view=True)

    if view == 'Wind':
        st.subheader('Wind roses')
        rose_hours = st.segmented_control(
            'Wind rose period', options=[12, 24], default=12,
            format_func=lambda h: f'{h} hours', key=f'wind_rose_period_{zone}'
        )
        st.caption(f'{rose_hours}-hour wind distribution ending at the selected analysis time. '
                   'Direction indicates where the wind came FROM; radial length is percent of valid readings. '
                   'QC-rejected speeds are excluded.')
        roses = [(name, fig) for name, df in rose_data
                 if (fig := make_wind_rose(df, name, end, rose_hours)) is not None]
        if roses:
            for index in range(0, len(roses), 2):
                cols = st.columns(2)
                for col, (name, fig) in zip(cols, roses[index:index + 2]):
                    with col:
                        st.plotly_chart(fig, use_container_width=True, key=f'rose_{zone}_{name}_{rose_hours}')
        else:
            st.caption('No valid wind speed/direction pairs available for this period.')

    with st.expander(f'QC Details — {zone} (past 24h: {len(zone_qc)} flagged readings)'):
        if zone_qc:
            st.dataframe(pd.DataFrame(zone_qc), hide_index=True, use_container_width=True)
            st.caption('Isolated one-reading spikes are interpolated and marked as smoothed. Persistent or ambiguous errors remain excluded and affected summaries are withheld.')
        else:
            if any(row['Status'] != '❌' for row in rows):
                st.write('No QC flags in the retrieved observations. Stations with no recent data are not evaluated.')
            else:
                st.write('No recent observations available for QC.')

st.sidebar.header('Controls')
st.sidebar.caption('Observations cached for 15 minutes.')
if st.sidebar.button('Refresh observations'):
    st.cache_data.clear()
    st.rerun()
st.caption('Est. Snow: experimental surface-temperature SLR adjusted by the strongest hourly average wind in the forecast zone. '
           'Uses net SWE increase within each 12h/24h window, distributed across positive hourly changes for SLR adjustment; hourly precipitation where available instead of SWE. ≥80% valid hourly coverage required. '
           'Base SLR is 5:1 from 32–35°F (before wind adjustment); above 35°F is treated as rain. '
           'Not measured snowfall. No wind data = temperature-only estimate.')
st.caption('Storm SWE: experimental net SWE loading since the last 24-hour dry period, where meaningful accumulation means ≥0.25 in above the previous high-water mark. SWE on PWL: net SWE change since midnight Mountain Time on the selected burial date. Both depend on station coverage and are not measured new snowfall.')
st.caption('Wind trend arrows (rolling 3h average, past 12h): ↑ = at least 15 mph above the starting 3h average; ↓ = at least 15 mph below; → = neither threshold reached. ↑↓ or ↓↑ = both thresholds reached, with the last arrow showing the most recent significant threshold crossing.')
st.caption('Station feeds: CAIC public station tables (with permission), NRCS SNOTEL and USGS. CAIC hourly precipitation totals are summed; rolling 24-hour precipitation and snowfall are not treated as cumulative sensor readings.')
st.caption('Last Obs: latest valid measurement of any type relative to the selected analysis time (including Historical). 🟢 ≤2 hours; 🟡 2–6 hours; 🔴 >6 hours. Blank means no valid observation. This is separate from QC.')
st.caption('QC limits: snow depth ±4 in/h; SWE ±0.4 in/h; temperature ±25°F/h; precipitation ±0.4 in/h (CAIC hourly totals outside ±0.4 in are flagged); wind speed >90 mph, wind-speed increase >50 mph/h, wind gust >140 mph, or continuously 0 mph for more than 12 hours. ' 
           'Wind direction is a speed-weighted 16-point compass average for the preceding 12 hours. '
           'SNOTEL SWE and snow-depth changes are net changes, not measured new snowfall. '
           'Isolated spikes are interpolated only when adjacent observations agree; persistent errors remain flagged. Historical data availability depends on upstream services. USGS observations are retrieved directly; missing or stale data remain blank.')

st.markdown('---')
st.caption('Zach Guy / Crested Butte Avalanche Center')
