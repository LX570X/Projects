#!/usr/bin/env python3
"""Tests for uae_store.py and the fetch_data.py parsers / UAE pipeline.

Run:  python3 advisor/test_uae_store.py      (stdlib unittest, no network)

Nothing here touches advisor/data: the end-to-end tests run fetch_data.main()
against a temporary directory with a fake network.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import uae_store as U  # noqa: E402
import fetch_data as F  # noqa: E402

# Real Yahoo DFM bars from advisor/data/snapshot.json (fetched 2026-12-07T07:48:38Z,
# 11:48 Dubai, so the 2026-12-07 bar is a live draft). Two windows: the
# 2026-03-02/03 closure (flat v=0 bars at the missing Friday's close, so NOT
# equal to the previous bar's close) and 2026-10-26..2026-12-07 (Nov 10 and
# Dec 2-3 placeholders, no Friday bars). Rows: date, o, h, l, c, v.
DFM_FIXTURE = {
    "EMAAR": [
        ("2026-02-23", 16.45, 17.05, 16.4, 17.05, 32471473),
        ("2026-02-24", 17.0, 17.25, 16.85, 17.1, 36847960),
        ("2026-02-25", 17.1, 17.1, 16.95, 17.1, 13543908),
        ("2026-02-26", 17.05, 17.1, 16.85, 16.9, 13938228),
        ("2026-03-02", 16.2, 16.2, 16.2, 16.2, 0), ("2026-03-03", 16.2, 16.2, 16.2, 16.2, 0),
        ("2026-03-04", 15.4, 15.4, 15.4, 15.4, 6015973),
        ("2026-03-05", 14.65, 14.65, 14.65, 14.65, 9349134),
        ("2026-10-26", 11.14, 11.28, 11.1, 11.14, 11929456),
        ("2026-10-27", 11.18, 11.52, 11.18, 11.52, 38793481),
        ("2026-10-28", 11.52, 11.62, 11.36, 11.48, 18692930),
        ("2026-10-29", 11.42, 11.5, 11.3, 11.48, 7568717),
        ("2026-11-02", 11.4, 11.5, 11.24, 11.5, 17279625),
        ("2026-11-03", 11.48, 11.78, 11.46, 11.78, 37716481),
        ("2026-11-04", 11.88, 12.42, 11.74, 12.3, 84083759),
        ("2026-11-05", 12.4, 12.64, 12.38, 12.52, 47238153),
        ("2026-11-09", 12.6, 12.94, 12.6, 12.8, 46427853),
        ("2026-11-10", 12.8, 12.8, 12.8, 12.8, 0),
        ("2026-11-11", 12.9, 13.08, 12.82, 12.9, 59278199),
        ("2026-11-12", 12.88, 12.96, 12.8, 12.88, 30245599),
        ("2026-11-16", 12.28, 12.32, 12.14, 12.3, 27428833),
        ("2026-11-17", 12.28, 12.46, 12.26, 12.46, 16909953),
        ("2026-11-18", 12.46, 12.58, 12.38, 12.44, 23579851),
        ("2026-11-19", 12.48, 12.54, 12.4, 12.48, 20780855),
        ("2026-11-23", 12.36, 12.44, 12.3, 12.34, 12817798),
        ("2026-11-24", 12.44, 12.66, 12.4, 12.64, 30093252),
        ("2026-11-25", 12.66, 12.98, 12.64, 12.98, 29034127),
        ("2026-11-26", 13.0, 13.34, 12.9, 13.2, 59390979),
        ("2026-11-30", 13.54, 14.06, 13.54, 14.0, 66099633),
        ("2026-12-01", 14.06, 14.1, 13.84, 13.92, 31616627),
        ("2026-12-02", 13.92, 13.92, 13.92, 13.92, 0),
        ("2026-12-03", 13.92, 13.92, 13.92, 13.92, 0),
        ("2026-12-07", 14.02, 14.2, 14.0, 14.04, 13306935),
    ],
    "EMIRATESNBD": [
        ("2026-02-23", 35.9, 37.4, 35.7, 37.0, 2748421),
        ("2026-02-24", 37.0, 37.2, 35.5, 35.5, 3365349),
        ("2026-02-25", 36.0, 36.55, 35.6, 36.3, 4228303),
        ("2026-02-26", 35.25, 35.8, 34.8, 34.8, 2694723),
        ("2026-03-02", 33.0, 33.0, 33.0, 33.0, 0), ("2026-03-03", 33.0, 33.0, 33.0, 33.0, 0),
        ("2026-03-04", 31.35, 31.35, 31.35, 31.35, 1380315),
        ("2026-03-05", 29.8, 29.8, 29.8, 29.8, 9645571),
        ("2026-10-26", 30.0, 30.26, 29.6, 30.06, 1927507),
        ("2026-10-27", 30.0, 30.62, 29.96, 30.62, 2064568),
        ("2026-10-28", 30.6, 30.78, 29.92, 30.3, 1149466),
        ("2026-10-29", 30.2, 30.28, 29.76, 30.28, 1967382),
        ("2026-11-02", 29.02, 29.92, 29.02, 29.92, 918047),
        ("2026-11-03", 29.72, 30.16, 29.56, 29.56, 2103047),
        ("2026-11-04", 29.98, 31.5, 29.86, 31.36, 2741776),
        ("2026-11-05", 31.4, 32.24, 31.3, 32.0, 4239149),
        ("2026-11-09", 31.6, 32.48, 31.5, 32.24, 2178755),
        ("2026-11-10", 32.24, 32.24, 32.24, 32.24, 0),
        ("2026-11-11", 32.5, 33.7, 32.28, 33.36, 5593625),
        ("2026-11-12", 34.78, 36.04, 34.68, 36.0, 6213654),
        ("2026-11-16", 35.5, 35.84, 35.12, 35.84, 2697965),
        ("2026-11-17", 35.4, 36.36, 35.4, 36.08, 2716825),
        ("2026-11-18", 36.08, 36.36, 35.84, 36.02, 2568034),
        ("2026-11-19", 36.04, 36.04, 35.0, 35.44, 3288006),
        ("2026-11-23", 34.98, 35.1, 34.66, 34.84, 2452690),
        ("2026-11-24", 35.1, 35.46, 34.6, 34.6, 4112330),
        ("2026-11-25", 34.84, 35.4, 34.2, 34.2, 2209723),
        ("2026-11-26", 34.5, 35.2, 34.08, 34.08, 5556824),
        ("2026-11-30", 35.26, 38.0, 35.26, 37.7, 10460775),
        ("2026-12-01", 37.5, 37.6, 36.7, 37.2, 6293003), ("2026-12-02", 37.2, 37.2, 37.2, 37.2, 0),
        ("2026-12-03", 37.2, 37.2, 37.2, 37.2, 0),
        ("2026-12-07", 37.0, 37.4, 36.6, 37.06, 1221141),
    ],
    "DIB": [
        ("2026-02-23", 8.42, 8.78, 8.4, 8.74, 9789982),
        ("2026-02-24", 8.8, 8.94, 8.6, 8.6, 8946008),
        ("2026-02-25", 8.68, 8.69, 8.5, 8.5, 5722571),
        ("2026-02-26", 8.5, 8.56, 8.48, 8.5, 7695004), ("2026-03-02", 8.3, 8.3, 8.3, 8.3, 0),
        ("2026-03-03", 8.3, 8.3, 8.3, 8.3, 0), ("2026-03-04", 7.89, 7.89, 7.89, 7.89, 4489874),
        ("2026-03-05", 7.5, 7.9, 7.5, 7.9, 21649318),
        ("2026-10-26", 7.04, 7.06, 6.99, 7.01, 2162822),
        ("2026-10-27", 7.01, 7.07, 7.0, 7.05, 4491280),
        ("2026-10-28", 7.05, 7.06, 6.98, 6.99, 2847796),
        ("2026-10-29", 7.0, 7.03, 6.94, 6.99, 2373719),
        ("2026-11-02", 6.97, 7.0, 6.92, 7.0, 2239532),
        ("2026-11-03", 7.0, 7.14, 6.97, 7.0, 3395242),
        ("2026-11-04", 7.03, 7.4, 7.01, 7.4, 9650242),
        ("2026-11-05", 7.32, 7.4, 7.29, 7.34, 3267664),
        ("2026-11-09", 7.26, 7.37, 7.21, 7.37, 2240349), ("2026-11-10", 7.37, 7.37, 7.37, 7.37, 0),
        ("2026-11-11", 7.37, 7.78, 7.35, 7.72, 22267461),
        ("2026-11-12", 7.7, 7.72, 7.58, 7.58, 10820448),
        ("2026-11-16", 7.59, 7.74, 7.59, 7.71, 9029326),
        ("2026-11-17", 7.7, 7.83, 7.66, 7.76, 8177735),
        ("2026-11-18", 7.76, 7.81, 7.7, 7.7, 4401393),
        ("2026-11-19", 7.65, 7.83, 7.65, 7.7, 3505758),
        ("2026-11-23", 8.0, 8.85, 7.87, 8.56, 49627614),
        ("2026-11-24", 8.56, 8.81, 8.56, 8.78, 29034741),
        ("2026-11-25", 8.75, 8.95, 8.72, 8.92, 22450141),
        ("2026-11-26", 9.1, 9.8, 9.05, 9.79, 70002229),
        ("2026-11-30", 9.8, 10.08, 9.8, 9.92, 23527620),
        ("2026-12-01", 9.93, 9.94, 9.58, 9.68, 12866820),
        ("2026-12-02", 9.68, 9.68, 9.68, 9.68, 0), ("2026-12-03", 9.68, 9.68, 9.68, 9.68, 0),
        ("2026-12-07", 10.06, 10.06, 9.87, 9.89, 3393924),
    ],
    "SALIK": [
        ("2026-02-23", 6.38, 6.44, 6.31, 6.38, 3634461),
        ("2026-02-24", 6.38, 6.4, 6.31, 6.39, 6210245),
        ("2026-02-25", 6.39, 6.44, 6.33, 6.37, 6512236),
        ("2026-02-26", 6.4, 6.42, 6.35, 6.41, 6263558), ("2026-03-02", 6.4, 6.4, 6.4, 6.4, 0),
        ("2026-03-03", 6.4, 6.4, 6.4, 6.4, 0), ("2026-03-04", 6.08, 6.1, 6.08, 6.08, 86357197),
        ("2026-03-05", 5.84, 6.2, 5.8, 6.2, 24541624),
        ("2026-10-26", 5.02, 5.15, 5.02, 5.14, 2756287),
        ("2026-10-27", 5.14, 5.28, 5.12, 5.21, 2926841),
        ("2026-10-28", 5.25, 5.29, 5.1, 5.24, 4887277),
        ("2026-10-29", 5.24, 5.32, 5.17, 5.29, 3933333),
        ("2026-11-02", 5.22, 5.22, 5.13, 5.17, 1356310),
        ("2026-11-03", 5.18, 5.41, 5.18, 5.25, 5634103),
        ("2026-11-04", 5.33, 5.46, 5.3, 5.46, 4603258),
        ("2026-11-05", 5.46, 5.54, 5.45, 5.51, 3911881),
        ("2026-11-09", 5.43, 5.51, 5.43, 5.51, 2295726), ("2026-11-10", 5.51, 5.51, 5.51, 5.51, 0),
        ("2026-11-11", 5.51, 5.62, 5.51, 5.59, 6937591),
        ("2026-11-12", 5.59, 5.61, 5.54, 5.55, 2389989),
        ("2026-11-16", 5.42, 5.5, 5.38, 5.45, 4270618),
        ("2026-11-17", 5.45, 5.5, 5.41, 5.47, 2889010),
        ("2026-11-18", 5.47, 5.48, 5.4, 5.42, 2481511),
        ("2026-11-19", 5.42, 5.45, 5.39, 5.42, 2233937),
        ("2026-11-23", 5.39, 5.43, 5.38, 5.4, 1873591),
        ("2026-11-24", 5.4, 5.45, 5.38, 5.45, 3116342),
        ("2026-11-25", 5.45, 5.6, 5.44, 5.58, 13206011),
        ("2026-11-26", 5.58, 5.83, 5.57, 5.75, 6848544),
        ("2026-11-30", 5.75, 6.11, 5.72, 6.11, 24942651),
        ("2026-12-01", 6.05, 6.05, 5.91, 6.02, 7132821), ("2026-12-02", 6.02, 6.02, 6.02, 6.02, 0),
        ("2026-12-03", 6.02, 6.02, 6.02, 6.02, 0), ("2026-12-07", 5.9, 5.98, 5.9, 5.96, 1188703),
    ],
    "DEWA": [
        ("2026-02-23", 3.01, 3.06, 3.01, 3.05, 5409684),
        ("2026-02-24", 3.04, 3.06, 3.03, 3.06, 8042200),
        ("2026-02-25", 3.04, 3.08, 3.01, 3.03, 6964205),
        ("2026-02-26", 3.02, 3.05, 2.99, 3.04, 9288511), ("2026-03-02", 3.0, 3.0, 3.0, 3.0, 0),
        ("2026-03-03", 3.0, 3.0, 3.0, 3.0, 0), ("2026-03-04", 2.85, 2.9, 2.85, 2.85, 12351116),
        ("2026-03-05", 2.75, 3.0, 2.75, 3.0, 26958151),
        ("2026-10-26", 2.64, 2.68, 2.64, 2.67, 9899287),
        ("2026-10-27", 2.67, 2.75, 2.66, 2.75, 29696569),
        ("2026-10-28", 2.74, 2.74, 2.67, 2.71, 5150989),
        ("2026-10-29", 2.71, 2.71, 2.68, 2.71, 4240939),
        ("2026-11-02", 2.68, 2.73, 2.67, 2.73, 8458096),
        ("2026-11-03", 2.72, 2.72, 2.67, 2.67, 7072411),
        ("2026-11-04", 2.7, 2.72, 2.68, 2.72, 9674009),
        ("2026-11-05", 2.73, 2.74, 2.68, 2.72, 11803410),
        ("2026-11-09", 2.7, 2.73, 2.7, 2.73, 6817041), ("2026-11-10", 2.73, 2.73, 2.73, 2.73, 0),
        ("2026-11-11", 2.73, 2.74, 2.7, 2.74, 13334695),
        ("2026-11-12", 2.73, 2.74, 2.71, 2.74, 5176242),
        ("2026-11-16", 2.74, 2.77, 2.72, 2.77, 7404329),
        ("2026-11-17", 2.76, 2.83, 2.76, 2.81, 13795168),
        ("2026-11-18", 2.78, 2.82, 2.78, 2.82, 8911390),
        ("2026-11-19", 2.8, 2.86, 2.8, 2.86, 7613204),
        ("2026-11-23", 2.84, 2.88, 2.82, 2.87, 4923729),
        ("2026-11-24", 2.87, 2.89, 2.86, 2.88, 10450845),
        ("2026-11-25", 2.88, 2.9, 2.84, 2.86, 5260234),
        ("2026-11-26", 2.86, 2.87, 2.85, 2.85, 3226392),
        ("2026-11-30", 2.87, 2.94, 2.86, 2.94, 23846098),
        ("2026-12-01", 2.9, 2.93, 2.88, 2.92, 7392455), ("2026-12-02", 2.92, 2.92, 2.92, 2.92, 0),
        ("2026-12-03", 2.92, 2.92, 2.92, 2.92, 0), ("2026-12-07", 2.94, 2.97, 2.94, 2.94, 1069971),
    ],
    "TALABAT": [
        ("2026-02-23", 0.735, 0.754, 0.725, 0.74, 43070441),
        ("2026-02-24", 0.74, 0.752, 0.712, 0.715, 81450981),
        ("2026-02-25", 0.723, 0.73, 0.685, 0.694, 72346778),
        ("2026-02-26", 0.696, 0.722, 0.69, 0.715, 46549554),
        ("2026-03-02", 0.692, 0.692, 0.692, 0.692, 0),
        ("2026-03-03", 0.692, 0.692, 0.692, 0.692, 0),
        ("2026-03-04", 0.658, 0.658, 0.658, 0.658, 10914217),
        ("2026-03-05", 0.627, 0.677, 0.627, 0.67, 53702673),
        ("2026-10-26", 1.085, 1.105, 1.085, 1.09, 16989859),
        ("2026-10-27", 1.09, 1.105, 1.08, 1.09, 32094654),
        ("2026-10-28", 1.09, 1.1, 1.075, 1.08, 24126355),
        ("2026-10-29", 1.08, 1.095, 1.07, 1.095, 35549218),
        ("2026-11-02", 1.08, 1.14, 1.075, 1.13, 68475694),
        ("2026-11-03", 1.13, 1.15, 1.12, 1.135, 31163098),
        ("2026-11-04", 1.13, 1.155, 1.12, 1.135, 36454790),
        ("2026-11-05", 1.13, 1.135, 1.11, 1.11, 31573403),
        ("2026-11-09", 1.11, 1.13, 1.11, 1.13, 18852497),
        ("2026-11-10", 1.13, 1.13, 1.13, 1.13, 0),
        ("2026-11-11", 1.115, 1.175, 1.115, 1.17, 53311184),
        ("2026-11-12", 1.165, 1.175, 1.155, 1.175, 23934550),
        ("2026-11-16", 1.18, 1.195, 1.175, 1.19, 36192788),
        ("2026-11-17", 1.19, 1.205, 1.185, 1.2, 50850840),
        ("2026-11-18", 1.19, 1.215, 1.19, 1.195, 31229508),
        ("2026-11-19", 1.185, 1.2, 1.185, 1.195, 15121767),
        ("2026-11-23", 1.185, 1.19, 1.17, 1.18, 13897806),
        ("2026-11-24", 1.18, 1.2, 1.175, 1.19, 14507475),
        ("2026-11-25", 1.19, 1.195, 1.18, 1.19, 15242334),
        ("2026-11-26", 1.19, 1.19, 1.17, 1.175, 14371389),
        ("2026-11-30", 1.185, 1.195, 1.18, 1.185, 17135853),
        ("2026-12-01", 1.185, 1.19, 1.175, 1.185, 19175783),
        ("2026-12-02", 1.185, 1.185, 1.185, 1.185, 0),
        ("2026-12-03", 1.185, 1.185, 1.185, 1.185, 0),
        ("2026-12-07", 1.185, 1.195, 1.18, 1.185, 5505457),
    ],
    "AIRARABIA": [
        ("2026-02-23", 5.5, 5.56, 5.47, 5.56, 8053462),
        ("2026-02-24", 5.55, 5.6, 5.52, 5.52, 5164117),
        ("2026-02-25", 5.52, 5.52, 5.35, 5.37, 16018527),
        ("2026-02-26", 5.35, 5.4, 5.35, 5.35, 10297438), ("2026-03-02", 5.41, 5.41, 5.41, 5.41, 0),
        ("2026-03-03", 5.41, 5.41, 5.41, 5.41, 0), ("2026-03-04", 5.14, 5.14, 5.14, 5.14, 6226914),
        ("2026-03-05", 4.89, 4.89, 4.89, 4.89, 2767357),
        ("2026-10-26", 4.9, 5.03, 4.9, 4.99, 12213687),
        ("2026-10-27", 5.0, 5.3, 4.98, 5.3, 20521199),
        ("2026-10-28", 5.28, 5.36, 5.21, 5.35, 14824488),
        ("2026-10-29", 5.35, 5.43, 5.09, 5.09, 18009490),
        ("2026-11-02", 4.91, 4.99, 4.83, 4.92, 3798064),
        ("2026-11-03", 4.9, 4.98, 4.87, 4.87, 2151411),
        ("2026-11-04", 4.92, 5.05, 4.88, 4.99, 5595399),
        ("2026-11-05", 5.0, 5.1, 5.0, 5.03, 3318886),
        ("2026-11-09", 5.01, 5.12, 5.01, 5.08, 1833848), ("2026-11-10", 5.08, 5.08, 5.08, 5.08, 0),
        ("2026-11-11", 5.1, 5.13, 5.08, 5.1, 1879632),
        ("2026-11-12", 5.1, 5.13, 5.03, 5.13, 1542711),
        ("2026-11-16", 5.04, 5.06, 4.99, 5.05, 1944130),
        ("2026-11-17", 5.05, 5.06, 5.0, 5.05, 2508127),
        ("2026-11-18", 5.05, 5.05, 5.01, 5.05, 1030191),
        ("2026-11-19", 5.02, 5.08, 5.0, 5.02, 1586487),
        ("2026-11-23", 5.0, 5.05, 5.0, 5.04, 1930233),
        ("2026-11-24", 5.04, 5.13, 5.03, 5.11, 4117430),
        ("2026-11-25", 5.11, 5.13, 5.09, 5.1, 3082363),
        ("2026-11-26", 5.11, 5.12, 5.03, 5.07, 3105406),
        ("2026-11-30", 5.06, 5.32, 5.06, 5.32, 18814395),
        ("2026-12-01", 5.2, 5.27, 5.14, 5.27, 4226091), ("2026-12-02", 5.27, 5.27, 5.27, 5.27, 0),
        ("2026-12-03", 5.27, 5.27, 5.27, 5.27, 0), ("2026-12-07", 5.3, 5.32, 5.26, 5.3, 739490),
    ],
    "EMAARDEV": [
        ("2026-02-23", 18.95, 19.45, 18.8, 19.4, 3240931),
        ("2026-02-24", 19.4, 19.8, 19.05, 19.45, 6685744),
        ("2026-02-25", 19.45, 19.7, 19.45, 19.6, 1942488),
        ("2026-02-26", 19.6, 20.1, 19.15, 20.0, 3872642),
        ("2026-03-02", 19.35, 19.35, 19.35, 19.35, 0),
        ("2026-03-03", 19.35, 19.35, 19.35, 19.35, 0),
        ("2026-03-04", 18.4, 18.4, 18.4, 18.4, 3705428),
        ("2026-03-05", 17.5, 17.5, 17.5, 17.5, 5253729),
        ("2026-10-26", 12.2, 12.3, 12.0, 12.22, 2064317),
        ("2026-10-27", 12.2, 12.6, 12.2, 12.46, 5752614),
        ("2026-10-28", 12.46, 12.58, 12.16, 12.32, 1815396),
        ("2026-10-29", 12.2, 12.4, 12.04, 12.06, 2135979),
        ("2026-11-02", 12.16, 12.56, 12.12, 12.56, 5274917),
        ("2026-11-03", 12.72, 14.0, 12.6, 13.9, 11755442),
        ("2026-11-04", 14.6, 14.64, 14.42, 14.58, 39448751),
        ("2026-11-05", 14.58, 14.58, 14.46, 14.52, 11191912),
        ("2026-11-09", 14.7, 14.76, 14.58, 14.72, 12184812),
        ("2026-11-10", 14.72, 14.72, 14.72, 14.72, 0),
        ("2026-11-11", 14.7, 14.72, 14.66, 14.66, 18388240),
        ("2026-11-12", 14.68, 14.7, 14.66, 14.68, 5840804),
        ("2026-11-16", 14.7, 14.74, 14.68, 14.7, 4747788),
        ("2026-11-17", 14.72, 14.76, 14.72, 14.72, 6416206),
        ("2026-11-18", 14.72, 14.74, 14.68, 14.68, 24253438),
        ("2026-11-19", 14.7, 14.72, 14.68, 14.72, 6154242),
        ("2026-11-23", 14.7, 14.74, 14.7, 14.72, 5875646),
        ("2026-11-24", 14.7, 14.72, 14.7, 14.72, 8640097),
        ("2026-11-25", 14.72, 14.76, 14.7, 14.74, 33876835),
        ("2026-11-26", 14.74, 14.78, 14.7, 14.74, 27818100),
        ("2026-11-30", 14.84, 14.88, 14.76, 14.76, 12360081),
        ("2026-12-01", 14.78, 14.8, 14.74, 14.8, 10544942),
        ("2026-12-02", 14.8, 14.8, 14.8, 14.8, 0), ("2026-12-03", 14.8, 14.8, 14.8, 14.8, 0),
        ("2026-12-07", 14.78, 14.8, 14.76, 14.76, 260854),
    ],
    "DU": [
        ("2026-02-23", 10.65, 10.85, 10.55, 10.85, 506276),
        ("2026-02-24", 10.8, 10.85, 10.75, 10.75, 456661),
        ("2026-02-25", 10.75, 10.95, 10.75, 10.95, 4371014),
        ("2026-02-26", 10.95, 10.95, 10.85, 10.95, 1395925),
        ("2026-03-02", 10.95, 10.95, 10.95, 10.95, 0),
        ("2026-03-03", 10.95, 10.95, 10.95, 10.95, 0),
        ("2026-03-04", 10.45, 10.45, 10.45, 10.45, 383940),
        ("2026-03-05", 9.93, 10.85, 9.93, 10.55, 6014863),
        ("2026-10-26", 12.2, 12.26, 12.0, 12.26, 1301521),
        ("2026-10-27", 12.26, 12.48, 12.12, 12.48, 5521951),
        ("2026-10-28", 12.48, 12.5, 12.3, 12.5, 978743),
        ("2026-10-29", 12.48, 12.48, 12.36, 12.46, 1172057),
        ("2026-11-02", 12.36, 12.58, 12.36, 12.5, 631413),
        ("2026-11-03", 12.5, 12.5, 12.04, 12.04, 1552700),
        ("2026-11-04", 12.34, 12.98, 12.14, 12.98, 3554426),
        ("2026-11-05", 12.6, 12.9, 12.5, 12.84, 946493),
        ("2026-11-09", 12.6, 12.96, 12.6, 12.88, 797884),
        ("2026-11-10", 12.88, 12.88, 12.88, 12.88, 0),
        ("2026-11-11", 12.88, 12.9, 12.68, 12.78, 1374434),
        ("2026-11-12", 13.0, 13.0, 12.82, 12.9, 1619141),
        ("2026-11-16", 12.98, 13.0, 12.84, 13.0, 1222472),
        ("2026-11-17", 12.9, 12.96, 12.82, 12.96, 1267664),
        ("2026-11-18", 12.94, 12.98, 12.84, 12.98, 802067),
        ("2026-11-19", 12.9, 13.0, 12.88, 13.0, 1403556),
        ("2026-11-23", 13.4, 13.64, 13.14, 13.58, 2783534),
        ("2026-11-24", 13.5, 13.76, 13.5, 13.72, 1304056),
        ("2026-11-25", 13.62, 13.78, 13.52, 13.68, 1238144),
        ("2026-11-26", 13.68, 13.76, 13.56, 13.76, 914524),
        ("2026-11-30", 14.0, 14.76, 13.82, 14.76, 11659965),
        ("2026-12-01", 14.6, 14.76, 14.28, 14.6, 2678527),
        ("2026-12-02", 14.6, 14.6, 14.6, 14.6, 0), ("2026-12-03", 14.6, 14.6, 14.6, 14.6, 0),
        ("2026-12-07", 14.8, 14.8, 14.6, 14.76, 49870),
    ],
    "TECOM": [
        ("2026-02-23", 3.98, 4.05, 3.95, 3.97, 472124),
        ("2026-02-24", 3.95, 4.01, 3.9, 3.9, 650581), ("2026-02-25", 3.9, 4.02, 3.87, 3.9, 679262),
        ("2026-02-26", 3.88, 3.92, 3.8, 3.82, 197341), ("2026-03-02", 3.75, 3.75, 3.75, 3.75, 0),
        ("2026-03-03", 3.75, 3.75, 3.75, 3.75, 0), ("2026-03-04", 3.57, 3.57, 3.57, 3.57, 429646),
        ("2026-03-05", 3.4, 4.05, 3.4, 3.75, 8066704),
        ("2026-10-26", 3.2, 3.2, 3.07, 3.14, 176127),
        ("2026-10-27", 3.14, 3.19, 3.14, 3.18, 133757),
        ("2026-10-28", 3.18, 3.26, 3.12, 3.21, 276747),
        ("2026-10-29", 3.22, 3.25, 3.17, 3.23, 221163),
        ("2026-11-02", 3.2, 3.24, 3.17, 3.23, 154032),
        ("2026-11-03", 3.23, 3.23, 3.19, 3.2, 122995),
        ("2026-11-04", 3.22, 3.24, 3.2, 3.2, 320328),
        ("2026-11-05", 3.23, 3.27, 3.21, 3.27, 100957),
        ("2026-11-09", 3.24, 3.31, 3.23, 3.3, 256106), ("2026-11-10", 3.3, 3.3, 3.3, 3.3, 0),
        ("2026-11-11", 3.32, 3.48, 3.3, 3.48, 516111),
        ("2026-11-12", 3.47, 3.47, 3.38, 3.39, 397521),
        ("2026-11-16", 3.41, 3.55, 3.35, 3.55, 522216),
        ("2026-11-17", 3.47, 3.57, 3.44, 3.48, 686940),
        ("2026-11-18", 3.48, 3.48, 3.42, 3.42, 34565),
        ("2026-11-19", 3.42, 3.42, 3.27, 3.28, 135396),
        ("2026-11-23", 3.35, 3.35, 3.25, 3.3, 199522),
        ("2026-11-24", 3.28, 3.34, 3.26, 3.28, 1155795),
        ("2026-11-25", 3.34, 3.34, 3.28, 3.28, 181408),
        ("2026-11-26", 3.3, 3.35, 3.29, 3.29, 865789),
        ("2026-11-30", 3.38, 3.4, 3.32, 3.38, 586362),
        ("2026-12-01", 3.38, 3.4, 3.34, 3.39, 137737), ("2026-12-02", 3.39, 3.39, 3.39, 3.39, 0),
        ("2026-12-03", 3.39, 3.39, 3.39, 3.39, 0), ("2026-12-07", 3.41, 3.44, 3.41, 3.44, 35296),
    ],
}
DFM_LAST = {"EMAAR": {"last": 14.04, "change24h_pct": 0.862068}, "EMIRATESNBD": {"last": 37.06, "change24h_pct": -0.376346}, "DIB": {"last": 9.89, "change24h_pct": 2.169418}, "SALIK": {"last": 5.96, "change24h_pct": -0.996677}, "DEWA": {"last": 2.94, "change24h_pct": 0.684929}, "TALABAT": {"last": 1.185, "change24h_pct": 5e-06}, "AIRARABIA": {"last": 5.3, "change24h_pct": 0.56926}, "EMAARDEV": {"last": 14.76, "change24h_pct": -0.270272}, "DU": {"last": 14.76, "change24h_pct": 1.095888}, "TECOM": {"last": 3.44, "change24h_pct": 1.474923}}


DFM = list(DFM_FIXTURE)
SNAP_TIME = datetime(2026, 12, 7, 7, 48, 38, tzinfo=timezone.utc)    # Mon 11:48 Dubai
SAT_TIME = datetime(2026, 12, 5, 8, 0, tzinfo=timezone.utc)          # Sat 12:00 Dubai
HOLIDAYS = {"2026-03-02", "2026-03-03", "2026-11-10", "2026-12-02", "2026-12-03"}
# Probe of the real scanner (advisor/data/probe.json, tradingview_index_eand head)
TV_PROBE = json.loads('{"totalCount":3,"data":[{"s":"DFM:DFMGI","d":["DFMGI","DFM General Index",'
                      '6750.77,-0.131515490424066]},{"s":"ADX:FADGI","d":["FADGI","FTSE ADX General '
                      'Index",10186.76,0.531932741595163]},{"s":"DFM:EMAAR","d":["EMAAR","Emaar '
                      'Properties (P.J.S.C)",14.06,0.42857142857143216]}]}')


def utc(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=timezone.utc)


def dubai(y, m, d, hh=0, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=U.DUBAI).astimezone(timezone.utc)


def rows_to_bars(rows):
    return [{"t": U.t_of(r[0]), "o": r[1], "h": r[2], "l": r[3], "c": r[4], "v": r[5]} for r in rows]


def friday_row(ticker):
    """A synthetic settled Fri 2026-12-04 bar, as Yahoo serves it on Sat/Sun."""
    thu = [r for r in DFM_FIXTURE[ticker] if r[0] == "2026-12-01"][0]
    c = round(thu[4] * 1.01, 4)
    return ("2026-12-04", thu[4], round(c * 1.005, 4), thu[4], c, 1234567)


def fixture_store(now=SNAP_TIME, with_friday=False):
    st = U.empty_store()
    for t in DFM:
        rows = list(DFM_FIXTURE[t])
        if with_friday:
            rows = [r for r in rows if r[0] <= "2026-12-03"] + [friday_row(t)]
        U.merge(st, t, rows_to_bars(rows), now, src="yahoo")
    return st


class DateRules(unittest.TestCase):
    def test_dates(self):
        self.assertEqual(U.date_of(1796623200), "2026-12-07")
        self.assertEqual(U.date_of(1796623200000), "2026-12-07")          # milliseconds
        self.assertEqual(U.t_of("2026-12-07"), 1796623200)                  # Yahoo's 06:00 UTC stamp
        self.assertEqual(U.dubai_today(utc(2026, 12, 6, 21, 0)), "2026-12-07")  # 01:00 Dubai

    def test_settled(self):
        self.assertFalse(U.is_settled("2026-12-07", SNAP_TIME))             # 11:48 Dubai
        self.assertFalse(U.is_settled("2026-12-07", dubai(2026, 12, 7, 15, 14)))
        self.assertTrue(U.is_settled("2026-12-07", dubai(2026, 12, 7, 15, 15)))
        self.assertTrue(U.is_settled("2026-12-04", SNAP_TIME))
        self.assertFalse(U.is_settled("2026-12-08", SNAP_TIME))

    def test_sessions(self):
        self.assertEqual(U.previous_session("2026-12-07"), "2026-12-04")
        self.assertEqual(U.previous_session("2026-12-04", {"2026-12-02", "2026-12-03"}), "2026-12-01")
        self.assertEqual(U.expected_sessions("2026-12-01", "2026-12-07", {"2026-12-02", "2026-12-03"}), 2)
        self.assertEqual(U.expected_sessions("2026-12-04", "2026-12-07"), 1)
        self.assertEqual(U.expected_sessions("2026-12-07", "2026-12-07"), 0)


class RealBarDefects(unittest.TestCase):
    """The defects documented in context.json data_notes, on the real bars."""

    def test_source_has_no_friday_bars(self):
        for t in DFM:
            wd = {datetime.fromisoformat(r[0]).weekday() for r in DFM_FIXTURE[t]}
            self.assertNotIn(4, wd, t)

    def test_placeholders_detected(self):
        for t in DFM:
            prev, flat, ph = None, set(), set()
            for b in rows_to_bars(DFM_FIXTURE[t]):
                d = U.date_of(b["t"])
                if U.is_flat_zero(b):
                    flat.add(d)
                if U.is_placeholder(b, prev):
                    ph.add(d)
                prev = b["c"]
            self.assertEqual(flat, HOLIDAYS, t)
            # Mar 2 is flat at the missing Friday's close, not Thursday's: not a
            # per-bar placeholder, but the holiday rule below catches it.
            self.assertEqual(ph, HOLIDAYS - {"2026-03-02"} | ({"2026-03-02"} if t == "DU" else set()), t)

    def test_real_bars_not_placeholders(self):
        b = rows_to_bars(DFM_FIXTURE["EMAAR"])
        live = [x for x in b if U.date_of(x["t"]) == "2026-12-07"][0]
        self.assertFalse(U.is_flat_zero(live))
        self.assertFalse(U.is_placeholder(live, 13.92))
        self.assertFalse(U.is_placeholder({"o": 1, "h": 1, "l": 1, "c": 1, "v": 0}, None))
        self.assertTrue(U.is_placeholder({"o": 1, "h": 1, "l": 1, "c": 1, "v": 0}, 1.0000000001))

    def test_detect_holidays(self):
        st = fixture_store()
        self.assertEqual(U.detect_holidays(st, DFM), HOLIDAYS)
        # 7 of 10 flat is not a holiday (threshold 8)
        for t in DFM[:3]:
            st["bars"][t]["2026-11-10"]["v"] = 5
        self.assertEqual(U.detect_holidays(st, DFM), HOLIDAYS - {"2026-11-10"})

    def test_bars_for_cleans(self):
        st = fixture_store()
        st["holidays"] = sorted(U.detect_holidays(st, DFM))
        for t in DFM:
            served = U.bars_for(st, t, now_utc=SNAP_TIME)
            dates = [U.date_of(b["t"]) for b in served]
            self.assertEqual(len(served), len(DFM_FIXTURE[t]) - len(HOLIDAYS), t)
            self.assertFalse(set(dates) & HOLIDAYS, t)
            self.assertEqual(dates, sorted(dates))
            self.assertFalse(any(U.is_flat_zero(b) for b in served), t)
            self.assertEqual(dates[-1], "2026-12-07")
            self.assertIs(served[-1]["settled"], False)                     # live draft
            self.assertTrue(all(b["settled"] for b in served[:-1]), t)
            self.assertTrue(all(b["src"] == "yahoo" for b in served))
            self.assertTrue(all(b["h"] is not None and b["l"] is not None for b in served))

    def test_session_stats_spans_missing_friday(self):
        """Without the store, Monday's move is measured from Tue Dec 1 across the
        Dec 2-3 holiday and the deleted Friday: two sessions, flagged."""
        st = fixture_store()
        hol = U.detect_holidays(st, DFM)
        served = U.bars_for(st, "EMAAR", hol, SNAP_TIME)
        s = U.session_stats(served, 14.04, hol)
        self.assertEqual(s["session_date"], "2026-12-07")
        self.assertEqual(s["prev_session_date"], "2026-12-01")
        self.assertEqual(s["prev_session_close"], 13.92)
        self.assertEqual(s["sessions_spanned"], 2)
        self.assertAlmostEqual(s["change_pct"], (14.04 / 13.92 - 1) * 100, places=9)


class MergeRules(unittest.TestCase):
    def test_friday_persists_after_monday_deletes_it(self):
        st = fixture_store(now=SAT_TIME, with_friday=True)                 # Saturday run sees Friday
        self.assertTrue(st["bars"]["EMAAR"]["2026-12-04"]["settled"])
        for t in DFM:                                                      # Monday: Friday gone at source
            U.merge(st, t, rows_to_bars(DFM_FIXTURE[t]), SNAP_TIME, src="yahoo")
        hol = U.detect_holidays(st, DFM)
        served = U.bars_for(st, "EMAAR", hol, SNAP_TIME)
        dates = [U.date_of(b["t"]) for b in served]
        self.assertIn("2026-12-04", dates)
        fri = friday_row("EMAAR")
        s = U.session_stats(served, 14.04, hol)
        self.assertEqual((s["prev_session_date"], s["sessions_spanned"]), ("2026-12-04", 1))
        self.assertAlmostEqual(s["change_pct"], (14.04 / fri[4] - 1) * 100, places=6)

    def test_settled_never_replaced_by_draft(self):
        st = U.empty_store()
        U.merge(st, "X", [{"date": "2026-12-04", "o": 1, "h": 2, "l": 1, "c": 1.5, "v": 10}],
                dubai(2026, 12, 4, 16, 0), src="yahoo")
        U.merge(st, "X", [{"date": "2026-12-04", "o": 1, "h": 2, "l": 1, "c": 1.9, "v": 5}],
                dubai(2026, 12, 4, 11, 0), src="yahoo")
        self.assertEqual(st["bars"]["X"]["2026-12-04"]["c"], 1.5)

    def test_draft_replaced_by_settled_and_by_newer_draft(self):
        st = U.empty_store()
        U.merge(st, "X", [{"date": "2026-12-07", "o": 1, "h": 2, "l": 1, "c": 1.5, "v": 10}],
                dubai(2026, 12, 7, 11, 0), src="yahoo")
        self.assertFalse(st["bars"]["X"]["2026-12-07"]["settled"])
        U.merge(st, "X", [{"date": "2026-12-07", "o": 1, "h": 2, "l": 1, "c": 1.6, "v": 20}],
                dubai(2026, 12, 7, 12, 0), src="yahoo")
        self.assertEqual(st["bars"]["X"]["2026-12-07"]["c"], 1.6)
        U.merge(st, "X", [{"date": "2026-12-07", "o": 1, "h": 2, "l": 1, "c": 1.7, "v": 30}],
                dubai(2026, 12, 8, 11, 0), src="tradingview")               # settled beats draft
        self.assertEqual(st["bars"]["X"]["2026-12-07"]["c"], 1.7)
        self.assertTrue(st["bars"]["X"]["2026-12-07"]["settled"])
        U.merge(st, "X", [{"date": "2026-12-07", "o": 1, "h": 2, "l": 1, "c": 1.8, "v": 30}],
                dubai(2026, 12, 9, 11, 0), src="yahoo")                     # corrected backfill
        self.assertEqual(st["bars"]["X"]["2026-12-07"]["c"], 1.8)
        U.merge(st, "X", [{"date": "2026-12-07", "o": 1, "h": 2, "l": 1, "c": 1.9, "v": 30}],
                dubai(2026, 12, 9, 12, 0), src="tradingview")               # lower priority source
        self.assertEqual(st["bars"]["X"]["2026-12-07"]["c"], 1.8)

    def test_placeholder_never_replaces_real_bar(self):
        st = U.empty_store()
        U.merge(st, "X", [{"date": "2026-11-10", "o": 1, "h": 2, "l": 1, "c": 1.5, "v": 10}],
                dubai(2026, 11, 10, 11, 0), src="yahoo")
        U.merge(st, "X", [{"date": "2026-11-10", "o": 1.4, "h": 1.4, "l": 1.4, "c": 1.4, "v": 0}],
                dubai(2026, 11, 12, 11, 0), src="yahoo")
        self.assertEqual(st["bars"]["X"]["2026-11-10"]["c"], 1.5)
        # ... but a real backfill does replace a stored placeholder
        U.merge(st, "Y", [{"date": "2026-11-10", "o": 1.4, "h": 1.4, "l": 1.4, "c": 1.4, "v": 0}],
                dubai(2026, 11, 12, 11, 0), src="yahoo")
        U.merge(st, "Y", [{"date": "2026-11-10", "o": 1.4, "h": 1.5, "l": 1.3, "c": 1.45, "v": 9}],
                dubai(2026, 11, 13, 11, 0), src="yahoo")
        self.assertEqual(st["bars"]["Y"]["2026-11-10"]["v"], 9)

    def test_weekend_future_and_bad_bars_ignored(self):
        st = U.empty_store()
        U.merge(st, "X", [{"date": "2026-12-05", "c": 1, "v": 1},           # Saturday
                          {"date": "2026-12-08", "c": 1, "v": 1},           # future
                          {"date": "2026-12-04", "c": None, "v": 1},        # no close
                          {"t": U.t_of("2026-12-03"), "c": -1},             # bad price
                          "junk"], SNAP_TIME, src="yahoo")
        self.assertEqual(st["bars"]["X"], {})

    def test_float32_noise_rounded(self):
        st = U.empty_store()
        U.merge(st, "X", [{"date": "2026-12-04", "o": 11.140000343322754, "h": 11.279999732971191,
                           "l": 11.100000381469727, "c": 11.140000343322754, "v": 11929456.0}],
                SNAP_TIME, src="yahoo")
        b = st["bars"]["X"]["2026-12-04"]
        self.assertEqual((b["o"], b["h"], b["c"], b["v"]), (11.14, 11.28, 11.14, 11929456))
        self.assertIsInstance(b["v"], int)

    def test_old_draft_served_as_settled_draft(self):
        st = U.empty_store()
        U.merge(st, "X", [{"date": "2026-12-03", "o": 1, "h": 2, "l": 1, "c": 1.5, "v": 10}],
                dubai(2026, 12, 3, 11, 0), src="yahoo")
        b = U.bars_for(st, "X", set(), SNAP_TIME)[0]
        self.assertTrue(b["settled"])
        self.assertTrue(b["draft"])


class StoreFile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_roundtrip_and_format(self):
        st = fixture_store()
        st["holidays"] = sorted(U.detect_holidays(st, DFM))
        p = os.path.join(self.tmp, "uae_bars.json")
        U.save(p, st, SNAP_TIME)
        with open(p, encoding="utf-8") as f:
            text = f.read()
        doc = json.loads(text)
        self.assertEqual(doc["schema"], 1)
        self.assertEqual(doc["updated_utc"], "2026-12-07T07:48:38+00:00")
        self.assertEqual(doc["holidays"], sorted(HOLIDAYS))
        self.assertEqual(doc["bars"], st["bars"])
        self.assertIn('   "2026-12-07": {"o": 14.02, "h": 14.2, "l": 14.0, "c": 14.04, "v": 13306935, '
                      '"src": "yahoo", "settled": false}', text)                # one line per bar
        self.assertEqual(os.listdir(self.tmp), ["uae_bars.json"])            # no temp file left
        self.assertEqual(U.load(p)["bars"], st["bars"])

    def test_missing_or_corrupt_file(self):
        self.assertEqual(U.load(os.path.join(self.tmp, "nope.json")), U.empty_store())
        p = os.path.join(self.tmp, "bad.json")
        with open(p, "w") as f:
            f.write("{not json")
        self.assertEqual(U.load(p), U.empty_store())
        with open(p, "w") as f:
            f.write('{"bars": []}')
        self.assertEqual(U.load(p), U.empty_store())


class TradingViewBars(unittest.TestCase):
    def test_session_date(self):
        self.assertEqual(U.tv_session_date(SAT_TIME)[0], "2026-12-04")
        self.assertEqual(U.tv_session_date(dubai(2026, 12, 7, 9, 30), set(), True)[0], "2026-12-04")
        self.assertEqual(U.tv_session_date(dubai(2026, 12, 7, 11, 0), set(), True)[0], "2026-12-07")
        self.assertEqual(U.tv_session_date(dubai(2026, 12, 7, 11, 0), set(), None)[0], "2026-12-07")
        self.assertIsNone(U.tv_session_date(dubai(2026, 12, 7, 11, 0), set(), False)[0])
        self.assertEqual(U.tv_session_date(dubai(2026, 12, 3, 11, 0), HOLIDAYS, False)[0], "2026-12-01")

    def test_weekend_snapshot_is_friday_and_repeat_is_not_duplicated(self):
        st = fixture_store(now=SAT_TIME, with_friday=True)
        vals = {"open": 9.35, "high": 9.45, "low": 9.3, "close": 9.4, "volume": 4000000, "change": 0.5}
        sd, _ = U.merge_tv_snapshot(st, "ALDAR", vals, SAT_TIME, set(), False)
        self.assertEqual(sd, "2026-12-04")
        self.assertTrue(st["bars"]["ALDAR"]["2026-12-04"]["settled"])
        # Monday morning, DFM state unknown, scanner still shows Friday's numbers
        sd, why = U.merge_tv_snapshot(st, "ALDAR", vals, dubai(2026, 12, 7, 10, 5), set(), None)
        self.assertEqual(sd, "2026-12-04", why)
        self.assertEqual(sorted(st["bars"]["ALDAR"]), ["2026-12-04"])

    def test_live_bar_and_previous_close_finalized(self):
        st = fixture_store(now=SAT_TIME, with_friday=True)
        cal = U.session_calendar(st, DFM, HOLIDAYS)
        self.assertEqual(cal[-1], "2026-12-04")
        # Friday was only captured as a mid-session draft
        U.merge(st, "ALDAR", [{"date": "2026-12-04", "o": 9.3, "h": 9.38, "l": 9.28, "c": 9.33,
                               "v": 1000, "src": "tradingview"}], dubai(2026, 12, 4, 11, 0))
        vals = {"open": 9.42, "high": 9.63, "low": 9.41, "close": 9.51, "volume": 5369006,
                "change": (9.51 / 9.40 - 1) * 100}
        sd, why = U.merge_tv_snapshot(st, "ALDAR", vals, SNAP_TIME, HOLIDAYS, True, cal)
        self.assertEqual(sd, "2026-12-07")
        self.assertIn("finalized 2026-12-04", why)
        fri = st["bars"]["ALDAR"]["2026-12-04"]
        self.assertEqual((fri["c"], fri["settled"], fri["c_src"], fri["o"]), (9.4, True, "change", 9.3))
        self.assertEqual(fri["h"], 9.4)                                      # widened to the close
        served = U.bars_for(st, "ALDAR", HOLIDAYS, SNAP_TIME)
        self.assertEqual([b["settled"] for b in served], [True, False])
        s = U.session_stats(served, 9.51, HOLIDAYS, tv_change=vals["change"], session_date=sd)
        self.assertEqual((s["prev_session_date"], s["sessions_spanned"], s["basis"]),
                         ("2026-12-04", 1, "store"))
        self.assertAlmostEqual(s["change_pct"], vals["change"], places=4)

    def test_no_finalize_when_calendar_disagrees(self):
        st = fixture_store()                                 # no Friday in the DFM calendar
        cal = U.session_calendar(st, DFM, HOLIDAYS)
        self.assertEqual(cal[-2:], ["2026-12-01", "2026-12-07"])
        vals = {"close": 9.51, "volume": 5369006, "change": 1.17}
        sd, why = U.merge_tv_snapshot(st, "ALDAR", vals, SNAP_TIME, HOLIDAYS, True, cal)
        self.assertEqual(sd, "2026-12-07")
        self.assertEqual(sorted(st["bars"]["ALDAR"]), ["2026-12-07"])
        self.assertNotIn("finalized", why)

    def test_close_only_bar_created_when_calendar_agrees(self):
        st = fixture_store(now=SAT_TIME, with_friday=True)
        cal = U.session_calendar(st, DFM, HOLIDAYS)
        U.merge_tv_snapshot(st, "FAB", {"close": 23.02, "volume": 10, "change": 2.0}, SNAP_TIME,
                            HOLIDAYS, True, cal)
        fri = st["bars"]["FAB"]["2026-12-04"]
        self.assertEqual((fri["c"], fri["o"], fri["src"]), (round(23.02 / 1.02, 6), None, "tradingview_prev"))
        served = U.bars_for(st, "FAB", HOLIDAYS, SNAP_TIME)
        self.assertEqual((served[0]["h"], served[0]["l"]), (fri["c"], fri["c"]))  # filled for consumers

    def test_ambiguous_day_not_stored(self):
        st = U.empty_store()
        sd, _ = U.merge_tv_snapshot(st, "ALDAR", {"close": 9.5, "volume": 1}, SNAP_TIME, set(), False)
        self.assertIsNone(sd)
        self.assertEqual(st["bars"].get("ALDAR") or {}, {})

    def test_stats_from_tv_change_without_history(self):
        s = U.session_stats([], 9.51, HOLIDAYS, tv_change=1.1702127659574406)
        self.assertEqual(s["basis"], "tradingview_change")
        self.assertEqual(s["sessions_spanned"], 1)
        self.assertAlmostEqual(s["prev_session_close"], 9.40, places=6)
        self.assertAlmostEqual(s["change_pct"], 1.1702127659574406, places=4)
        s = U.session_stats([], 9.51, HOLIDAYS, tv_change=1.17, session_date="2026-12-07")
        self.assertEqual(s["prev_session_date"], "2026-12-04")


class SeedFromSnapshots(unittest.TestCase):
    def test_replay_keeps_friday_and_adx_closes(self):
        def snap(when, with_friday, aldar):
            assets = {}
            for t in DFM:
                rows = list(DFM_FIXTURE[t])
                if with_friday:
                    rows = [r for r in rows if r[0] <= "2026-12-03"] + [friday_row(t)]
                assets[t] = {"kind": "stock", "market": "DFM", "source": f"yahoo:{t}.AE",
                             "bars": rows_to_bars(rows)}
            assets["ALDAR"] = {"kind": "stock", "market": "ADX", "source": "tradingview:ADX:ALDAR",
                               "bars": [], "last": aldar[0], "change24h_pct": aldar[1],
                               "high24h": aldar[0], "low24h": aldar[0], "quote_volume24h": aldar[2]}
            return {"fetched_at_utc": when.isoformat(), "assets": assets}
        st = U.empty_store()
        U.seed_from_snapshot(st, snap(SAT_TIME, True, (9.40, 0.5, 4000000)))
        U.seed_from_snapshot(st, snap(SNAP_TIME, False, (9.51, (9.51 / 9.4 - 1) * 100, 5369006)))
        self.assertIn("2026-12-04", st["bars"]["EMAAR"])
        self.assertEqual(sorted(st["bars"]["ALDAR"]), ["2026-12-04", "2026-12-07"])
        self.assertEqual(set(st["holidays"]), HOLIDAYS)


# ------------------------------------------------------------ fetch_data parsers

class Parsers(unittest.TestCase):
    def test_parse_tv_rows_probe(self):
        rows = F.parse_tv_rows(TV_PROBE, ["name", "description", "close", "change"])
        self.assertEqual(sorted(rows), ["ADX:FADGI", "DFM:DFMGI", "DFM:EMAAR"])
        self.assertEqual(rows["DFM:DFMGI"]["close"], 6750.77)
        self.assertEqual(F.parse_tv_rows({"data": [{"s": "X"}, "junk", {"d": [1]}]}, ["close"]), {})
        self.assertEqual(F.parse_tv_rows(None, ["close"]), {})

    def test_index_from_tv(self):
        rows = F.parse_tv_rows(TV_PROBE, ["name", "description", "close", "change"])
        i = F.index_from_tv(rows["ADX:FADGI"], "ADX:FADGI", "2026-12-07")
        self.assertEqual((i["close"], round(i["change"], 4), i["ok"], i["session_date"]),
                         (10186.76, 0.5319, True, "2026-12-07"))
        miss = F.index_from_tv(None, "DFM:DFMGI")
        self.assertEqual((miss["close"], miss["change"], miss["ok"]), (None, None, False))

    def test_pick_tv_candidate(self):
        rows = {
            "ADX:EANDSUK": {"name": "EANDSUK", "description": "e& Sukuk 2031", "close": 101.2},
            "DFM:ETEL": {"name": "ETEL", "description": "Emirates Telecom Holding", "close": 3.1},
            "ADX:ETISALAT": {"name": "ETISALAT",
                             "description": "Emirates Telecommunications Group Company PJSC", "close": 20.9},
            "ADX:EAND_R": {"name": "EAND_R", "description": "Emirates Telecommunications rights",
                           "close": 1.1},
            "ADX:BAD": {"name": "BAD", "description": "Emirates Telecommunications", "close": None},
        }
        hints = F.resolve_hints("EAND", "e& (Etisalat Group)")
        self.assertEqual(F.pick_tv_candidate(rows, "EAND", "ADX", hints), "ADX:ETISALAT")
        self.assertIsNone(F.pick_tv_candidate(rows, "EAND", "ADX", hints, exclude={"ADX:ETISALAT"}))
        self.assertIsNone(F.pick_tv_candidate({}, "EAND", "ADX", hints))
        # an exact ticker on the right exchange wins even without a description hint
        self.assertEqual(F.pick_tv_candidate({"ADX:EAND": {"name": "EAND", "description": "x",
                                                           "close": 20}}, "EAND", "ADX", []), "ADX:EAND")

    def test_resolve_hints(self):
        h = F.resolve_hints("EAND", "e& (Etisalat Group)")
        self.assertEqual(h[0], "Emirates Telecommunications")
        self.assertIn("e&", h)
        self.assertIn("Etisalat Group", h)
        self.assertEqual(F.resolve_hints("FAB", "First Abu Dhabi Bank"), ["First Abu Dhabi Bank"])

    def test_resolve_tv_symbol_stops_at_first_match(self):
        calls = []

        def fake_search(text, field="description"):
            calls.append((field, text))
            if text == "Emirates Telecom":
                return {"ADX:ETISALAT": {"name": "ETISALAT", "close": 20.9,
                                         "description": "Emirates Telecommunications Group Company PJSC"}}
            if text == "Emirates Telecommunications":
                raise RuntimeError("HTTP 400")
            return {}
        log = []
        with mock.patch.object(F, "tv_search", fake_search):
            sym, vals, q = F.resolve_tv_symbol("EAND", "e& (Etisalat Group)", "ADX", log)
        self.assertEqual(sym, "ADX:ETISALAT")
        self.assertEqual(q, "description~Emirates Telecom")
        self.assertEqual(len(calls), 2)
        with mock.patch.object(F, "tv_search", lambda *a, **k: {}):
            sym, vals, err = F.resolve_tv_symbol("EAND", "e& (Etisalat Group)", "ADX", [])
        self.assertIsNone(sym)

    def test_parse_pegs(self):
        payload = [{"symbol": "BTCUSDT", "lastPrice": "47807.59"},
                   {"symbol": "USDCUSDT", "lastPrice": "1.00048000", "highPrice": "1.0006",
                    "lowPrice": "0.9998"},
                   {"symbol": "FDUSDUSDT", "lastPrice": "0.99910000", "highPrice": "1.0001",
                    "lowPrice": "0.9970"}]
        pegs, rng = F.parse_pegs(payload)
        self.assertEqual(pegs, {"USDCUSDT": 1.00048, "FDUSDUSDT": 0.9991})
        self.assertEqual(rng["FDUSDUSDT"], {"last": 0.9991, "high": 1.0001, "low": 0.997})
        pegs, rng = F.parse_pegs({"symbol": "USDCUSDT", "lastPrice": "1.0"})       # single-symbol form
        self.assertEqual(pegs, {"USDCUSDT": 1.0, "FDUSDUSDT": None})
        self.assertIsNone(rng["FDUSDUSDT"])
        pegs, _ = F.parse_pegs([{"symbol": "USDCUSDT", "lastPrice": "abc"}, None])
        self.assertEqual(pegs, {"USDCUSDT": None, "FDUSDUSDT": None})
        self.assertEqual(F.parse_pegs(None)[0], {"USDCUSDT": None, "FDUSDUSDT": None})

    def test_update_data_health(self):
        prev = {"fetched_at_utc": "2026-12-07T07:48:38+00:00", "failures": ["EAND"],
                "assets": {"BTCUSDT": {}, "ALDAR": {}}}
        dh = F.update_data_health(prev, ["BTCUSDT", "ALDAR", "EAND", "NEW"],
                                  {"BTCUSDT": True, "ALDAR": False, "EAND": False, "NEW": True},
                                  {"ALDAR": "tradingview batch failed"}, "2026-12-07T08:48:00+00:00",
                                  {"BTCUSDT": "binance"})
        self.assertEqual(dh["BTCUSDT"], {"consecutive_failures": 0, "last_ok_utc": "2026-12-07T08:48:00+00:00",
                                         "last_error": None, "source": "binance"})
        self.assertEqual(dh["ALDAR"]["consecutive_failures"], 1)
        self.assertEqual(dh["ALDAR"]["last_ok_utc"], "2026-12-07T07:48:38+00:00")
        self.assertEqual(dh["ALDAR"]["last_error"], "tradingview batch failed")
        self.assertEqual(dh["EAND"]["consecutive_failures"], 2)
        self.assertIsNone(dh["EAND"]["last_ok_utc"])
        dh2 = F.update_data_health({"data_health": dh}, ["EAND", "ALDAR"], {"ALDAR": True}, {},
                                   "2026-12-07T09:48:00+00:00")
        self.assertEqual(dh2["EAND"]["consecutive_failures"], 3)
        self.assertEqual(dh2["ALDAR"]["consecutive_failures"], 0)
        self.assertEqual(F.update_data_health(None, ["X"], {}, {}, "t")["X"]["consecutive_failures"], 1)


# ------------------------------------------------------------ end-to-end (fake network)

TEST_WATCHLIST = {
    "crypto": [
        {"symbol": "BTCUSDT", "base": "BTC", "name": "Bitcoin", "binance": "BTCUSDT"},
        {"symbol": "ETHUSDT", "base": "ETH", "name": "Ethereum", "binance": "ETHUSDT"},
        {"symbol": "GRAMUSDT", "base": "GRAM", "name": "Gram", "binance": "GRAMUSDT",
         "kraken": ["TONUSD"]},
    ],
    "uae_stocks": [{"ticker": t, "name": t, "exchange": "DFM", "yahoo": [f"{t}.AE"], "tv": f"DFM:{t}"}
                   for t in DFM] + [
        {"ticker": "ALDAR", "name": "Aldar Properties", "exchange": "ADX", "yahoo": [], "tv": "ADX:ALDAR"},
        {"ticker": "FAB", "name": "First Abu Dhabi Bank", "exchange": "ADX", "yahoo": [], "tv": "ADX:FAB"},
        {"ticker": "EAND", "name": "e& (Etisalat Group)", "exchange": "ADX", "yahoo": [], "tv": "ADX:EAND"},
    ],
}


class FakeNet:
    """URL-pattern fake for fetch_data.get_json."""

    def __init__(self, now, yahoo_rows, yahoo_last, tv_db):
        self.now, self.yahoo_rows, self.yahoo_last, self.tv_db = now, yahoo_rows, yahoo_last, tv_db
        self.calls = []

    def klines(self, n):
        end = int(self.now.timestamp()) // 86400 * 86400
        out = []
        for i in range(n):
            t = end - (n - 1 - i) * 86400
            c = 100 + 10 * ((i % 40) / 40.0)
            out.append([t * 1000, str(c), str(c * 1.01), str(c * 0.99), str(c), "1000"])
        return out

    def __call__(self, url, timeout=20, retries=2, headers=None, data=None):
        self.calls.append((url, json.loads(data) if data else None))
        if "GRAMUSDT" in url or "kraken.com" in url:
            raise RuntimeError("HTTP Error 451")
        if "data-api.binance.vision/api/v3/klines" in url:
            return self.klines(int(url.rsplit("limit=", 1)[1]))
        if "data-api.binance.vision/api/v3/ticker/24hr?symbol=" in url:
            return {"lastPrice": "109", "priceChangePercent": "1.5", "highPrice": "111",
                    "lowPrice": "99", "quoteVolume": "1000000"}
        if url.endswith("data-api.binance.vision/api/v3/ticker/24hr"):
            return [{"symbol": "USDCUSDT", "lastPrice": "1.00048000", "highPrice": "1.0006",
                     "lowPrice": "0.9998", "quoteVolume": "9e8", "priceChangePercent": "0.01"},
                    {"symbol": "FDUSDUSDT", "lastPrice": "0.99910000", "highPrice": "1.0001",
                     "lowPrice": "0.997", "quoteVolume": "9e8", "priceChangePercent": "-0.02"},
                    {"symbol": "PEPEUSDT", "lastPrice": "0.0000037", "highPrice": "0.000004",
                     "lowPrice": "0.000003", "quoteVolume": "101398766", "priceChangePercent": "17.8"}]
        if "query1.finance.yahoo.com" in url:
            sym = url.split("/chart/", 1)[1].split("?", 1)[0]
            t = sym.split(".", 1)[0]
            rows = self.yahoo_rows[t]
            q = {"open": [r[1] for r in rows], "high": [r[2] for r in rows], "low": [r[3] for r in rows],
                 "close": [r[4] for r in rows], "volume": [r[5] for r in rows]}
            meta = {"currency": "AED", "symbol": sym, "exchangeName": "DFM",
                    "regularMarketPrice": self.yahoo_last[t], "regularMarketPreviousClose": rows[-2][4],
                    "regularMarketDayHigh": rows[-1][2], "regularMarketDayLow": rows[-1][3],
                    "regularMarketVolume": rows[-1][5]}
            return {"chart": {"result": [{"meta": meta, "timestamp": [U.t_of(r[0]) for r in rows],
                                          "indicators": {"quote": [q]}}], "error": None}}
        if "scanner.tradingview.com" in url:
            body = json.loads(data)
            cols = body["columns"]
            tick = ((body.get("symbols") or {}).get("tickers")) or []
            if tick:
                syms = [s for s in tick if s in self.tv_db]
            else:
                right = body["filter"][0]["right"].lower()
                syms = [s for s, v in self.tv_db.items() if right in str(v.get("description", "")).lower()]
            return {"totalCount": len(syms),
                    "data": [{"s": s, "d": [self.tv_db[s].get(c) for c in cols]} for s in syms]}
        raise RuntimeError(f"unexpected url {url}")


class DownNet(FakeNet):
    """TradingView down entirely (and optionally the store layer broken)."""

    def __call__(self, url, timeout=20, retries=2, headers=None, data=None):
        if "scanner.tradingview.com" in url:
            self.calls.append((url, json.loads(data) if data else None))
            raise RuntimeError("HTTP Error 503")
        return super().__call__(url, timeout, retries, headers, data)


def tv_db(aldar_close, aldar_change, fab_close, fab_change, vol_mult=1):
    return {
        "ADX:ALDAR": {"name": "ALDAR", "description": "Aldar Properties", "close": aldar_close,
                      "change": aldar_change, "open": aldar_close * 0.99, "high": aldar_close * 1.01,
                      "low": aldar_close * 0.98, "volume": 4000000 * vol_mult, "currency": "AED",
                      "RSI": 55.0, "SMA20": 9.0, "SMA50": 8.5, "MACD.macd": 0.2, "MACD.signal": 0.1,
                      "ATR": 0.2, "BB.upper": 9.8, "BB.lower": 8.2},
        "ADX:FAB": {"name": "FAB", "description": "First Abu Dhabi Bank", "close": fab_close,
                    "change": fab_change, "open": fab_close, "high": fab_close * 1.01,
                    "low": fab_close * 0.99, "volume": 2000000 * vol_mult, "currency": "AED"},
        "ADX:ETISALAT": {"name": "ETISALAT", "description": "Emirates Telecommunications Group Company PJSC",
                         "close": 20.9, "change": 0.3, "open": 20.8, "high": 21.0, "low": 20.7,
                         "volume": 900000 * vol_mult, "currency": "AED"},
        "DFM:DFMGI": {"name": "DFMGI", "description": "DFM General Index", "close": 6750.77,
                      "change": -0.131515490424066},
        "ADX:FADGI": {"name": "FADGI", "description": "FTSE ADX General Index", "close": 10186.76,
                      "change": 0.531932741595163},
    }


class FixedClock(datetime):
    current = None

    @classmethod
    def now(cls, tz=None):
        return cls.current if tz is None else cls.current.astimezone(tz)


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.root, "data"))
        with open(os.path.join(self.root, "watchlist.json"), "w") as f:
            json.dump(TEST_WATCHLIST, f)
        self.real_data = os.path.join(HERE, "data")
        self.real_mtimes = {n: os.path.getmtime(os.path.join(self.real_data, n))
                            for n in os.listdir(self.real_data)} if os.path.isdir(self.real_data) else {}

    def tearDown(self):
        shutil.rmtree(self.root)
        if self.real_mtimes:   # the real data directory was never written
            now = {n: os.path.getmtime(os.path.join(self.real_data, n)) for n in os.listdir(self.real_data)}
            self.assertEqual(now, self.real_mtimes)

    def run_main(self, when, yahoo_rows, yahoo_last, db):
        net = FakeNet(when, yahoo_rows, yahoo_last, db)
        FixedClock.current = when
        with mock.patch.object(F, "get_json", net), mock.patch.object(F, "DATA_DIR", os.path.join(self.root, "data")), \
                mock.patch.object(F, "HERE", self.root), mock.patch.object(F, "datetime", FixedClock), \
                mock.patch.object(F.time, "sleep", lambda s: None), mock.patch("builtins.print"):
            F.main()
        with open(os.path.join(self.root, "data", "snapshot.json")) as f:
            return json.load(f), net

    def test_unresolved_symbol_and_scanner_outage_do_not_crash(self):
        rows = {t: DFM_FIXTURE[t] for t in DFM}
        last = {t: DFM_LAST[t]["last"] for t in DFM}
        db = tv_db(9.51, 1.17, 23.02, 0.5)
        del db["ADX:ETISALAT"]                              # resolver finds nothing
        snap, net = self.run_main(SNAP_TIME, rows, last, db)
        self.assertIn("EAND", snap["failures"])
        self.assertNotIn("EAND", snap["assets"])
        self.assertLessEqual(len([b for u, b in net.calls if b and "filter" in b]),
                             2 * F.TV_RESOLVE_MAX_QUERIES)
        with open(os.path.join(self.root, "data", "symbol_map.json")) as f:
            smap = json.load(f)
        self.assertEqual(smap["unresolved"]["EAND"]["watchlist_tv"], "ADX:EAND")
        self.assertEqual(smap["map"], {})
        self.assertEqual(snap["data_health"]["EAND"]["consecutive_failures"], 1)
        # an hour later the search is not repeated (6 h back-off)
        snap1b, net = self.run_main(SNAP_TIME + timedelta(hours=1), rows, last, db)
        self.assertEqual([b for u, b in net.calls if b and "filter" in b], [])
        self.assertEqual(snap1b["data_health"]["EAND"]["consecutive_failures"], 2)
        # next run: the scanner is down; ADX names fail, indices are flagged, nothing crashes
        FixedClock.current = SNAP_TIME + timedelta(hours=2)
        net = DownNet(FixedClock.current, rows, last, db)
        with mock.patch.object(F, "get_json", net), mock.patch.object(F, "DATA_DIR", os.path.join(self.root, "data")), \
                mock.patch.object(F, "HERE", self.root), mock.patch.object(F, "datetime", FixedClock), \
                mock.patch.object(F.time, "sleep", lambda s: None), mock.patch("builtins.print"):
            F.main()
        with open(os.path.join(self.root, "data", "snapshot.json")) as f:
            snap2 = json.load(f)
        self.assertEqual(sorted(t for t in snap2["failures"] if t in ("ALDAR", "FAB", "EAND")),
                         ["ALDAR", "EAND", "FAB"])
        self.assertFalse(snap2["indices"]["DFMGI"]["ok"])
        self.assertEqual(snap2["data_health"]["EAND"]["consecutive_failures"], 3)
        self.assertEqual(snap2["data_health"]["ALDAR"]["last_error"], "tradingview batch failed")
        self.assertIn("EMAAR", snap2["assets"])

    def test_store_failure_falls_back_to_raw_bars(self):
        rows = {t: DFM_FIXTURE[t] for t in DFM}
        last = {t: DFM_LAST[t]["last"] for t in DFM}

        def boom(*a, **k):
            raise RuntimeError("store broken")
        with mock.patch.object(U, "merge", boom), mock.patch.object(U, "bars_for", boom):
            snap, _ = self.run_main(SNAP_TIME, rows, last, tv_db(9.51, 1.17, 23.02, 0.5))
        self.assertEqual(len(snap["assets"]["EMAAR"]["bars"]), len(DFM_FIXTURE["EMAAR"]))
        self.assertIn("ALDAR", snap["assets"])

    def test_three_runs(self):
        sat_rows = {t: [r for r in DFM_FIXTURE[t] if r[0] <= "2026-12-03"] + [friday_row(t)] for t in DFM}
        sat_last = {t: friday_row(t)[4] for t in DFM}
        snap1, _ = self.run_main(SAT_TIME, sat_rows, sat_last, tv_db(9.40, 0.5, 22.80, -0.2))
        self.assertEqual(snap1["assets"]["EMAAR"]["bars"][-1]["t"], U.t_of("2026-12-04"))
        self.assertTrue(snap1["assets"]["EMAAR"]["bars"][-1]["settled"])
        self.assertEqual(snap1["data_health"]["GRAMUSDT"]["consecutive_failures"], 1)

        # Monday 11:48 Dubai: Yahoo has deleted Friday again (the real fixture)
        mon_last = {t: DFM_LAST[t]["last"] for t in DFM}
        db = tv_db(9.51, (9.51 / 9.40 - 1) * 100, 23.02, (23.02 / 22.80 - 1) * 100, vol_mult=1.5)
        snap, net = self.run_main(SNAP_TIME, {t: DFM_FIXTURE[t] for t in DFM}, mon_last, db)

        # contract keys kept
        for k in ("fetched_at_utc", "fetched_at_epoch", "failures", "assets"):
            self.assertIn(k, snap)
        self.assertEqual(snap["failures"], ["GRAMUSDT"])
        self.assertEqual(snap["pegs"], {"USDCUSDT": 1.00048, "FDUSDUSDT": 0.9991})
        self.assertEqual(snap["indices"]["DFMGI"]["close"], 6750.77)
        self.assertAlmostEqual(snap["indices"]["FADGI"]["change"], 0.531932741595163)
        bulk = [u for u, _ in net.calls if u.endswith("/api/v3/ticker/24hr")]
        self.assertEqual(len(bulk), 1)                       # pegs + scanner share one request

        em = snap["assets"]["EMAAR"]
        dates = [U.date_of(b["t"]) for b in em["bars"]]
        self.assertIn("2026-12-04", dates)                   # Friday kept by the store
        self.assertFalse(set(dates) & HOLIDAYS)              # holidays / placeholders dropped
        self.assertFalse(any(U.is_flat_zero(b) for b in em["bars"]))
        self.assertEqual(dates[-1], "2026-12-07")
        self.assertIs(em["bars"][-1]["settled"], False)
        self.assertEqual(em["bars"][-1]["src"], "yahoo")
        self.assertEqual((em["prev_session_date"], em["sessions_spanned"]), ("2026-12-04", 1))
        fri = friday_row("EMAAR")[4]
        self.assertAlmostEqual(em["prev_session_close"], fri)
        self.assertAlmostEqual(em["change24h_pct"], (14.04 / fri - 1) * 100, places=6)
        for k in ("last", "high24h", "low24h", "quote_volume24h", "currency", "kind", "name",
                  "market", "ticker", "source"):
            self.assertIn(k, em)

        al = snap["assets"]["ALDAR"]
        self.assertIn("precomputed", al)                     # engine path unchanged
        self.assertEqual([U.date_of(b["t"]) for b in al["bars"]], ["2026-12-04", "2026-12-07"])
        self.assertEqual([b["settled"] for b in al["bars"]], [True, False])
        self.assertEqual((al["prev_session_date"], al["sessions_spanned"]), ("2026-12-04", 1))
        self.assertAlmostEqual(al["change24h_pct"], (9.51 / 9.40 - 1) * 100, places=4)

        ea = snap["assets"]["EAND"]                          # resolved through the scanner search
        self.assertEqual(ea["source"], "tradingview:ADX:ETISALAT")
        self.assertEqual(ea["last"], 20.9)
        with open(os.path.join(self.root, "data", "symbol_map.json")) as f:
            smap = json.load(f)
        self.assertEqual(smap["map"]["EAND"]["tv"], "ADX:ETISALAT")
        self.assertEqual(snap["data_health"]["EAND"]["consecutive_failures"], 0)

        dh = snap["data_health"]
        self.assertEqual(dh["GRAMUSDT"]["consecutive_failures"], 2)
        self.assertIsNone(dh["GRAMUSDT"]["last_ok_utc"])
        self.assertTrue(dh["GRAMUSDT"]["last_error"])
        self.assertEqual(dh["BTCUSDT"], {"consecutive_failures": 0, "last_ok_utc": "2026-12-07T07:48:38+00:00",
                                         "last_error": None, "source": "binance"})

        with open(os.path.join(self.root, "data", "uae_bars.json")) as f:
            store = json.load(f)
        self.assertEqual(set(store["holidays"]), HOLIDAYS)
        self.assertIn("2026-12-04", store["bars"]["EMAAR"])
        self.assertIn("DFMGI", store["bars"])

        # the engine still analyzes every asset of the new snapshot
        import engine
        for t, a in snap["assets"].items():
            engine.analyze(t, a)

        # Run 3, Monday 16:30 Dubai: EAND comes from the cached symbol (no search),
        # today's bars are now settled
        after = dubai(2026, 12, 7, 16, 30)
        rows = {t: [r for r in DFM_FIXTURE[t]] for t in DFM}
        snap3, net3 = self.run_main(after, rows, mon_last, db)
        self.assertEqual(snap3["assets"]["EAND"]["source"], "tradingview:ADX:ETISALAT")
        searches = [b for u, b in net3.calls if b and "filter" in b]
        self.assertEqual(searches, [])
        self.assertIs(snap3["assets"]["EMAAR"]["bars"][-1]["settled"], True)
        self.assertIs(snap3["assets"]["ALDAR"]["bars"][-1]["settled"], True)
        self.assertEqual(snap3["data_health"]["GRAMUSDT"]["consecutive_failures"], 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
