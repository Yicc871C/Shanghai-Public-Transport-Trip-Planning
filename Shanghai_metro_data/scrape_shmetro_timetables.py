# -*- coding: utf-8 -*-
"""
抓取上海地铁官网时刻表数据:
1. hcskb 页面: 各线路发车间隔表(工作日/双休日分时段) + 16号线定点班车/加班车
2. hcczskb 接口 (m.shmetro.com exfltime): 各换乘站首末班车时间(含周末延长、特殊日期调整)

输出到同目录下的 地铁运营时间/:
- metro_headway_intervals.csv   发车间隔
- metro_headway_raw.json        发车间隔(含原表网格与识别依据)
- metro_transfer_firstlast.csv  换乘站首末班车
- metro_transfer_firstlast_raw.json  接口原始返回
"""
import json
import os
import re
import time
import urllib.request
from collections import defaultdict

import shapefile
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "地铁运营时间")
os.makedirs(OUT_DIR, exist_ok=True)

METRO_DIR = os.path.join(BASE_DIR, "Shanghai_metro_shapefiles", "Shanghai")

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
      "Referer": "https://service.shmetro.com/"}

# shapefile 缺失线路的已知站点别名 (用于区间两端匹配)
ALIAS_STOPS = {
    41: {"沈杜公路", "汇臻路"},                                  # 浦江线
    51: {"虹桥2号航站楼", "浦东1号2号航站楼", "虹桥火车站", "中春路"},  # 机场联络线
}


def fetch(url, data=None):
    req = urllib.request.Request(url, headers=UA, data=data)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


# ---------- 用 shapefile 建立每条线路的站点集合 ----------
def load_line_stops():
    """返回 {line_no: set(stop_names)}"""
    routes = shapefile.Reader(os.path.join(METRO_DIR, "shanghai_metro_routes"))
    stops = shapefile.Reader(os.path.join(METRO_DIR, "shanghai_metro_stops"))
    info = {}  # route_id -> line_no
    for rec in stops.iterRecords():
        d = rec.as_dict()
        rid, cn = d.get("route_id"), d.get("route_cn", "")
        if rid and rid not in info:
            m = re.search(r"(\d+)号线", cn)
            if m:
                info[rid] = int(m.group(1))
    out = defaultdict(set)
    for rec in stops.iterRecords():
        d = rec.as_dict()
        rid = d.get("route_id")
        if rid in info:
            name = d.get("name_cn", "").strip()
            if name:
                out[info[rid]].add(name)
    for rec in routes.iterRecords():
        d = rec.as_dict()
        m = re.search(r"(\d+)号线", d.get("route_cn", ""))
        if m:
            no = int(m.group(1))
            out[no].update({d.get("s_stop_cn", "").strip(), d.get("e_stop_cn", "").strip()})
    for no, s in ALIAS_STOPS.items():
        out[no] |= s
    return dict(out)


LINE_STOPS = load_line_stops()

DAY_WORDS = {"周一", "周二", "周三", "周四", "周五", "周六", "周日",
             "星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日",
             "双休日", "工作日"}
RANGE_RE = re.compile(
    r"([A-Za-z0-9\u4e00-\u9fa5·]{2,14})\s*[～~\-—]\s*([A-Za-z0-9\u4e00-\u9fa5·]{2,14})")


def clean_station(s):
    return s.strip().rstrip("站").strip()


def is_station_token(t):
    t = clean_station(t)
    if not t or t in DAY_WORDS or re.match(r"^周[一二三四五六日天]", t):
        return False
    return bool(re.search(r"[\u4e00-\u9fa5]", t)) and len(t) >= 2


def extract_ranges(texts):
    """提取 A～B 形式的区间(两端均为疑似站名)。"""
    out = []
    for t in texts:
        for a, b in RANGE_RE.findall(t):
            a, b = clean_station(a), clean_station(b)
            if is_station_token(a) and is_station_token(b):
                out.append((a, b))
    return out


def extract_tokens(texts):
    """提取单个站名 token(含 '往X方向' 中的 X)。"""
    toks = set()
    for t in texts:
        for m in re.findall(r"往([\u4e00-\u9fa5]{2,12})方向", t):
            toks.add(clean_station(m))
        for m in re.findall(r"[\u4e00-\u9fa5A-Za-z0-9·]{2,12}", t):
            if is_station_token(m):
                toks.add(clean_station(m))
    return toks


def score_line(texts):
    """线路打分: 区间两端都落在同一线路记 2 分, 单站名命中记 0.5 分。
    返回 (最佳线路号或 None, 分数表)。"""
    ranges = set(extract_ranges(texts))
    tokens = extract_tokens(texts)
    scores = {}
    for no, stops in LINE_STOPS.items():
        s = 0.0
        hits = set()
        for a, b in ranges:
            if a in stops and b in stops:
                s += 2.0
                hits.add(a + "～" + b)
        single = {t for t in tokens if t in stops}
        for a, b in ranges:  # 区间两端至少一端命中也算单站
            if a in stops:
                single.add(a)
            if b in stops:
                single.add(b)
        s += len(single) * 0.5
        if s:
            scores[no] = {"score": s, "range_hits": sorted(hits), "single_hits": sorted(single)}
    if not scores:
        return None, {}
    ranked = sorted(scores.items(), key=lambda kv: -kv[1]["score"])
    top, second = ranked[0], (ranked[1] if len(ranked) > 1 else (None, None))
    if top[1]["score"] >= 1.5 and (second[1] is None or
                                   top[1]["score"] - second[1]["score"] >= 0.5):
        return top[0], scores
    return None, scores  # 平票或证据不足


def interval_to_seconds(text):
    """'平均2分30秒' / '5分' / '4分～9分' -> (min_sec, max_sec) 或 None"""
    t = text.replace("～", "~")
    secs = []
    for p in filter(str.strip, re.split(r"~", t)):
        p = re.sub(r"[^0-9分秒]", "", p)
        m = re.search(r"(\d+)分(?:钟)?(?:(\d+)秒)?", p)
        if m:
            secs.append(int(m.group(1)) * 60 + int(m.group(2) or 0))
        else:
            m2 = re.search(r"(\d+)秒", p)
            if m2:
                secs.append(int(m2.group(1)))
    return (min(secs), max(secs)) if secs else None


# ---------- 解析 hcskb 发车间隔页 ----------
DAY_PAT = re.compile(r"周一|周二|周五|周六|周日|星期|双休日")


def expand_grid(table):
    rows = table.find_all("tr")
    matrix = defaultdict(dict)
    occupied = set()
    for r, tr in enumerate(rows):
        c = 0
        for cell in tr.find_all(["td", "th"]):
            while (r, c) in occupied:
                c += 1
            rs = int(cell.get("rowspan", 1) or 1)
            cs = int(cell.get("colspan", 1) or 1)
            txt = re.sub(r"\s+", " ", cell.get_text(strip=True))
            for i in range(rs):
                for j in range(cs):
                    matrix[(r, c + j)] = txt if (i == 0 and j == 0) else ""
                    occupied.add((r + i, c + j))
            c += cs
    n_cols = (max(c for _, c in matrix) + 1) if matrix else 0
    return [[matrix.get((r, c), "") for c in range(n_cols)] for r in range(len(rows))]


def pick_leaf_tables(cands):
    """若候选表互为祖先/后代, 只保留最深的。"""
    return [t for t in cands if not any(d in cands for d in t.find_all("table"))]


def parse_hcskb():
    html = fetch("https://service.shmetro.com/hcskb/index.htm").decode("utf-8", "replace")
    with open(os.path.join(OUT_DIR, "hcskb_raw.html"), "w", encoding="utf-8") as f:
        f.write(html)
    soup = BeautifulSoup(html, "lxml")
    all_tables = soup.find_all("table")
    headway_c, special_c = [], []
    for t in all_tables:
        txt = t.get_text()
        if "列车间隔" in txt:
            headway_c.append(t)
        elif ("途经" in txt and ("终点站" in txt or "下客" in txt)) or "往滴水湖方向" in txt:
            special_c.append(t)

    records, specials = [], []
    for t in pick_leaf_tables(special_c):
        grid = expand_grid(t)
        if len(grid) >= 2:
            _, scores = score_line([c for row in grid for c in row])
            specials.append({"grid": grid, "line_scores": scores})

    for t in pick_leaf_tables(headway_c):
        grid = expand_grid(t)
        if len(grid) < 3:
            continue
        day, header_seen, rows_of_table = "", False, []
        for row in grid:
            joined = " ".join(c for c in row if c)
            if DAY_PAT.search(row[0] or "") and "列车间隔" not in joined and "时段" not in joined:
                day = re.sub(r"\s+", "", joined)
                header_seen = False
                continue
            if "列车间隔" in joined:
                header_seen = True
                continue
            if not header_seen or not any(row):
                continue
            rows_of_table.append((day, [c for c in row]))
        best, scores = score_line([c for _, row in rows_of_table for c in row] +
                                  [c for row in grid for c in row])
        for day, cells in rows_of_table:
            rec = {"line": best, "line_source": "score", "line_scores": scores,
                   "day_group": day, "cells": cells}
            for c in reversed(cells):
                if "分" in c or "秒" in c:
                    rng = interval_to_seconds(c)
                    if rng:
                        rec["interval_min_sec"] = list(rng)
                    break
            records.append(rec)
    return records, specials


# ---------- 抓取 hcczskb 换乘站首末班车 ----------
def fetch_transfer_firstlast():
    all_rows, raw = [], {}
    for no in list(range(1, 19)) + [41, 51]:
        url = f"https://m.shmetro.com/interface/metromap/metromap.aspx?func=exfltime&line1={no}"
        try:
            data = fetch(url, data=b"").decode("utf-8", "replace")
            arr = json.loads(data)
        except Exception as e:
            print(f"line {no} 失败: {e}")
            continue
        if not isinstance(arr, list) or not arr:
            print(f"line {no}: 无数据")
            continue
        raw[no] = arr
        for it in arr:
            wd, dateday = "", ""
            try:
                ld = json.loads(it.get("last_time_desc") or "{}")
                wd = ",".join(map(str, ld.get("weekday", [])))
                dateday = ";".join(f"{d['date']}:{d['adjust']}" for d in ld.get("dateday", []))
            except Exception:
                pass
            all_rows.append({
                "line": it.get("line"), "station": it.get("name"),
                "station_code": it.get("station_code"),
                "direction": it.get("description"),
                "first_time": it.get("first_time"), "last_time": it.get("last_time"),
                "weekday_last_extension": wd, "special_date_adjust": dateday,
            })
        print(f"line {no}: {len(arr)} 条")
        time.sleep(0.4)
    return all_rows, raw


def write_csv(path, rows, cols):
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


HEADWAY_COLS = ["line", "day_group", "cell0", "cell1", "cell2", "cell3",
                "cell4", "cell5", "cell6", "cell7", "interval_min_sec"]
FL_COLS = ["line", "station", "station_code", "direction", "first_time",
           "last_time", "weekday_last_extension", "special_date_adjust"]

if __name__ == "__main__":
    print("== 解析 hcskb 发车间隔 ==")
    headway, specials = parse_hcskb()
    for r in headway:
        for i, c in enumerate(r["cells"][:8]):
            r[f"cell{i}"] = c
    write_csv(os.path.join(OUT_DIR, "metro_headway_intervals.csv"), headway, HEADWAY_COLS)
    with open(os.path.join(OUT_DIR, "metro_headway_raw.json"), "w", encoding="utf-8") as f:
        json.dump({"headway": headway, "special_tables": specials}, f, ensure_ascii=False, indent=1)
    print(f"间隔记录 {len(headway)} 条, 特殊表 {len(specials)} 张")

    print("== 抓取换乘站首末班车 ==")
    fl, raw = fetch_transfer_firstlast()
    write_csv(os.path.join(OUT_DIR, "metro_transfer_firstlast.csv"), fl, FL_COLS)
    with open(os.path.join(OUT_DIR, "metro_transfer_firstlast_raw.json"), "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)
    print(f"首末班车记录 {len(fl)} 条")
    print("完成, 输出目录:", OUT_DIR)
