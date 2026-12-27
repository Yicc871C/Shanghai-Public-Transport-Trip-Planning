# -*- coding: utf-8 -*-
"""
从 上海市POI全集.csv 按类别导出:
- poi_地铁站_all.csv          全量 (交通设施服务;地铁站)
- poi_交通枢纽_all.csv        全量 (火车站/机场/长途汽车站/轮渡/班车站/港口码头)
- poi_景点公园_top1000.csv    风景名胜/风景名胜相关/公园广场
- poi_学校_top1000.csv        科教文化服务;学校 (高校优先)
- poi_商场_top1000.csv        购物服务;商场 + 特色商业街
- poi_酒店_top1000.csv        住宿服务;宾馆酒店 (知名品牌加权)
- poi_餐饮_top2000.csv        正餐、快餐、咖啡厅，兼顾各区和菜系覆盖

通用规则:
1. 全局去重: name+location 完全重复
2. 80m 合并: 同类别同名称 POI 相距 <=80m 视为同一POI(如出入口/多入口), 保留权重最高的一条
3. 类别内按 importance_score 降序取 Top N
输出目录: poi_exports/
"""
import argparse
import os
import re
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

OUT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(OUT), "上海市POI全集.csv")
os.makedirs(OUT, exist_ok=True)

BRAND_KEYWORDS = ("希尔顿|洲际|万豪|香格里拉|凯悦|威斯汀|索菲特|丽思卡尔顿|四季|半岛|"
                  "皇冠假日|JW|喜来登|凯宾斯基|安达仕|艾迪逊|华尔道夫|康莱德|英迪格|"
                  "亚朵|全季|汉庭|如家|锦江|首旅|七天|7天|维也纳|桔子|麗枫|丽枫|美居|诺富特|万怡")
UNIV_RE = re.compile(r"大学|学院|高等|University|Institute")

# ---------- 读取与全局去重 ----------
df = pd.read_csv(SRC, encoding="gbk", dtype=str)
print("原始行数:", len(df))
df = df.drop_duplicates(subset=["name", "location"]).reset_index(drop=True)
print("去重后:", len(df))

parts = df["type"].str.split(";", expand=True)
df["t1"] = parts[0].fillna("")
df["t2"] = parts[1].fillna("") if parts.shape[1] > 1 else ""
df["t3"] = parts[2].fillna("") if parts.shape[1] > 2 else ""

lnglat = df["location"].str.split(",", expand=True).astype(float)
df["mx"] = (lnglat[0] - 121.5) * 111320.0 * np.cos(np.radians(31.2))
df["my"] = (lnglat[1] - 31.2) * 110540.0


# ---------- 80m 同名合并 ----------
def merge_same_name_80m(sub: pd.DataFrame) -> pd.DataFrame:
    """sub 按 score 降序排好; 同名且相距<=80m 的保留排序最前的一条。"""
    removed_local = set()
    for name, g in sub.groupby("name", sort=False):
        idx = list(g.index)
        if len(idx) == 1:
            continue
        pts = np.column_stack([g["mx"].to_numpy(), g["my"].to_numpy()])
        pairs = cKDTree(pts).query_pairs(r=80.0)
        # 并查集
        parent = {i: i for i in range(len(idx))}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a, b in pairs:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)  # 保留排序最前的一条。
        for i in range(len(idx)):
            if find(i) != i:
                removed_local.add(idx[i])
    return sub.drop(index=removed_local) if removed_local else sub


def export(sub: pd.DataFrame, filename: str, top_n=None):
    sub = sub.sort_values(["importance_score", "name"], ascending=[False, True])
    before = len(sub)
    sub = merge_same_name_80m(sub)
    after = len(sub)
    if top_n:
        sub = sub.head(top_n)
    sub = sub.drop(columns=["t1", "t2", "t3", "mx", "my"])
    sub.to_csv(os.path.join(OUT, filename), index=False, encoding="utf-8-sig")
    print(f"{filename}: {before} -> 合并后 {after} -> 输出 {len(sub)} 条")


def export_dining():
    """Scored local selection with a floor for every district and separate café coverage."""
    kind = df["t2"]
    names = df["name"].fillna("")
    addresses = df["address"].fillna("")
    excluded = r"员工食堂|内部食堂|培训|配送中心|中央厨房|已停业|筹备中|^食堂$|^餐厅$|^咖啡厅$"
    eligible = (df["t1"] == "餐饮服务") & kind.isin(["中餐厅", "外国餐厅", "快餐厅", "咖啡厅"])
    eligible &= (names.str.len() >= 3) & addresses.str.strip().ne("") & ~names.str.contains(excluded)
    eligible &= lnglat[0].between(120.8, 122.2) & lnglat[1].between(30.6, 31.9)
    sub = df[eligible].copy()
    sub["dining_category"] = np.where(sub["t2"] == "咖啡厅", "cafe", "food")
    sub["cuisine"] = sub["t3"].where(sub["t3"].ne(""), sub["t2"])
    detail = sub["cuisine"].ne(sub["t2"])
    local = sub["cuisine"].isin(["上海菜", "特色/地方风味餐厅"])
    sub["importance_score"] = (
        sub["t2"].map({"中餐厅": 75, "外国餐厅": 73, "快餐厅": 68, "咖啡厅": 74})
        + np.where(detail, 4, 0)
        + np.where(local, 3, 0)
        + np.where(addresses[sub.index].str.contains(r"\d+号|\d+楼"), 2, 0)
    )
    sub = sub.sort_values(["importance_score", "name", "address", "location"],
                          ascending=[False, True, True, True])
    before = len(sub)
    sub = merge_same_name_80m(sub).copy()
    sub["cell_x"] = (lnglat.loc[sub.index, 0] / .011).round()
    sub["cell_y"] = (lnglat.loc[sub.index, 1] / .011).round()
    sub["brand"] = sub["name"].str.replace(r"[（(].*$", "", regex=True)
    cell_rank = sub.groupby(["dining_category", "cell_x", "cell_y"]).cumcount()
    brand_rank = sub.groupby(["dining_category", "brand"]).cumcount()
    cuisine_rank = sub.groupby(["dining_category", "cuisine", "cell_x", "cell_y"]).cumcount()
    sub["importance_score"] -= cell_rank.clip(upper=10) * 4 + brand_rank.clip(upper=16) * 2 + cuisine_rank.clip(upper=6) * 2
    sub = sub.sort_values(["importance_score", "name", "address", "location"],
                          ascending=[False, True, True, True])
    selected = []
    for category, quota, floor in [("food", 1600, 22), ("cafe", 400, 5)]:
        eligible = sub[sub["dining_category"] == category]
        district_groups = eligible.groupby("adname", sort=False, dropna=False)
        counts = district_groups.size()
        floors = counts.clip(upper=floor)
        weights = np.sqrt(counts - floors)
        district_caps = floors + ((quota - floors.sum()) * weights / weights.sum()).fillna(0).astype(int)
        covered = pd.concat([rows.head(int(district_caps.at[district])) for district, rows in district_groups])
        rest = eligible.drop(index=covered.index).head(quota - len(covered))
        selected.append(pd.concat([covered, rest]))
    result = pd.concat(selected).sort_values(["importance_score", "name"], ascending=[False, True])
    result = result.drop(columns=["t1", "t2", "t3", "mx", "my", "cell_x", "cell_y", "brand"])
    filename = "poi_餐饮_top2000.csv"
    result.to_csv(os.path.join(OUT, filename), index=False, encoding="utf-8-sig")
    print(f"{filename}: {before} -> 同名合并后 {len(sub)} -> 输出 {len(result)} 条，覆盖 {result['adname'].nunique()} 个区")


parser = argparse.ArgumentParser(description="从全量 POI 生成精选分类表。")
parser.add_argument("--dining-only", action="store_true", help="仅导出餐饮 Top 2000。")
args = parser.parse_args()
if args.dining_only:
    export_dining()
    raise SystemExit


# 明显非主体的杂项名称(景点/学校通用过滤)
JUNK_RE = re.compile(
    r"AED|厕所|卫生间|停车场|售票|售检票|出入口|入口|大门|游客中心|游客服务|服务点|"
    "网点|工作站|管理处|办公楼|教学楼|宿舍|食堂|家属|公寓|校门|操场|篮球场|足球场|"
    "健身房|仓库|锅炉|配电|机房")

# ---------- 分类 ----------
c1, c2, c3 = df["t1"], df["t2"], df["t3"]

# 1. 地铁站: 主体(三级=地铁站)全量 + 出入口单独文件
m = (c1 == "交通设施服务") & (c2 == "地铁站") & (c3 == "地铁站")
sub = df[m].copy()
sub["importance_score"] = 98
export(sub, "poi_地铁站_all.csv")

m = (c1 == "交通设施服务") & (c2 == "地铁站") & (c3 == "出入口")
sub = df[m].copy()
sub["importance_score"] = 60
export(sub, "poi_地铁站出入口_all.csv")

# 2. 交通枢纽 (全量): 火车站/机场/长途/轮渡/班车站/港口
m = (c1 == "交通设施服务") & (c2.isin(
    ["火车站", "机场相关", "长途汽车站", "轮渡站", "班车站", "港口码头"]))
sub = df[m].copy()
SCORE = {"火车站": 96, "机场相关": 96, "长途汽车站": 90, "轮渡站": 90, "班车站": 90, "港口码头": 85}
sub["importance_score"] = c2[m].map(SCORE)
export(sub, "poi_交通枢纽_all.csv")

# 3. 景点公园 (Top1000), 过滤 AED/售票处等杂项
m = (c1 == "风景名胜") & ~df["name"].str.contains(JUNK_RE, na=False)
S = {"风景名胜": 95, "风景名胜相关": 90, "公园广场": 88}
sub = df[m].copy()
sub["importance_score"] = c2[m].map(S)
# 三级类型加权: 省级/国家级/红色景区优先, 一般绿地小景降后
t3m = c3[m]
sub["importance_score"] += np.where(
    t3m.str.contains("国家级|省级|红色|世界|国家森林|国家地质"), 5, 0)
sub["importance_score"] -= np.where(
    t3m.str.contains("绿地|街心|村|寺庙附属|相关"), 3, 0)
export(sub, "poi_景点公园_top1000.csv", top_n=1000)

# 4. 学校 (Top1000, 高校优先), 过滤教学楼/宿舍等杂项
m = (c1 == "科教文化服务") & (c2 == "学校") & ~df["name"].str.contains(JUNK_RE, na=False)
sub = df[m].copy()
score = np.where(c3[m].str.contains("高等院校|大学|学院"), 90, 70)
sub["importance_score"] = score
export(sub, "poi_学校_top1000.csv", top_n=1000)

# 5. 商场 (Top1000)
m = (c1 == "购物服务") & (c2.isin(["商场", "特色商业街"]))
sub = df[m].copy()
sub["importance_score"] = np.where(c2[m] == "商场", 88, 86)
export(sub, "poi_商场_top1000.csv", top_n=1000)

# 6. 酒店 (Top1000): 高端国际品牌 > 一般酒店 > 连锁
m = (c1 == "住宿服务") & (c2 == "宾馆酒店") & ~df["name"].str.contains(JUNK_RE, na=False)
sub = df[m].copy()
score = np.full(int(m.sum()), 80.0)
lux = sub["name"].str.contains(
    "希尔顿|洲际|万豪|香格里拉|凯悦|威斯汀|索菲特|丽思卡尔顿|四季|半岛|JW|华尔道夫|"
    "康莱德|安达仕|艾迪逊|凯宾斯基|丽笙|柏悦|瑞吉|W酒店|瑰丽|宝格丽|璞富腾|雅高|诺富特|美居|万怡|英迪格",
    case=False, na=False).to_numpy()
chain = sub["name"].str.contains(
    "7天|汉庭|如家|锦江之星|全季|桔子|麗枫|丽枫|维也纳|尚客优|驿亭|莫泰|布丁|易佰|海友",
    case=False, na=False).to_numpy()
score = score + np.where(lux, 10, 0) - np.where(chain, 8, 0)
sub["importance_score"] = score
export(sub, "poi_酒店_top1000.csv", top_n=1000)
export_dining()

print("\n完成, 输出目录:", OUT)
