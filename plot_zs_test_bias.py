#!/usr/bin/env python3
"""
可视化零-shot 测试结果：按测试集数量倒序，画各类别的样本数（柱状）与准确率（折线），
用于观察模型是否受训练数据数量偏差影响。

用法:
  python plot_zs_test_bias.py                    # 从默认嵌入的测评结果绘图
  python plot_zs_test_bias.py  <log.txt>         # 从文件解析 "Per-class accuracy" 段落后绘图
"""

import re
import sys
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "SimHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False


def parse_per_class_lines(lines):
    """解析 '  [  0] name:   3.88%  (13/335)' 格式，返回 [(cls_idx, name, total, correct, acc_pct), ...]"""
    pat = re.compile(r"\[\s*(\d+)\]\s*(.+?):\s*([\d.]+)%\s*\((\d+)/(\d+)\)")
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = pat.search(line)
        if m:
            cls_idx = int(m.group(1))
            name = m.group(2).strip()
            acc_pct = float(m.group(3))
            correct = int(m.group(4))
            total = int(m.group(5))
            rows.append((cls_idx, name, total, correct, acc_pct))
    return rows


def load_from_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    # 只保留 "Per-class accuracy" 之后的表格行
    if "* Per-class accuracy" in text:
        text = text.split("* Per-class accuracy")[-1]
    lines = [l for l in text.splitlines() if "]" in l and "%" in l and "(" in l and "/" in l]
    return parse_per_class_lines(lines)


def main():
    if len(sys.argv) > 1:
        data = load_from_file(sys.argv[1])
        out_path = "zs_test_bias.png"
        if len(sys.argv) > 2:
            out_path = sys.argv[2]
    else:
        # 使用你提供的测评结果（终端 4.txt 中的 Per-class 段落）
        raw = """
  [  0] rice_leaf_roller:  74.63%  (250/335)
  [  1] rice_leaf_caterpillar:  53.06%  (78/147)
  [  2] paddy_stem_maggot:  44.30%  (35/79)
  [  3] asiatic_rice_borer:  58.86%  (186/316)
  [  4] yellow_rice_borer:  69.74%  (106/152)
  [  5] rice_gall_midge:  75.66%  (115/152)
  [  6] rice_stemfly:  63.96%  (71/111)
  [  7] brown_plant_hopper:  50.20%  (126/251)
  [  8] white_backed_plant_hopper:  57.09%  (153/268)
  [  9] small_brown_plant_hopper:  52.41%  (87/166)
  [ 10] rice_water_weevil:  73.93%  (190/257)
  [ 11] rice_leafhopper:  50.82%  (62/122)
  [ 12] grain_spreader_thrips:  59.62%  (31/52)
  [ 13] rice_shell_pest:  40.65%  (50/123)
  [ 14] grub:  91.47%  (236/258)
  [ 15] mole_cricket:  97.17%  (481/495)
  [ 16] wireworm:  92.13%  (246/267)
  [ 17] white_margined_moth:  57.78%  (26/45)
  [ 18] black_cutworm:  56.81%  (146/257)
  [ 19] large_cutworm:  35.14%  (52/148)
  [ 20] yellow_cutworm:  40.97%  (59/144)
  [ 21] red_spider:  68.55%  (109/159)
  [ 22] corn_borer:  75.29%  (384/510)
  [ 23] army_worm:  57.45%  (185/322)
  [ 24] aphids:  76.08%  (935/1229)
  [ 25] potosiabre_vitarsis:  90.59%  (154/170)
  [ 26] peach_borer:  81.73%  (170/208)
  [ 27] english_grain_aphid:  41.12%  (81/197)
  [ 28] green_bug:  34.69%  (34/98)
  [ 29] bird_cherry-oataphid:  46.48%  (99/213)
  [ 30] wheat_blossom_midge:  96.58%  (141/146)
  [ 31] penthaleus_major:  67.14%  (47/70)
  [ 32] longlegged_spider_mite:  63.51%  (47/74)
  [ 33] wheat_phloeothrips:  73.86%  (65/88)
  [ 34] wheat_sawfly:  83.33%  (85/102)
  [ 35] cerodonta_denticornis:  47.62%  (20/42)
  [ 36] beet_fly:  40.62%  (13/32)
  [ 37] flea_beetle:  91.98%  (218/237)
  [ 38] cabbage_army_worm:  45.14%  (116/257)
  [ 39] beet_army_worm:  57.88%  (279/482)
  [ 40] beet_spot_flies:  75.56%  (68/90)
  [ 41] meadow_moth:  74.07%  (60/81)
  [ 42] beet_weevil:  73.12%  (68/93)
  [ 43] sericaorient_alismots_chulsky:  84.48%  (49/58)
  [ 44] alfalfa_weevil:  75.95%  (120/158)
  [ 45] flax_budworm:  43.12%  (138/320)
  [ 46] alfalfa_plant_bug:  62.44%  (123/197)
  [ 47] tarnished_plant_bug:  68.70%  (169/246)
  [ 48] locustoidea:  95.47%  (400/419)
  [ 49] lytta_polita:  56.85%  (112/197)
  [ 50] legume_blister_beetle:  76.60%  (324/423)
  [ 51] blister_beetle:  71.05%  (405/570)
  [ 52] therioaphis_maculata_buckton:  26.92%  (21/78)
  [ 53] odontothrips_loti:  72.22%  (39/54)
  [ 54] thrips:  49.62%  (131/264)
  [ 55] alfalfa_seed_chalcid:  60.71%  (34/56)
  [ 56] pieris_canidia:  96.45%  (136/141)
  [ 57] apolygus_lucorum:  66.09%  (76/115)
  [ 58] limacodidae:  94.30%  (397/421)
  [ 59] viteus_vitifoliae:  79.44%  (85/107)
  [ 60] colomerus_vitis:  73.58%  (39/53)
  [ 61] brevipoalpus_lewisi_mcgregor:  87.50%  (21/24)
  [ 62] oides_decempunctata:  96.47%  (82/85)
  [ 63] polyphagotars_onemus_latus:  65.38%  (17/26)
  [ 64] pseudococcus_comstocki_kuwana:  70.97%  (66/93)
  [ 65] parathrene_regalis:  78.57%  (33/42)
  [ 66] ampelophaga:  78.26%  (180/230)
  [ 67] lycorma_delicatula:  88.39%  (1409/1594)
  [ 68] xylotrechus:  86.67%  (299/345)
  [ 69] cicadella_viridis:  86.98%  (334/384)
  [ 70] miridae:  81.44%  (1242/1525)
  [ 71] trialeurodes_vaporariorum:  91.83%  (191/208)
  [ 72] erythroneura_apicalis:  81.82%  (18/22)
  [ 73] papilio_xuthus:  99.26%  (134/135)
  [ 74] panonchus_citri_mcgregor:  73.28%  (85/116)
  [ 75] phyllocoptes_oleiverus_ashmead:  80.77%  (42/52)
  [ 76] icerya_purchasi_maskell:  84.33%  (183/217)
  [ 77] unaspis_yanonensis:  73.02%  (92/126)
  [ 78] ceroplastes_rubens:  93.59%  (73/78)
  [ 79] chrysomphalus_aonidum:  82.35%  (56/68)
  [ 80] parlatoria_zizyphus_lucus:  73.91%  (17/23)
  [ 81] nipaecoccus_vastalor:  53.33%  (16/30)
  [ 82] aleurocanthus_spiniferus:  91.35%  (190/208)
  [ 83] tetradacus_c_bactrocera_minax:  74.36%  (87/117)
  [ 84] dacus_dorsalis(hendel):  79.55%  (105/132)
  [ 85] bactrocera_tsuneonis:  50.98%  (26/51)
  [ 86] prodenia_litura:  65.82%  (258/392)
  [ 87] adristyrannus:  84.04%  (79/94)
  [ 88] phyllocnistis_citrella_stainton:  85.25%  (104/122)
  [ 89] toxoptera_citricidus:  56.14%  (32/57)
  [ 90] toxoptera_aurantii:  57.35%  (39/68)
  [ 91] aphis_citricola_vander_goot:  65.09%  (69/106)
  [ 92] scirtothrips_dorsalis_hood:  70.78%  (172/243)
  [ 93] dasineura_sp:  68.42%  (104/152)
  [ 94] lawana_imitata_melichar:  86.78%  (151/174)
  [ 95] salurnis_marginella_guerr:  80.27%  (118/147)
  [ 96] deporaus_marginatus_pascoe:  65.08%  (41/63)
  [ 97] chlumetia_transversa:  60.87%  (56/92)
  [ 98] mango_flat_beak_leafhopper:  57.14%  (16/28)
  [ 99] rhytidodera_bowrinii_white:  69.46%  (116/167)
  [100] sternochetus_frigidus:  69.57%  (96/138)
  [101] cicadellidae:  84.79%  (1461/1723)
"""
        data = parse_per_class_lines(raw.splitlines())
        out_path = "zs_test_bias.png"

    if not data:
        print("No per-class data found.")
        return

    # 按测试集数量倒序
    data_sorted = sorted(data, key=lambda x: x[2], reverse=True)
    totals = np.array([x[2] for x in data_sorted])
    accs = np.array([x[4] for x in data_sorted])
    names = [x[1] for x in data_sorted]
    n = len(data_sorted)
    x = np.arange(n)

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.bar(x, totals, color="steelblue", alpha=0.7, label="Test set size")
    ax1.set_xlabel("Class (sorted by test count descending)")
    ax1.set_ylabel("Test samples", color="steelblue")
    ax1.tick_params(axis="y", labelcolor="steelblue")

    ax2 = ax1.twinx()
    ax2.plot(x, accs, color="coral", linewidth=1.5, marker="o", markersize=2, label="Accuracy %")
    ax2.set_ylabel("Accuracy (%)", color="coral")
    ax2.tick_params(axis="y", labelcolor="coral")
    ax2.set_ylim(-5, 105)

    ax1.set_title("Zero-shot on test set: sample count (bar) vs per-class accuracy (line), sorted by count desc")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {out_path}")
    plt.close()


if __name__ == "__main__":
    main()
