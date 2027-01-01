# -*- coding: utf-8 -*-
"""
首顆自動比對系統 v6.0 — 自動化核心、離線多模態視覺引擎、多光源二次檢與 GUI 測試
執行方式：
  QT_QPA_PLATFORM=offscreen python3 test_core.py
"""
import os
import json
import math
import tempfile
import shutil
import numpy as np
import cv2

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication
import first_piece_compare as fpc

REPO_DIR = os.path.dirname(os.path.abspath(__file__))


def make_synthetic_panel(rows=3, cols=10, ppm_x=12.0, ppm_y=16.0, unit_w=10.0, unit_h=40.0,
                         gap_x=2.5, gap_y=3.0, drop_unit=None, drop_ref=None,
                         drop_pin1_unit=None, glare_unit=None, glare_ref=None, coords=None):
    uw, uh = int(round(unit_w * ppm_x)), int(round(unit_h * ppm_y))
    gx, gy = int(round(gap_x * ppm_x)), int(round(gap_y * ppm_y))
    margin = 60
    W = margin * 2 + cols * uw + (cols - 1) * gx
    H = margin * 2 + rows * uh + (rows - 1) * gy
    img = np.full((H, W, 3), 10, dtype=np.uint8)
    numbering = fpc.unit_numbering(rows, cols, 1, "RB", True, False, False, True)
    rects = {}
    for r in range(rows):
        for c in range(cols):
            n = numbering[(r, c)]
            x0, y0 = margin + c * (uw + gx), margin + r * (uh + gy)
            rects[n] = (x0, y0, uw, uh)
            cv2.rectangle(img, (x0, y0), (x0 + uw - 1, y0 + uh - 1), (85, 115, 90), -1)
            if coords:
                for comp in coords:
                    if drop_unit == n and drop_ref == comp["ref"]:
                        continue
                    cx, cy = fpc.comp_center_px((x0, y0, uw, uh), comp["x"] * 0.001, comp["y"] * 0.001, ppm_x, ppm_y, {"origin": "center"})
                    if comp["ref"].startswith("U"):
                        rw, rh = max(14, int(round(1.4 * ppm_x))), max(14, int(round(1.4 * ppm_y)))
                        cv2.rectangle(img, (int(cx - rw), int(cy - rh)), (int(cx + rw), int(cy + rh)), (42, 46, 52), -1)
                        cv2.rectangle(img, (int(cx - rw), int(cy - rh)), (int(cx + rw), int(cy + rh)), (190, 195, 200), 2)
                        cv2.putText(img, "IC667", (int(cx - rw + 4), int(cy + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (215, 215, 215), 1)
                        if drop_pin1_unit != n:
                            cv2.circle(img, (int(cx - rw + 7), int(cy - rh + 7)), 4, (245, 245, 245), -1)
                        if glare_unit == n and glare_ref == comp["ref"]:
                            # 模擬主同軸光在 IC 表面產生強烈白光過曝反光（蓋掉本體與字碼）
                            cv2.rectangle(img, (int(cx - rw + 2), int(cy - rh + 2)), (int(cx + rw - 2), int(cy + rh - 2)), (250, 250, 252), -1)
                    else:
                        rw, rh = max(4, int(round(0.7 * ppm_x))), max(4, int(round(0.7 * ppm_y)))
                        cv2.rectangle(img, (int(cx - rw), int(cy - rh)), (int(cx + rw), int(cy + rh)), (220, 220, 230), -1)
                        cv2.rectangle(img, (int(cx - rw * 0.5), int(cy - rh * 0.6)), (int(cx + rw * 0.5), int(cy + rh * 0.6)), (30, 35, 45), -1)
    return img, rects


def test_4seg_naming_fuzzy_and_config_path():
    assert os.path.dirname(fpc.LOCAL_CONFIG_PATH) == fpc.get_app_dir()
    assert os.path.basename(fpc.LOCAL_CONFIG_PATH) == "first_piece_compare_config.json"
    assert fpc.DEFAULT_MACHINE_MODELS == ["ALL", "PARMI", "TRI"]

    name5 = fpc.compose_program_name("6-33UG79", "PARMI", "SMT1", "Re-con", bd_code="BD01")
    assert name5 == "6-33UG79-BD01-PARMI-SMT1-Re-con"
    assert fpc.parse_program_name(name5) == ("6-33UG79", "BD01", "PARMI", "SMT1", "Re-con")

    name4 = fpc.compose_program_name("6-33UG79", "PARMI", "SMT1", "Re-con")
    assert name4 == "6-33UG79-PARMI-SMT1-Re-con"
    assert fpc.parse_program_name(name4) == ("6-33UG79", "", "PARMI", "SMT1", "Re-con")
    assert fpc.parse_program_name("6-33UG79-SMT1-Re-con") == ("6-33UG79", "", "ALL", "SMT1", "Re-con")

    progs = [
        "A12345-ALL-SMT-未切割",
        "6-33UG79-PARMI-SMT1-Re-con",
        "6-49UG25-TRI-SMT2-單顆",
        "B99999-ALL-SMT3-未切割",
    ]
    assert fpc.fuzzy_rank_programs("ug79", progs)[0] == "6-33UG79-PARMI-SMT1-Re-con"
    assert fpc.fuzzy_rank_programs("tri 49", progs)[0] == "6-49UG25-TRI-SMT2-單顆"
    print("[PASS] 4段程式命名（含機型 ALL/PARMI/TRI 與舊版相容）+ config 路徑 + 模糊搜尋通過")


def test_offline_hybrid_vision_engine_vs_legacy():
    # 建立同亮度但不同色系元件：藍色精密電阻 vs 棕色 MLCC 電容（傳統灰階 ZNCC 無法分辨色差）
    ref = np.full((36, 48, 3), (80, 110, 85), dtype=np.uint8)
    cv2.rectangle(ref, (6, 8), (42, 28), (220, 220, 225), -1)
    cv2.rectangle(ref, (14, 10), (34, 26), (175, 85, 30), -1)  # 藍色本體 (BGR)

    wrong_color = np.full((44, 56, 3), (80, 110, 85), dtype=np.uint8)
    cv2.rectangle(wrong_color, (10, 12), (46, 32), (220, 220, 225), -1)
    cv2.rectangle(wrong_color, (18, 14), (38, 30), (30, 95, 185), -1)  # 棕橘色電容本體（灰階亮度相近）

    sc_legacy, _, _ = fpc.match_score(ref, wrong_color, model_mode="legacy_zncc")
    sc_hybrid, _, _, bdown = fpc.match_component_patch(ref, wrong_color, model_mode="hybrid_aoi")
    assert sc_legacy > 0.90, f"傳統灰階對同亮度錯色料會誤給高分：{sc_legacy}"
    assert bdown["lab"] < 0.35 and sc_hybrid < sc_legacy - 0.12, f"v6 離線多模態引擎應透過 Lab 色度有效壓低錯色料分數：{sc_hybrid}, {bdown}"
    print(f"[PASS] 離線 AOI 多模態引擎 v6 錯色料鑑別力驗證通過（Legacy={sc_legacy:.3f} vs Hybrid={sc_hybrid:.3f}, Lab={bdown['lab']:.3f}）")


def test_fullboard_mask_ignore_mark_and_stretch():
    tmp = tempfile.mkdtemp(prefix="pin1_fb_")
    try:
        tsv = os.path.join(tmp, "fb.txt")
        with open(tsv, "w", encoding="utf-8") as f:
            f.write("No\tName\tLayer\tType\tGlobal_X\tGlobal_Y\tUnit_X\tUnit_Y\tOBB_L\tOBB_W\tOBB_Angle_deg\tHandle\n")
            f.write("1\tSMT_Mark_1\tSMT_Mark\tCIRCLE\t0.0\t0.0\t0\t0\t0.5\t0.5\t0\tH1\n")
            f.write("2\tSMT_Unit_1\tSMT_Unit\tLWPOLYLINE\t100.0\t0.0\t0\t0\t0.5\t0.5\t0\tH2\n")
            f.write("3\tSMT_Unit_2\tSMT_Unit\tLWPOLYLINE\t0.0\t80.0\t0\t0\t0.5\t0.5\t0\tH3\n")
            f.write("4\tSMT_Mark_2\tSMT_Mark\tCIRCLE\t100.0\t80.0\t0\t0\t0.5\t0.5\t0\tH4\n")
            f.write("5\tSMT_Unit_3\tSMT_Unit\tLWPOLYLINE\t50.0\t40.0\t0\t0\t0.8\t0.6\t0\tH5\n")
        rows, info = fpc.parse_fullboard_coords(tsv)
        assert info["count"] == 5
        corners = fpc.auto_pick_four_corners(rows)
        fov_map = {
            (0.0, 0.0): (100.0, 100.0),
            (100.0, 0.0): (1320.0, 118.0),
            (0.0, 80.0): (92.0, 1060.0),
            (100.0, 80.0): (1355.0, 1095.0),
        }
        for c in corners:
            c["fx"], c["fy"] = fov_map[(c["gx"], c["gy"])]
        res = fpc.solve_fullboard_transform(corners)
        assert res is not None and "Homography" in res["mode"] and res["mean_err_px"] < 0.5
        print("[PASS] 全板遮罩無視 Mark/Unit + 支援形變拉伸 Homography 通過")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_gui_v6_end_to_end():
    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="pin1_v6_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "first_piece_compare_config.json")
    try:
        win = fpc.Main()
        win.show()
        app.processEvents()

        # 1. 驗證 4 段命名、機型維護、離線視覺引擎選單
        assert [win.cb_machine_model.itemText(i) for i in range(win.cb_machine_model.count())] == ["ALL", "PARMI", "TRI"]
        assert win.cb_vision_model.currentData() == "hybrid_aoi"

        win.open_options_floating()
        win.ed_opt_model.setText("KOHYOUNG")
        win.opt_add("machine_model")
        assert "KOHYOUNG" in win.machine_models
        win.options_win.close()

        nas = os.path.join(tmp, "NAS")
        os.makedirs(nas, exist_ok=True)
        win.ed_root.set_path_silently(nas)
        win.refresh_bd()

        # 2. 切到「程式建立」建立 4 段程式 + 標準件
        win.switch_mode("create")
        win.ed_device.setText("6-33UG79")
        win.cb_machine_model.setCurrentText("PARMI")
        win.cb_process.setCurrentText("SMT1")
        win.cb_process_type.setCurrentText("Re-con")

        synth_coords = [
            {"ref": "R1", "x": -2200.0, "y": -9500.0, "rot": 0.0, "side": ""},
            {"ref": "C1", "x": 2200.0, "y": 9500.0, "rot": 0.0, "side": ""},
            {"ref": "U1", "x": 0.0, "y": 0.0, "rot": 0.0, "side": ""},
        ]
        img_gold, _ = make_synthetic_panel(coords=synth_coords)
        p_gold = os.path.join(tmp, "gold.png")
        fpc.imwrite_any(p_gold, img_gold)
        p_coord = os.path.join(tmp, "coords.txt")
        with open(p_coord, "w", encoding="utf-8") as f:
            f.write("REFDES\tSYM_CENTER_X\tSYM_CENTER_Y\tSYM_ROTATE\n----\t----\t----\t----\n")
            for c in synth_coords:
                f.write(f"{c['ref']}\t{c['x']}\t{c['y']}\t{c['rot']}\n")

        win.load_image(p_gold)
        win.cal_add_row()
        win.cal_add_row()
        win.start_measure_row(0)
        win.on_box_picked(100, 100, 220, 100)
        win.start_measure_row(1)
        win.on_box_picked(100, 100, 100, 740)
        win.tb_cal.cellWidget(0, 3).setText("10")
        win.tb_cal.cellWidget(1, 3).setText("40")
        win.load_coords(p_coord)
        win.auto_grid()
        win.save_recipe(save_as=False)

        prog_name = "6-33UG79-PARMI-SMT1-Re-con"
        assert win.bd() == prog_name
        win.build_golden()

        # 3. 驗證「從目前大圖加入代料」：聚焦大圖錨點 + 開啟浮動裁切視窗
        win.prog_tabs.setCurrentIndex(1)
        row_c1 = next(r for r in range(win.tb_refs.rowCount()) if win.tb_refs.item(r, 0).text() == "C1")
        win.tb_refs.selectRow(row_c1)
        win.show_ref(row_c1, 0)
        win.ed_partno.setText("ALT-C1-CUSTOM")
        win.alt_from_image()
        assert win.crop_win.isVisible() and win.crop_win._mode == "alt"
        h_c1, w_c1 = win.crop_win._patch_bgr.shape[:2]
        win.crop_win._on_rect_selected(2, 2, max(8, w_c1 - 2), max(8, h_c1 - 2))

        # 3b. 驗證加代料介面「放大／縮小橘框」→ 回溯基底 crop_mm、連動主料 main.png、縮小搜尋框，且套用成功後自動關閉視窗
        old_main_shape = win.golden["refs"]["C1"][0].shape[:2]
        win.crop_win._scale_orange_box(1.40)
        win.crop_win._commit_orange_box()
        assert not win.crop_win.isVisible(), "套用新橘框成功後視窗應直接關閉"
        enlarged_shape = win.golden["refs"]["C1"][0].shape[:2]
        assert enlarged_shape[0] > old_main_shape[0] and enlarged_shape[1] > old_main_shape[1], "放大橘框後主料應連動放大"
        assert "C1=" in win.ed_crop.text(), "放大橘框應回溯寫入基底切圖尺寸"

        win.alt_from_image()
        assert win.crop_win.isVisible()
        win.crop_win._scale_orange_box(0.75)
        win.crop_win._commit_orange_box()
        assert not win.crop_win.isVisible(), "縮小橘框套用成功後視窗應直接關閉"
        shrunk_shape = win.golden["refs"]["C1"][0].shape[:2]
        assert shrunk_shape[0] < enlarged_shape[0], "縮小橘框後主料應連動縮小"
        assert win._ref_search_mm("C1") < win.sp_search.value(), "縮小橘框時搜尋框應同步縮小"

        win.alt_from_image()
        assert win.crop_win.isVisible()
        # 驗證建立代料時可同步框選「代料特徵點」並設定「特徵點允收分數」
        win.crop_win._set_drag_role("feature")
        ox0, oy0, ox1, oy1 = win.crop_win._orange_rect
        win.crop_win._on_alt_feat_selected(ox0 + 2, oy0 + 2, min(ox1 - 1, ox0 + 8), min(oy1 - 1, oy0 + 8))
        win.crop_win.canvas.set_feat_rect(win.crop_win._alt_feat_rect)
        win.crop_win.sp_alt_feat_thr.setValue(0.76)

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "").strip()
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            app.processEvents()
            win.crop_win.grab().save(os.path.join(shot_dir, "v6_crop_float_alt.png"))

        win.crop_win._on_confirm()
        assert not win.crop_win.isVisible(), "確認加入代料成功後視窗應直接關閉"
        assert len(win.golden["refs"]["C1"]) == 2
        alt_feats = win.golden.get("ref_feats", {}).get("C1", [])
        assert len(alt_feats) == 2 and len(alt_feats[1]) == 1 and abs(alt_feats[1][0]["min_score"] - 0.76) < 1e-6, "代料特徵點與允收分數應正確保存"

        # 3c. 驗證大板／小板金點數量提示與清單同步（含刪除後右側畫布標註同步消失）
        win.align_add_mark("panel")
        assert "已新增 2 個｜已框金點 0/2" in win.align_ui["panel"]["lb_cnt"].text()
        assert win.align_ui["panel"]["tb"].rowCount() == 2
        win.align_cur_idx["panel"] = 1
        win.start_align_pick("panel", "mark")
        win.on_box_picked(80, 80, 120, 120)
        assert len(win.view.overlay) > 0
        assert "已框金點 1/2" in win.align_ui["panel"]["lb_cnt"].text()
        win.align_delete_mark("panel", 1)
        assert len(win.view.overlay) == 0, "刪除大板對位點後，畫布上該點標註應同步移除"
        assert "已新增 1 個｜已框金點 0/1" in win.align_ui["panel"]["lb_cnt"].text()

        # 3d. 驗證多 Block 固定元件框選進度條與自動接續下一個 Block
        win.sp_blocks.setValue(2)
        win.clear_block_anchors()
        win.start_pick_block_anchor()
        win.on_box_picked(100, 100, 130, 130)
        assert "Block 1 ✓已完成" in win.lb_block_progress.text()
        assert win.view.pick_mode is True and win.view.pick_target == "block_anchor", "完成第 1 Block 應自動進入第 2 Block 框選"
        win.on_box_picked(300, 100, 330, 130)
        assert "全部 2 個 Block 固定元件已完成 ✓" in win.lb_block_progress.text()
        assert win.view.pick_mode is False
        win.sp_blocks.setValue(1)
        win.clear_block_anchors()

        # 4. 驗證標準件「特徵點 / PIN1」學習
        row_u1 = next(r for r in range(win.tb_refs.rowCount()) if win.tb_refs.item(r, 0).text() == "U1")
        win.tb_refs.selectRow(row_u1)
        win.show_ref(row_u1, 0)
        win.open_feature_editor()
        assert win.crop_win.isVisible() and win.crop_win._mode == "feature"
        h_u1, w_u1 = win.crop_win._patch_bgr.shape[:2]
        gray_u1 = cv2.cvtColor(win.crop_win._patch_bgr, cv2.COLOR_BGR2GRAY)
        py_dot, px_dot = np.unravel_index(np.argmax(gray_u1[:h_u1 // 2, :w_u1 // 2]), (h_u1 // 2, w_u1 // 2))
        win.crop_win._on_rect_selected(max(0, int(px_dot) - 6), max(0, int(py_dot) - 6), min(w_u1, int(px_dot) + 7), min(h_u1, int(py_dot) + 7))
        win.crop_win.cb_feat_name.setCurrentText("PIN1")
        win.crop_win.sp_feat_thr.setValue(0.75)

        if shot_dir:
            app.processEvents()
            win.crop_win.grab().save(os.path.join(shot_dir, "v6_crop_float_pin1.png"))

        win.crop_win._on_confirm()
        win.load_golden(silent=True)
        assert len(win.golden["features"]["U1"]) == 1

        # 5. 驗證離線 AOI 雙階段比對 + 多光源二次檢！
        # 5. 切到「比對」：設定 BD 欄位、驗證程式下拉清單可瀏覽、設定不比 Board (#2)、執行整板比對並驗證大板紅點地圖＋異常復判介面
        win.ed_bd.setText("BD01")
        win.save_recipe()
        assert "BD01" in win.bd()
        assert win.cb_program.count() >= 1, "程式下拉選單應列出目前公用槽所有程式"

        win.switch_mode("compare")
        img_main, _ = make_synthetic_panel(
            coords=synth_coords, drop_unit=5, drop_ref="R1",
            drop_pin1_unit=7, glare_unit=3, glare_ref="U1",
        )
        img_side_light, _ = make_synthetic_panel(
            coords=synth_coords, drop_unit=5, drop_ref="R1",
            drop_pin1_unit=7, glare_unit=None, glare_ref=None,
        )
        p_main = os.path.join(tmp, "lot03_MainCoaxial.png")
        p_side = os.path.join(tmp, "SideBlue_LowAngle.png")
        fpc.imwrite_any(p_main, img_main)
        fpc.imwrite_any(p_side, img_side_light)

        win.load_image(p_main)
        win.auto_grid()
        # 測試視覺化「選擇不比 Board (Unit)」浮動視窗：跳過第 2 片
        win.open_skip_unit_selector()
        assert win.skip_win.isVisible()
        win.skip_win._toggle_unit(2)
        if shot_dir:
            app.processEvents()
            win.skip_win.grab().save(os.path.join(shot_dir, "v6_skip_unit_selector.png"))
        win.skip_win._apply_and_close()
        assert not win.skip_win.isVisible()
        assert win.ed_cmp_skip.text().strip() == "2"

        win.add_secondary_light_image(p_side, label="側藍低角光")
        win.sp_thr.setValue(0.72)
        win.sp_sec_thr.setValue(0.70)
        win.ck_multi_light.setChecked(True)
        win.run_compare()

        assert all(r["unit"] != 2 for r in win.results), "設定不比的第 2 片不應出現在比對結果中"
        rec_u3 = next(r for r in win.results if (r["unit"], r["ref"]) == (3, "U1"))
        rec_u5 = next(r for r in win.results if (r["unit"], r["ref"]) == (5, "R1"))
        rec_u7 = next(r for r in win.results if (r["unit"], r["ref"]) == (7, "U1"))

        assert rec_u3["primary_score"] < 0.72
        assert rec_u3["status"] == "OK(二次檢)" and "側藍低角光" in rec_u3["light_tag"]
        assert rec_u5["status"] == "NG"
        assert rec_u7["status"] == "NG"

        # 驗證分頁 1「大板異常總覽（紅點地圖）」與點擊紅點自動跳轉至分頁 2「異常復判」
        win.cmp_tabs.setCurrentIndex(0)
        if shot_dir:
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v6_cmp_red_dot_map.png"))

        win.on_compare_map_clicked(rec_u5["gx"], rec_u5["gy"])
        assert win.cmp_tabs.currentIndex() == 1, "點擊大板紅點應自動切換至異常復判分頁"
        assert win.cur_result()["unit"] == 5 and win.cur_result()["ref"] == "R1"
        if shot_dir:
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v6_cmp_review_ui.png"))

        # 驗證於異常復判介面直接開啟代料視窗加入代料並自動覆判 OK
        win.ed_ov_partno.setText("ALT-R1-REV")
        win.review_open_alt_window()
        assert win.crop_win.isVisible()
        win.crop_win._on_confirm()
        assert not win.crop_win.isVisible()
        assert rec_u5["override"] == "OK(已學)"
        assert len(win.golden["refs"]["R1"]) == 2
        # 清除不比片號供後續測試乾淨執行
        win.set_skip_units([])

        # 6. 測試整合後「程式建立」(Tab 0) 內的全板 SMD 浮動呼吸點位遮罩 + 獨立「全板切圖」(Tab 2)
        win.switch_mode("create")
        assert win.prog_tabs.count() == 4
        assert win.prog_tabs.tabText(0) == "程式建立", "Recipe 與全板座標對位應整合為單一『程式建立』分頁"
        assert win.prog_tabs.tabText(2) == "全板切圖", "切全板圖應為獨立分頁"
        assert isinstance(win.prog_tabs.widget(0), fpc.QScrollArea), "程式建立分頁應可捲動避免底部設定被截斷"
        win.prog_tabs.setCurrentIndex(0)
        win.sp_blocks.setValue(2)
        assert win.sp_blocks.value() == 2

        win.load_image(p_gold)
        win.view.fitInView(win.view.scene_.sceneRect(), fpc.Qt.KeepAspectRatio)
        tsv = os.path.join(tmp, "fb_gui.txt")
        with open(tsv, "w", encoding="utf-8") as f:
            f.write("No\tName\tLayer\tType\tGlobal_X\tGlobal_Y\tUnit_X\tUnit_Y\tOBB_L\tOBB_W\tOBB_Angle_deg\tHandle\n")
            for gy_i, gy_v in enumerate([-600.0, -200.0, 200.0, 750.0]):
                for gx_i, gx_v in enumerate([-2000.0, -700.0, 600.0, 1720.0]):
                    idx_n = gy_i * 4 + gx_i + 1
                    f.write(f"{idx_n}\tSUB_{idx_n}\tSMT_Unit\tLWPOLYLINE\t{gx_v}\t{gy_v}\t0\t0\t18.0\t14.0\t0\tH{idx_n}\n")
        win.load_fullboard_coords(tsv)
        assert win.view.teach_mode == "select" and win.view.teach_scope == "fullboard"

        target_fov = [(120.0, 120.0), (1460.0, 125.0), (115.0, 2010.0), (1470.0, 2020.0)]
        for i_c, (tx, ty) in enumerate(target_fov):
            c = win.fb_corners[i_c]
            win.on_teach_dropped(f"{c['corner']}:{c['name']}", tx, ty)

        # 儲存 Recipe 確認全板 Homography 持久化
        win.save_recipe()
        saved_prog_name = win.bd()

        if shot_dir:
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v6_fullboard_setup.png"))
            win.align_add_mark("panel")
            win.start_align_pick("panel", "mark")
            win.on_box_picked(80, 80, 120, 120)
            sc_fb = win.prog_tabs.widget(0)
            sc_fb.verticalScrollBar().setValue(sc_fb.verticalScrollBar().maximum())
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v6_fullboard_marks.png"))
            win.align_delete_mark("panel", 1)

        # 切到獨立「全板切圖」分頁：先切全板 16 顆
        win.prog_tabs.setCurrentIndex(2)
        win.run_fullboard_crop()
        assert "共 16 顆" in win.lb_fb_crop.text()

        # 模擬新開啟狀態（清空目前全板狀態與程式名），匯入含 Program + Name + 直接座標的來源檔，驗證自動開啟程式並切 3 顆
        win.fb_rows = []
        win.fb_transform = None
        win._set_program_fields("OTHER", "ALL", "SMT", "未切割")
        p_tgt = os.path.join(tmp, "target_refs.csv")
        with open(p_tgt, "w", encoding="utf-8") as f:
            f.write("Program,Name,Global_X,Global_Y\n")
            f.write(f"{saved_prog_name},SUB_1,,\n")
            f.write(f"{saved_prog_name},SUB_16,,\n")
            f.write(f"{saved_prog_name},CUSTOM_PT,0.0,100.0\n")
        win.load_fb_target_source(p_tgt)
        assert win.bd() == saved_prog_name, f"應自動開啟來源檔指定程式：{win.bd()} != {saved_prog_name}"
        assert win.fb_transform is not None and not win.fb_transform.get("is_preview"), "重新開啟程式後應自動還原全板 Homography"
        assert win.tb_fb_targets.rowCount() == 3
        win.run_fullboard_crop()
        assert "共 3 顆" in win.lb_fb_crop.text(), f"指定來源檔（2 位號 + 1 直接座標）應切 3 顆：{win.lb_fb_crop.text()}"

        if shot_dir:
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v6_fullboard_crop_tab.png"))

        # 7. 驗證「重開程式／重啟軟體」自動載入 AOI 大圖，以及「全板 90° 旋轉與最上排透視抑制」PIXEL 比例不跑掉
        rot_corners = [
            {"corner": "左上", "name": "R1", "gx": 0.0, "gy": 0.0, "fx": 100.0, "fy": 100.0},
            {"corner": "右上", "name": "R2", "gx": 0.0, "gy": 100.0, "fx": 1100.0, "fy": 100.0},   # +100 CAD-Y -> +1000 img-X (10 px/mm)
            {"corner": "左下", "name": "R3", "gx": 50.0, "gy": 0.0, "fx": 100.0, "fy": 1100.0},   # +50 CAD-X -> +1000 img-Y (20 px/mm)
            {"corner": "右下", "name": "R4", "gx": 50.0, "gy": 100.0, "fx": 1100.0, "fy": 1100.0},
        ]
        rot_fit = fpc.solve_fullboard_transform(rot_corners)
        assert rot_fit is not None and abs(rot_fit["ppm_x"] - 10.0) < 0.2 and abs(rot_fit["ppm_y"] - 20.0) < 0.2, \
            f"90° 旋轉板面不可對調 X/Y Pixel 比例：{rot_fit}"

        keystone_corners = [
            {"corner": "左上", "name": "K1", "gx": 0.0, "gy": 100.0, "fx": 300.0, "fy": 100.0},
            {"corner": "右上", "name": "K2", "gx": 100.0, "gy": 100.0, "fx": 700.0, "fy": 100.0},  # 故意極端收窄上排
            {"corner": "左下", "name": "K3", "gx": 0.0, "gy": 0.0, "fx": 100.0, "fy": 1100.0},
            {"corner": "右下", "name": "K4", "gx": 100.0, "gy": 0.0, "fx": 1100.0, "fy": 1100.0},
        ]
        ks_fit = fpc.solve_fullboard_transform(keystone_corners)
        assert ks_fit is not None and "穩健 Affine" in ks_fit["mode"], f"極端梯形畸變應自動降級穩健 Affine 抑制最上排比例跑掉：{ks_fit}"

        win.close()

        # 刪除原始暫存 FOV 大圖，驗證程式資料夾內的內建 fov_image 仍可正常載入（不依賴固定本機路徑）
        bundled_expected = os.path.join(nas, saved_prog_name, "fov_image.png")
        assert os.path.isfile(bundled_expected), f"儲存程式時應將 FOV 大圖複製進程式資料夾：{bundled_expected}"
        os.remove(p_gold)
        assert not os.path.exists(p_gold)

        # 模擬完全關閉軟體後重新啟動：只記住公用槽根目錄（不自動帶入任何程式），手動開啟時仍可載入程式內建 FOV 大圖
        win2 = fpc.Main()
        assert os.path.abspath(win2.root()) == os.path.abspath(nas), f"重開軟體應記住公用槽根目錄：{win2.root()} != {nas}"
        assert win2.bd() == "" and win2.loaded_program_name == "" and win2.golden is None, \
            f"啟動 .exe 只記住公用槽根目錄，不可自動帶入程式：bd={win2.bd()!r}, loaded={win2.loaded_program_name!r}"
        assert saved_prog_name in win2.all_programs
        assert win2.load_recipe(saved_prog_name) is True
        assert win2.img is not None and os.path.abspath(win2.img_path) == os.path.abspath(bundled_expected), \
            f"原圖已刪仍應載入程式內建 FOV 大圖：{win2.img_path} != {bundled_expected}"
        assert win2.view.pix_item is not None and win2.cmp_board_view.pix_item is not None

        # 模擬跨電腦開啟（整包程式資料夾搬移至另一根目錄 + 換機台名）
        moved_root = os.path.join(tmp, "another_pc_share")
        os.makedirs(moved_root, exist_ok=True)
        shutil.copytree(os.path.join(nas, saved_prog_name), os.path.join(moved_root, saved_prog_name))
        win2.ed_root.setText(moved_root)
        win2.ed_machine.setText("OTHER_PC_02")
        win2.refresh_bd(silent=True)
        win2.img = None
        win2.img_path = ""
        win2.load_recipe(saved_prog_name)
        moved_fov = os.path.join(moved_root, saved_prog_name, "fov_image.png")
        assert win2.img is not None and os.path.abspath(win2.img_path) == os.path.abspath(moved_fov), \
            f"跨電腦搬移程式資料夾後應載入新路徑的內建 FOV 大圖：{win2.img_path}"

        # 驗證「比對模式保護」：在比對模式載入待測板圖後再開程式或存 Recipe，不會把標準內建 FOV 大圖蓋掉
        win2.switch_mode("compare")
        cmp_test_img = os.path.join(tmp, "lot_test_board.png")
        cv2.imwrite(cmp_test_img, np.full((200, 300, 3), 50, np.uint8))
        orig_fov_shape = win2.img.shape
        win2.load_image(cmp_test_img, source="compare")
        assert win2._img_loaded_from == "compare"
        win2.load_recipe(saved_prog_name)
        assert os.path.abspath(win2.img_path) == os.path.abspath(cmp_test_img), "比對模式已載入待測圖時開啟程式應保留待測圖"
        win2.switch_mode("create")
        win2.save_recipe(save_as=False)
        recheck_fov = fpc.imread_any(moved_fov)
        assert recheck_fov is not None and recheck_fov.shape == orig_fov_shape, "從比對模式帶來的待測圖不可誤覆蓋程式內建標準 FOV 大圖"
        win2.load_program_fov_image()
        assert os.path.abspath(win2.img_path) == os.path.abspath(moved_fov) and win2.img.shape == orig_fov_shape
        win2.close()

        print("[PASS] v6.0 端對端 GUI（含程式內建FOV大圖跨機可攜/原圖刪除仍可開/比對模式防誤覆蓋/全板Pixel穩定性）全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_variable_block_cols_geometry_and_ui():
    """驗證非固定 X 排數（各 Block 欄數不同，例如 B1=4, B2=5, B3=3）之幾何、板序、UI 雙向同步、儲存載入與不比片號視窗。"""
    # 1. normalize_block_cols 相容性與調整
    assert fpc.normalize_block_cols(10, 1) == [10]
    assert fpc.normalize_block_cols(10, 2) == [5, 5]
    assert fpc.normalize_block_cols(10, 3) == [3, 3, 4]
    assert fpc.normalize_block_cols(12, 3, [4, 5, 3]) == [4, 5, 3]
    assert fpc.normalize_block_cols(99, 3, [4, 5, 3]) == [4, 5, 3]

    # 2. Geometry 精確驗證：3 Block（B1=4, B2=5, B3=3）、不等跨距（gap1=40px, gap2=65px）
    wpx, ppx = 100.0, 110.0
    gap1, gap2 = 40.0, 65.0
    # 實際中心點
    b0 = [50.0 + i * ppx for i in range(4)]                                 # [50, 160, 270, 380]
    b1_start = b0[-1] + ppx + gap1                                          # 530
    b1 = [b1_start + i * ppx for i in range(5)]                             # [530, 640, 750, 860, 970]
    b2_start = b1[-1] + ppx + gap2                                          # 1145
    b2 = [b2_start + i * ppx for i in range(3)]                             # [1145, 1255, 1365]
    true_ccent = b0 + b1 + b2
    box = (0.0, 0.0, true_ccent[-1] + wpx / 2.0, 300.0)
    dx_anchor = 22.0
    anchors = [[b0[-1] + dx_anchor, 280.0], [b1[-1] + dx_anchor, 280.0], [b2[-1] + dx_anchor, 280.0]]

    rec = fpc.default_recipe()
    rec["panel"].update(rows=2, cols=12, blocks=3, block_cols=[4, 5, 3], unit_w=10.0, unit_h=10.0, block_anchors=anchors)
    geo = fpc.Geometry(rec, ppm_x=10.0, ppm_y=10.0, box=box)
    assert geo.block_cols == [4, 5, 3] and geo.cols == 12
    for c_i, (got, exp) in enumerate(zip(geo.ccent, true_ccent)):
        assert abs(got - exp) < 1e-6, f"欄 {c_i} 中心偏差：got={got}, exp={exp}"
    assert abs(geo.pitch_x - 11.0) < 1e-6, f"pitch_x 應為 11.0 mm，實得 {geo.pitch_x}"

    # 3. 邊界案例：部分 Block 錨點（K=2 < B=3，等 rib gap）與 B1=1 欄（[1, 5, 3]）
    b2_eq_start = b1[-1] + ppx + gap1
    b2_eq = [b2_eq_start + i * ppx for i in range(3)]
    rec_part = fpc.default_recipe()
    rec_part["panel"].update(
        rows=2, cols=12, blocks=3, block_cols=[4, 5, 3], unit_w=10.0, unit_h=10.0,
        block_anchors=[[b0[-1] + dx_anchor, 280.0], [b1[-1] + dx_anchor, 280.0]],
    )
    geo_part = fpc.Geometry(rec_part, ppm_x=10.0, ppm_y=10.0, box=(0.0, 0.0, b2_eq[-1] + wpx / 2.0, 300.0))
    for c_i, (got, exp) in enumerate(zip(geo_part.ccent, b0 + b1 + b2_eq)):
        assert abs(got - exp) < 1e-6, f"部分錨點欄 {c_i} 中心偏差：got={got}, exp={exp}"

    # B1=1 欄：[1, 5, 3]
    u0 = [50.0]
    u1 = [50.0 + ppx + gap1 + i * ppx for i in range(5)]
    u2 = [u1[-1] + ppx + gap1 + i * ppx for i in range(3)]
    rec_one = fpc.default_recipe()
    rec_one["panel"].update(
        rows=2, cols=9, blocks=3, block_cols=[1, 5, 3], unit_w=10.0, unit_h=10.0,
        block_anchors=[[u0[-1] + 15.0, 280.0], [u1[-1] + 15.0, 280.0], [u2[-1] + 15.0, 280.0]],
    )
    geo_one = fpc.Geometry(rec_one, ppm_x=10.0, ppm_y=10.0, box=(0.0, 0.0, u2[-1] + wpx / 2.0, 300.0))
    for c_i, (got, exp) in enumerate(zip(geo_one.ccent, u0 + u1 + u2)):
        assert abs(got - exp) < 1e-6, f"B1=1 欄 {c_i} 中心偏差：got={got}, exp={exp}"

    # 4. unit_numbering 驗證：LB + col_first + block_continuous=True -> B1=1..8, B2=9..18, B3=19..24
    num_lb = fpc.unit_numbering(2, 12, 3, "LB", True, False, False, True, block_cols=[4, 5, 3])
    assert len(num_lb) == 24
    b1_nums = sorted(num_lb[(r, c)] for r in range(2) for c in range(0, 4))
    b2_nums = sorted(num_lb[(r, c)] for r in range(2) for c in range(4, 9))
    b3_nums = sorted(num_lb[(r, c)] for r in range(2) for c in range(9, 12))
    assert b1_nums == list(range(1, 9)) and b2_nums == list(range(9, 19)) and b3_nums == list(range(19, 25))

    # RB + col_first -> 從右起算：B3(3欄)=1..6, B2(5欄)=7..16, B1(4欄)=17..24
    num_rb = fpc.unit_numbering(2, 12, 3, "RB", True, False, False, True, block_cols=[4, 5, 3])
    assert sorted(num_rb[(r, c)] for r in range(2) for c in range(9, 12)) == list(range(1, 7))
    assert sorted(num_rb[(r, c)] for r in range(2) for c in range(4, 9)) == list(range(7, 17))
    assert sorted(num_rb[(r, c)] for r in range(2) for c in range(0, 4)) == list(range(17, 25))

    # 5. GUI 端對端：Recipe <-> Fullboard 雙向同步、存檔重載保留不等排數、畫布繪製、不比片號視窗
    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="fpc_varblk_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "first_piece_compare_config.json")
        win = fpc.Main()
        win.ed_root.setText(tmp)
        win._set_program_fields("VARBLK", "ALL", "SMT", "未切割", bd_code="BD2")
        win.show()
        win.switch_mode("create")

        # 建立 1500x400 合成板面影像
        img = np.full((400, 1500, 3), 230, np.uint8)
        for cx in true_ccent:
            for cy in (100.0, 230.0):
                cv2.rectangle(img, (int(cx - 48), int(cy - 48)), (int(cx + 48), int(cy + 48)), (40, 120, 60), -1)
        p_img = os.path.join(tmp, "varblk.png")
        cv2.imwrite(p_img, img)
        win.load_image(p_img)
        win.ppm_x = win.ppm_y = 10.0
        win.sp_uw.setValue(10.0)
        win.sp_uh.setValue(10.0)
        win.sp_rows.setValue(2)

        # 設定 Block=3，於整合後「程式建立」分頁設定 B1=4, B2=5, B3=3
        win.sp_blocks.setValue(3)
        assert not win.w_block_cols.isHidden()
        assert len(win._block_col_spins) == 3
        win._block_col_spins[0].setValue(4)
        win._block_col_spins[1].setValue(5)
        win._block_col_spins[2].setValue(3)

        assert win._block_cols == [4, 5, 3]
        assert win.sp_cols.value() == 12
        assert [s.value() for s in win._block_col_spins] == [4, 5, 3]
        assert "4 + 5 + 3 ＝ 12 欄" in win.lb_block_cols_hdr.text()

        # 對角定位 + 3 個 Block 固定元件定位
        win.box = (0.0, 50.0, true_ccent[-1] + 50.0, 280.0)
        win.start_pick_block_anchor()
        for ax, ay in anchors:
            win.on_box_picked(ax - 8, ay - 8, ax + 8, ay + 8)
        assert win.geo is not None and win.geo.block_cols == [4, 5, 3]
        for got, exp in zip(win.geo.ccent, true_ccent):
            assert abs(got - exp) < 1.0, f"GUI geo 欄中心偏差：got={got}, exp={exp}"

        # 儲存並重新開啟程式，確認 [4, 5, 3] 完整保留
        win.save_recipe(save_as=False)
        saved_name = win.bd()
        win.new_recipe()
        assert win.sp_blocks.value() == 1 and win.w_block_cols.isHidden()
        win.load_recipe(saved_name)
        assert win.sp_blocks.value() == 3 and win.sp_cols.value() == 12
        assert win._block_cols == [4, 5, 3], f"重載後 block_cols 應保留 [4, 5, 3]，實得 {win._block_cols}"
        assert [s.value() for s in win._block_col_spins] == [4, 5, 3]

        # 驗證不比片號選擇視窗不崩潰且顯示 24 片與 3 個 Block 標題
        win.open_skip_unit_selector()
        assert len(win.skip_win._btns) == 24
        assert "4+5+3" in win.skip_win.lb_title.text()

        win.skip_win.close()
        win.close()
        print("[PASS] 非固定各 Block X 排數（4+5+3）幾何、板序與存檔重載全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_unified_program_create_unit_pitch_and_fiducials():
    """驗證整合後「程式建立」流程：第一步 SMD+座標檔+小板金點(含所屬Unit下層) → 先單顆 → 單顆 Pitch 展開陣列與小板金點。"""
    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="fpc_v8_unified_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "first_piece_compare_config.json")
        win = fpc.Main()
        win.ed_root.setText(tmp)
        win._set_program_fields("UNIFIED8", "ALL", "SMT", "未切割", bd_code="BD8")
        win.show()
        win.switch_mode("create")

        # 1. 驗證分頁結構：無獨立 Recipe 設定，Tab 0 即「程式建立」
        tab_names = [win.prog_tabs.tabText(i) for i in range(win.prog_tabs.count())]
        assert tab_names == ["程式建立", "標準件（程式內）", "全板切圖", "NG 切圖"], f"分頁名稱不符：{tab_names}"

        # 2. 合成 2 列 × 12 欄（3 Block：4+5+3，gap1=40px, gap2=65px），每顆 Unit 左上內縮 (+22, +22) 畫一顆高亮金點圓
        ppm = 10.0
        uw_mm, uh_mm = 10.0, 10.0
        px_mm, py_mm = 11.0, 13.0
        ppx, ppy = px_mm * ppm, py_mm * ppm
        gap1, gap2 = 40.0, 65.0
        b0 = [80.0 + i * ppx for i in range(4)]
        b1 = [b0[-1] + ppx + gap1 + i * ppx for i in range(5)]
        b2 = [b1[-1] + ppx + gap2 + i * ppx for i in range(3)]
        true_ccent = b0 + b1 + b2
        true_rcent = [100.0, 100.0 + ppy]

        img = np.full((380, 1560, 3), 235, np.uint8)
        for cx in true_ccent:
            for cy in true_rcent:
                x0, y0 = int(cx - 50), int(cy - 50)
                cv2.rectangle(img, (x0 + 2, y0 + 2), (x0 + 98, y0 + 98), (38, 118, 58), -1)
                # 每片固定相對位置 (+22, +22) 的小板金點（亮金色實心圓 + 十字特徵）
                mx, my = x0 + 22, y0 + 22
                cv2.circle(img, (mx, my), 8, (40, 200, 245), -1)
                cv2.circle(img, (mx, my), 3, (15, 60, 120), -1)
        p_img = os.path.join(tmp, "panel_v8.png")
        cv2.imwrite(p_img, img)
        win.load_image(p_img, source="program")
        win.ppm_x = win.ppm_y = ppm

        # 3. 步驟 1：匯入 SMD 檔（含 Mark 列）＋ 匯入座標檔
        smd_p = os.path.join(tmp, "board.smd")
        with open(smd_p, "w", encoding="utf-8") as f:
            f.write("No\tName\tLayer\tType\tGlobal_X\tGlobal_Y\tUnit_X\tUnit_Y\tOBB_L\tOBB_W\tOBB_Angle_deg\tHandle\n")
            f.write("1\tSMT_Mark_1\tSMT_Mark\tCIRCLE\t10.0\t20.0\t-2.8\t2.8\t0.8\t0.8\t0\tH1\n")
            f.write("2\tSMT_Unit_1\tSMT_Unit\tLWPOLYLINE\t12.0\t22.0\t0.0\t0.0\t1.0\t0.5\t0\tH2\n")
            f.write("3\tSMT_Unit_2\tSMT_Unit\tLWPOLYLINE\t80.0\t22.0\t1.0\t0.0\t1.0\t0.5\t0\tH3\n")
            f.write("4\tSMT_Unit_3\tSMT_Unit\tLWPOLYLINE\t12.0\t60.0\t0.0\t1.0\t1.0\t0.5\t0\tH4\n")
            f.write("5\tSMT_Unit_4\tSMT_Unit\tLWPOLYLINE\t80.0\t60.0\t1.0\t1.0\t1.0\t0.5\t0\tH5\n")
        win.load_fullboard_coords(smd_p)
        assert len(win.fb_rows) == 5
        cb_smd = win.align_ui["unit"]["cb_smd_mark"]
        assert cb_smd.count() >= 1 and cb_smd.itemData(0) is not None, "SMD Mark 應自動帶入小板金點下拉選單"

        crd_p = os.path.join(tmp, "unit_coords.csv")
        with open(crd_p, "w", encoding="utf-8") as f:
            f.write("Ref,X,Y,Rot\nR1,0,0,0\nC1,2000,1500,0\n")
        win.load_coords(crd_p)
        assert len(win.recipe["coords"]["rows"]) == 2

        # 4. 步驟 2：先完成單顆（框選右下角 Unit #1 的 FOV：true_ccent[-1], true_rcent[-1]）
        u1_x0, u1_y0 = true_ccent[-1] - 50.0, true_rcent[-1] - 50.0
        win.view.start_pick("unit_fov")
        win.on_box_picked(u1_x0, u1_y0, u1_x0 + 100.0, u1_y0 + 100.0)
        assert abs(win.sp_uw.value() - uw_mm) < 1e-3 and abs(win.sp_uh.value() - uh_mm) < 1e-3

        # 5. 步驟 3：先設 2 列 × 3 Block (4+5+3) 與 Block 固定元件，再「框相鄰顆算 Pitch」＋「依單顆 Pitch 展開陣列」
        win.sp_rows.setValue(2)
        win.sp_blocks.setValue(3)
        win._block_col_spins[0].setValue(4)
        win._block_col_spins[1].setValue(5)
        win._block_col_spins[2].setValue(3)
        win.sp_ref_unit.setValue(1)  # RB 起點：Unit #1 = (row=1, col=11)
        win.recipe["panel"]["block_anchors"] = [
            [b0[-1] + 20.0, 260.0],
            [b1[-1] + 20.0, 260.0],
            [b2[-1] + 20.0, 260.0],
        ]
        # 框選 Unit #1 左上方相鄰顆（同時差 1 欄 X 與 1 列 Y），一次算出 Pitch X=11mm, Pitch Y=13mm 並展開！
        adj_cx, adj_cy = true_ccent[-2], true_rcent[0]
        win.start_pick_adjacent_pitch()
        win.on_box_picked(adj_cx - 50.0, adj_cy - 50.0, adj_cx + 50.0, adj_cy + 50.0)
        assert abs(win.sp_pitch_x.value() - px_mm) < 1e-3, f"Pitch X 應為 {px_mm}，實得 {win.sp_pitch_x.value()}"
        assert abs(win.sp_pitch_y.value() - py_mm) < 1e-3, f"Pitch Y 應為 {py_mm}，實得 {win.sp_pitch_y.value()}"
        assert win.geo is not None and win.geo.block_cols == [4, 5, 3]
        for c_i, (got, exp) in enumerate(zip(win.geo.ccent, true_ccent)):
            assert abs(got - exp) < 1e-4, f"單顆展開欄 {c_i} 偏差：got={got}, exp={exp}"
        for r_i, (got, exp) in enumerate(zip(win.geo.rcent, true_rcent)):
            assert abs(got - exp) < 1e-4, f"單顆展開列 {r_i} 偏差：got={got}, exp={exp}"

        # 6. 驗證「小板金點所屬 Unit 下層選項（設為 Unit #5）」＋「依單顆 Pitch 展開至全部 24 片」
        win.align_ui["unit"]["sp_unit_no"].setValue(5)
        assert win._align_cfg("unit")["unit_no"] == 5
        u5_rect = win.unit_rect_by_no(5)
        assert u5_rect is not None
        # 在 Unit #5 內 (+22, +22) 框選小板金點
        u5_mx, u5_my = u5_rect[0] + 22.0, u5_rect[1] + 22.0
        win.start_align_pick("unit", "mark")
        win.on_box_picked(u5_mx - 12.0, u5_my - 12.0, u5_mx + 12.0, u5_my + 12.0)

        exp_marks = win.expanded_unit_marks()
        assert len(exp_marks) == 24, f"小板金點應依單顆 Pitch 展開至全部 24 片，實得 {len(exp_marks)}"
        base_marks = [m for m in exp_marks if m["is_base"]]
        assert len(base_marks) == 1 and base_marks[0]["unit_no"] == 5

        # 驗證跨 B1 / B2 / B3 每一片展開後的小板金點實際測定都能精準命中且分數 > 0.90
        for check_u in (1, 5, 10, 16, 20, 24):
            ur = win.unit_rect_by_no(check_u)
            comb = win.align_test_all("unit", urect=ur, draw=False)
            assert comb["ok"] and comb["passed"] == 1, f"Unit #{check_u} 展開之小板金點測定應通過：{comb}"
            assert abs(comb["dx"]) < 1.5 and abs(comb["dy"]) < 1.5, f"Unit #{check_u} 小板金點偏移過大：{comb}"

        # 儲存並重載，驗證 unit_no=5、pitch_x=11、pitch_y=13、expand_from_unit=True 完整保留
        win.save_recipe(save_as=False)
        saved_name = win.bd()
        win.new_recipe()
        win.load_recipe(saved_name)
        assert win._align_cfg("unit")["unit_no"] == 5
        assert abs(win.sp_pitch_x.value() - px_mm) < 1e-3 and abs(win.sp_pitch_y.value() - py_mm) < 1e-3
        assert win.recipe["panel"].get("expand_from_unit") is True

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            win.prog_tabs.setCurrentIndex(0)
            sc = win.prog_tabs.widget(0)
            win.draw_units()
            win.view.fit_view()
            sc.verticalScrollBar().setValue(0)
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v8_unified_step1.png"))
            sc.verticalScrollBar().setValue(sc.verticalScrollBar().maximum() - 260)
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v8_unified_pitch_expand.png"))

        win.close()
        print("[PASS] 整合「程式建立」分頁（SMD+座標檔+小板金點所屬Unit+先單顆後Pitch展開陣列與小板金點）全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_smd_bom_import_nc_filter_and_pin1_tags():
    """驗證真實 ASE 規格 SMD BOM（含 Excel 過時 dimension 標籤）＋單顆座標檔匯入、自動辨識面別、NC 過濾、Pin1 必檢標記與存檔重載。"""
    import re
    import zipfile
    import openpyxl

    tmp = tempfile.mkdtemp(prefix="pin1_smd_bom_test_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "local_config.json")
        root = os.path.join(tmp, "shared")
        os.makedirs(root, exist_ok=True)

        # 1. 建立與實務 ASE SMD_Import.xlsx 完全同構之測試檔，並刻意注入過時的 <dimension ref="A1:H1"/>
        xlsx_p = os.path.join(tmp, "DEMO_SMD_Import.xlsx")
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "工作表1"
        ws.append([
            "SMD Type", "Item Type", "SMD Component Spec", "SMD Consumption Rate",
            "SMD SMT Required", "SMD SMT Order", "SMD Chip Number", "ASE SMD PN with Pin1 marking",
        ])
        ws.append(["SMD_SUB1", "SMD Component", "CAP 01005 1uF", 2, "Y", 2.0, "C100,C101,", None])
        ws.append(["SMD_SUB1", "SMD Component", "IC QFN-24", 1, "Y", 2.0, "U2100,", 2501250302.0])
        ws.append(["SMD_SUB2", "SMD Component", "RES 01005 10K", 2, "Y", 2.0, "R200,R201,", None])
        wb.save(xlsx_p)
        wb.close()

        # 改寫 sheet1.xml 的 dimension 為 A1:H1，模擬客戶實務匯出的 Excel 異常 dimension 標籤
        xlsx_stale = os.path.join(tmp, "DEMO_SMD_Import_stale.xlsx")
        with zipfile.ZipFile(xlsx_p, "r") as zin, zipfile.ZipFile(xlsx_stale, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "xl/worksheets/sheet1.xml":
                    txt = data.decode("utf-8")
                    txt = re.sub(r'<dimension ref="[^"]*"\s*/>', '<dimension ref="A1:H1"/>', txt)
                    data = txt.encode("utf-8")
                zout.writestr(item, data)

        assert fpc.is_smd_bom_file(xlsx_stale), "應能正確辨識含過時 dimension 的 SMD BOM xlsx"
        bom = fpc.parse_smd_bom(xlsx_stale)
        assert bom["smd_types"] == ["SMD_SUB1", "SMD_SUB2"], f"SMD Types 異常：{bom['smd_types']}"
        assert set(bom["by_type"]["SMD_SUB1"].keys()) == {"C100", "C101", "U2100"}
        assert bom["by_type"]["SMD_SUB1"]["U2100"]["pin1_pn"] == "2501250302", "Excel 浮點料號應去除 .0"
        assert bom["by_type"]["SMD_SUB1"]["U2100"]["need_pin1"] is True

        # 2. 建立與實務 SMD_SUB1_*.txt 完全同構之單顆座標檔（utf-8-sig、Tab 分隔、==== 分隔線、um 單位、含 1 顆 NC）
        coord_p = os.path.join(tmp, "SMD_SUB1_DEMO_UNIT.txt")
        with open(coord_p, "w", encoding="utf-8-sig") as f:
            f.write("REFDES\tSYM_CENTER_X\tSYM_CENTER_Y\tSYM_ROTATE\n")
            f.write("====\t====\t====\t====\n")
            f.write("C100\t-5000.5\t-2000.0\t0\n")
            f.write("C101\t1000.0\t-1500.0\t90\n")
            f.write("U2100\t4500.0\t2200.0\t180\n")
            f.write("C9999\t8000.0\t3000.0\t0\n")  # NC / 不打件空焊盤

        app = QApplication.instance() or QApplication([])
        win = fpc.Main()
        win.ed_root.setText(root)
        win.switch_mode("program")
        win.ed_device.setText("SMDBOM")
        win.ed_bd.setText("BD1")

        win.load_smd_bom(xlsx_stale)
        win.load_coords(coord_p)
        assert win.cb_smd_type.currentData() == "SMD_SUB1", "應依座標檔名自動切換為 SMD_SUB1"
        active_refs = [r["ref"] for r in win.recipe["coords"]["rows"]]
        assert active_refs == ["C100", "C101", "U2100"], f"啟用 NC 過濾後應濾掉 C9999，實得 {active_refs}"
        assert len(win.recipe["coords"]["raw_rows"]) == 4
        u2100_row = [r for r in win.recipe["coords"]["rows"] if r["ref"] == "U2100"][0]
        assert u2100_row["need_pin1"] is True and u2100_row["pin1_pn"] == "2501250302"

        # 關閉 NC 過濾時應還原全部 4 顆並標記 C9999 is_nc=True
        win.ck_smd_filter_nc.setChecked(False)
        assert len(win.recipe["coords"]["rows"]) == 4
        c9999_row = [r for r in win.recipe["coords"]["rows"] if r["ref"] == "C9999"][0]
        assert c9999_row["is_nc"] is True
        win.ck_smd_filter_nc.setChecked(True)
        assert len(win.recipe["coords"]["rows"]) == 3

        # 驗證「標準件（程式內）」清單對必設 PIN1 之警示與已設 PIN1 之綠色勾選
        dummy_tpl = np.full((32, 32, 3), 180, np.uint8)
        win.golden = {
            "unit": np.full((120, 120, 3), 200, np.uint8),
            "ppm": 10.0, "ppm_x": 10.0, "ppm_y": 10.0,
            "refs": {"C100": [dummy_tpl], "U2100": [dummy_tpl]},
            "ref_feats": {"C100": [[]], "U2100": [[]]},
            "features": {},
            "meta": {"unit": 1, "ppm": 10.0},
        }
        win.fill_refs()
        row_map = {win.tb_refs.item(r, 0).text(): (win.tb_refs.item(r, 2).text(), win.tb_refs.item(r, 3).text())
                   for r in range(win.tb_refs.rowCount())}
        assert row_map["U2100"][0] == "⚠ 必設PIN1", f"未教導特徵前應警示必設 PIN1：{row_map['U2100']}"
        assert "PN:2501250302" in row_map["U2100"][1] and "IC QFN-24" in row_map["U2100"][1]
        assert row_map["C100"][0] == "—" and "CAP 01005 1uF" in row_map["C100"][1]

        win.golden["features"]["U2100"] = [{"name": "PIN1", "rx": 0.2, "ry": 0.2, "rw": 0.2, "rh": 0.2, "thr": 0.7}]
        win.fill_refs()
        row_map2 = {win.tb_refs.item(r, 0).text(): win.tb_refs.item(r, 2).text() for r in range(win.tb_refs.rowCount())}
        assert row_map2["U2100"] == "✓ PIN1 (1)", f"教導特徵後應顯示已設 PIN1：{row_map2['U2100']}"

        # 驗證儲存並重新開啟程式後，smd_bom、面別、NC 過濾與 Pin1 標記完整保留
        win.save_recipe(save_as=False)
        prog_name = win.bd()
        win.new_recipe()
        assert win.smd_bom is None
        win.load_recipe(prog_name)
        assert win.smd_bom is not None and win.cb_smd_type.currentData() == "SMD_SUB1"
        assert [r["ref"] for r in win.recipe["coords"]["rows"]] == ["C100", "C101", "U2100"]
        assert len(win.recipe["coords"]["raw_rows"]) == 4

        # 3. 若本機存在使用者提供的 2 份真實 ASE 來源檔，一併做實檔回歸驗證
        real_xlsx = "/home/antigravity/upload/fb3fd2a3-afcf-4380-9685-a75e06ecbf29/AAH@A358670008-0_SMD_Import_(Security_C).xlsx"
        real_txt = "/home/antigravity/upload/fb3fd2a3-afcf-4380-9685-a75e06ecbf29/SMD_SUB1_AAH@A358670008-0_(Security_C).txt"
        if os.path.isfile(real_xlsx) and os.path.isfile(real_txt):
            win.new_recipe()
            win.load_smd_bom(real_xlsx)
            win.load_coords(real_txt)
            assert win.smd_bom["smd_types"] == ["SMD_SUB1", "SMD_SUB2"]
            assert len(win.smd_bom["by_type"]["SMD_SUB1"]) == 110
            assert len(win.smd_bom["by_type"]["SMD_SUB2"]) == 256
            assert win.cb_smd_type.currentData() == "SMD_SUB1"
            assert len(win.recipe["coords"]["raw_rows"]) == 119
            assert len(win.recipe["coords"]["rows"]) == 110
            pin1_cnt = sum(1 for r in win.recipe["coords"]["rows"] if r.get("need_pin1"))
            assert pin1_cnt == 22, f"實檔 SMD_SUB1 Pin1 必檢應為 22 顆，實得 {pin1_cnt}"
            nc_real = sorted(
                {r["ref"] for r in win.recipe["coords"]["raw_rows"]}
                - {r["ref"] for r in win.recipe["coords"]["rows"]}
            )
            assert nc_real == ["C1513", "C1514", "C1811", "C1812", "C3319", "L1609", "R1810", "R2910", "R2911"], nc_real
            shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
            if shot_dir:
                os.makedirs(shot_dir, exist_ok=True)
                win.prog_tabs.setCurrentIndex(0)
                win.prog_tabs.widget(0).verticalScrollBar().setValue(0)
                app.processEvents()
                win.grab().save(os.path.join(shot_dir, "v9_real_smd_bom_step1.png"))

        win.close()
        print("[PASS] 真實 ASE SMD BOM（過時 dimension 修復）＋單顆座標檔交叉過濾 NC 與 Pin1 必檢標記全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_breathing_first_unit_localize_then_box_then_array():
    """驗證無需先拉比例尺：匯入大圖＋座標檔即自動跳出首顆呼吸框 → 拖曳對角 2 顆自動解算方向與 Pixel → 框選首顆大小（鎖定元件不跑位）→ 展開陣列。"""
    import math
    tmp = tempfile.mkdtemp(prefix="pin1_breath_first_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "local_config.json")
        root = os.path.join(tmp, "shared")
        os.makedirs(root, exist_ok=True)

        # 真實幾何參數：刻意帶入微小 X/Y 異向比例與 X 翻轉，驗證 2 點呼吸拖曳即可自動解出
        true_px, true_py = 12.0, 12.2  # px/mm
        uw_mm, uh_mm = 26.0, 10.0
        px_mm, py_mm = 28.0, 12.0
        uw_px, uh_px = uw_mm * true_px, uh_mm * true_py
        ppx_px, ppy_px = px_mm * true_px, py_mm * true_py

        # 2 列 × 3 欄整板圖（約 1200 × 450 px），首顆 Unit #1 放在右下角 (row=1, col=2)
        img = np.full((460, 1200, 3), 235, np.uint8)
        x0_board, y0_board = 90.0, 80.0
        unit_rects = {}
        for r_i in range(2):
            for c_i in range(3):
                ux = x0_board + c_i * ppx_px
                uy = y0_board + r_i * ppy_px
                unit_rects[(r_i, c_i)] = (ux, uy, uw_px, uh_px)
                cv2.rectangle(img, (int(round(ux)), int(round(uy))),
                              (int(round(ux + uw_px)), int(round(uy + uh_px))), (70, 130, 80), 2)

        # 單顆內 4 顆元件（單位 um，真實貼裝在 Unit #1 內相對於外框中心偏移 +0.8mm, -0.4mm，且 X 翻轉）
        # 使用真實首顆 Unit #1 = (row=1, col=2)
        u1 = unit_rects[(1, 2)]
        true_cfg = {"rot90": False, "flip_x": True, "flip_y": False, "off_x": 0.8, "off_y": -0.4, "origin": "center"}
        comps_um = [
            ("C1", -10000.0, -3200.0),
            ("U1", 9500.0, 3000.0),
            ("R1", -8000.0, 2500.0),
            ("L1", 6000.0, -2400.0),
        ]
        true_fov_pts = {}
        for ref, xum, yum in comps_um:
            fx, fy = fpc.comp_center_px(u1, xum * 0.001, yum * 0.001, true_px, true_py, true_cfg)
            true_fov_pts[ref] = (fx, fy)
            cv2.rectangle(img, (int(round(fx - 10)), int(round(fy - 7))),
                          (int(round(fx + 10)), int(round(fy + 7))), (40, 60, 180), -1)

        img_p = os.path.join(tmp, "board.png")
        cv2.imwrite(img_p, img)
        crd_p = os.path.join(tmp, "unit_coords.txt")
        with open(crd_p, "w", encoding="utf-8-sig") as f:
            f.write("REFDES\tSYM_CENTER_X\tSYM_CENTER_Y\tSYM_ROTATE\n")
            f.write("====\t====\t====\t====\n")
            for ref, xum, yum in comps_um:
                f.write(f"{ref}\t{xum}\t{yum}\t0\n")

        app = QApplication.instance() or QApplication([])
        win = fpc.Main()
        win.ed_root.setText(root)
        win.switch_mode("program")
        win.prog_tabs.setCurrentIndex(0)
        win.ed_device.setText("BREATH1")
        win.ed_bd.setText("BD1")

        # 情境 A：先載入大圖 → 再匯入座標檔（完全不拉比例尺、不先框首顆）→ 應自動啟動首顆浮動呼吸框！
        win.load_image(img_p)
        assert win.ppm_x is None and not win.measures
        win.load_coords(crd_p)
        assert win.ppm_is_preview is True, "尚未定位 2 顆前應處於預估浮動比例尺狀態"
        assert win.view.teach_mode == "select" and win.view.teach_scope == "unit", "匯入座標後應自動啟動首顆浮動呼吸模式"
        assert len(win.view.teach_comp_items) == 4

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            win.prog_tabs.widget(0).verticalScrollBar().setValue(0)
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v10_breathing_auto.png"))

        # 拖曳第 1 顆 (C1) 到實測位置 → C1 應立刻跟上，且呼吸模式維持開啟以便直接拉第 2 顆
        win.on_teach_dropped("C1", *true_fov_pts["C1"])
        assert len(win.teach_anchors) == 1
        assert win.ppm_is_preview is True
        assert win.view.teach_mode == "select" and win.view.teach_scope == "unit"
        px_after_1 = dict((r, (cx, cy)) for r, cx, cy, _, _ in win.comp_px_list(win._active_teach_unit_rect(allow_preview=True)))
        assert math.hypot(px_after_1["C1"][0] - true_fov_pts["C1"][0], px_after_1["C1"][1] - true_fov_pts["C1"][1]) < 0.5

        # 拖曳對角第 2 顆 (U1) 到實測位置 → 自動解算方向 (flip_x=True) 與真實 Pixel (12.0, 12.2)，其餘未教導元件 R1/L1 全數貼齊！
        win.on_teach_dropped("U1", *true_fov_pts["U1"])
        assert win.ppm_is_preview is False, "拉滿 2 顆對角元件後應自動解算真實 Pixel 並離開預估模式"
        assert abs(win.ppm_x - true_px) < 0.05, f"ppm_x 應解算為 {true_px}，實得 {win.ppm_x}"
        assert abs(win.ppm_y - true_py) < 0.05, f"ppm_y 應解算為 {true_py}，實得 {win.ppm_y}"
        assert win.ck_fx.isChecked() is True and win.ck_fy.isChecked() is False and win.ck_r90.isChecked() is False
        px_after_2 = dict((r, (cx, cy)) for r, cx, cy, _, _ in win.comp_px_list(win._active_teach_unit_rect(allow_preview=True)))
        for ref in ("C1", "U1", "R1", "L1"):
            err = math.hypot(px_after_2[ref][0] - true_fov_pts[ref][0], px_after_2[ref][1] - true_fov_pts[ref][1])
            assert err < 0.5, f"2 點定位後未教導元件 {ref} 應貼齊實測位置，偏差={err:.2f} px"

        # 步驟 2B：定位完再「框選首顆大小（單片外框）」→ 精準換算 26 × 10 mm，且所有元件像素位置完全鎖定不跑位！
        win.start_fb_define_first_unit()
        assert win.view.pick_mode is True and win.view.pick_target == "unit_fov"
        win.on_box_picked(u1[0], u1[1], u1[0] + u1[2], u1[1] + u1[3])
        assert abs(win.sp_uw.value() - uw_mm) < 0.1, f"單片寬應為 {uw_mm}，實得 {win.sp_uw.value()}"
        assert abs(win.sp_uh.value() - uh_mm) < 0.1, f"單片高應為 {uh_mm}，實得 {win.sp_uh.value()}"
        px_after_box = dict((r, (cx, cy)) for r, cx, cy, _, _ in win.comp_px_list(win._active_teach_unit_rect(allow_preview=False)))
        for ref in ("C1", "U1", "R1", "L1"):
            err = math.hypot(px_after_box[ref][0] - true_fov_pts[ref][0], px_after_box[ref][1] - true_fov_pts[ref][1])
            assert err < 0.5, f"框選首顆大小後元件 {ref} 不可跑位，偏差={err:.2f} px"

        # 步驟 3：接著直接做單顆 Pitch 展開陣列（2 列 × 3 欄）
        win.sp_rows.setValue(2)
        win.sp_blocks.setValue(1)
        win.sp_cols.setValue(3)
        win.sp_ref_unit.setValue(1)
        adj = unit_rects[(0, 1)]  # 左上相鄰顆，同時差 1 欄 Pitch X 與 1 列 Pitch Y
        win.start_pick_adjacent_pitch()
        win.on_box_picked(adj[0], adj[1], adj[0] + adj[2], adj[1] + adj[3])
        assert win.geo is not None
        assert abs(win.sp_pitch_x.value() - px_mm) < 0.15
        assert abs(win.sp_pitch_y.value() - py_mm) < 0.15

        # 驗證小板／大板對位表列均具備每列專屬「框對位點」按鈕（緊貼搜尋框「未框」旁），點第 2 列自動切換並啟動框選
        win.align_add_mark("unit")
        tb_u = win.align_ui["unit"]["tb"]
        assert tb_u.columnCount() == 7 and tb_u.rowCount() == 2
        assert tb_u.horizontalHeaderItem(3).text() == "搜尋框" and tb_u.horizontalHeaderItem(4).text() == "框對位點"
        assert tb_u.cellWidget(1, 4) is not None
        win.start_align_pick_row("unit", 1, "mark")
        assert win.align_cur_idx["unit"] == 1 and win.view.pick_mode is True and win.view.pick_target == "unit_mark"
        win.view.pick_mode = False
        tb_p = win.align_ui["panel"]["tb"]
        assert tb_p.columnCount() == 6 and tb_p.horizontalHeaderItem(2).text() == "搜尋框" and tb_p.horizontalHeaderItem(3).text() == "框對位點"

        if shot_dir:
            sc = win.prog_tabs.widget(0)
            sc.verticalScrollBar().setValue(0)
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v11_step1_breath_below_coord.png"))
            sc.verticalScrollBar().setValue(370)
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v11_step1_unit_mark_rowbtn.png"))

        # 儲存與重載驗證（全程未手動拉比例尺，仍完整保存 Teach-in 解算之 ppm_x/ppm_y）
        win.save_recipe(save_as=False)
        saved_name = win.bd()
        win.new_recipe()
        win.load_recipe(saved_name)
        assert win.ppm_is_preview is False
        assert abs(win.ppm_x - true_px) < 0.05 and abs(win.ppm_y - true_py) < 0.05
        assert abs(win.sp_uw.value() - uw_mm) < 0.1 and abs(win.sp_uh.value() - uh_mm) < 0.1

        # 情境 B：反向順序（先匯入座標檔 → 再載入大圖）同樣應在載入大圖瞬間自動啟動首顆浮動呼吸框！
        win.new_recipe()
        win.load_coords(crd_p)
        win.load_image(img_p)
        assert win.view.teach_mode == "select" and win.view.teach_scope == "unit"
        assert win.ppm_is_preview is True

        win.close()
        print("[PASS] 匯入即出首顆呼吸框 → 2點拖曳自動解算方向與Pixel → 框首顆大小鎖定不跑位 → Pitch展開陣列 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_fullboard_array_sync_and_bfs_unit_fiducials():
    """重現並驗證修正：1) 手動對角定位後小板金點與單顆元件自動重鎖零漂移；2) 全板小板金點 BFS 逐片對位克服累計 Pitch 誤差抓滿 8/8 片；3) 全板陣列同步展開單顆元件疊圖。"""
    import math
    tmp = tempfile.mkdtemp(prefix="pin1_bfs_fid_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "local_config.json")
        root = os.path.join(tmp, "shared")
        os.makedirs(root, exist_ok=True)

        # 4 列 × 2 欄 = 8 片，每往上一列累積真實 Pitch 漂移 +10 px（最遠列累計 +30 px，大於單一搜尋框半徑）
        ppm = 10.0
        uw_mm, uh_mm = 16.0, 10.0
        px_mm, py_mm = 18.0, 12.0
        uw_px, uh_px = uw_mm * ppm, uh_mm * ppm
        ppx_px, ppy_px = px_mm * ppm, py_mm * ppm

        img = np.full((620, 560, 3), 20, np.uint8)
        base_x0, base_y0 = 80.0, 70.0
        true_rects = {}
        true_mark_centers = {}
        # 每片都畫清楚的倒 T（⊥）金色小板金點 + 2 顆白色 SMT 元件
        for r in range(4):
            # 從最底列 r=3 (Unit #1) 往上 r=2,1,0 每列累積漂移 dx=+4, dy=-10 px
            steps_up = 3 - r
            drift_x = steps_up * 4.0
            drift_y = -steps_up * 10.0
            for c in range(2):
                ux = base_x0 + c * ppx_px + drift_x
                uy = base_y0 + r * ppy_px + drift_y
                true_rects[(r, c)] = (ux, uy, uw_px, uh_px)
                cv2.rectangle(img, (int(ux), int(uy)), (int(ux + uw_px), int(uy + uh_px)), (40, 75, 45), 1)
                # 畫金色 ⊥ 小板金點於 (ux+28, uy+24)
                mx, my = int(round(ux + 28)), int(round(uy + 24))
                true_mark_centers[(r, c)] = (float(mx), float(my))
                cv2.rectangle(img, (mx - 2, my - 10), (mx + 2, my + 8), (0, 180, 255), -1)
                cv2.rectangle(img, (mx - 10, my + 4), (mx + 10, my + 8), (0, 180, 255), -1)
                # 畫 2 顆元件
                for cx_o, cy_o in ((55, 50), (115, 72)):
                    cv2.rectangle(img, (int(ux + cx_o - 8), int(uy + cy_o - 5)),
                                  (int(ux + cx_o + 8), int(uy + cy_o + 5)), (220, 235, 240), -1)

        img_p = os.path.join(tmp, "panel_drift.png")
        cv2.imwrite(img_p, img)
        # 座標檔單位 um（相對單片中心）
        crd_p = os.path.join(tmp, "unit_um.txt")
        with open(crd_p, "w", encoding="utf-8-sig") as f:
            f.write("REFDES\tSYM_CENTER_X\tSYM_CENTER_Y\tSYM_ROTATE\n")
            f.write("====\t====\t====\t====\n")
            f.write("C1\t-2500.0\t0.0\t0\n")     # (-2.5mm, 0mm) -> (ux+55, uy+50)
            f.write("C2\t3500.0\t-2200.0\t0\n")  # (+3.5mm, -2.2mm) -> (ux+115, uy+72)

        app = QApplication.instance() or QApplication([])
        win = fpc.Main()
        win.ed_root.setText(root)
        win.switch_mode("program")
        win.prog_tabs.setCurrentIndex(0)
        win.load_image(img_p)
        win.load_coords(crd_p)

        # 1. 先以單顆 2 點呼吸定位 Unit #1 (row=3, col=1)
        u1 = true_rects[(3, 1)]
        win.on_teach_dropped("C1", u1[0] + 55.0, u1[1] + 50.0)
        win.on_teach_dropped("C2", u1[0] + 115.0, u1[1] + 72.0)
        assert not win.ppm_is_preview and abs(win.ppm_x - ppm) < 0.1 and abs(win.ppm_y - ppm) < 0.1

        # 框首顆大小（刻意略偏左 18px，模擬實務單顆框與後續對角陣列框不一致！）
        win.start_fb_define_first_unit()
        win.on_box_picked(u1[0] - 18.0, u1[1], u1[0] - 18.0 + uw_px, u1[1] + uh_px)

        # 框小板 1 金點（實測 ⊥ 中心在 true_mark_centers[(3,1)]）並給較窄的搜尋框（半徑 24px < 30px 累計漂移）
        m1x, m1y = true_mark_centers[(3, 1)]
        win.start_align_pick_row("unit", 0, "mark")
        win.on_box_picked(m1x - 14.0, m1y - 14.0, m1x + 14.0, m1y + 14.0)
        win.start_align_pick("unit", "search")
        win.on_box_picked(m1x - 24.0, m1y - 24.0, m1x + 24.0, m1y + 24.0)

        # 2. 接著設 4 列 × 2 欄並執行「手動對角定位」（假設未含漂移之理想剛體陣列框）
        win.sp_rows.setValue(4)
        win.sp_blocks.setValue(1)
        win.sp_cols.setValue(2)
        win.sp_ref_unit.setValue(1)
        win.view.start_pick("box")
        win.on_box_picked(base_x0, base_y0, base_x0 + ppx_px + uw_px, base_y0 + 3 * ppy_px + uh_px)

        # 驗證 1：Unit #1 小板金點已由 abs_mark_rect 自動重鎖至新陣列 Unit #1，絕對沒有先前 18px 跳位！
        u1_geo = win.unit_rect_by_no(1)
        cfg0 = win._align_cfg("unit", 0)
        locked_cx = u1_geo[0] + cfg0["ref_center"][0]
        locked_cy = u1_geo[1] + cfg0["ref_center"][1]
        assert math.hypot(locked_cx - m1x, locked_cy - m1y) < 0.5, f"Unit #1 小板金點應鎖死在原金點，偏差=({locked_cx-m1x:.1f},{locked_cy-m1y:.1f})"

        # 驗證 2：BFS 逐片自動對位應克服最遠列累計 30px 漂移，抓滿全部 8/8 片！
        assert len(win.unit_align_offsets) == 8
        passed_u = sum(1 for v in win.unit_align_offsets.values() if v["ok"])
        assert passed_u == 8, f"BFS 逐片小板對位應通過 8/8 片，實得 {passed_u}/8：{win.unit_align_offsets}"

        # 驗證 3：最遠片 (row=0, col=0) 展開後的單顆元件應緊貼真實漂移後的元件中心（誤差 < 1.5 px）
        u_far_no = win.numbering[(0, 0)]
        u_far_geo = win.geo.unit_rect(0, 0)
        u_far_off = win.unit_align_offsets[u_far_no]
        snapped_rect = (u_far_geo[0] + u_far_off["dx"], u_far_geo[1] + u_far_off["dy"], u_far_geo[2], u_far_geo[3])
        c_list = dict((rf, (cx, cy)) for rf, cx, cy, _, _ in win.comp_px_list(snapped_rect))
        far_true = true_rects[(0, 0)]
        err_c1 = math.hypot(c_list["C1"][0] - (far_true[0] + 55.0), c_list["C1"][1] - (far_true[1] + 50.0))
        err_c2 = math.hypot(c_list["C2"][0] - (far_true[0] + 115.0), c_list["C2"][1] - (far_true[1] + 72.0))
        assert err_c1 < 1.5 and err_c2 < 1.5, f"最遠片單顆展開元件應對齊真實位置，偏差 C1={err_c1:.2f}px, C2={err_c2:.2f}px"

        # 驗證 4：框選 Block 按鈕在未全部完成前反灰鎖定防誤按，完成後恢復可按，再按一律重頭從 Block 1 開始（右鍵取消也會解鎖）
        win.sp_blocks.setValue(3)
        assert win.btn_pick_block.isEnabled() is True
        win.start_pick_block_anchor()
        assert win.btn_pick_block.isEnabled() is False and len(win.recipe["panel"]["block_anchors"]) == 0
        win.on_box_picked(100, 300, 120, 320)  # Block 1/3
        assert len(win.recipe["panel"]["block_anchors"]) == 1 and win.btn_pick_block.isEnabled() is False
        win.on_box_picked(250, 300, 270, 320)  # Block 2/3
        assert len(win.recipe["panel"]["block_anchors"]) == 2 and win.btn_pick_block.isEnabled() is False
        # 右鍵取消會解鎖按鈕，再按仍重頭清空從 Block 1 開始
        win.view.pickCancelled.emit()
        assert win.btn_pick_block.isEnabled() is True
        win.start_pick_block_anchor()
        assert len(win.recipe["panel"]["block_anchors"]) == 0 and win.btn_pick_block.isEnabled() is False
        win.on_box_picked(100, 300, 120, 320)  # Block 1/3
        win.on_box_picked(250, 300, 270, 320)  # Block 2/3
        win.on_box_picked(400, 300, 420, 320)  # Block 3/3 完成！
        assert len(win.recipe["panel"]["block_anchors"]) == 3 and win.btn_pick_block.isEnabled() is True

        # 驗證 5：全域滑鼠滾輪鎖定（下拉選單 / SpinBox / DoubleSpinBox / 內嵌輸入框皆不隨滾輪誤改，且仍可捲動外層 QScrollArea）
        from PySide6.QtCore import QPoint, QPointF, Qt as _Qt
        from PySide6.QtGui import QWheelEvent
        def _send_wheel(w, dy=120):
            ev = QWheelEvent(
                QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, dy),
                _Qt.NoButton, _Qt.NoModifier, _Qt.NoScrollPhase, False,
            )
            QApplication.sendEvent(w, ev)

        old_proc, old_unit, old_rows, old_uw, old_b0 = (
            win.cb_process.currentIndex(), win.cb_unit.currentIndex(),
            win.sp_rows.value(), win.sp_uw.value(), win._block_col_spins[0].value(),
        )
        for target_w in (
            win.cb_process, win.cb_unit, win.cb_program, win.cb_program.lineEdit(),
            win.sp_rows, win.sp_rows.lineEdit(), win.sp_uw, win._block_col_spins[0],
        ):
            _send_wheel(target_w, 120)
            _send_wheel(target_w, -120)
        assert win.cb_process.currentIndex() == old_proc, "下拉選單不可被滑鼠滾輪改變"
        assert win.cb_unit.currentIndex() == old_unit, "單位下拉不可被滑鼠滾輪改變"
        assert win.sp_rows.value() == old_rows, "SpinBox 不可被滑鼠滾輪改變"
        assert abs(win.sp_uw.value() - old_uw) < 1e-6, "DoubleSpinBox 不可被滑鼠滾輪改變"
        assert win._block_col_spins[0].value() == old_b0, "動態 Block 排數 SpinBox 不可被滑鼠滾輪改變"

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            win.view.fit_view()
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v12_fullboard_synced_expanded.png"))

        win.close()
        print("[PASS] 全板陣列同步重鎖單顆/小板金點 + BFS逐片對位克服30px累計漂移(8/8通過) + 全板元件疊圖展開 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_orange_box_center_safe_sync_and_pin1_search():
    """驗證：
    1. 在 PatchCropFloatingWindow 拖曳偏心橘框 → 精準鎖定所框中心與尺寸（ref_offset_mm 持久化，重開視窗不再跳回原 CAD 中心）
    2. 同步範圍改依 SMD 料件規格／封裝（CAP_01005 與 CAP_0201 不互相覆蓋），預設「僅此位號」
    3. 移除多餘的「① 框選代料範圍（青框）」，改為 PIN1 紅框 + PIN1 專屬搜尋框（紫虛線）
    4. PIN1 專屬搜尋框（search_rect）可正確在指定範圍內找到位移 > 6px 的 PIN1，並於轉向 180°（PIN1 落在搜尋框外）判定 NG
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_obox_pin1_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        # 1. 純演算法驗證：extract_smd_package_key 區分 01005 / 0201 / 0402 / IC
        assert fpc.extract_smd_package_key("CAP_01005_100NF_6.3V_X5R") == "CAP_01005"
        assert fpc.extract_smd_package_key("CAP_0201_1UF_10V_X5R") == "CAP_0201"
        assert fpc.extract_smd_package_key("CAP_0402_10UF_6.3V") == "CAP_0402"
        assert fpc.extract_smd_package_key("IC_LDO_6P_XWLCSP_1.2V") == "IC_LDO_6P_XWLCSP_1.2V"

        # 2. 純演算法驗證：check_ref_features 專屬 PIN1 search_rect（容許紫框內 +10px 位移，拒絕框外 180° 轉向）
        base_patch = np.full((60, 60, 3), 50, dtype=np.uint8)
        cv2.circle(base_patch, (14, 14), 4, (240, 240, 240), -1)  # PIN1 在左上角 (14,14)
        pin1_tpl = base_patch[8:20, 8:20].copy()

        # 位移到 (24, 14)（+10px，超過預設 ±6px，但在自訂紫框 [4, 4, 34, 26] 內）
        shifted_ok = np.full((60, 60, 3), 50, dtype=np.uint8)
        cv2.circle(shifted_ok, (24, 14), 4, (240, 240, 240), -1)

        # 預設 ±6px 會找不到 (NG)，但帶自訂 PIN1 搜尋框 [4, 4, 34, 26] 會 PASS！
        ok_default, _ = fpc.check_ref_features(shifted_ok, [{"name": "PIN1", "rect": [8, 8, 20, 20], "min_score": 0.70, "tpl": pin1_tpl}])
        ok_custom, det_custom = fpc.check_ref_features(shifted_ok, [{
            "name": "PIN1", "rect": [8, 8, 20, 20], "search_rect": [4, 4, 34, 26], "min_score": 0.70, "tpl": pin1_tpl,
        }])
        assert not ok_default, "位移 +10px 應超出預設 ±6px 範圍"
        assert ok_custom and det_custom[0]["score"] >= 0.85, f"自訂 PIN1 搜尋框內位移 +10px 應 PASS，實得 {det_custom}"

        # 元件 180° 反向（PIN1 跑到右下角 (46, 46)，落在紫框外）→ 必判 NG！
        rotated_ng = np.full((60, 60, 3), 50, dtype=np.uint8)
        cv2.circle(rotated_ng, (46, 46), 4, (240, 240, 240), -1)
        ok_rot, det_rot = fpc.check_ref_features(rotated_ng, [{
            "name": "PIN1", "rect": [8, 8, 20, 20], "search_rect": [4, 4, 34, 26], "min_score": 0.70, "tpl": pin1_tpl,
        }])
        assert not ok_rot, f"PIN1 落在自訂搜尋框外應判 NG，實得 {det_rot}"

        # 3. GUI 整合驗證：偏心拖曳橘框不跑位 + 安全同封裝同步 + 無多餘青框鈕 + PIN1 紫框持久化
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        img = np.full((520, 620, 3), 215, dtype=np.uint8)
        # 在 Unit (60,60,400,320) 內畫 4 顆電容（C01/C02 為 CAP_01005，C03/C04 為 CAP_0201），其中 C01 刻意偏右下 (+14,+10)px 模擬偏移元件
        cv2.rectangle(img, (60, 60), (460, 380), (170, 175, 180), 2)
        # C01 真實圖案故意偏移到 (160+14, 160+10) = (174, 170)（偏心亮紅特徵塊，便於驗證裁切中心是否精準）
        cv2.rectangle(img, (158, 158), (190, 182), (40, 60, 220), -1)
        cv2.circle(img, (164, 164), 3, (250, 250, 250), -1)  # PIN1 白點
        cv2.rectangle(img, (245, 150), (275, 170), (60, 140, 60), -1)   # C02 (CAP_01005)
        cv2.rectangle(img, (140, 240), (180, 280), (160, 120, 40), -1)  # C03 (CAP_0201)
        cv2.rectangle(img, (240, 240), (280, 280), (120, 80, 160), -1)  # C04 (CAP_0201)
        img_path = os.path.join(tmp, "board.png")
        fpc.imwrite_any(img_path, img)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_OBOX")
        win.ed_bd.setText("BD99")
        win.load_image(img_path)
        win.ppm = win.ppm_x = win.ppm_y = 20.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(1)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(20.0)
        win.sp_uh.setValue(16.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentIndex(2)  # 左上 lt
        win.recipe["coords"]["rows"] = [
            {"ref": "C01", "x": 5.0, "y": 5.0, "smd_spec": "CAP_01005_100NF_6.3V_X5R"},
            {"ref": "C02", "x": 10.0, "y": 5.0, "smd_spec": "CAP_01005_220NF_6.3V_X5R"},
            {"ref": "C03", "x": 5.0, "y": 10.0, "smd_spec": "CAP_0201_1UF_10V_X5R"},
            {"ref": "C04", "x": 10.0, "y": 10.0, "smd_spec": "CAP_0201_1UF_10V_X5R"},
        ]
        win.recipe["crop_mm"] = {"C": 1.2, "C03": 2.0, "C04": 2.0, "DEFAULT": 1.2}
        win.ed_crop.setText(fpc.format_crop_mm_table(win.recipe["crop_mm"]))
        win.box = (60.0, 60.0, 400.0, 320.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.ck_auto_blob_snap.setChecked(False)
        win.build_golden()
        win.save_recipe(save_as=False)

        # 檢查 UI 結構：多餘的「① 框選代料範圍（青框）」已移除，且存在「PIN1 搜尋框（紫虛線）」與安全「同步範圍」下拉
        assert not hasattr(win.crop_win, "btn_role_alt"), "多餘的框選代料範圍（青框）按鈕應已移除"
        assert hasattr(win.crop_win, "btn_role_feat_search"), "應提供 PIN1 專屬搜尋框（紫虛線）按鈕"
        assert hasattr(win.crop_win, "cb_sync_scope"), "同步群組應改為安全的規格／封裝下拉選單"

        # 開啟 C01 的橘框／代料視窗
        win._open_alt_window_for_ref("C01", 1)
        cw_win = win.crop_win
        assert cw_win.isVisible() and cw_win._mode == "alt"

        # 驗證同步範圍下拉選單：預設「僅此位號」，同封裝選項只含 CAP_01005 (C01, C02)，絕不含 CAP_0201 (C03, C04)
        assert cw_win.cb_sync_scope.currentData() == ["C01"], "預設同步範圍應為僅此位號"
        pkg_idx = -1
        for i in range(cw_win.cb_sync_scope.count()):
            if "CAP_01005" in cw_win.cb_sync_scope.itemText(i):
                pkg_idx = i
                break
        assert pkg_idx > 0, "應自動辨識出 CAP_01005 同封裝群組"
        assert set(cw_win.cb_sync_scope.itemData(pkg_idx)) == {"C01", "C02"}, "同封裝 CAP_01005 不可包含 CAP_0201 元件"

        # 偏心框選：畫布中心對應 (160,160)，實際元件在 (174,170) → 在 ctx_img 中偏 (+14, +10)
        ch, cw = cw_win._patch_bgr.shape[:2]
        tx0, ty0 = int(round(cw / 2.0 + 14 - 16)), int(round(ch / 2.0 + 10 - 12))
        tx1, ty1 = tx0 + 32, ty0 + 24
        cw_win._on_rect_selected(tx0, ty0, tx1, ty1)
        assert cw_win._orange_rect == (tx0, ty0, tx1, ty1), "拖曳完橘框應立即精準鎖定所框範圍，不可跑位"
        assert abs(cw_win._orange_center_offset_px[0] - 14.0) <= 1.0
        assert abs(cw_win._orange_center_offset_px[1] - 10.0) <= 1.0

        # 選「同封裝 CAP_01005」並套用
        cw_win.cb_sync_scope.setCurrentIndex(pkg_idx)
        cw_win._commit_orange_box()
        assert not cw_win.isVisible()

        # 驗證 C01 與 C02 尺寸同步更新為 1.6×1.2 mm，而 C03/C04 (CAP_0201) 完整保持 2.0×2.0 mm！
        assert fpc.crop_size_xy_mm("C01", win.recipe["crop_mm"]) == (1.6, 1.2)
        assert fpc.crop_size_xy_mm("C02", win.recipe["crop_mm"]) == (1.6, 1.2)
        assert fpc.crop_size_xy_mm("C03", win.recipe["crop_mm"]) == (2.0, 2.0), "CAP_0201 元件不可被 CAP_01005 同步覆蓋！"
        assert fpc.crop_size_xy_mm("C04", win.recipe["crop_mm"]) == (2.0, 2.0), "CAP_0201 元件不可被 CAP_01005 同步覆蓋！"

        # 驗證 C01 的中心偏移確實保存於 ref_offset_mm 且主料 main.png 中心就是剛框的紅塊（B<80, R>180）
        off_c01 = win.recipe["coords"]["ref_offset_mm"]["C01"]
        assert abs(off_c01[0] - 0.7) < 0.08 and abs(off_c01[1] - 0.5) < 0.08, f"C01 偏心位移未正確保存：{off_c01}"
        assert "C02" not in win.recipe["coords"]["ref_offset_mm"], "群組同步尺寸不可盲目位移其他位號中心"
        main_c01 = win.golden["refs"]["C01"][0]
        mh, mw = main_c01.shape[:2]
        center_bgr = main_c01[mh // 2, mw // 2]
        assert int(center_bgr[2]) > 180 and int(center_bgr[0]) < 80, f"重建後主料中心應精準落在所框紅塊上，實得 BGR={center_bgr}"

        # 驗證重新開啟代料視窗時，視窗中心已對準新橘框位置（offset ~ 0），不再跳回舊點！
        win._open_alt_window_for_ref("C01", 1)
        assert abs(cw_win._orange_center_offset_px[0]) <= 1.0 and abs(cw_win._orange_center_offset_px[1]) <= 1.0
        # 驗證代料 PIN1 紅框 + PIN1 紫虛線搜尋框一起建立並持久化
        ox0, oy0, ox1, oy1 = cw_win._orange_rect
        cw_win._set_drag_role("feature")
        cw_win._on_alt_feat_selected(ox0 + 2, oy0 + 2, ox0 + 10, oy0 + 10)
        cw_win._set_drag_role("feat_search")
        cw_win._on_alt_feat_search_selected(ox0, oy0, ox0 + 18, oy0 + 16)
        # 驗證 Windows 安全毫秒時間戳記（絕不使用會讓 Windows UCRT 崩潰的 time.strftime('%f')）
        ts_val = fpc.now_ms_stamp()
        assert len(ts_val) == 17 and ts_val.isdigit(), f"now_ms_stamp 格式異常：{ts_val}"
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "first_piece_compare.py"), "r", encoding="utf-8") as _sf:
            _src = _sf.read()
        assert 'time.strftime("%Y%m%d%H%M%S%f")' not in _src and "time.strftime('%Y%m%d%H%M%S%f')" not in _src, "不可使用 Windows 不支援的 time.strftime %f"

        # 驗證代料視窗未填料號時顯示清楚紅框錯誤提示
        cw_win.ed_partno.setText("")
        cw_win._on_confirm()
        assert cw_win.isVisible() and cw_win.lb_err.isVisible() and "代料料號" in cw_win.lb_err.text()

        cw_win.ed_partno.setText("ALT-C01-PIN1SR")
        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            cw_win.canvas.set_feat_rect(cw_win._alt_feat_rect)
            cw_win.canvas.set_feat_search_rect(cw_win._alt_feat_search_rect)
            app.processEvents()
            cw_win.grab().save(os.path.join(shot_dir, "v13_crop_alt_pin1_search.png"))
        cw_win._on_confirm()
        assert not cw_win.isVisible()
        alt_f = win.golden["ref_feats"]["C01"][1][0]
        assert alt_f.get("search_rect") == [0, 0, 18, 16], f"代料 PIN1 專屬搜尋框未正確保存：{alt_f}"

        # 驗證主料標準件特徵點模式（open_for_feature）也支援 PIN1 專屬搜尋框且無重複參數列
        row_c01 = next(r for r in range(win.tb_refs.rowCount()) if win.tb_refs.item(r, 0).text() == "C01")
        win.tb_refs.selectRow(row_c01)
        win.open_feature_editor()
        assert cw_win.isVisible() and not cw_win.row_feat.isVisible(), "主料特徵點視窗不應重複顯示兩列特徵名稱"
        cw_win._on_alt_feat_selected(2, 2, 10, 10)
        cw_win._on_alt_feat_search_selected(0, 0, 18, 16)
        if shot_dir:
            cw_win.canvas.set_feat_rect(cw_win._alt_feat_rect)
            cw_win.canvas.set_feat_search_rect(cw_win._alt_feat_search_rect)
            app.processEvents()
            cw_win.grab().save(os.path.join(shot_dir, "v13_crop_feat_pin1_search.png"))
        cw_win._on_confirm()
        assert not cw_win.isVisible(), "加入主料特徵點／PIN1 後視窗應關閉"
        win.load_golden(silent=True)
        assert win.golden["features"]["C01"][0].get("search_rect") == [0, 0, 18, 16], "主料 PIN1 專屬搜尋框未正確持久化"

        win.close()
        print("[PASS] 偏心橘框不跑位 + SMD規格/封裝安全同步(不覆蓋異尺寸) + 移除冗餘青框 + PIN1專屬搜尋框(紫虛線) + Windows安全時間戳記 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_edge_main_crop_rotation_adapt_and_exact_spec_sync():
    """驗證：
    1. 靠邊元件（如 C1502 位於 Unit 最左邊界 x=0）調整橘框後，主料 main.png 直接由完整大圖 self.img 重建，與右側預覽 100% 一致、絕不被 unit.png 邊界裁掉一半或補黑邊；整板比對亦不裁邊。
    2. 自適應旋轉角：選取 0° 垂直料（0.40×0.85 mm）進行群組覆蓋時，90°／270° 同品名元件自動互換為 0.85×0.40 mm、180° 維持 0.40×0.85 mm、45° 計算旋轉外接框；反向由 90° 回推 0° 亦完全對稱。
    3. 「完全相同品名」群組性覆蓋：精準只更新完全相同 SMD 品名（CAP_0201_2P_6.3V_1uF_20%_T=0.3_X5R），絕不覆蓋同封裝但不同品名（如 2.2uF）的元件，且縮圖維持顯示目前選取位號。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_rot_edge_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        # 1. 純演算法驗證：adapt_box_size_for_rotation
        assert fpc.adapt_box_size_for_rotation(0.40, 0.85, 0.0, 0.0) == (0.40, 0.85)
        assert fpc.adapt_box_size_for_rotation(0.40, 0.85, 0.0, 90.0) == (0.85, 0.40)
        assert fpc.adapt_box_size_for_rotation(0.40, 0.85, 0.0, 180.0) == (0.40, 0.85)
        assert fpc.adapt_box_size_for_rotation(0.40, 0.85, 0.0, 270.0) == (0.85, 0.40)
        assert fpc.adapt_box_size_for_rotation(0.85, 0.40, 90.0, 0.0) == (0.40, 0.85)
        w45, h45 = fpc.adapt_box_size_for_rotation(0.40, 0.80, 0.0, 45.0)
        expected_45 = round((0.40 + 0.80) * fpc.math.cos(fpc.math.radians(45.0)), 3)
        assert abs(w45 - expected_45) < 1e-3 and abs(h45 - expected_45) < 1e-3

        # 2. 建立含靠左邊界元件 C1502（0° 垂直）與不同旋轉角同品名元件 C1500(90°)/C1503(270°)/C1769(180°) + 異品名同封裝 C1040 的測試圖
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        img = np.full((460, 560, 3), 180, dtype=np.uint8)
        # Unit 框在 (100, 80, 360, 280)，ppm=40 (9.0 × 7.0 mm)
        # C1502 位在 Unit 最左邊界 x=0.05 mm → 全圖中心 cx = 102 px，寬 0.40mm=16px → 左半邊落在 x=94..100（超出 unit.png 左邊界！）
        cv2.rectangle(img, (92, 160), (112, 200), (80, 190, 90), -1)   # C1502 綠色本體（跨越 x=100 邊界）
        cv2.rectangle(img, (92, 160), (112, 168), (240, 240, 245), -1) # 上焊點
        cv2.rectangle(img, (92, 192), (112, 200), (240, 240, 245), -1) # 下焊點
        # C1500 (90° 橫向) 在 (220, 180)
        cv2.rectangle(img, (200, 170), (240, 190), (80, 190, 90), -1)
        cv2.rectangle(img, (200, 170), (208, 190), (240, 240, 245), -1)
        cv2.rectangle(img, (232, 170), (240, 190), (240, 240, 245), -1)
        # C1503 (270° 橫向) 在 (320, 180)
        cv2.rectangle(img, (300, 170), (340, 190), (80, 190, 90), -1)
        cv2.rectangle(img, (300, 170), (308, 190), (240, 240, 245), -1)
        cv2.rectangle(img, (332, 170), (340, 190), (240, 240, 245), -1)
        # C1769 (180° 垂直) 在 (220, 280)
        cv2.rectangle(img, (210, 260), (230, 300), (80, 190, 90), -1)
        # C1040 (同封裝 CAP_0201 但不同品名 2.2uF) 在 (320, 280)
        cv2.rectangle(img, (308, 268), (332, 292), (200, 130, 60), -1)
        img_path = os.path.join(tmp, "edge_rot.png")
        fpc.imwrite_any(img_path, img)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_ROT")
        win.ed_bd.setText("BD02")
        win.load_image(img_path)
        win.ppm = win.ppm_x = win.ppm_y = 40.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(1)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(9.0)
        win.sp_uh.setValue(7.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentIndex(2)  # 左上 lt
        spec_1uf = "CAP_0201_2P_6.3V_1uF_20%_T=0.3_X5R"
        spec_22uf = "CAP_0201_2P_6.3V_2.2uF_20%_T=0.3_X5R"
        win.recipe["coords"]["rows"] = [
            {"ref": "C1502", "x": 0.05, "y": 2.5, "rot": 0.0, "spec": spec_1uf},
            {"ref": "C1500", "x": 3.0, "y": 2.5, "rot": 90.0, "spec": spec_1uf},
            {"ref": "C1503", "x": 5.5, "y": 2.5, "rot": 270.0, "spec": spec_1uf},
            {"ref": "C1769", "x": 3.0, "y": 5.0, "rot": 180.0, "spec": spec_1uf},
            {"ref": "C1040", "x": 5.5, "y": 5.0, "rot": 0.0, "spec": spec_22uf},
        ]
        win.recipe["crop_mm"] = {"C": 0.6, "C1040": 0.7, "*": 0.6}
        win.ed_crop.setText(fpc.format_crop_mm_table(win.recipe["crop_mm"]))
        win.box = (100.0, 80.0, 360.0, 280.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.build_golden()
        win.save_recipe(save_as=False)

        # 3. 驗證同步群組選項：「完全相同品名」精準包含 4 顆 1uF（含 0°/90°/180°/270°），不含 2.2uF (C1040)
        win._open_alt_window_for_ref("C1502", 1)
        cw = win.crop_win
        assert cw.isVisible() and "0°" in cw.lb_header.text()
        exact_idx = -1
        for i in range(cw.cb_sync_scope.count()):
            if "完全相同品名" in cw.cb_sync_scope.itemText(i):
                exact_idx = i
                break
        assert exact_idx == 1, f"應將「完全相同品名」列為第一組同步選項，實得 {[cw.cb_sync_scope.itemText(i) for i in range(cw.cb_sync_scope.count())]}"
        assert set(cw.cb_sync_scope.itemData(exact_idx)) == {"C1502", "C1500", "C1503", "C1769"}
        assert "C1040" not in cw.cb_sync_scope.itemData(exact_idx), "完全相同品名覆蓋絕不可波及不同品名 (2.2uF)"

        # 4. 在 C1502 (0° 垂直) 設定橘框 0.45×0.95 mm 並選「完全相同品名」套用
        cw.sp_ob_w.setValue(0.45)
        cw.sp_ob_h.setValue(0.95)
        cw.cb_sync_scope.setCurrentIndex(exact_idx)
        cw._commit_orange_box()
        assert not cw.isVisible()

        # 驗證各旋轉角自動適配結果！
        assert fpc.crop_size_xy_mm("C1502", win.recipe["crop_mm"]) == (0.45, 0.95), "0° 應維持 0.45×0.95"
        assert fpc.crop_size_xy_mm("C1500", win.recipe["crop_mm"]) == (0.95, 0.45), "90° 應自動互換為 0.95×0.45"
        assert fpc.crop_size_xy_mm("C1503", win.recipe["crop_mm"]) == (0.95, 0.45), "270° 應自動互換為 0.95×0.45"
        assert fpc.crop_size_xy_mm("C1769", win.recipe["crop_mm"]) == (0.45, 0.95), "180° 應維持 0.45×0.95"
        assert fpc.crop_size_xy_mm("C1040", win.recipe["crop_mm"]) == (0.7, 0.7), "異品名 C1040 不可被覆蓋"

        # 5. 驗證靠邊元件 C1502 重建後的 main.png 完全沒有被 unit.png 左邊界裁切補黑邊！
        main_1502 = win.golden["refs"]["C1502"][0]
        main_1500 = win.golden["refs"]["C1500"][0]
        assert main_1502.shape[0] > main_1502.shape[1], f"C1502 (0°) 主料應為直向，實得 {main_1502.shape}"
        assert main_1500.shape[1] > main_1500.shape[0], f"C1500 (90°) 主料應為橫向，實得 {main_1500.shape}"
        # 最左排像素必須是真實綠色元件本體（G > 140），絕不是被 unit.png 截斷補黑的 0！
        left_col_green = float(np.mean(main_1502[main_1502.shape[0] // 2, :4, 1]))
        assert left_col_green > 140.0, f"C1502 左側主料被裁切補黑了！最左欄平均綠值={left_col_green}"
        # 且與完整大圖即時裁切 100% 像素一致
        comp_map = {r_k: (cx, cy, sw, sh) for r_k, cx, cy, sw, sh in win.comp_px_list(win.unit_rect_by_no(1))}
        cx2, cy2, sw2, sh2 = comp_map["C1502"]
        expected_1502 = fpc.safe_crop(win.img, cx2, cy2, sw2, sh2)
        assert np.array_equal(main_1502, expected_1502), "主料 main.png 必須與右側大圖預覽橘框 100% 像素一致"

        # 6. 驗證整板比對對靠邊元件 C1502 與旋轉後 C1500 皆能高分通過（不因邊界裁切假性 NG）
        win.run_compare()
        res_map = {r["ref"]: r for r in win.results}
        assert res_map["C1502"]["status"] == "OK" and res_map["C1502"]["score"] >= 0.90 and res_map["C1502"]["breakdown"]["lab"] >= 0.98, f"靠邊 C1502 比對異常：{res_map['C1502']}"
        assert res_map["C1500"]["status"] == "OK" and res_map["C1500"]["score"] >= 0.90 and res_map["C1500"]["breakdown"]["lab"] >= 0.98, f"旋轉 C1500 比對異常：{res_map['C1500']}"

        # 7. 驗證反向對稱：從 C1500 (90°) 改成 1.00×0.50 mm 並以完全相同品名覆蓋 → C1502 (0°) 自動變 0.50×1.00 mm
        win.update_ref_orange_box("C1500", 1.00, 0.50, sync_refs=["C1500", "C1502", "C1503", "C1769"], reopen_win=False)
        assert fpc.crop_size_xy_mm("C1500", win.recipe["crop_mm"]) == (1.00, 0.50)
        assert fpc.crop_size_xy_mm("C1502", win.recipe["crop_mm"]) == (0.50, 1.00)
        assert fpc.crop_size_xy_mm("C1769", win.recipe["crop_mm"]) == (0.50, 1.00)

        win.close()
        print("[PASS] 靠邊主料完整重建不裁半 + 自適應旋轉角(0/90/180/270/45°) + 完全相同品名群組覆蓋 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_group_pin1_sync_blue_button_and_feature_mode():
    """驗證：
    1. 在「代料裁切 & PIN1／橘框視窗」中，框選橘框＋PIN1 紅框＋PIN1 紫虛線搜尋框，選擇「完全相同品名」群組後按藍色鈕：
       → 自動將橘框與 PIN1（含紫虛線搜尋框）依各顆旋轉角（180°→0°→90°）幾何旋轉並微幅自動吸附，一次套用至整個群組！
    2. 重複套用同名特徵（PIN1）時自動覆蓋舊同名特徵，不產生重複垃圾項目。
    3. 在「標準件 PIN1／特徵點」獨立視窗（open_for_feature）中，同樣提供「PIN1 同步範圍」下拉，可一次批次寫入全群組。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_grp_feat_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        # Unit=(80, 60, 440, 320), origin="center", ppm=40 -> 11.0 x 8.0 mm, Unit center = (300, 220)
        img = np.full((460, 620, 3), 30, dtype=np.uint8)
        # L1600 (180°, 1.2x1.5mm = 48x60px) at CAD (-3.0, +1.0) -> img (180, 180)
        # PIN1 亮綠點在右下 (+12, +14) -> (192, 194)
        cv2.rectangle(img, (156, 150), (204, 210), (45, 55, 50), -1)
        cv2.rectangle(img, (186, 188), (198, 200), (60, 235, 90), -1)

        # L1601 (0°, Δθ=-180°, 48x60px) at CAD (0.0, +1.0) -> img (300, 180)
        # 旋轉 180° 後 PIN1 亮綠點應在左上 (-12, -14) -> (288, 166)
        cv2.rectangle(img, (276, 150), (324, 210), (45, 55, 50), -1)
        cv2.rectangle(img, (282, 160), (294, 172), (60, 235, 90), -1)

        # L1606 (90°, Δθ=-90° 視覺順時針 90°, 60x48px) at CAD (+3.0, +1.0) -> img (420, 180)
        # (dx=+12, dy=+14) 視覺順時針 90° (phi=-90°) -> (-14, +12) -> 左下 (406, 192)，刻意再加 (+3, -2) 驗證自動吸附！
        cv2.rectangle(img, (390, 156), (450, 204), (45, 55, 50), -1)
        cv2.rectangle(img, (403, 184), (415, 196), (60, 235, 90), -1)

        # R01 (異品名電阻) at CAD (0.0, -2.0) -> img (300, 300)
        cv2.rectangle(img, (284, 288), (316, 312), (160, 140, 120), -1)
        img_path = os.path.join(tmp, "ind_group.png")
        fpc.imwrite_any(img_path, img)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_GRP_PIN1")
        win.ed_bd.setText("BD03")
        win.load_image(img_path)
        win.ppm = win.ppm_x = win.ppm_y = 40.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(1)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(11.0)
        win.sp_uh.setValue(8.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentIndex(0)  # 中心 center
        spec_ind = "PIND_0605_2P_0.47uH_20%_T=0.8"
        win.recipe["coords"]["rows"] = [
            {"ref": "L1600", "x": -3.0, "y": 1.0, "rot": 180.0, "spec": spec_ind, "need_pin1": True},
            {"ref": "L1601", "x": 0.0, "y": 1.0, "rot": 0.0, "spec": spec_ind, "need_pin1": True},
            {"ref": "L1606", "x": 3.0, "y": 1.0, "rot": 90.0, "spec": spec_ind, "need_pin1": True},
            {"ref": "R01", "x": 0.0, "y": -2.0, "rot": 0.0, "spec": "RES_0201_10K"},
        ]
        win.recipe["crop_mm"] = {"L": 1.2, "R": 0.8, "*": 1.0}
        win.ed_crop.setText(fpc.format_crop_mm_table(win.recipe["crop_mm"]))
        win.box = (80.0, 60.0, 440.0, 320.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.build_golden()
        win.save_recipe(save_as=False)

        # Flow 1：在「代料裁切 & PIN1／橘框視窗」框橘框 + PIN1紅框 + PIN1紫虛線，選「完全相同品名」按藍色鈕！
        win._open_alt_window_for_ref("L1600", 1)
        cw = win.crop_win
        assert cw.isVisible() and cw._mode == "alt"
        cw.sp_ob_w.setValue(1.20)
        cw.sp_ob_h.setValue(1.50)
        ox0, oy0, ox1, oy1 = cw._orange_rect
        # L1600 的亮綠點在橘框相對 (30..42, 38..50)，框選含周圍深色邊緣 (27..45, 35..53)
        cw._set_drag_role("feature")
        cw._on_alt_feat_selected(ox0 + 27, oy0 + 35, ox0 + 45, oy0 + 53)
        cw._set_drag_role("feat_search")
        cw._on_alt_feat_search_selected(ox0 + 20, oy0 + 28, ox0 + 48, oy0 + 58)
        exact_idx = next(i for i in range(cw.cb_sync_scope.count()) if "完全相同品名" in cw.cb_sync_scope.itemText(i))
        cw.cb_sync_scope.setCurrentIndex(exact_idx)

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            cw.canvas.set_feat_rect(cw._alt_feat_rect)
            cw.canvas.set_feat_search_rect(cw._alt_feat_search_rect)
            app.processEvents()
            cw.grab().save(os.path.join(shot_dir, "v14_alt_group_pin1.png"))

        cw._commit_orange_box()
        assert not cw.isVisible()

        # 重新由磁碟載入標準件，驗證 3 顆同品名電感皆完整持久化 PIN1 與旋轉後搜尋框，R01 不受影響
        win.load_golden(silent=True)
        for rf in ("L1600", "L1601", "L1606"):
            fl = win.golden["features"].get(rf, [])
            assert len(fl) == 1, f"{rf} 應已同步獲得 1 個 PIN1 特徵，實得 {len(fl)}"
            assert fl[0].get("search_rect") and len(fl[0]["search_rect"]) == 4, f"{rf} 應同步獲得旋轉後 PIN1 搜尋框"
        assert len(win.golden["features"].get("R01", [])) == 0, "不同品名 R01 不應被套用 PIN1"

        # 驗證各角度 PIN1 位置與裁切樣板內容皆精準對準該顆亮綠點！
        f0 = win.golden["features"]["L1600"][0]
        f1 = win.golden["features"]["L1601"][0]
        f6 = win.golden["features"]["L1606"][0]
        h0, w0 = win.golden["refs"]["L1600"][0].shape[:2]
        h1, w1 = win.golden["refs"]["L1601"][0].shape[:2]
        h6, w6 = win.golden["refs"]["L1606"][0].shape[:2]
        assert (f0["rect"][0] + f0["rect"][2]) / 2.0 > w0 / 2.0 and (f0["rect"][1] + f0["rect"][3]) / 2.0 > h0 / 2.0, "L1600(180°) PIN1 應在右下"
        assert (f1["rect"][0] + f1["rect"][2]) / 2.0 < w1 / 2.0 and (f1["rect"][1] + f1["rect"][3]) / 2.0 < h1 / 2.0, f"L1601(0°) PIN1 應旋轉至左上，實得 {f1['rect']}"
        assert (f6["rect"][0] + f6["rect"][2]) / 2.0 < w6 / 2.0 and (f6["rect"][1] + f6["rect"][3]) / 2.0 > h6 / 2.0, f"L1606(90°) PIN1 應旋轉至左下，實得 {f6['rect']}"
        for rf, fi in (("L1600", f0), ("L1601", f1), ("L1606", f6)):
            tpl = fi["tpl"]
            ch_g = float(tpl[tpl.shape[0] // 2, tpl.shape[1] // 2, 1])
            assert ch_g > 180.0, f"{rf} PIN1 樣板中心應精準落在亮綠點上，實得 G={ch_g}"

        # 驗證整板比對 3 顆電感 PIN1 全部 PASS！
        win.run_compare()
        rmap = {r["ref"]: r for r in win.results}
        for rf in ("L1600", "L1601", "L1606"):
            assert rmap[rf]["status"] == "OK" and rmap[rf]["feat_ok"] is True, f"{rf} 群組 PIN1 比對未通過：{rmap[rf]}"

        # 驗證重複按藍色鈕更新同名 PIN1 不會堆疊重複項
        win._open_alt_window_for_ref("L1600", 1)
        ox0, oy0, ox1, oy1 = cw._orange_rect
        cw._on_alt_feat_selected(ox0 + 30, oy0 + 38, ox0 + 42, oy0 + 50)
        cw.cb_sync_scope.setCurrentIndex(exact_idx)
        cw._commit_orange_box()
        for rf in ("L1600", "L1601", "L1606"):
            assert len(win.golden["features"][rf]) == 1, f"覆蓋同名 PIN1 不應重複疊加，{rf} 實得 {len(win.golden['features'][rf])}"

        # Flow 2：驗證「標準件 PIN1／特徵點」獨立視窗（open_for_feature）也支援群組同步！
        row_l = next(r for r in range(win.tb_refs.rowCount()) if win.tb_refs.item(r, 0).text() == "L1600")
        win.tb_refs.selectRow(row_l)
        win.open_feature_editor()
        assert cw.isVisible() and cw.row_feat_sync.isVisible(), "標準件特徵點視窗應顯示 PIN1 同步範圍"
        cw.cb_alt_feat_name.setCurrentText("極性線")
        cw._on_alt_feat_selected(28, 36, 44, 52)
        cw._on_alt_feat_search_selected(20, 28, 48, 58)
        f_idx = next(i for i in range(cw.cb_feat_sync_scope.count()) if "完全相同品名" in cw.cb_feat_sync_scope.itemText(i))
        cw.cb_feat_sync_scope.setCurrentIndex(f_idx)
        if shot_dir:
            cw.canvas.set_feat_rect(cw._alt_feat_rect)
            cw.canvas.set_feat_search_rect(cw._alt_feat_search_rect)
            app.processEvents()
            cw.grab().save(os.path.join(shot_dir, "v14_feat_group_pin1.png"))
        cw._on_confirm()
        assert not cw.isVisible()
        win.load_golden(silent=True)
        for rf in ("L1600", "L1601", "L1606"):
            names = [f["name"] for f in win.golden["features"][rf]]
            assert set(names) == {"PIN1", "極性線"}, f"{rf} 應同時保留 PIN1 與新增群組極性線，實得 {names}"

        win.close()
        print("[PASS] 藍色鈕一鍵群組套用橘框+PIN1(含180°/0°/90°自動旋轉+微幅吸附+搜尋框) + 特徵點模式群組同步 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_fast_recipe_open_golden_pack_and_ssd_cache():
    """驗證選定 Recipe 開啟加速機制：
    1. build_golden / add_alt / add_ref_feature_group 皆自動同步單檔 golden_pack.zip，load_recipe 直接以極速快取包單次讀取。
    2. 舊版無 golden_pack.zip 的程式改以 16 執行緒 os.scandir 併發載入並自動補建 golden_pack.zip。
    3. read_bytes_cached 本機 SSD 快取於來源檔異動時立即自動失效，絕不讀到舊檔。
    4. load_audit_events 尾端 256KB 讀取在大型日誌下仍精準取回最新紀錄。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_fast_open_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        # 1. 驗證 read_bytes_cached 命中與自動失效
        big_p = os.path.join(tmp, "big_fov.bin")
        payload_v1 = b"A" * 300000
        payload_v2 = b"B" * 310000
        with open(big_p, "wb") as f:
            f.write(payload_v1)
        assert fpc.read_bytes_cached(big_p) == payload_v1
        assert fpc.read_bytes_cached(big_p) == payload_v1  # 命中本機 SSD 快取
        with open(big_p, "wb") as f:
            f.write(payload_v2)
        assert fpc.read_bytes_cached(big_p) == payload_v2, "來源檔異動後本機 SSD 快取應立即失效"

        # 2. 驗證 load_audit_events 尾端 256KB 讀取
        audit_root = os.path.join(tmp, "audit_nas")
        os.makedirs(audit_root, exist_ok=True)
        with open(os.path.join(audit_root, "_audit_log.jsonl"), "w", encoding="utf-8") as f:
            for i in range(2500):
                f.write(fpc.json.dumps({"t": f"2026-01-01 00:{i:04d}", "program": "P1", "event": "比對", "target": f"U{i}", "detail": "X" * 100}) + "\n")
        evs = fpc.load_audit_events(audit_root, limit=10)
        assert len(evs) == 10 and evs[0]["target"] == "U2499", f"尾端讀取應取回最新 U2499，實得 {evs[:2]}"

        # 3. 驗證 golden_pack.zip 建置、更新同步、併發降級重掃與快速 load_recipe
        shared = os.path.join(tmp, "nas_fast")
        os.makedirs(shared, exist_ok=True)
        img = np.full((360, 480, 3), 150, dtype=np.uint8)
        for i in range(12):
            cx, cy = 80 + (i % 6) * 60, 100 + (i // 6) * 120
            cv2.rectangle(img, (cx - 12, cy - 12), (cx + 12, cy + 12), (50 + i * 10, 180, 70), -1)
        img_path = os.path.join(tmp, "panel12.png")
        fpc.imwrite_any(img_path, img)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_FAST")
        win.ed_bd.setText("BD12")
        win.load_image(img_path)
        win.ppm = win.ppm_x = win.ppm_y = 20.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(1)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(20.0)
        win.sp_uh.setValue(14.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentIndex(2)
        win.recipe["coords"]["rows"] = [
            {"ref": f"C{i+1:02d}", "x": 2.0 + (i % 6) * 3.0, "y": 3.0 + (i // 6) * 6.0, "rot": 0.0}
            for i in range(12)
        ]
        win.box = (40.0, 40.0, 400.0, 280.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.build_golden()
        win.save_recipe(save_as=False)
        prog_name = win.bd()
        pack_p = os.path.join(shared, prog_name, "golden", "golden_pack.zip")
        assert os.path.isfile(pack_p), "build_golden 應自動產出單檔 golden_pack.zip"

        # 加入代料與 PIN1（驗證 pack 同步更新）
        patch_c01 = win.golden["refs"]["C01"][0].copy()
        assert win.add_alt("C01", patch_c01, "ALT-FAST-1", "test")
        assert win.add_ref_feature("C01", "PIN1", (2, 2, 12, 12), patch_c01[2:12, 2:12].copy(), 0.72, search_rect=(0, 0, 18, 18))

        # 重開 Recipe：應直接命中極速快取包並完整還原 12 顆、代料與 PIN1 search_rect
        win.new_recipe()
        win.load_recipe(prog_name)
        assert "極速快取包" in win.lb_goldinfo.text(), f"應命中極速快取包：{win.lb_goldinfo.text()}"
        assert len(win.golden["refs"]) == 12 and len(win.golden["refs"]["C01"]) == 2
        assert win.golden["features"]["C01"][0].get("search_rect") == [0, 0, 18, 18]

        # 刪除 golden_pack.zip 模擬舊版程式 → 應走 16 執行緒併發 os.scandir 載入並自動補建 golden_pack.zip！
        os.remove(pack_p)
        assert not os.path.isfile(pack_p)
        win.load_golden(silent=True)
        assert len(win.golden["refs"]) == 12 and len(win.golden["refs"]["C01"]) == 2
        assert win.golden["features"]["C01"][0].get("search_rect") == [0, 0, 18, 18]
        assert os.path.isfile(pack_p), "載入舊版標準件後應自動補建 golden_pack.zip 加速下次開啟"

        win.close()
        print("[PASS] Recipe極速開啟（單檔golden_pack.zip + 16執行緒併發掃描 + 本機SSD防過期快取 + 尾端Log讀取）全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_golden_progress_alert_guide_and_component_library():
    """驗證：
    1. 建立標準件時每顆元件預設皆為「⚠ 未處理」（必設 PIN1 且無特徵點為「⚠ 缺PIN1」），最上方進度條清楚示警「已處理 X 顆｜未處理 Y 顆」。
    2. 引導按鈕 goto_first_unprocessed_ref() 嚴格從最上列（第 1 列）往下定位第一顆未處理元件並選取／捲動／聚焦右側大圖；必設 PIN1 元件不可在未設特徵點時直接略過標記已處理。
    3. 跨程式元件庫（ComponentLibraryFloatingWindow + scan_component_library_index + import_from_component_library）：
       可抓取別隻程式相同品名（SMD Component Spec）的影像（主料／代料）與橘框／PIN1，並依 CAD 旋轉角 Δθ 自動旋轉縮放；支援單顆／同品名群組覆蓋以及「一鍵套用全部未處理元件」。
    4. 已處理狀態完整持久化至 golden.json 與 golden_pack.zip，重開程式後不遺失。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_complib_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")

        # ---------- 來源程式 A：建立帶亮綠 PIN1 的 L1600 (180°) 與 C100 (0°) ----------
        img_a = np.full((320, 440, 3), 185, dtype=np.uint8)
        # Unit=(40,40,360,240), ppm=40 -> 9.0x6.0 mm
        # L1600 (180°) 橫向 1.6x1.0 mm = 64x40 px 在 (140, 140)，亮綠 PIN1 落在右下角 (156..168, 148..158)
        cv2.rectangle(img_a, (108, 120), (172, 160), (45, 45, 55), -1)
        cv2.rectangle(img_a, (156, 148), (168, 158), (30, 235, 40), -1)
        # C100 (0°) 在 (260, 140)
        cv2.rectangle(img_a, (246, 128), (274, 152), (170, 110, 60), -1)
        img_a_path = os.path.join(tmp, "prog_a.png")
        fpc.imwrite_any(img_a_path, img_a)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_SRC")
        win.ed_bd.setText("BD01")
        win.load_image(img_a_path)
        win.ppm = win.ppm_x = win.ppm_y = 40.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(1)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(9.0)
        win.sp_uh.setValue(6.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentText("左上 lt")
        win.ck_fy.setChecked(False)
        win.ck_fx.setChecked(False)
        win.ck_r90.setChecked(False)
        spec_ind = "PIND_0605_2P_0.47uH_20%_T=0.8"
        spec_cap = "CAP_0402_2P_10V_1uF_X5R"
        win.recipe["coords"]["rows"] = [
            {"ref": "C100", "x": 5.5, "y": 2.5, "rot": 0.0, "spec": spec_cap, "need_pin1": False},
            {"ref": "L1600", "x": 2.5, "y": 2.5, "rot": 180.0, "spec": spec_ind, "need_pin1": True, "pin1_pn": "PN-IND-1"},
        ]
        win.ed_crop.setText("C100=0.8x0.7, L1600=1.6x1.0")
        win.box = (40.0, 40.0, 360.0, 240.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.build_golden()

        # 剛建立標準件：兩顆皆未處理，最上方示警條必須顯示「已處理 0 顆｜未處理 2 顆」
        assert "已處理 0 顆" in win.lb_gold_progress.text() and "未處理 2 顆" in win.lb_gold_progress.text(), win.lb_gold_progress.text()
        assert win.tb_refs.columnCount() == 5
        assert win.tb_refs.item(0, 0).text() == "C100" and "未處理" in win.tb_refs.item(0, 4).text()
        assert win.tb_refs.item(1, 0).text() == "L1600" and "缺PIN1" in win.tb_refs.item(1, 4).text()

        # 引導按鈕從最上列（第 1 列）開始 → 選取 C100
        first_ref = win.goto_first_unprocessed_ref()
        assert first_ref == "C100" and win.cur_ref() == "C100"
        assert win.mark_current_ref_processed() is True

        # 下一顆未處理 → L1600（必設 PIN1）；未加 PIN1 前不可直接標記已處理！
        next_ref = win.goto_first_unprocessed_ref()
        assert next_ref == "L1600"
        assert win.mark_current_ref_processed() is False, "必設 PIN1 元件無特徵點時不可允許略過標記已處理"

        # 幫 L1600 加入 PIN1（右下角亮綠點）與 1 張代料
        l1600_main = win.golden["refs"]["L1600"][0]
        lh, lw = l1600_main.shape[:2]
        assert lw == 64 and lh == 40, f"expected 64x40, got {lw}x{lh}"
        pin_rect = (46, 26, 62, 39)
        pin_sr = (42, 22, 64, 40)
        assert win.add_ref_feature("L1600", "PIN1", pin_rect, l1600_main[26:39, 46:62].copy(), 0.72, search_rect=pin_sr)
        assert win.add_alt("L1600", l1600_main.copy(), "ALT-SRC-L1600", "test")
        assert "已全部處理完成" in win.lb_gold_progress.text() and "未處理 0 顆" in win.lb_gold_progress.text()
        assert not win.btn_goto_unprocessed.isEnabled()
        win.save_recipe(save_as=False)
        prog_a = win.bd()

        # ---------- 新程式 B：不同旋轉角 L2001(90°)、L2002(0°)、C200(0°)、R999(無他程式同品名) ----------
        img_b = np.full((320, 440, 3), 190, dtype=np.uint8)
        img_b_path = os.path.join(tmp, "prog_b.png")
        fpc.imwrite_any(img_b_path, img_b)

        win.new_recipe()
        win.ed_device.setText("DEV_NEW")
        win.ed_bd.setText("BD02")
        win.load_image(img_b_path)
        win.ppm = win.ppm_x = win.ppm_y = 40.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(1)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(9.0)
        win.sp_uh.setValue(6.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentText("左上 lt")
        win.ck_fy.setChecked(False)
        win.ck_fx.setChecked(False)
        win.ck_r90.setChecked(False)
        win.recipe["coords"]["rows"] = [
            {"ref": "C200", "x": 2.0, "y": 2.0, "rot": 0.0, "spec": spec_cap, "need_pin1": False},
            {"ref": "L2001", "x": 4.5, "y": 2.5, "rot": 90.0, "spec": spec_ind, "need_pin1": True, "pin1_pn": "PN-IND-1"},
            {"ref": "L2002", "x": 7.0, "y": 2.5, "rot": 0.0, "spec": spec_ind, "need_pin1": True, "pin1_pn": "PN-IND-1"},
            {"ref": "R999", "x": 4.5, "y": 4.5, "rot": 0.0, "spec": "RES_0201_10K_UNIQUE", "need_pin1": False},
        ]
        win.ed_crop.setText("C=0.8, L=1.0, R=0.8")
        win.box = (40.0, 40.0, 360.0, 240.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.build_golden()
        win.save_recipe(save_as=False)
        prog_b = win.bd()

        assert "已處理 0 顆" in win.lb_gold_progress.text() and "未處理 4 顆" in win.lb_gold_progress.text()
        assert "含 2 顆必設 PIN1" in win.lb_gold_progress.text()

        # 截圖：標準件分頁（頂部示警進度條 + 引導按鈕 + 5 欄處理狀態表）
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            win.switch_mode("create")
            win.prog_tabs.setCurrentIndex(1)
            win.goto_first_unprocessed_ref()
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v15_golden_progress_alert.png"))

        # 選取 L2001 並開啟跨程式元件庫視窗
        row_l2001 = next(r for r in range(win.tb_refs.rowCount()) if win.tb_refs.item(r, 0).text() == "L2001")
        win.tb_refs.selectRow(row_l2001)
        win.open_component_library()
        lib_win = win.comp_lib_win
        assert lib_win.isVisible()
        assert len(lib_win._filtered_entries) == 1, f"應精準配對到來源程式 A 的同品名 L1600：{lib_win._filtered_entries}"
        ent_src = lib_win._filtered_entries[0]
        assert ent_src["program"] == prog_a and ent_src["ref"] == "L1600" and ent_src["processed"] is True
        assert lib_win.lst_preview.count() == 2, "應載入來源 L1600 的主料與代料共 2 張影像"
        if shot_dir:
            app.processEvents()
            lib_win.grab().save(os.path.join(shot_dir, "v15_component_library_window.png"))

        # 1) 抓取影像加入代料（單顆 L2001）
        cnt_alt = win.import_from_component_library("L2001", ent_src, mode="alt", img_indices=[0], sync_refs=["L2001"])
        assert cnt_alt == 1 and len(win.golden["refs"]["L2001"]) == 2

        # 2) 覆蓋主料＋套用橘框與 PIN1（同品名群組 L2001(90°) 與 L2002(0°) 一次旋轉適配！）
        cnt_main = win.import_from_component_library(
            "L2001", ent_src, mode="main_and_pin1", img_indices=[0], sync_refs=["L2001", "L2002"],
        )
        assert cnt_main == 2
        # L1600 (180°) 為 1.6×1.0 mm -> L2001 (90°) 自動長寬互換為 1.0×1.6 mm (40×64 px)；L2002 (0°) 維持 1.6×1.0 mm (64×40 px)
        assert win.recipe["crop_mm"]["L2001"] == [1.0, 1.6], f"L2001(90°) 橘框應自動互換為 [1.0, 1.6]，實得 {win.recipe['crop_mm']['L2001']}"
        assert win.recipe["crop_mm"]["L2002"] == [1.6, 1.0], f"L2002(0°) 橘框應維持 [1.6, 1.0]，實得 {win.recipe['crop_mm']['L2002']}"
        assert win.golden["refs"]["L2001"][0].shape[:2] == (64, 40)
        assert win.golden["refs"]["L2002"][0].shape[:2] == (40, 64)

        # 檢查旋轉後 L2001 / L2002 的 PIN1 皆成功定位在亮綠點上，且兩顆皆變為「✓ 已處理」
        for rk in ("L2001", "L2002"):
            f_list = win.golden["features"].get(rk) or []
            assert len(f_list) == 1 and f_list[0].get("search_rect"), f"{rk} 應同步取得旋轉後 PIN1 與搜尋框"
            tpl_g = f_list[0]["tpl"]
            green_ratio = float(np.mean((tpl_g[:, :, 1] > 180) & (tpl_g[:, :, 2] < 80)))
            assert green_ratio > 0.30, f"{rk} 元件庫旋轉匯入後 PIN1 應對準亮綠點，實得 green_ratio={green_ratio:.2f}"
            assert win._ref_process_state(rk)[0] == "done"

        # 3) 一鍵套用他程式同品名至剩餘全部未處理元件 → 自動配對 C200，跳過無同品名的 R999
        applied_b, skipped_b = win.batch_apply_component_library_to_unprocessed()
        assert applied_b == 1 and skipped_b == 1, f"應自動套用 C200(1 顆) 並跳過 R999(1 顆)，實得 {(applied_b, skipped_b)}"
        assert "已處理 3 顆" in win.lb_gold_progress.text() and "未處理 1 顆" in win.lb_gold_progress.text()

        # 4) 引導按鈕直接前往最後一顆未處理元件 R999，標記已處理後進度條轉綠
        assert win.goto_first_unprocessed_ref() == "R999"
        assert win.mark_current_ref_processed() is True
        assert "已全部處理完成" in win.lb_gold_progress.text() and "未處理 0 顆" in win.lb_gold_progress.text()
        assert not win.btn_goto_unprocessed.isEnabled()

        # 5) 重新載入程式 B → 驗證 processed_refs 完整保留於 golden_pack.zip 與 golden.json
        win.new_recipe()
        win.load_recipe(prog_b)
        assert "已全部處理完成" in win.lb_gold_progress.text() and "已處理 4 顆" in win.lb_gold_progress.text()

        lib_win.close()
        win.close()
        print("[PASS] 標準件未處理示警 + 最上列引導按鈕 + 必設PIN1防呆 + 跨程式元件庫抓取(自動旋轉縮放/群組/一鍵批次套用) 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_compare_progress_bar_never_premature_100():
    """驗證比對進度條絕不提前達 100%（徹底消除進度條 100% 但實際還在算圖／二次檢／繪圖的脫離現象）：
    1. 開始比對瞬間進度條歸零（即使上一次已是 100%）。
    2. 每一顆初檢 match_component_patch 運算當下，pb 嚴格 < 100%（且單調遞增，算完才推進）。
    3. 每一顆多光源二次檢 multi_light_recheck_component 運算當下，pb 嚴格落在 [75%, 95%)、絕不為 100%。
    4. 繪製結果表與紅點地圖 draw_compare_board_map 當下，pb 嚴格 < 100%。
    5. 唯有所有算圖、二次檢與繪圖全部完成後，pb 才精準抵達 100%（1000/1000）。
    6. 手動執行 run_secondary_recheck(manual=True) 亦嚴守相同零脫離原則。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_pb_sync_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        # 建立標準件大圖（兩片皆完整）
        img_gold = np.full((320, 460, 3), 185, dtype=np.uint8)
        for x0 in (30, 230):
            cv2.rectangle(img_gold, (x0 + 35, 85), (x0 + 65, 115), (60, 150, 70), -1)
            cv2.rectangle(img_gold, (x0 + 115, 85), (x0 + 145, 115), (180, 130, 70), -1)
            cv2.line(img_gold, (x0 + 118, 92), (x0 + 142, 108), (245, 245, 245), 3)
        img_gold_p = os.path.join(tmp, "pb_gold.png")
        fpc.imwrite_any(img_gold_p, img_gold)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_PB")
        win.ed_bd.setText("BD01")
        win.load_image(img_gold_p)
        win.ppm = win.ppm_x = win.ppm_y = 40.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(2)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(4.5)
        win.sp_uh.setValue(5.0)
        win.sp_pitch_x.setValue(5.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentText("左上 lt")
        win.ck_fy.setChecked(False)
        win.ck_fx.setChecked(False)
        win.ck_r90.setChecked(False)
        win.recipe["coords"]["rows"] = [
            {"ref": "C01", "x": 1.25, "y": 1.5, "rot": 0.0},
            {"ref": "C02", "x": 3.25, "y": 1.5, "rot": 0.0},
        ]
        win.ed_crop.setText("C=0.8")
        win.box = (30.0, 40.0, 380.0, 200.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.build_golden()

        # 建立待測異常大圖：把兩片上的 C02 塗成亮紅異料，確保初檢必然出現 NG 進入多光源二次檢！
        img_test = img_gold.copy()
        for u_no in (1, 2):
            ur = win.unit_rect_by_no(u_no)
            if ur is not None:
                ux, uy, uw, uh = ur
                cx2 = int(round(ux + 3.25 * 40.0))
                cy2 = int(round(uy + 1.5 * 40.0))
                cv2.rectangle(img_test, (cx2 - 18, cy2 - 18), (cx2 + 18, cy2 + 18), (185, 185, 185), -1)
                cv2.circle(img_test, (cx2, cy2), 5, (20, 20, 240), -1)
        img_test_p = os.path.join(tmp, "pb_test_ng.png")
        fpc.imwrite_any(img_test_p, img_test)
        win.load_image(img_test_p)
        win.box = (30.0, 40.0, 380.0, 200.0)
        win.ensure_geo()

        # 刻意先把進度條設成 100%，模擬「前一次比對已完成」後再次按比對
        win.pb.setRange(0, 1000)
        win.pb.setValue(1000)
        win.ck_multi_light.setChecked(True)
        win.ck_spectral_recheck.setChecked(True)

        pb_during_primary = []
        pb_during_recheck = []
        pb_during_draw = []
        state = {"in_recheck": False}

        orig_match = fpc.match_component_patch
        orig_recheck = fpc.multi_light_recheck_component
        orig_draw = win.draw_compare_board_map

        def _wrap_match(*args, **kwargs):
            if not state["in_recheck"]:
                pb_during_primary.append(win.pb.value())
            return orig_match(*args, **kwargs)

        def _wrap_recheck(*args, **kwargs):
            pb_during_recheck.append(win.pb.value())
            state["in_recheck"] = True
            try:
                return orig_recheck(*args, **kwargs)
            finally:
                state["in_recheck"] = False

        def _wrap_draw(*args, **kwargs):
            pb_during_draw.append(win.pb.value())
            return orig_draw(*args, **kwargs)

        fpc.match_component_patch = _wrap_match
        fpc.multi_light_recheck_component = _wrap_recheck
        win.draw_compare_board_map = _wrap_draw
        try:
            win.run_compare()
        finally:
            fpc.match_component_patch = orig_match
            fpc.multi_light_recheck_component = orig_recheck
            win.draw_compare_board_map = orig_draw

        assert len(pb_during_primary) >= 4, f"預期執行至少 4 顆初檢，實得 {len(pb_during_primary)}"
        assert pb_during_primary[0] < 100, f"首顆算圖當下不應延續舊的 100%，實得 {pb_during_primary[0]}"
        assert all(v < 750 for v in pb_during_primary), f"初檢算圖期間進度條不可提早達到 75%/100%：{pb_during_primary}"
        assert pb_during_primary == sorted(pb_during_primary), f"進度條應單調遞增：{pb_during_primary}"
        assert len(pb_during_recheck) >= 1, f"預期至少有 1 顆 NG 進入多光源二次檢：{[(r['unit'], r['ref'], r['score'], r['status']) for r in win.results]}"
        assert all(750 <= v < 950 for v in pb_during_recheck), f"多光源二次檢期間進度條應位於 [750, 950)，絕不可是 1000：{pb_during_recheck}"
        assert len(pb_during_draw) == 1 and pb_during_draw[0] < 1000, f"繪製大板紅叉地圖時進度條尚不可為 100%：{pb_during_draw}"
        assert win.pb.value() == 1000 and win.pb.maximum() == 1000, f"全部完成後進度條應達 100%：{win.pb.value()}/{win.pb.maximum()}"
        assert win.btn_run_compare.isEnabled() and win.btn_run_recheck.isEnabled()

        # 驗證手動執行多光源二次檢同樣嚴守零脫離
        pb_manual_re = []
        pb_manual_draw = []
        for r in win.results:
            if r["ref"] == "C02":
                r["status"] = "NG"
                r["override"] = ""

        def _wrap_recheck_m(*args, **kwargs):
            pb_manual_re.append(win.pb.value())
            return orig_recheck(*args, **kwargs)

        def _wrap_draw_m(*args, **kwargs):
            pb_manual_draw.append(win.pb.value())
            return orig_draw(*args, **kwargs)

        fpc.multi_light_recheck_component = _wrap_recheck_m
        win.draw_compare_board_map = _wrap_draw_m
        try:
            win.run_secondary_recheck(manual=True)
        finally:
            fpc.multi_light_recheck_component = orig_recheck
            win.draw_compare_board_map = orig_draw

        assert len(pb_manual_re) >= 1 and all(v < 950 for v in pb_manual_re), f"手動二次檢算圖中不可先達 100%：{pb_manual_re}"
        assert len(pb_manual_draw) == 1 and pb_manual_draw[0] < 1000, f"手動二次檢繪圖中不可先達 100%：{pb_manual_draw}"
        assert win.pb.value() == 1000

        win.close()
        print("[PASS] 比對進度條嚴格同步（對位/初檢逐顆算完推進/多光源二次檢/繪圖全完成才到100%，零脫離）全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_red_x_callout_spec_rules_refilter_and_map_single_adjust():
    """驗證五項現場比對／復判優化：
    1. 大板異常總覽使用超小紅叉 QGraphicsPathItem（絕不使用遮擋元件的大圓點 QGraphicsEllipseItem）。
    2. 復判區未填代料料號按下「直接加入代料」時，出現指向 ed_ov_partno 的懸浮小視窗 AnchoredCalloutTip，輸入即自動消失。
    3. 綁定元件品名（Spec）的「偏移上限(px)」與「特徵分數規格」：超標即判 NG 並在復判表與詳情區明確顯示「異常來源（偏移超標／影像相似度過低／特徵異常）」。
    4. 復判區修改規格或加入代料後跳出非模態過篩詢問條，執行 refilter_ng_results() 可只對剩餘差品重算過篩並即時通過。
    5. 前往「在大板地圖定位」時自動顯示單顆調整列，支援方向鍵微調／地圖拖曳重框此顆，即時重算該顆分數並同步更新紅叉地圖。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_review_ops_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")

        # 建立 2x1 拼板標準件大圖（ppm=40 -> 4.5x5.0 mm，pitch_x=5.0mm=200px）
        def _draw_pcb_bg(im_dst, ux_i, uy_i):
            ux_i, uy_i = int(ux_i), int(uy_i)
            cv2.rectangle(im_dst, (ux_i + 4, uy_i + 4), (ux_i + 176, uy_i + 196), (25, 25, 25), 4)
            for k in range(12, 168, 16):
                cv2.rectangle(im_dst, (ux_i + k, uy_i + 148), (ux_i + k + 8, uy_i + 188), (20, 20, 20), -1)
                cv2.rectangle(im_dst, (ux_i + k, uy_i + 12), (ux_i + k + 8, uy_i + 26), (245, 245, 245), -1)
            cv2.circle(im_dst, (ux_i + 20, uy_i + 165), 7, (40, 210, 220), -1)
            cv2.circle(im_dst, (ux_i + 160, uy_i + 165), 7, (40, 210, 220), -1)

        img_gold = np.full((320, 460, 3), 185, dtype=np.uint8)
        for x0 in (30, 200):
            _draw_pcb_bg(img_gold, x0, 40)
            # C01: 綠底白條元件
            cv2.rectangle(img_gold, (x0 + 35, 85), (x0 + 65, 115), (60, 150, 70), -1)
            cv2.rectangle(img_gold, (x0 + 40, 92), (x0 + 60, 100), (240, 240, 240), -1)
            # U01: 藍底帶亮綠 PIN1 圓點
            cv2.rectangle(img_gold, (x0 + 115, 85), (x0 + 145, 115), (160, 100, 50), -1)
            cv2.rectangle(img_gold, (x0 + 133, 103), (x0 + 143, 113), (30, 235, 40), -1)
        img_gold_p = os.path.join(tmp, "rev_gold.png")
        fpc.imwrite_any(img_gold_p, img_gold)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_REV")
        win.ed_bd.setText("BD01")
        win.load_image(img_gold_p)
        win.ppm = win.ppm_x = win.ppm_y = 40.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(2)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(4.5)
        win.sp_uh.setValue(5.0)
        win.sp_pitch_x.setValue(5.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentText("左上 lt")
        win.ck_fy.setChecked(False)
        win.ck_fx.setChecked(False)
        win.ck_r90.setChecked(False)
        spec_c = "CAP_0402_1uF_SPEC"
        spec_u = "IC_QFN16_SPEC"
        win.recipe["coords"]["rows"] = [
            {"ref": "C01", "x": 1.25, "y": 1.5, "rot": 0.0, "spec": spec_c},
            {"ref": "U01", "x": 3.25, "y": 1.5, "rot": 0.0, "spec": spec_u, "need_pin1": True},
        ]
        win.ed_crop.setText("C=0.8, U=0.8")
        win.box = (30.0, 40.0, 380.0, 200.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.build_golden()
        # 替 U01 加入 PIN1 特徵點（右下亮綠點）
        u_main = win.golden["refs"]["U01"][0]
        uh, uw = u_main.shape[:2]
        assert win.add_ref_feature("U01", "PIN1", (uw - 14, uh - 14, uw - 2, uh - 2), u_main[uh - 14:uh - 2, uw - 14:uw - 2].copy(), 0.70)
        win.save_recipe(save_as=False)

        # 建立待測大圖：
        # 1) 兩片的 C01 都向右偏移 +6px（用於測試品名「偏移上限(px)」規格與大板單顆微調）
        # 2) Unit 2 的 U01 把 PIN1 綠點改暗成灰褐（用於測試「特徵異常」來源與品名特徵分數規格）
        img_test = np.full((320, 460, 3), 185, dtype=np.uint8)
        for u_no in (1, 2):
            ur = win.unit_rect_by_no(u_no)
            ux, uy, _, _ = ur
            _draw_pcb_bg(img_test, ux, uy)
            # C01 右移 +6px
            cx1 = int(round(ux + 1.25 * 40.0)) + 6
            cy1 = int(round(uy + 1.5 * 40.0))
            cv2.rectangle(img_test, (cx1 - 15, cy1 - 15), (cx1 + 15, cy1 + 15), (60, 150, 70), -1)
            cv2.rectangle(img_test, (cx1 - 10, cy1 - 8), (cx1 + 10, cy1), (240, 240, 240), -1)
            # U01 維持原位，但 Unit 2 的 PIN1 故意改暗成灰褐
            cx2 = int(round(ux + 3.25 * 40.0))
            cy2 = int(round(uy + 1.5 * 40.0))
            cv2.rectangle(img_test, (cx2 - 15, cy2 - 15), (cx2 + 15, cy2 + 15), (160, 100, 50), -1)
            if u_no == 1:
                cv2.rectangle(img_test, (cx2 + 3, cy2 + 3), (cx2 + 13, cy2 + 13), (30, 235, 40), -1)
            else:
                # 第 2 片 U01 模擬 180° 反向貼片（PIN1 跑到左上角，右下角缺 PIN1）
                cv2.rectangle(img_test, (cx2 - 13, cy2 - 13), (cx2 - 3, cy2 - 3), (30, 235, 40), -1)
        img_test_p = os.path.join(tmp, "rev_test.png")
        fpc.imwrite_any(img_test_p, img_test)
        win.load_image(img_test_p)
        win.box = (30.0, 40.0, 380.0, 200.0)
        win.ensure_geo()

        # 先設定品名規格：CAP_0402_1uF_SPEC 偏移上限 = 3.0 px；IC_QFN16_SPEC 特徵分數規格 = 0.85
        win._set_spec_rule(spec_c, max_offset_px=3.0, feat_min_score=0.0)
        win._set_spec_rule(spec_u, max_offset_px=0.0, feat_min_score=0.85)
        win.ck_multi_light.setChecked(False)
        win.sp_search.setValue(0.4)
        win.run_compare()

        # 1) 驗證異常來源精準分類：C01 兩片皆因「偏移超標」判 NG；Unit 2 U01 因「特徵異常」判 NG！
        res_map = {(r["unit"], r["ref"]): r for r in win.results}
        assert res_map[(1, "C01")]["status"] == "NG" and "偏移超標" in res_map[(1, "C01")]["ng_reason"], res_map[(1, "C01")]
        assert res_map[(2, "C01")]["status"] == "NG" and "偏移超標" in res_map[(2, "C01")]["ng_reason"], res_map[(2, "C01")]
        assert res_map[(2, "U01")]["status"] == "NG" and "特徵異常" in res_map[(2, "U01")]["ng_reason"], res_map[(2, "U01")]
        assert win.tb_res.columnCount() == 7
        assert any("偏移超標" in win.tb_res.item(r, 5).text() for r in range(win.tb_res.rowCount()))

        # 2) 驗證大板異常總覽使用超小紅叉 QGraphicsPathItem（不含任何大圓點 QGraphicsEllipseItem！）
        path_marks = [it for it in win.cmp_board_view.overlay if isinstance(it, fpc.QGraphicsPathItem)]
        dot_marks = [it for it in win.cmp_board_view.overlay if isinstance(it, fpc.QGraphicsEllipseItem)]
        assert len(path_marks) >= 3 and len(dot_marks) == 0, f"大板應使用超小紅叉(PathItem)而非大圓點：paths={len(path_marks)}, dots={len(dot_marks)}"

        # 3) 驗證新版復判 UI：無確認NG、規格調整收斂於編輯元件視窗、未復判完不可匯出、大 PASS 等高於右側多列按鈕
        win.show()
        win.switch_mode("compare")
        win.cmp_tabs.setCurrentIndex(1)
        app.processEvents()
        win.tb_res.selectRow(0)
        win.show_result(0, 0)
        assert "異常來源" in win.lb_ng_reason.text()
        assert "規格" in win.lb_cmpinfo.text() and not win.ed_ov_partno.isVisible()
        assert win.sp_spec_max_off is win.crop_win.sp_spec_max_off and not win.crop_win.isVisible()
        assert abs(win.btn_rev_pass.height() - win.w_rev_actions.height()) <= 2, "大 PASS 按鈕應與右側多列小按鈕等高"
        assert not win.btn_export_results.isEnabled(), "尚有未復判異常時不可匯出"
        assert win.export_results() is False, "尚有未復判異常時呼叫 export_results 必須被阻擋"
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v17_review_redesign_pass.png"))

        # 3b) 驗證「加替代料」自動帶入既有位號品名並隱藏後綴／指紋、亮起「反應差品」並自動跳下一顆
        c01_row = next(r for r in range(win.tb_res.rowCount()) if win.tb_res.item(r, 1).text() == "C01")
        win.tb_res.selectRow(c01_row)
        win.show_result(c01_row, 0)
        first_c01_unit = win.cur_result()["unit"]
        assert win.review_add_alt_auto() is True
        assert win._refilter_pending is True and win.btn_rev_refilter.isEnabled(), "加替代料後「反應差品」應亮起可點"
        assert len(win.golden["refs"]["C01"]) == 2
        c01_meta = win.ref_meta("C01")
        alt_fn = next(k for k in c01_meta.keys() if k.startswith("alt_"))
        assert c01_meta[alt_fn]["part_no"] == spec_c and len(c01_meta[alt_fn].get("fingerprint", "")) == 8
        assert win.cur_result()["unit"] != first_c01_unit or win.cur_result()["ref"] != "C01", "加替代料後應自動跳至下一顆未復判異常"

        # 3c) 驗證「編輯元件／加影像」視窗：主料下方一排小圖（隱藏指紋）、內藏品名規格、指向懸浮提示與移除代料
        win.tb_res.selectRow(c01_row)
        win.show_result(c01_row, 0)
        win.review_open_alt_window()
        app.processEvents()
        assert win.crop_win.isVisible() and win.crop_win.gb_spec.isVisible()
        assert win.crop_win.lst_existing_alts.flow() == fpc.QListWidget.LeftToRight
        assert not win.crop_win.lst_existing_alts.isWrapping()
        assert win.crop_win.lst_existing_alts.count() == 2, "主料下方一排小圖應顯示 主料 + 1 張代料"
        alt_item_lbl = win.crop_win.lst_existing_alts.item(1).text()
        assert spec_c in alt_item_lbl and c01_meta[alt_fn]["fingerprint"] not in alt_item_lbl, f"小圖顯示應隱藏指紋：{alt_item_lbl}"
        if shot_dir:
            app.processEvents()
            win.crop_win.grab().save(os.path.join(shot_dir, "v17_edit_comp_alt_strip_and_spec.png"))

        # 清空編輯視窗料號按確認 → 指向懸浮提示指向 crop_win.ed_partno
        win.crop_win.ed_partno.clear()
        win.crop_win._on_confirm()
        assert win.crop_win._callout_tip.isVisible() and win.crop_win._callout_tip._target_widget is win.crop_win.ed_partno
        win.crop_win.ed_partno.setText(spec_c)
        assert not win.crop_win._callout_tip.isVisible()

        # 於編輯視窗選取該代料小圖並移除 → 代料清單縮回 1（僅剩主料）
        win.crop_win.lst_existing_alts.setCurrentRow(1)
        assert win.crop_win.btn_remove_alt.isEnabled()
        win.crop_win._remove_selected_alt()
        assert len(win.golden["refs"]["C01"]) == 1 and win.crop_win.lst_existing_alts.count() == 1
        win.crop_win.close()

        # 4) 驗證「在大板地圖定位」開啟雙排單顆調整列 + 實際拖曳放開重框 & 方向微調皆精準位移不拉回！
        c01_rem_row = next(r for r in range(win.tb_res.rowCount()) if win.tb_res.item(r, 1).text() == "C01" and win.tb_res.item(r, 4).text() == "NG" and not win.results[win.tb_res.item(r, 0).data(fpc.Qt.UserRole)]["override"])
        win.tb_res.selectRow(c01_rem_row)
        win.show_result(c01_rem_row, 0)
        win.locate_current_ng_on_map()
        assert win.cmp_tabs.currentIndex() == 0 and win.w_map_single_adj.isVisible()

        loc_idx = win._map_located_idx
        orig_gx = float(win.results[loc_idx]["gx"])
        orig_gy = float(win.results[loc_idx]["gy"])
        win.cb_map_adj_scope.setCurrentIndex(0)  # 僅調此顆
        win.sp_map_step_px.setValue(10.0)
        nudged = win.nudge_map_located_comp(-1, 0)
        assert nudged is not None and abs(nudged["gx"] - (orig_gx - 10.0)) < 0.2

        win.btn_map_drag_adj.setChecked(True)
        win.toggle_map_single_adjust(True)
        assert win._map_adj_mode is True and win.cmp_board_view.pick_mode is True
        win.cmp_board_view.pick_first = fpc.QPointF(orig_gx - 16.0, orig_gy - 16.0)
        p_end_vp = win.cmp_board_view.mapFromScene(fpc.QPointF(orig_gx + 16.0, orig_gy + 16.0))
        from PySide6.QtGui import QMouseEvent
        ev_rel = QMouseEvent(
            fpc.QEvent.MouseButtonRelease,
            fpc.QPointF(p_end_vp),
            fpc.Qt.LeftButton,
            fpc.Qt.NoButton,
            fpc.Qt.NoModifier,
        )
        win.cmp_board_view.mouseReleaseEvent(ev_rel)
        dragged = win.results[loc_idx]
        assert not win._map_adj_mode and not win.btn_map_drag_adj.isChecked()
        assert abs(dragged["gx"] - orig_gx) < 1.5 and abs(dragged["gy"] - orig_gy) < 1.5
        assert dragged["status"] == "OK" and dragged["off"] == 0.0

        # 4c) 回歸驗證：大板針對單顆重新定位（仍為 NG）後，回到復判按「反應差品 / 二次檢 / 整板重算」，絕不把剛調好的位置清掉或拉回！
        win.cmp_tabs.setCurrentIndex(1)
        u01_row = next(r for r in range(win.tb_res.rowCount()) if win.tb_res.item(r, 1).text() == "U01")
        win.tb_res.selectRow(u01_row)
        win.show_result(u01_row, 0)
        win.locate_current_ng_on_map()
        u01_idx = win._map_located_idx
        u01_orig_gx = float(win.results[u01_idx]["gx"])
        u01_orig_gy = float(win.results[u01_idx]["gy"])
        win.cb_map_adj_scope.setCurrentIndex(0)  # 僅調此顆
        win.sp_map_step_px.setValue(12.0)
        u01_shifted = win.nudge_map_located_comp(-1, 0)
        u01_unit = u01_shifted["unit"]
        shifted_gx, shifted_gy = float(u01_shifted["gx"]), float(u01_shifted["gy"])
        assert abs(shifted_gx - (u01_orig_gx - 12.0)) < 0.3

        # 回到復判區按「反應差品」→ 位置必須鎖定在 shifted_gx，不可被搜尋框拉回 u01_orig_gx！
        win.cmp_tabs.setCurrentIndex(1)
        win.refilter_ng_results()
        u01_after_rf = next(r for r in win.results if r["unit"] == u01_unit and r["ref"] == "U01")
        assert abs(u01_after_rf["gx"] - shifted_gx) < 0.5 and abs(u01_after_rf["gy"] - shifted_gy) < 0.5, (
            f"反應差品重算不應清除或拉回大板單顆調整位置：expected ({shifted_gx:.1f},{shifted_gy:.1f}), got ({u01_after_rf['gx']:.1f},{u01_after_rf['gy']:.1f})"
        )
        # 按「多光源二次檢」→ 同樣必須鎖定在 shifted_gx！
        win.run_secondary_recheck(manual=True)
        u01_after_sec = next(r for r in win.results if r["unit"] == u01_unit and r["ref"] == "U01")
        assert abs(u01_after_sec["gx"] - shifted_gx) < 0.5 and abs(u01_after_sec["gy"] - shifted_gy) < 0.5, (
            f"多光源二次檢不應清除或拉回大板單顆調整位置：expected ({shifted_gx:.1f},{shifted_gy:.1f}), got ({u01_after_sec['gx']:.1f},{u01_after_sec['gy']:.1f})"
        )
        # 同張圖再按「開始整板比對」→ 絕不可清空 _unit_comp_overrides，仍須保持 shifted_gx，且先前調好的 C01 也維持 OK！
        dragged_unit = dragged["unit"]
        win.run_compare()
        u01_after_cmp = next(r for r in win.results if r["unit"] == u01_unit and r["ref"] == "U01")
        c01_after_cmp = next(r for r in win.results if r["unit"] == dragged_unit and r["ref"] == "C01")
        assert (u01_unit, "U01") in win._unit_comp_overrides, "同張圖重算比對不可清空單顆定位紀錄"
        assert abs(u01_after_cmp["gx"] - shifted_gx) < 0.5 and abs(u01_after_cmp["gy"] - shifted_gy) < 0.5, (
            f"同張圖整板重算不應清除大板單顆調整位置：expected ({shifted_gx:.1f},{shifted_gy:.1f}), got ({u01_after_cmp['gx']:.1f},{u01_after_cmp['gy']:.1f})"
        )
        assert c01_after_cmp["status"] == "OK" and abs(c01_after_cmp["gx"] - orig_gx) < 1.5, "同張圖整板重算應保留先前單顆調整過關的 C01 位置"

        # 5) 驗證於編輯視窗修改品名規格 → 亮起「反應差品」→ 點擊執行過篩 + 大 PASS 逐顆復判完成後直接輸出結果！
        win.cmp_tabs.setCurrentIndex(1)
        c01_ng_row = next(r for r in range(win.tb_res.rowCount()) if win.tb_res.item(r, 1).text() == "C01" and win.tb_res.item(r, 4).text() == "NG")
        win.tb_res.selectRow(c01_ng_row)
        win.show_result(c01_ng_row, 0)
        win.review_open_alt_window()
        win.crop_win.sp_spec_max_off.setValue(10.0)
        win.crop_win._on_apply_spec_rule()
        win.crop_win.close()
        assert win._refilter_pending is True, "於編輯視窗更新品名規格後「反應差品」應亮起"
        passed_rf, rem_rf = win.refilter_ng_results()
        assert passed_rf >= 1 and win.pb.value() == 1000

        # 剩餘 NG 逐顆按大 PASS 自動跳下一顆 → 全部復判完成 → 再按一次大 PASS 直接輸出結果！
        rem_before_pass = win._remaining_ng_count()
        assert rem_before_pass >= 1 and not win.btn_export_results.isEnabled()
        for _ in range(rem_before_pass):
            assert win.on_review_pass_clicked() is True
        assert win._remaining_ng_count() == 0 and win.btn_export_results.isEnabled()
        assert "輸出結果" in win.btn_rev_pass.text()
        res_dir = win.results_dir(create=True)
        before_files = set(os.listdir(res_dir)) if os.path.isdir(res_dir) else set()
        assert win.on_review_pass_clicked() is True, "全部復判完成後按 PASS 應直接輸出結果"
        after_files = set(os.listdir(res_dir))
        new_files = after_files - before_files
        assert any(f.endswith(".csv") for f in new_files) and any(f.endswith(".json") for f in new_files), f"按 PASS 應輸出 csv/json：{new_files}"

        win.close()
        print("[PASS] 大PASS自動跳下一顆＆全部復判後直接輸出 + 未完禁止匯出 + 自動品名加替代料(隱藏指紋) + 編輯視窗主料下方一排代料移除＆品名規格 + 反應差品 + 大板單顆調整重算不跑位 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_rotation_coord_fullboard_group_sync_and_pin1_no_drift():
    """全面驗證 7 項旋轉／座標／全板／群組編輯／PIN1 防位偏修正：
    1. 非等向相機 (ppm_y/ppm_x ≈ 1.24) 上 2 點對角 Teach-in 絕不誤選鏡像翻轉，並支援真實 3 點鏡像板。
    2. 全板 90° 旋轉 Homography 於疊圖與最終切圖正確互換 obb_l/obb_w。
    3. 比對模式群組編輯改橘框時取用內建標準 FOV 原圖（絕不誤裁偏移待測板污染標準件），且復判編輯視窗不重複累加比對偏移。
    4. 改橘框大小或移動中心後，既有 PIN1 的 rect 與 search_rect 自動平移維持零偏移。
    5. 群組中心偏移預設不影響其他顆，勾選 sync_center_shift=True 時依 Δθ (0/90/180/270°) 精準旋轉同步。
    6. PIN1 群組套用「色彩＋梯度＋同極性半邊救援」：修正 L1600→L1601/L1603/L1606 同側橫向偏移、拒絕亮色焊盤搶框、同步平移 search_rect、且 180° 反向不良品必判 NG。
    7. 跨程式元件庫抓取涵蓋兩支程式板面旋轉角差 (rot90/flip) 與不同解析度比例 (src_ppm → tgt_ppm)。
    """
    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="pin1_rot_audit_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")

        # ------------------------------------------------------------------
        # 1) 非等向相機 2 點對角 Teach-in：絕不誤選鏡像 (det=-1)
        # ------------------------------------------------------------------
        true_cfg = {"rot90": True, "flip_x": True, "flip_y": True, "off_x": 0.0, "off_y": 0.0, "origin": "center"}
        assert fpc.coord_visual_rot_sign(true_cfg) == 1.0
        assert abs(fpc.coord_board_visual_rot_deg(true_cfg) - 270.0) < 1e-3
        urect_t = (100.0, 100.0, 400.0, 500.0)
        ppm_x_t, ppm_y_t = 37.2, 46.2  # 真實線掃 AOI 非等向比例 (~1.24x)

        # 使用真實 SMD_SUB1 座標（若工作區有附檔則直接載入驗證，否則使用等價座標集）
        real_coord_path = "/home/antigravity/upload/fb3fd2a3-afcf-4380-9685-a75e06ecbf29/SMD_SUB1_AAH@A358670008-0_(Security_C).txt"
        if os.path.isfile(real_coord_path):
            rows_t, info_t = fpc.parse_coords(real_coord_path)
            unit_k_t = info_t["unit_guess"]
            k_t = fpc.UNIT_TO_MM[unit_k_t]
            r_map_t = {r["ref"]: (r["x"] * k_t, r["y"] * k_t) for r in rows_t}
            anchor_refs = ("L1600", "L1605")
            check_ref = "L1607"
        else:
            unit_k_t = "mm"
            k_t = 1.0
            rows_t = [
                {"ref": "L1600", "x": -1.8, "y": -2.4, "rot": 180.0},
                {"ref": "L1605", "x": 1.9, "y": 2.1, "rot": 0.0},
                {"ref": "L1607", "x": -1.6, "y": 2.2, "rot": 0.0},
                {"ref": "L1601", "x": 1.7, "y": -2.0, "rot": 0.0},
            ]
            r_map_t = {r["ref"]: (r["x"], r["y"]) for r in rows_t}
            anchor_refs = ("L1600", "L1605")
            check_ref = "L1607"

        anchors_2 = []
        for ar in anchor_refs:
            fx, fy = fpc.comp_center_px(urect_t, *r_map_t[ar], ppm_x_t, ppm_y_t, true_cfg)
            anchors_2.append({"ref": ar, "fx": fx, "fy": fy})
        solved = fpc.solve_teach_in(
            anchors_2, urect_t, 20.0, 20.0, rows_t, unit_k_t,
            origin="center", cur_cfg={"rot90": False, "flip_x": False, "flip_y": False},
            auto_orient=True, refine_scale=True, scale_unconstrained=True,
            has_unit_rect=False, img_shape=(900, 900),
        )
        assert solved is not None
        assert (solved["rot90"], solved["flip_x"], solved["flip_y"]) == (True, True, True), (
            f"2點非等向 Teach-in 應解出剛體旋轉 (T,T,T)，卻誤選 {(solved['rot90'], solved['flip_x'], solved['flip_y'])}"
        )
        assert abs(solved["ppm_x"] - ppm_x_t) < 0.2 and abs(solved["ppm_y"] - ppm_y_t) < 0.2
        exp_ck = fpc.comp_center_px(urect_t, *r_map_t[check_ref], ppm_x_t, ppm_y_t, true_cfg)
        got_ck = fpc.comp_center_px(urect_t, *r_map_t[check_ref], solved["ppm_x"], solved["ppm_y"], {**solved, "origin": "center"})
        assert math.hypot(got_ck[0] - exp_ck[0], got_ck[1] - exp_ck[1]) < 2.0, "非錨點元件位置誤差應 < 2 px"

        # 3 點真實底面鏡像板仍可被正確解出鏡像
        mir_cfg = {"rot90": False, "flip_x": False, "flip_y": True, "off_x": 0.0, "off_y": 0.0, "origin": "center"}
        anchors_3_mir = []
        for ar in (anchor_refs[0], anchor_refs[1], check_ref):
            fx, fy = fpc.comp_center_px(urect_t, *r_map_t[ar], ppm_x_t, ppm_y_t, mir_cfg)
            anchors_3_mir.append({"ref": ar, "fx": fx, "fy": fy})
        solved_mir = fpc.solve_teach_in(
            anchors_3_mir, urect_t, 20.0, 20.0, rows_t, unit_k_t,
            origin="center", cur_cfg={"rot90": False, "flip_x": False, "flip_y": False},
            auto_orient=True, refine_scale=True, scale_unconstrained=True,
            has_unit_rect=False, img_shape=(900, 900),
        )
        assert solved_mir is not None and (solved_mir["rot90"], solved_mir["flip_x"], solved_mir["flip_y"]) == (False, False, True)

        # ------------------------------------------------------------------
        # 2) 全板 90° 旋轉板疊圖與最終切圖長寬正確互換
        # ------------------------------------------------------------------
        root_dir = os.path.join(tmp, "share_root")
        os.makedirs(root_dir, exist_ok=True)
        win = fpc.Main()
        win.ed_root.setText(root_dir)

        fb_img = np.full((600, 800, 3), 40, dtype=np.uint8)
        fb_img_path = os.path.join(tmp, "fb_rot90.png")
        fpc.imwrite_any(fb_img_path, fb_img)
        win.load_image(fb_img_path, source="program")
        # 構造 90° 旋轉 Homography: CAD +X -> Image +Y (26 px/mm), CAD +Y -> Image +X (20 px/mm)
        H_rot90 = np.array([
            [0.0, 20.0, 200.0],
            [26.0, 0.0, 150.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)
        assert fpc._fullboard_is_rot90(H_rot90, 5.0, 5.0) is True
        win.fb_rows = [
            {"no": 1, "name": "COMP_ANG0", "layer": "SMT", "type": "POLY", "gx": 2.0, "gy": 2.0, "ux": 0.0, "uy": 0.0, "obb_l": 2.0, "obb_w": 0.6, "angle": 0.0, "handle": "", "is_mark": False},
            {"no": 2, "name": "COMP_ANG90", "layer": "SMT", "type": "POLY", "gx": 8.0, "gy": 12.0, "ux": 0.0, "uy": 0.0, "obb_l": 2.0, "obb_w": 0.6, "angle": 90.0, "handle": "", "is_mark": False},
        ]
        win.fb_corners = []
        win.fb_transform = {"H": H_rot90, "ppm_x": 20.0, "ppm_y": 26.0, "is_preview": False}
        win.sp_fb_pad.setValue(0.10)
        items_fb = win.draw_fullboard_overlay(start_breathing=False)
        by_ref_fb = {it["ref"]: it for it in items_fb}
        # 90° 旋轉板：angle=0° 長邊沿 CAD X (=影像 Y) -> 高 > 寬；angle=90° 長邊沿 CAD Y (=影像 X) -> 寬 > 高！
        assert by_ref_fb["COMP_ANG0"]["bh"] > by_ref_fb["COMP_ANG0"]["bw"] * 2.0, f"全板疊圖 90°板 ang=0 應為直立框：{by_ref_fb['COMP_ANG0']}"
        assert by_ref_fb["COMP_ANG90"]["bw"] > by_ref_fb["COMP_ANG90"]["bh"] * 1.5, f"全板疊圖 90°板 ang=90 應為橫向框：{by_ref_fb['COMP_ANG90']}"
        win.run_fullboard_crop()
        fb_res_root = os.path.join(tmp, "fullboard_results")
        fb_crop_dirs = [os.path.join(fb_res_root, d) for d in os.listdir(fb_res_root) if d.endswith("_fullboard_crops")] if os.path.isdir(fb_res_root) else []
        assert fb_crop_dirs, "應產出全板切圖資料夾"
        crop_ang0 = fpc.imread_any(os.path.join(fb_crop_dirs[0], "0001_COMP_ANG0.png"))
        crop_ang90 = fpc.imread_any(os.path.join(fb_crop_dirs[0], "0002_COMP_ANG90.png"))
        assert crop_ang0.shape[0] > crop_ang0.shape[1] * 1.8, f"全板切圖 90°板 ang=0 應為直立圖：{crop_ang0.shape}"
        assert crop_ang90.shape[1] > crop_ang90.shape[0] * 1.4, f"全板切圖 90°板 ang=90 應為橫向圖：{crop_ang90.shape}"

        # ------------------------------------------------------------------
        # 3~6) 建立真實 90° 旋轉＋非等向像素 (40×50 px/mm) 程式，驗證：
        #   - 比對模式群組編輯防污染 + review_open_alt_window 防重複偏移
        #   - 改橘框／移中心後既有 PIN1 自動平移零跑位
        #   - 群組中心偏移預設保護 + sync_center_shift=True 旋轉換算
        #   - PIN1 群組套用色彩＋梯度＋同極性半邊救援 & 180° 反向必判 NG
        # ------------------------------------------------------------------
        ppm_x, ppm_y = 40.0, 50.0  # 非等向比例 1.25x
        unit_w_mm, unit_h_mm = 10.0, 8.0
        uw_px, uh_px = int(unit_w_mm * ppm_x), int(unit_h_mm * ppm_y)  # 400 x 400
        ux0, uy0 = 80, 60
        spec_name = "PIND_0605_2P_0.47uH"
        b_cfg = {"rot90": True, "flip_x": True, "flip_y": True, "off_x": 0.0, "off_y": 0.0, "origin": "center"}

        # 5 顆同品名元件（與實板 L1600/L1601/L1603/L1606 + 1 顆 180° 反向不良品 L_REV）
        comp_defs = [
            ("L1600", -2.2, -2.6, 180.0, (0.72, 0.80)),  # 180° 綠點在右下 (BR)
            ("L1601", -2.2,  2.4,   0.0, (0.70, 0.20)),  # 0°   綠點在右上 (TR，與預測 TL 同在 TOP 半邊但橫移)
            ("L1603",  2.2, -2.6,   0.0, (0.28, 0.20)),  # 0°   綠點在左上 (TL，精準吻合旋轉預測)
            ("L1606",  2.2,  2.4,  90.0, (0.20, 0.50)),  # 90°  綠點在左中 (ML，與預測 BL 同在 LEFT 半邊但橫移)
            ("L_REV",  0.0,  0.0,   0.0, (0.72, 0.80)),  # 0°   180° 反向不良品（綠點誤在 BOTTOM！）
        ]

        def _render_board(shift_x=0, shift_y=0, taint_ref=None):
            img = np.full((620, 620, 3), (38, 42, 46), dtype=np.uint8)
            # 繪製 unit 外框與微弱定位紋理讓相位對位鎖死
            cv2.rectangle(img, (ux0 + shift_x, uy0 + shift_y), (ux0 + shift_x + uw_px, uy0 + shift_y + uh_px), (62, 68, 72), 2)
            cv2.circle(img, (ux0 + shift_x + 28, uy0 + shift_y + 28), 10, (190, 190, 190), -1)
            cv2.rectangle(img, (ux0 + shift_x + uw_px - 42, uy0 + shift_y + uh_px - 36), (ux0 + shift_x + uw_px - 18, uy0 + shift_y + uh_px - 18), (180, 180, 180), -1)
            for ref, cx_mm, cy_mm, rot, (dot_rx, dot_ry) in comp_defs:
                cx, cy = fpc.comp_center_px((ux0 + shift_x, uy0 + shift_y, float(uw_px), float(uh_px)), cx_mm, cy_mm, ppm_x, ppm_y, b_cfg)
                # 0°/180° 在 rot90 板上直立 (1.4 x 1.8 mm -> 56 x 90 px)；90° 橫向 (1.8 x 1.4 mm -> 72 x 70 px)
                w_mm, h_mm = (1.8, 1.4) if int(rot) % 180 == 90 else (1.4, 1.8)
                bw, bh = int(round(w_mm * ppm_x)), int(round(h_mm * ppm_y))
                x0, y0 = int(round(cx - bw / 2.0)), int(round(cy - bh / 2.0))
                x1, y1 = x0 + bw, y0 + bh
                # 周圍畫亮白／橘色焊盤干擾（驗證色彩防呆絕不被焊盤搶走！）
                pad_col = (55, 165, 245)
                cv2.rectangle(img, (x0 - 6, y0 - 6), (x1 + 6, y0 + 2), pad_col, -1)
                cv2.rectangle(img, (x0 - 6, y1 - 2), (x1 + 6, y1 + 6), pad_col, -1)
                # 深黑電感本體（若 taint_ref 指定則塗成大紅故障件）
                body_col = (25, 25, 235) if ref == taint_ref else (32, 34, 38)
                cv2.rectangle(img, (x0 + 3, y0 + 3), (x1 - 3, y1 - 3), body_col, -1)
                # 亮綠色 PIN1 極性點（外暗環＋亮綠核心，具清晰色彩與邊緣梯度）
                dx_p = int(round(x0 + dot_rx * bw))
                dy_p = int(round(y0 + dot_ry * bh))
                cv2.circle(img, (dx_p, dy_p), 6, (40, 225, 65), -1)
                cv2.circle(img, (dx_p, dy_p), 2, (110, 255, 130), -1)
            return img

        gold_img = _render_board(0, 0)
        gold_path = os.path.join(tmp, "gold_rot_board.png")
        fpc.imwrite_any(gold_path, gold_img)

        win.ed_device.setText("DEV_ROT")
        win.ed_bd.setText("BD01")
        win.load_image(gold_path, source="program")
        win.ppm = (ppm_x + ppm_y) / 2.0
        win.ppm_x, win.ppm_y = ppm_x, ppm_y
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(1)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(unit_w_mm)
        win.sp_uh.setValue(unit_h_mm)
        win.sp_pitch_x.setValue(unit_w_mm)
        win.sp_pitch_y.setValue(unit_h_mm)
        win.box = (float(ux0), float(uy0), float(ux0 + uw_px), float(uy0 + uh_px))
        win.teach_unit_rect = (float(ux0), float(uy0), float(uw_px), float(uh_px))
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentText("中心 center")
        win.ck_r90.setChecked(True)
        win.ck_fx.setChecked(True)
        win.ck_fy.setChecked(True)
        win.recipe["coords"] = {
            "unit": "mm", "origin": "center",
            "rot90": True, "flip_x": True, "flip_y": True,
            "off_x": 0.0, "off_y": 0.0, "ref_offset_mm": {},
            "rows": [
                {"ref": ref, "x": cx_mm, "y": cy_mm, "rot": rot, "spec": spec_name, "smd_spec": spec_name, "need_pin1": True}
                for ref, cx_mm, cy_mm, rot, _ in comp_defs
            ],
        }
        win.recipe["crop_mm"] = {
            "L1600": [1.4, 1.8], "L1601": [1.4, 1.8], "L1603": [1.4, 1.8],
            "L1606": [1.8, 1.4], "L_REV": [1.4, 1.8], "*": 1.5,
        }
        win.ed_crop.setText(fpc.format_crop_mm_table(win.recipe["crop_mm"]))
        win.ui_to_recipe()
        win.ensure_geo()
        win.save_recipe(save_as=False)
        win.build_golden()
        assert win.golden is not None and len(win.golden["meta"].get("urect", [])) == 4, "build_golden 應保存 urect"

        # 6) PIN1 群組套用：由 L1600 (180° BR) 同步至 [L1600, L1601, L1603, L1606, L_REV]
        m_1600 = win.golden["refs"]["L1600"][0]
        h0, w0 = m_1600.shape[:2]
        cx_dot, cy_dot = int(round(0.72 * w0)), int(round(0.80 * h0))
        pin1_rect = [cx_dot - 8, cy_dot - 8, cx_dot + 8, cy_dot + 8]
        pin1_srect = [max(0, cx_dot - 14), max(0, cy_dot - 14), min(w0, cx_dot + 14), min(h0, cy_dot + 14)]
        pin1_crop = m_1600[pin1_rect[1]:pin1_rect[3], pin1_rect[0]:pin1_rect[2]].copy()
        cnt_p1 = win.add_ref_feature_group(
            ref="L1600", name="PIN1", rect=pin1_rect, crop_bgr=pin1_crop,
            min_score=0.70, search_rect=pin1_srect,
            sync_refs=["L1600", "L1601", "L1603", "L1606", "L_REV"],
            src_shape=(h0, w0), replace_same_name=True, quiet=False,
        )
        assert cnt_p1 == 5

        # 驗證 L1601 (0° TR)、L1603 (0° TL)、L1606 (90° ML) 全數精準吸附到真實綠點，且 search_rect 同步平移！
        for ok_ref, (exp_rx, exp_ry) in [("L1600", (0.72, 0.80)), ("L1601", (0.70, 0.20)), ("L1603", (0.28, 0.20)), ("L1606", (0.20, 0.50))]:
            fi = win.golden["features"][ok_ref][0]
            mh, mw = win.golden["refs"][ok_ref][0].shape[:2]
            fr = fi["rect"]
            sr = fi["search_rect"]
            fcx, fcy = (fr[0] + fr[2]) / 2.0, (fr[1] + fr[3]) / 2.0
            assert abs(fcx - exp_rx * mw) <= 4.0 and abs(fcy - exp_ry * mh) <= 4.0, (
                f"{ok_ref} PIN1 應精準對齊 ({exp_rx*mw:.1f},{exp_ry*mh:.1f})，實際 ({fcx:.1f},{fcy:.1f})"
            )
            assert sr[0] <= fr[0] and sr[1] <= fr[1] and sr[2] >= fr[2] and sr[3] >= fr[3], f"{ok_ref} search_rect 應完整包覆平移後 PIN1"
            # 確認裁出的特徵中心為綠色（G 通道明顯高於 R 通道，絕非亮橘／白焊盤！）
            tpl_ok = fi["tpl"]
            ch_mid = tpl_ok[tpl_ok.shape[0] // 2, tpl_ok.shape[1] // 2]
            assert int(ch_mid[1]) > int(ch_mid[2]) + 40, f"{ok_ref} 吸附結果應為綠色 PIN1 而非焊盤：BGR={ch_mid}"
            ok_chk, det_chk = fpc.check_ref_features(win.golden["refs"][ok_ref][0], win.golden["features"][ok_ref])
            assert ok_chk is True and det_chk[0]["score"] >= 0.85, f"{ok_ref} PIN1 檢驗應高分通過：{det_chk}"

        # 驗證 180° 反向不良品 L_REV 絕不可跨越至 BOTTOM 半邊，保留旋轉樣板並必判 NG！
        fi_rev = win.golden["features"]["L_REV"][0]
        mh_r, mw_r = win.golden["refs"]["L_REV"][0].shape[:2]
        assert (fi_rev["rect"][1] + fi_rev["rect"][3]) / 2.0 < 0.45 * mh_r, f"180° 反向件不應被吸附到下半邊：{fi_rev['rect']}"
        assert float(np.std(fpc.to_gray(fi_rev["tpl"]))) > 5.0, "未找到同側點時應保留旋轉樣板而非存成全黑雜訊"
        ok_rev, det_rev = fpc.check_ref_features(win.golden["refs"]["L_REV"][0], win.golden["features"]["L_REV"])
        assert ok_rev is False, f"180° 反向元件 L_REV 必須判定 NG，卻誤判通過：{det_rev}"

        # 4) 改橘框大小與移動中心（不重框 PIN1）→ 既有 PIN1 rect & search_rect 必須自動平移且維持高分通過！
        assert win.update_ref_orange_box(
            "L1600", 1.80, 2.20, new_search_mm=0.35,
            sync_refs=["L1600", "L1601", "L1603", "L1606"],
            center_shift_mm=(0.10, -0.08),
            reopen_win=False, sync_center_shift=False,
        ) is True
        # 預設 sync_center_shift=False：僅 L1600 有中心偏移，L1601/L1603/L1606 不應被亂動！
        off_m = win.recipe["coords"]["ref_offset_mm"]
        assert abs(off_m["L1600"][0] - 0.10) < 1e-3 and abs(off_m["L1600"][1] - (-0.08)) < 1e-3
        assert "L1601" not in off_m and "L1603" not in off_m and "L1606" not in off_m
        # 所有被放大／移動橘框的元件，其既有 PIN1 仍須精準對齊綠點並高分過關！
        for ok_ref in ("L1600", "L1601", "L1603", "L1606"):
            ok_after, det_after = fpc.check_ref_features(win.golden["refs"][ok_ref][0], win.golden["features"][ok_ref])
            assert ok_after is True and det_after[0]["score"] >= 0.85, (
                f"放大／移動橘框後 {ok_ref} 既有 PIN1 不應跑位：{det_after}"
            )

        # 5) 勾選 sync_center_shift=True → 中心偏移依 Δθ (180°/270°) 精準旋轉同步！
        assert win.update_ref_orange_box(
            "L1600", 1.80, 2.20, new_search_mm=0.35,
            sync_refs=["L1600", "L1601", "L1606"],
            center_shift_mm=(0.10, 0.05),
            reopen_win=False, sync_center_shift=True,
        ) is True
        off_m = win.recipe["coords"]["ref_offset_mm"]
        # L1600 (180°): +0.10, +0.05 (累加於 0.10, -0.08 -> 0.20, -0.03)
        assert abs(off_m["L1600"][0] - 0.20) < 1e-3 and abs(off_m["L1600"][1] - (-0.03)) < 1e-3
        # L1601 (0°, Δθ=180°): 旋轉 180° -> (-0.10, -0.05)
        assert abs(off_m["L1601"][0] - (-0.10)) < 1e-3 and abs(off_m["L1601"][1] - (-0.05)) < 1e-3
        # L1606 (90°, Δθ=270° CCW = 90° CW): (+0.10, +0.05) -> (dx*0 + dy*(-1), -dx*(-1) + dy*0) = (-0.05, +0.10)
        assert abs(off_m["L1606"][0] - (-0.05)) < 1e-3 and abs(off_m["L1606"][1] - 0.10) < 1e-3
        # 歸零偏移以便後續比對測試
        win.recipe["coords"]["ref_offset_mm"] = {}
        assert win.update_ref_orange_box("L1600", 1.4, 1.8, sync_refs=["L1600", "L1601", "L1603", "L1606"], reopen_win=False) is True

        # 3) 比對模式載入「大幅平移 (+35, +25 px) 且 L1600 塗成大紅」的待測板 →
        #    在比對復判開啟編輯視窗修改群組橘框，絕不可用待測板污染任何標準件主料，也不重複累加比對偏移！
        cmp_img = _render_board(shift_x=35, shift_y=25, taint_ref="L1600")
        cmp_path = os.path.join(tmp, "cmp_shifted_tainted.png")
        fpc.imwrite_any(cmp_path, cmp_img)
        win.stack.setCurrentIndex(0)
        win.load_image(cmp_path, source="compare")
        assert win._img_loaded_from == "compare"
        win.run_compare()
        assert len(win.results) == 5

        # 選取 L1600（已由多光譜二次檢救回，須取消「只列差品」才列示）並驗證復判小圖嚴格 1:1 同倍率顯示，且異常來源橫條絕不壓蓋小圖
        win.ck_only_ng.setChecked(False)
        l1600_row = next(r for r in range(win.tb_res.rowCount()) if win.tb_res.item(r, 1).text() == "L1600")
        win.cmp_tabs.setCurrentIndex(1)
        win.show()
        win.tb_res.selectRow(l1600_row)
        win.show_result(l1600_row, 0)
        app.processEvents()
        pg, pt = win.lb_gold.pixmap(), win.lb_tgt.pixmap()
        assert pg is not None and pt is not None and not pg.isNull() and not pt.isNull()
        assert pg.width() == pt.width() and pg.height() == pt.height(), (
            f"標準件與實測小圖應 1:1 同尺寸顯示：gold={pg.width()}x{pg.height()}, tgt={pt.width()}x{pt.height()}"
        )
        g_bot = win.lb_gold.mapTo(win, win.lb_gold.rect().bottomLeft()).y()
        r_top = win.lb_ng_reason.mapTo(win, win.lb_ng_reason.rect().topLeft()).y()
        assert r_top >= g_bot, f"異常來源紅框不可壓蓋縮圖：lb_gold bottom={g_bot}, lb_ng_reason top={r_top}"
        win.review_open_alt_window()
        win.crop_win.sp_ob_w.setValue(1.60)
        win.crop_win.sp_ob_h.setValue(2.00)
        # 選擇完全相同品名群組
        grp_idx = next(i for i in range(win.crop_win.cb_sync_scope.count()) if len(win.crop_win.cb_sync_scope.itemData(i) or []) >= 4)
        win.crop_win.cb_sync_scope.setCurrentIndex(grp_idx)
        win.crop_win._commit_orange_box()

        # 確認 L1600 與 L1601 的標準主料取自內建標準 FOV 原圖（深黑本體 R < 80），絕未被紅色待測板 (R ≈ 235) 或位移背景污染！
        m1600_after = win.golden["refs"]["L1600"][0]
        c_bgr = m1600_after[m1600_after.shape[0] // 2, m1600_after.shape[1] // 2]
        assert int(c_bgr[2]) < 80, f"比對模式重建標準主料絕不可誤裁紅色待測板：center BGR={c_bgr}"
        assert "L1600" not in win.recipe["coords"].get("ref_offset_mm", {}), "未拖曳橘框時不可將比對偏移誤寫入 ref_offset_mm"

        # 驗證在復判視窗真的拖曳橘框抵銷既有 match 偏移時，ctx_base_offset_mm 正確抵銷而非反向倍增！
        win.review_open_alt_window()
        win.crop_win._ctx_base_offset_mm = (0.15, -0.10)
        h_cw, w_cw = win.crop_win._patch_bgr.shape[:2]
        # 往反方向拖曳 (-0.15*ppm_x, +0.10*ppm_y) 回到標稱中心 -> 淨偏移應為 ~0！
        dx_back = -0.15 * win.crop_win._ppm_x
        dy_back = 0.10 * win.crop_win._ppm_y
        win.crop_win._on_rect_selected(
            int(round(w_cw / 2.0 + dx_back - 24)),
            int(round(h_cw / 2.0 + dy_back - 30)),
            int(round(w_cw / 2.0 + dx_back + 24)),
            int(round(h_cw / 2.0 + dy_back + 30)),
        )
        win.crop_win.cb_sync_scope.setCurrentIndex(0)
        win.crop_win._commit_orange_box()
        off_after_back = win.recipe["coords"].get("ref_offset_mm", {}).get("L1600", [0.0, 0.0])
        assert abs(off_after_back[0]) < 0.04 and abs(off_after_back[1]) < 0.04, (
            f"復判拖回標稱位置不應反向重複累加偏移：{off_after_back}"
        )

        # ------------------------------------------------------------------
        # 7) 跨程式元件庫：不同板面旋轉角 (rot90=False -> rot90=True,fx=T,fy=T) ＋ 不同解析度 (30x30 -> 40x50)
        # ------------------------------------------------------------------
        src_prog_name = "SRC_NOROT_ALL_SMT1_未切割"
        src_pdir = os.path.join(root_dir, src_prog_name)
        src_gdir = os.path.join(src_pdir, "golden")
        src_rdir = os.path.join(src_gdir, "refs", "U_LIB")
        src_fdir = os.path.join(src_rdir, "features")
        os.makedirs(src_fdir, exist_ok=True)
        # 來源程式為 rot90=False (板角 0°), ppm=30x30, 橫向元件 1.8x0.9 mm (54x27 px), 綠點在右端 (cx_rel=0.82, cy_rel=0.50)
        src_main = np.full((27, 54, 3), (32, 34, 38), dtype=np.uint8)
        cv2.circle(src_main, (44, 13), 5, (40, 225, 65), -1)
        fpc.imwrite_any(os.path.join(src_rdir, "main.png"), src_main)
        src_pin1_rect = [38, 7, 50, 20]
        src_pin1_srect = [34, 3, 53, 24]
        fpc.imwrite_any(os.path.join(src_fdir, "feat_lib.png"), src_main[7:20, 38:50])
        with open(os.path.join(src_fdir, "features.json"), "w", encoding="utf-8") as f:
            json.dump([{"id": "feat_lib", "name": "PIN1", "rect": src_pin1_rect, "search_rect": src_pin1_srect, "min_score": 0.70, "file": "feat_lib.png"}], f)
        with open(os.path.join(src_gdir, "golden.json"), "w", encoding="utf-8") as f:
            json.dump({"unit": 1, "ppm": 30.0, "ppm_x": 30.0, "ppm_y": 30.0, "processed_refs": ["U_LIB"]}, f)
        src_rec = fpc.default_recipe()
        src_rec["coords"] = {
            "unit": "mm", "origin": "center", "rot90": False, "flip_x": False, "flip_y": False,
            "rows": [{"ref": "U_LIB", "x": 0.0, "y": 0.0, "rot": 0.0, "spec": "SPEC_CROSS_ROT"}],
        }
        src_rec["crop_mm"] = {"U_LIB": [1.8, 0.9], "*": 1.5}
        with open(os.path.join(src_pdir, "recipe.json"), "w", encoding="utf-8") as f:
            json.dump(src_rec, f)

        lib_entries = fpc.scan_component_library_index(root_dir, exclude_program=win.bd(), target_spec="SPEC_CROSS_ROT")
        assert len(lib_entries) == 1
        # 目標程式為 rot90=True,fx=T,fy=T (板角 270°), ppm=40x50, L1601 的 CAD rot=0° -> 視覺角差 phi = 270° (順時針 90°)!
        n_imp = win.import_from_component_library("L1601", lib_entries[0], mode="main_and_pin1", sync_refs=["L1601"], quiet=False)
        assert n_imp == 1
        imp_main = win.golden["refs"]["L1601"][0]
        # 橫向 1.8x0.9 mm 順轉 90° -> 直立 0.9x1.8 mm (36x90 px)!
        assert imp_main.shape[0] > imp_main.shape[1] * 2.0, f"跨程式 90° 板面旋轉應自動直立互換長寬：{imp_main.shape}"
        imp_fi = win.golden["features"]["L1601"][0]
        ih, iw = imp_main.shape[:2]
        ifr = imp_fi["rect"]
        # 來源右端 (+X) 順轉 90° -> 目標底端 (+Y, cy_rel ≈ 0.82)!
        assert (ifr[1] + ifr[3]) / 2.0 > 0.68 * ih, f"跨程式板面 90° 旋轉後 PIN1 應落於底端，實際 {ifr} / {ih}"
        ok_imp, det_imp = fpc.check_ref_features(imp_main, win.golden["features"]["L1601"])
        assert ok_imp is True and det_imp[0]["score"] >= 0.85, f"跨程式導入旋轉後 PIN1 檢驗應高分通過：{det_imp}"

        win.close()
        print("[PASS] 旋轉／座標／全板90°／比對防污染／改橘框PIN1自動平移／旋轉中心偏移同步／同極性色彩PIN1吸附／跨程式板面旋轉 7大Bug修正全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_compare_first_ui_floating_builder_lock_and_color_blob_snap():
    """驗證三項最新核心更新：
    1. 主視窗全比對 UI（移除頂部模式切換列）、開始比對改為綠色播放符號 ▶、「程式建立」移至「開啟程式」右側並開啟獨立浮動視窗。
    2. 獨立浮動「程式建立」視窗可邊掃檢邊建新程式，並嚴格鎖定主視窗當下掃檢程式（下拉標記 🔒 反灰不可選、手動/模糊叫出與覆寫/改標準件皆阻擋；新存程式自動同步回主視窗下拉）。
    3. 座標附近 CIE Lab 色差圖塊＋旋轉樣板自動拉正（build_golden 自動對中、群組 update_ref_orange_box 同步前先鎖正本體再算 PIN1、一鍵色差圖塊對中；深色電感緊鄰亮白電容絕不被搶走、已置中元件零飄移）。
    4. 異常復判小圖嚴格 1:1 比例裁切且不與紅色異常來源橫幅重疊。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_v19_builder_blob_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")

        # 建立高密度深底模擬實板（含緊鄰深色電感與亮白電容、亮橘晶振）
        # Unit=(40, 40, 440, 320), center=(260, 200), origin='center', ppm=40 -> 11.0 x 8.0 mm
        img = np.full((400, 520, 3), (8, 8, 8), dtype=np.uint8)

        # 亮橘晶振緊鄰 L1600 左側（x=96..140, y=102..148，距離 L1600 僅 4 px 黑縫！）
        cv2.rectangle(img, (96, 102), (140, 148), (75, 165, 238), -1)
        # 亮白電容緊鄰 L1603 左側（x=218..236, y=100..156，僅 4 px 黑縫！）
        cv2.rectangle(img, (218, 100), (236, 156), (225, 230, 222), -1)
        # 亮白電容緊鄰 L1606 下方（x=355..410, y=156..176，僅 4 px 黑縫！）
        cv2.rectangle(img, (355, 156), (410, 176), (225, 230, 222), -1)

        # L1600 (180°, 48x60px) 真實正中心 (168, 128)，CAD 座標精準對齊 (-2.30, +1.80)
        cv2.rectangle(img, (144, 98), (192, 158), (40, 48, 22), -1)
        cv2.rectangle(img, (174, 138), (186, 150), (55, 225, 85), -1)

        # L1603 (0°, 48x60px) 真實正中心 (264, 128)，刻意把 CAD 座標偏 (+15, +11 px) 模擬半截元件！
        cv2.rectangle(img, (240, 98), (288, 158), (40, 48, 22), -1)
        cv2.rectangle(img, (246, 106), (258, 118), (55, 225, 85), -1)

        # L1606 (90°, 60x48px) 真實正中心 (380, 128)，刻意把 CAD 座標偏 (-14, +10 px) 模擬旋轉半截元件！
        cv2.rectangle(img, (350, 104), (410, 152), (40, 48, 22), -1)
        cv2.rectangle(img, (358, 134), (370, 146), (55, 225, 85), -1)

        # C201 (0°, 44x32px 亮白電容，含左右銀色焊端＋中間深色陶瓷體) 真實正中心 (260, 260)，刻意把 CAD 座標偏 (+14, -9 px) 模擬半截電容！
        cv2.rectangle(img, (238, 244), (282, 276), (215, 220, 210), -1)
        cv2.rectangle(img, (248, 246), (272, 274), (135, 165, 155), -1)

        img_p = os.path.join(tmp, "board_blob.png")
        fpc.imwrite_any(img_p, img)

        # ------------------------------------------------------------------
        # 1) 驗證主視窗全比對 UI + 綠色播放符號 ▶ + 「程式建立」緊鄰「開啟程式」右側
        # ------------------------------------------------------------------
        win = fpc.Main()
        win.show()
        app.processEvents()
        assert win.builder_mode is False
        assert win.stack.currentIndex() == 0, "主視窗啟動應直接顯示比對 UI"
        assert not win.btn_mode_compare.isVisible() and not win.btn_mode_create.isVisible(), "頂部舊模式切換列應已移除"
        assert win.btn_run_compare.text() == "▶" and win.btn_run_compare.objectName() == "PlayCompareBtn"
        assert win.btn_open_builder is not None and win.btn_open_builder.text() == "程式維護" and win.btn_open_builder.isVisible()
        # 確認「程式維護」按鈕位於「開啟程式」右側
        hdr_btns = [b for b in win.findChildren(fpc.QPushButton) if b.text() in ("開啟程式", "程式維護") and b.isVisible()]
        btn_open_prog = next(b for b in hdr_btns if b.text() == "開啟程式")
        assert win.btn_open_builder.x() > btn_open_prog.x(), "「程式維護」按鈕必須位於「開啟程式」右側"

        win.ed_root.setText(shared)
        win.refresh_bd(silent=True)

        # ------------------------------------------------------------------
        # 2) 開啟獨立浮動「程式建立」視窗建立 PROG_A（含半截元件色差自動拉正）與 PROG_B
        # ------------------------------------------------------------------
        bwin = win.open_program_builder_floating()
        app.processEvents()
        assert bwin is win.builder_win and bwin.builder_mode is True and bwin.isVisible()
        assert not bwin.isModal(), "「程式建立」浮動視窗必須為非模態，才可邊掃邊建"
        assert bwin.stack.currentIndex() == 1

        spec_ind = "PIND_0605_BLOB_SPEC"
        # origin='center', fy=True -> px_x = 260 + x*40, px_y = 200 - y*40
        rows_half_cropped = [
            {"ref": "L1600", "x": (168 - 260) / 40.0, "y": (200 - 128) / 40.0, "rot": 180.0, "spec": spec_ind, "need_pin1": True},
            {"ref": "L1603", "x": (264 + 15 - 260) / 40.0, "y": (200 - (128 + 11)) / 40.0, "rot": 0.0, "spec": spec_ind, "need_pin1": True},
            {"ref": "L1606", "x": (380 - 14 - 260) / 40.0, "y": (200 - (128 + 10)) / 40.0, "rot": 90.0, "spec": spec_ind, "need_pin1": True},
            {"ref": "C201", "x": (260 + 14 - 260) / 40.0, "y": (200 - (260 - 9)) / 40.0, "rot": 0.0, "spec": "CAP_0402_BLOB"},
        ]

        def _setup_prog(w, dev, bd_code, auto_snap=True):
            w.ed_device.setText(dev)
            w.ed_bd.setText(bd_code)
            w.load_image(img_p, source="program")
            w.ppm = w.ppm_x = w.ppm_y = 40.0
            w.ppm_is_preview = False
            w.sp_rows.setValue(1)
            w.sp_cols.setValue(1)
            w.sp_blocks.setValue(1)
            w.sp_uw.setValue(11.0)
            w.sp_uh.setValue(8.0)
            w.cb_unit.setCurrentText("mm")
            w.cb_origin.setCurrentIndex(0)  # center
            w.ck_fx.setChecked(False)
            w.ck_fy.setChecked(False)
            w.ck_r90.setChecked(False)
            w.recipe["coords"]["rows"] = [dict(r) for r in rows_half_cropped]
            w.recipe["coords"]["ref_offset_mm"] = {}
            w.recipe["crop_mm"] = {"L1600": [1.2, 1.5], "L1603": [1.2, 1.5], "L1606": [1.5, 1.2], "C201": [1.1, 0.8], "*": 1.0}
            w.ed_crop.setText(fpc.format_crop_mm_table(w.recipe["crop_mm"]))
            w.box = (40.0, 40.0, 440.0, 320.0)
            w.ui_to_recipe()
            w.ensure_geo()
            w.ck_auto_blob_snap.setChecked(auto_snap)
            w.build_golden()

        # 2a) build_golden 開啟自動色差圖塊拉正 → 半截電感 L1603/L1606 與電容 C201 全部自動拉回實體正中心，已置中 L1600 零飄移！
        _setup_prog(bwin, "DEV_ALPHA", "BD01", auto_snap=True)
        off_a = bwin.recipe["coords"]["ref_offset_mm"]
        assert "L1600" not in off_a, f"已置中元件 L1600 不應產生偏移：{off_a.get('L1600')}"
        for rf, exp_dx_px, exp_dy_px in (("L1603", -15.0, -11.0), ("L1606", +14.0, -10.0), ("C201", -14.0, +9.0)):
            assert rf in off_a, f"半截元件 {rf} 應被自動色差圖塊拉正：{off_a}"
            got_dx, got_dy = off_a[rf][0] * 40.0, off_a[rf][1] * 40.0
            res_err = math.hypot(got_dx - exp_dx_px, got_dy - exp_dy_px)
            assert res_err <= 3.0, f"{rf} 色差拉正殘差應 <=3px，實得 ({got_dx:.1f},{got_dy:.1f}) vs 預期 ({exp_dx_px:.1f},{exp_dy_px:.1f}) err={res_err:.1f}px"

        # 2b) 驗證群組 update_ref_orange_box(auto_snap_body=True)＋PIN1 群組同步：
        # 先清掉 L1603/L1606 偏移（還原半截狀態），從 L1600 同步橘框＋PIN1 到全群組 → 自動先把 L1603/L1606 拉回電感本體中心，PIN1 精準命中綠點！
        bwin.recipe["coords"]["ref_offset_mm"] = {}
        l0_main = bwin.golden["refs"]["L1600"][0]
        p_rect = (26, 36, 46, 56)
        p_srect = (18, 28, 48, 60)
        ok_up = bwin.update_ref_orange_box(
            "L1600", 1.2, 1.5, sync_refs=["L1600", "L1603", "L1606"], reopen_win=False,
            pin1_feature={
                "name": "PIN1", "rect": p_rect, "search_rect": p_srect,
                "img": l0_main[p_rect[1]:p_rect[3], p_rect[0]:p_rect[2]].copy(),
                "min_score": 0.70, "src_shape": l0_main.shape[:2],
            },
            auto_snap_body=True,
        )
        assert ok_up is True
        off_grp = bwin.recipe["coords"]["ref_offset_mm"]
        for rf, exp_dx_px, exp_dy_px in (("L1603", -15.0, -11.0), ("L1606", +14.0, -10.0)):
            assert rf in off_grp, f"群組同步應自動拉正半截同品名 {rf}"
            res_err = math.hypot(off_grp[rf][0] * 40.0 - exp_dx_px, off_grp[rf][1] * 40.0 - exp_dy_px)
            assert res_err <= 3.0, f"群組同步 {rf} 應鎖回深色電感正中心（不被亮白電容搶走），實得 err={res_err:.1f}px"
            m_rf = bwin.golden["refs"][rf][0]
            # 本體正中應是深藍綠電感 (G ~ 48, R ~ 22)，絕非黑縫 (8) 或亮白電容 (225)！
            cb = m_rf[m_rf.shape[0] // 2, m_rf.shape[1] // 2]
            assert 25 <= int(cb[1]) <= 90 and int(cb[2]) <= 60, f"{rf} 主料中心應落在深色電感本體上，實得 BGR={cb}"
            ok_f, det_f = fpc.check_ref_features(m_rf, bwin.golden["features"][rf])
            assert ok_f is True and det_f[0]["score"] >= 0.80, f"{rf} 先鎖正本體後 PIN1 應高分通過：{det_f}"

        # 2c) 驗證「一鍵色差圖塊對中」auto_snap_all_golden_blobs() 可事後修復既有的半截標準件
        bwin.recipe["coords"]["ref_offset_mm"] = {}
        bwin.ck_auto_blob_snap.setChecked(False)
        bwin.build_golden()
        assert len(bwin.recipe["coords"]["ref_offset_mm"]) == 0
        n_fixed = bwin.auto_snap_all_golden_blobs(quiet=True)
        assert n_fixed == 3, f"一鍵色差圖塊對中應剛好修復 3 顆半截元件(L1603/L1606/C201)，實得 {n_fixed}"
        # 補回 PIN1 並儲存 PROG_A（並驗證儲存後立即出現在主視窗下拉選單！）
        bwin.add_ref_feature_group(
            "L1600", "PIN1", p_rect, l0_main[p_rect[1]:p_rect[3], p_rect[0]:p_rect[2]].copy(),
            min_score=0.70, search_rect=p_srect, sync_refs=["L1600", "L1603", "L1606"],
            src_shape=l0_main.shape[:2], quiet=True,
        )
        assert bwin.save_recipe(save_as=False) is True
        prog_a = bwin.bd()
        assert prog_a in win.all_programs, "浮動程式建立視窗儲存新程式後應自動同步至主比對視窗下拉"

        # 再建第二支程式 PROG_B
        _setup_prog(bwin, "DEV_BETA", "BD02", auto_snap=True)
        assert bwin.save_recipe(save_as=True) is True
        prog_b = bwin.bd()
        assert prog_b != prog_a and prog_b in win.all_programs

        # 2d) 若本機有使用者真實 AOI 照片，額外實測深色電感緊鄰晶振與白電容的色差拉正精度
        real_aoi_p = "/home/antigravity/upload/0d3032e2-6c7c-4d12-9035-61076393cb6f/image.png"
        if os.path.isfile(real_aoi_p):
            real_im = fpc.imread_any(real_aoi_p)
            rdx0, rdy0, _, rtag0 = fpc._snap_component_body_near_coord(real_im, 409, 83, 44, 56, 60, 60)
            assert rtag0 == "none" and rdx0 == 0.0 and rdy0 == 0.0, "真實 AOI 已置中深色電感應零飄移"
            rdx1, rdy1, _, rtag1 = fpc._snap_component_body_near_coord(real_im, 409 + 14, 83 + 12, 44, 56, 60, 60)
            assert rtag1 != "none" and math.hypot(rdx1 + 14, rdy1 + 12) <= 3.5, f"真實 AOI 半截深色電感拉正殘差異常：({rdx1},{rdy1})"

        # ------------------------------------------------------------------
        # 3) 驗證主視窗載入 PROG_A 掃檢 → 浮動視窗嚴格鎖定 PROG_A，但可並行操作 PROG_B 與另存 PROG_C！
        # ------------------------------------------------------------------
        bwin.new_recipe()
        assert win.load_recipe(explicit_name=prog_a) is True
        assert win.active_compare_program() == prog_a
        app.processEvents()

        # 浮動視窗頂部鎖定徽章與下拉選單即時更新
        assert "🔒" in bwin.lb_builder_lock.text() and prog_a in bwin.lb_builder_lock.text()
        bwin_model = bwin.cb_program.model()
        idx_locked = next(i for i in range(bwin.cb_program.count()) if bwin.cb_program.itemData(i) == prog_a)
        assert "🔒" in bwin.cb_program.itemText(idx_locked)
        assert not (bwin_model.item(idx_locked).flags() & fpc.Qt.ItemIsEnabled), "掃檢中程式在下拉選單應反灰停用"

        # 強制以精準名稱、帶鎖文字、模糊關鍵字嘗試叫出 PROG_A → 全部嚴格阻擋！
        assert bwin.load_recipe(explicit_name=prog_a) is False
        assert bwin.load_recipe(explicit_name=f"🔒 {prog_a}（掃檢中鎖定）") is False
        assert bwin.load_recipe(explicit_name="DEV_ALPHA") is False
        assert bwin.loaded_program_name == "", "被阻擋的叫出不可改動浮動視窗載入狀態"

        # 強制在浮動視窗填寫 PROG_A 名稱並按儲存 → 嚴格阻擋覆寫！
        prog_a_json = os.path.join(shared, prog_a, "recipe.json")
        orig_mtime = os.path.getmtime(prog_a_json)
        bwin.ed_device.setText("DEV_ALPHA")
        bwin.ed_bd.setText("BD01")
        assert bwin.save_recipe(save_as=False) is False
        assert os.path.getmtime(prog_a_json) == orig_mtime, "鎖定中之程式不可被覆寫磁碟檔案"

        # 並行作業：主視窗執行 PROG_A 整板比對，同時浮動視窗載入 PROG_B 並另存 PROG_C！
        win.load_image(img_p, source="compare")
        win.box = (40.0, 40.0, 440.0, 320.0)
        win.ensure_geo()
        win.run_compare()
        assert len(win.results) == 4 and all(r["status"] == "OK" for r in win.results), f"主視窗 PROG_A 掃檢應全數 OK：{win.results}"

        assert bwin.load_recipe(explicit_name=prog_b) is True, "未鎖定之 PROG_B 應可自由於浮動視窗叫出編輯"
        bwin.ed_device.setText("DEV_GAMMA")
        bwin.ed_bd.setText("BD03")
        assert bwin.save_recipe(save_as=True) is True
        prog_c = bwin.bd()
        assert prog_c in win.all_programs, "浮動視窗邊掃邊建新存的 PROG_C 應立即出現在主視窗程式清單"
        assert win.loaded_program_name == prog_a and len(win.results) == 4, "主視窗掃檢程式與比對結果不可受浮動視窗影響"

        # 4) 驗證 1:1 復判縮圖比例與無紅色橫幅重疊
        win.cmp_tabs.setCurrentIndex(1)
        app.processEvents()
        if win.tb_res.rowCount() > 0:
            win.tb_res.selectRow(0)
            win.show_result(0, 0)
            app.processEvents()
            assert win.lb_gold.geometry().bottom() <= win.w_cmp_imgs.height() + 2
            assert win.w_cmp_imgs.geometry().bottom() <= win.lb_ng_reason.geometry().top() + 2, "縮圖容器絕不可與異常來源橫幅重疊"

        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            win.cmp_tabs.setCurrentIndex(0)
            app.processEvents()
            win.grab().save(os.path.join(shot_dir, "v19_main_compare_first.png"))
            bwin.prog_tabs.setCurrentIndex(2)
            app.processEvents()
            bwin.grab().save(os.path.join(shot_dir, "v19_floating_builder_locked.png"))

        # 5) 動態切換鎖定：主視窗改開 PROG_B → 浮動視窗若原開著 PROG_B，所有寫入動作即時上鎖！
        assert bwin.load_recipe(explicit_name=prog_b) is True
        assert win.load_recipe(explicit_name=prog_b) is True
        assert "🔒" in bwin.lb_builder_lock.text() and prog_b in bwin.lb_builder_lock.text()
        assert bwin.save_recipe(save_as=False) is False
        assert bwin.update_ref_orange_box("L1600", 1.3, 1.5, reopen_win=False) is False
        assert bwin.auto_snap_all_golden_blobs(quiet=True) == 0
        assert bwin.add_alt("L1600", l0_main, "TEST_ALT", "test") is False
        assert bwin.load_recipe(explicit_name=prog_a) is True, "主視窗切換至 PROG_B 後，原 PROG_A 應自動解鎖可叫出"

        win.close()
        print("[PASS] 全比對主介面 + 綠色▶按鈕 + 獨立浮動「程式建立」視窗(邊掃邊建/🔒掃檢程式嚴格鎖定) + CIE Lab 色差圖塊自動拉正半截元件 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_inductor_body_lock_polarity_pin1_and_review_ng_stepping():
    """驗證四項實戰現場修復：
    1. 深色電感（黑身＋單一亮綠點）於大搜尋框比對時，採用本體遮罩＋Lab外輪廓對位，絕不被印刷橫移之綠點拖飛主框。
    2. 兩端長方形極性元件（長寬比 >=1.18）於同極性半邊內以 Lab 色度把關搜尋 PIN1，
       同極性端綠點橫移 25~40 px 仍高分通過，且 180° 反向／缺點／誤照亮白橘焊盤／正方形 IC 90° 轉向全數嚴格判 NG！
    3. 已驗證通過之偏移 PIN1 不再拖垮整顆元件 CLAHE 分數（以排除偏移點之本體四模態重算，還原真實本體分數）。
    4. 異常復判清單勾選「只列差品 (NG)」時隱藏 OK(二次檢)／OK(過篩)，且 ◀／▶ 左右鍵嚴格於未復判差品 (NG) 間循環跳躍。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_v20_inductor_nav_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        # 1) 真實現場截圖實測（若檔案存在）：驗證 L1611 綠點橫移 +26px 不再拖飛主框、PIN1 由 0.05 -> 0.90+、本體由 0.46 -> 0.72+
        real_s2 = "/home/antigravity/upload/6f4f9347-d7ef-4b90-b530-00f9457d4062/image_2.png"
        if os.path.isfile(real_s2):
            im2 = fpc.imread_any(real_s2)
            g_real = im2[72:72 + 160, 848:848 + 109].copy()
            t_real = im2[72:72 + 160, 1217:1217 + 109].copy()
            b_c, g_c, r_c = cv2.split(g_real.astype(np.int16))
            ys, xs = np.where((g_c - np.maximum(r_c, b_c)) > 40)
            gx0, gy0 = max(0, int(xs.min()) - 4), max(0, int(ys.min()) - 4)
            gx1, gy1 = min(g_real.shape[1], int(xs.max()) + 4), min(g_real.shape[0], int(ys.max()) + 4)
            real_feat = [{
                "name": "PIN1", "rect": [gx0, gy0, gx1, gy1],
                "search_rect": [max(0, gx0 - 6), max(0, gy0 - 6), min(g_real.shape[1], gx1 + 6), min(g_real.shape[0], gy1 + 6)],
                "min_score": 0.70, "tpl": g_real[gy0:gy1, gx0:gx1].copy(),
            }]
            # 放進 ±25px 搜尋區：傳入 feature_list 時主框必須鎖在電感本體中心 (drift <= 2.5px)，不可被綠點拉飛 +25px！
            t_big = cv2.copyMakeBorder(t_real, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=(8, 8, 8))
            _, ox_r, oy_r, _ = fpc.match_component_patch(g_real, t_big, model_mode="hybrid_aoi", feature_list=real_feat)
            assert abs(ox_r) <= 2.5 and abs(oy_r) <= 2.5, f"真實 L1611 主框不應被偏移綠點拖飛：drift=({ox_r:.1f},{oy_r:.1f})"
            ok_r, det_r = fpc.check_ref_features(t_real, real_feat, allow_polarity_band=True)
            assert ok_r is True and det_r[0]["score"] >= 0.85 and det_r[0]["shift_px"] >= 20.0, f"真實 L1611 同極性端橫移綠點應高分通過：{det_r}"
            bsc_r, _ = fpc._score_body_excluding_rects(g_real, t_real, [det_r[0]["rect"], det_r[0]["matched_rect"]])
            assert bsc_r is not None and bsc_r >= 0.72, f"真實 L1611 排除偏移綠點後本體分數應 >=0.72，實得 {bsc_r}"
            # 負對照 1：180° 反向必判 NG！
            t_flip180 = cv2.rotate(t_real, cv2.ROTATE_180)
            ok_f180, det_f180 = fpc.check_ref_features(t_flip180, real_feat, allow_polarity_band=True)
            assert ok_f180 is False and det_f180[0]["score"] < 0.45, f"180° 反向電感必須嚴格判 NG：{det_f180}"
            # 負對照 2：缺綠點必判 NG！
            t_nodot = t_real.copy()
            t_nodot[92:135, 48:85] = (32, 42, 30)
            ok_nd, det_nd = fpc.check_ref_features(t_nodot, real_feat, allow_polarity_band=True)
            assert ok_nd is False, f"缺綠點電感必須判 NG：{det_nd}"
            # 負對照 3：同極性端出現亮橘／白焊盤（非綠點）必判 NG（色度把關）！
            t_orange = t_nodot.copy()
            cv2.rectangle(t_orange, (54, 100), (78, 128), (60, 170, 245), -1)
            ok_or, det_or = fpc.check_ref_features(t_orange, real_feat, allow_polarity_band=True)
            assert ok_or is False, f"亮橘假點絕不可被誤認為綠色 PIN1：{det_or}"

        # 2) 正方形 QFN IC 90° 誤轉保護：長寬比 1.0 (<1.18) 不可啟動寬橫向搜尋，90° 轉向必判 NG！
        qfn_g = np.full((80, 80, 3), (35, 38, 36), dtype=np.uint8)
        cv2.circle(qfn_g, (18, 18), 6, (60, 230, 80), -1)
        qfn_90 = cv2.rotate(qfn_g, cv2.ROTATE_90_CLOCKWISE)  # PIN1 跑到右上 (62, 18)
        qfn_feat = [{"name": "PIN1", "rect": [10, 10, 26, 26], "search_rect": [6, 6, 30, 30], "min_score": 0.70, "tpl": qfn_g[10:26, 10:26].copy()}]
        ok_q90, det_q90 = fpc.check_ref_features(qfn_90, qfn_feat, allow_polarity_band=True)
        assert ok_q90 is False, f"正方形 QFN IC 90° 誤轉必須嚴格判 NG：{det_q90}"

        # 3) 端對端 GUI 比對實測：2片拼板深色電感（Unit1 綠點橫移+26px 應鎖中 OK；Unit2 180°反向應 NG）
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)

        def _draw_inductor(canvas, cx, cy, dot_dx, dot_dy):
            # 外圈黑縫 + 深藍綠本體 (92x140) + 頂端微亮銅邊 + 亮綠點
            cv2.rectangle(canvas, (cx - 46, cy - 70), (cx + 46, cy + 70), (34, 46, 34), -1)
            cv2.rectangle(canvas, (cx - 45, cy - 69), (cx + 45, cy + 69), (46, 60, 48), 2)
            cv2.rectangle(canvas, (cx - 42, cy - 71), (cx + 42, cy - 66), (40, 110, 165), -1)
            # 綠點 (22x26)
            dx0, dy0 = cx + dot_dx - 11, cy + dot_dy - 13
            cv2.rectangle(canvas, (dx0, dy0), (dx0 + 22, dy0 + 26), (55, 225, 85), -1)

        def _draw_unit_bg(canvas, ux, uy):
            cv2.rectangle(canvas, (ux + 4, uy + 4), (ux + 246, uy + 276), (30, 30, 30), 2)
            # 四角固定銅墊與鄰近電容，確保單片相位對位鎖在基板上而非單一綠點
            cv2.rectangle(canvas, (ux + 12, uy + 14), (ux + 56, uy + 48), (185, 190, 182), -1)
            cv2.rectangle(canvas, (ux + 194, uy + 14), (ux + 238, uy + 48), (185, 190, 182), -1)
            cv2.rectangle(canvas, (ux + 12, uy + 230), (ux + 56, uy + 264), (175, 180, 190), -1)
            cv2.rectangle(canvas, (ux + 194, uy + 230), (ux + 238, uy + 264), (175, 180, 190), -1)

        img_g = np.full((340, 620, 3), (8, 8, 8), dtype=np.uint8)
        for ux in (40, 290):
            _draw_unit_bg(img_g, ux, 30)
            _draw_inductor(img_g, ux + 125, 170, dot_dx=-16, dot_dy=+38)  # 綠點在左下
        img_gp = os.path.join(tmp, "ind_gold.png")
        fpc.imwrite_any(img_gp, img_g)

        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_IND_LOCK")
        win.ed_bd.setText("BD01")
        win.load_image(img_gp, source="program")
        win.ppm = win.ppm_x = win.ppm_y = 100.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(2)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(2.5)
        win.sp_uh.setValue(2.8)
        win.sp_pitch_x.setValue(2.9)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentIndex(2)  # lt
        win.ck_fx.setChecked(False)
        win.ck_fy.setChecked(False)
        win.ck_r90.setChecked(False)
        win.recipe["coords"]["rows"] = [
            {"ref": "L1611", "x": 1.25, "y": 1.40, "rot": 180.0, "spec": "PIND_0605_LOCK", "need_pin1": True},
        ]
        win.recipe["crop_mm"] = {"L1611": [1.04, 1.52], "*": 1.0}
        win.ed_crop.setText("L1611=1.04x1.52")
        win.box = (40.0, 30.0, 540.0, 280.0)
        win.ui_to_recipe()
        win.ensure_geo()
        win.ck_auto_blob_snap.setChecked(False)
        win.build_golden()
        g_main = win.golden["refs"]["L1611"][0]
        # 故意給予舊程式常見的「極緊 PIN1 搜尋框」（僅包覆左下角綠點 ±6px）
        mh, mw = g_main.shape[:2]
        pr = (mw // 2 - 16 - 14, mh // 2 + 38 - 16, mw // 2 - 16 + 14, mh // 2 + 38 + 16)
        sr = (max(0, pr[0] - 6), max(0, pr[1] - 6), min(mw, pr[2] + 6), min(mh, pr[3] + 6))
        assert win.add_ref_feature("L1611", "PIN1", pr, g_main[pr[1]:pr[3], pr[0]:pr[2]].copy(), 0.70, search_rect=sr)
        win.save_recipe(save_as=False)

        # 建立待測板：Unit 1 綠點橫向印偏 +28px（仍在底端同極性半邊！）；Unit 2 180° 反向（綠點跑到頂端！）
        img_t = np.full((340, 620, 3), (8, 8, 8), dtype=np.uint8)
        for u_no in (1, 2):
            ur = win.unit_rect_by_no(u_no)
            ux, uy = int(round(ur[0])), int(round(ur[1]))
            _draw_unit_bg(img_t, ux, uy)
            if u_no == 1:
                _draw_inductor(img_t, ux + 125, uy + 140, dot_dx=+12, dot_dy=+38)  # 橫移 +28px (良)
            else:
                _draw_inductor(img_t, ux + 125, uy + 140, dot_dx=+16, dot_dy=-38)  # 180° 反向 (不良!)
        img_tp = os.path.join(tmp, "ind_live.png")
        fpc.imwrite_any(img_tp, img_t)
        win.load_image(img_tp, source="compare")
        win.box = (40.0, 30.0, 540.0, 280.0)
        win.ensure_geo()
        win.sp_search.setValue(0.45)  # 大搜尋框 ±45px
        win.ck_multi_light.setChecked(False)
        win.run_compare()

        rmap = {r["unit"]: r for r in win.results}
        assert rmap[1]["off"] <= 3.0, f"Unit 1 電感主框不可被橫移綠點拉偏，實得 off={rmap[1]['off']}px"
        assert rmap[1]["feat_ok"] is True and rmap[1]["score"] >= 0.72 and rmap[1]["status"] == "OK", f"Unit 1 同極性橫移綠電感應直接 PASS：{rmap[1]}"
        assert rmap[2]["feat_ok"] is False and rmap[2]["status"] == "NG" and "特徵異常" in rmap[2]["ng_reason"], f"Unit 2 180° 反向電感必須嚴格判 NG：{rmap[2]}"

        # 4) 驗證復判「只列差品 (NG)」過濾 OK(二次檢)/OK(過篩) + ◀/▶ 左右鍵嚴格於未復判差品間循環跳躍
        def _mk(u, rf, st, ov=""):
            return {
                "unit": u, "ref": rf, "spec_key": rf, "score": 0.50 if st == "NG" else 0.90,
                "primary_score": 0.50, "sec_score": None, "off": 1.0, "max_off_px": 0.0,
                "spec_feat_min": 0.0, "off_ok": True, "status": st, "override": ov,
                "gx": 165.0, "gy": 170.0, "s": 100.0, "sx": 104.0, "sy": 152.0,
                "cx_local": 125.0, "cy_local": 140.0, "sw_gold": 104.0, "sh_gold": 152.0,
                "best_idx": 0, "align_src": "相位", "feat_ok": st != "NG", "feat_note": "",
                "ng_reasons": ["測試異常"] if st == "NG" else [], "ng_reason": "測試異常" if st == "NG" else "",
                "breakdown": {}, "light_tag": "多光譜(G)" if st == "OK(二次檢)" else "", "recheck_note": "",
            }

        win.results = [
            _mk(1, "C01", "OK"),
            _mk(1, "L1604", "OK(二次檢)"),
            _mk(1, "L1606", "NG"),                  # idx 2: 未復判 NG #1
            _mk(1, "L1608", "OK(二次檢)"),
            _mk(1, "L1609", "NG", ov="OK(人判)"),    # idx 4: 已人工覆判
            _mk(1, "L1610", "OK(過篩)"),
            _mk(1, "L1611", "NG"),                  # idx 6: 未復判 NG #2
            _mk(1, "L1612", "OK(二次檢)"),
        ]
        win.ck_only_ng.setChecked(True)
        win.fill_results()
        vis_refs = [win.tb_res.item(r, 1).text() for r in range(win.tb_res.rowCount())]
        assert vis_refs == ["L1606", "L1609", "L1611"], f"勾選只列差品時不應混入 OK(二次檢)/OK(過篩)：{vis_refs}"

        # 從 L1606 (row 0) 按 ▶ → 必須直接略過已覆判之 L1609 (row 1) 跳到 L1611 (row 2)！
        win.tb_res.selectRow(0)
        win._step_result(1)
        assert win.cur_result()["ref"] == "L1611", f"按 ▶ 應跳至下一筆未復判差品 L1611，實得 {win.cur_result()['ref']}"
        win._step_result(1)
        assert win.cur_result()["ref"] == "L1606", f"末筆按 ▶ 應循環回第一筆未復判差品 L1606，實得 {win.cur_result()['ref']}"
        win._step_result(-1)
        assert win.cur_result()["ref"] == "L1611", f"首筆按 ◀ 應循環至最後一筆未復判差品 L1611，實得 {win.cur_result()['ref']}"

        # 取消勾選顯示全表（混有 OK / OK(二次檢)）時，按 ◀ / ▶ 仍直接於未復判差品 L1606 ↔ L1611 間跳躍！
        win.ck_only_ng.setChecked(False)
        win.fill_results()
        assert win.tb_res.rowCount() == 8
        win.tb_res.selectRow(0)  # 停在 OK 的 C01
        win._step_result(1)
        assert win.cur_result()["ref"] == "L1606"
        win._step_result(1)
        assert win.cur_result()["ref"] == "L1611"
        win._step_result(-1)
        assert win.cur_result()["ref"] == "L1606"

        # 5) 驗證頂部「依 Device / BD / 機型 / 製程 / 製程種類 五段鍵入與即時搜尋」開啟程式流程
        seg_progs = [
            "6-33A-BD01-ALL-SMT-未切割",
            "6-33A-BD02-PARMI-SMT1-Re-con",
            "6-33B-BD01-TRI-SMT1-單顆",
            "9-99Z-BD05-ALL-SMT-未切割",
        ]
        for sp in seg_progs:
            pdir = os.path.join(shared, sp)
            os.makedirs(pdir, exist_ok=True)
            with open(os.path.join(pdir, "recipe.json"), "w", encoding="utf-8") as f:
                json.dump(fpc.default_recipe(sp), f)
        win.refresh_bd(silent=True)

        # 依 Device 模糊搜尋 "6-33" → 精準篩出 3 支
        win.ed_find_device.setText("6-33")
        assert win.cb_program.count() == 3 and "3/" in win.lb_prog_cnt.text(), f"Device='6-33' 應篩出 3 支：{win.cb_program.count()}"
        # 疊加 BD / 機型 / 製程 / 製程種類 → 鎖定唯一目標並自動帶入下拉，直接呼叫 load_recipe() 開啟！
        win.ed_find_bd.setText("BD02")
        win.cb_find_model.setCurrentIndex(win.cb_find_model.findData("PARMI"))
        win.cb_find_proc.setCurrentIndex(win.cb_find_proc.findData("SMT1"))
        win.cb_find_type.setCurrentIndex(win.cb_find_type.findData("Re-con"))
        assert win.cb_program.count() == 1
        assert win.cb_program.currentText() == "6-33A-BD02-PARMI-SMT1-Re-con"
        assert win.load_recipe() is True and win.loaded_program_name == "6-33A-BD02-PARMI-SMT1-Re-con"

        # 清除篩選 → 恢復顯示全部程式
        win._clear_program_segment_filter()
        assert win.cb_program.count() == len(win.all_programs) and win.cb_find_model.currentData() == ""

        # 維護選項新增製程 → 頂部搜尋列 cb_find_proc 自動同步新增，且索引 0 維持「全部」
        win.ed_opt_proc.setText("SMT9")
        win.opt_add("process")
        assert win.cb_find_proc.itemText(0) == "全部" and win.cb_find_proc.findData("SMT9") > 0

        win.ed_find_device.setText("6-33")
        win.ck_only_ng.setChecked(True)
        win.fill_results()
        win.cmp_tabs.setCurrentIndex(1)
        win.show()
        app.processEvents()
        # 驗證「程式名稱」與下拉已移至「清除篩選」右側同一列，且無截斷
        assert win.lb_prog_cnt.x() > win.btn_clear_prog_filter.x(), "程式名稱標籤應在清除篩選右側"
        assert win.cb_program.x() > win.lb_prog_cnt.x(), "程式名稱下拉應在程式名稱標籤右側"
        assert abs(win.cb_program.y() - win.btn_clear_prog_filter.y()) <= 6, "程式名稱與清除篩選應位於同一列"

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            win.grab().save(os.path.join(shot_dir, "v24_header_2row_clean.png"))

        win.close()
        print("[PASS] 深色電感本體鎖中不追綠點 + 長方形同極性端Lab色度PIN1驗證(180°/缺點/假色點/方形IC90°必NG) + 偏移PIN1本體分數還原 + 復判只列差品與◀/▶嚴格跳躍NG + 五段程式搜尋列 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_rainbow_passive_16grid_shape_picker_and_spec_channel_binding():
    """驗證「彩虹色小被動元件按鈕 + 4×4 十六宮格色差選形浮動視窗 + 品名色差通道綁定與實際套用」：
    1. `_make_rainbow_passive_icon` 繪製清晰彩虹被動元件圖示（含多色相彩條與左右銀色焊端）。
    2. `extract_rainbow_shape_candidates` 在深色電感＋亮橘焊盤＋亮白鄰件場景下：
       - body 模式透過 `lab_no_pad` 精準分離純深色本體（排除亮橘焊盤），且 NMS 去重不重複塞垃圾格（<=16 格）。
       - pin1 模式於橘框內精準分離綠色 PIN1 極性點。
    3. `PatchCropFloatingWindow` 橘／藍框調整列具備彩虹被動元件小按鈕 (`btn_rainbow_shapes`)，
       點擊即時開啟非模態 4×4 十六宮格視窗 (`ShapePicker16Window`)，未用格位自動反灰 (`—`)。
    4. 點選並套用本體／PIN1 候選形狀後：
       - 橘框與 PIN1 紅框立即更新，並將所選彩虹色差通道 (`body_channel` / `pin1_channel`) 寫入 `spec_rules[spec_key]` 與 `recipe.json`。
       - 後續調整偏移／特徵規格 (`_set_spec_rule`) 絕不覆蓋已綁定之色差通道。
       - 群組同步 (`update_ref_orange_box`) 沿用該品名綁定通道自動拉正偏位同品名元件，且實機比對同極性偏移過關、180° 反向必判 NG。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_rainbow16_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        # 1) 驗證彩虹被動元件向量圖示包含豐富多色相（非純灰／單色）
        ico = fpc._make_rainbow_passive_icon(26)
        assert not ico.isNull()
        pm = ico.pixmap(26, 26)
        assert pm.width() == 26 and pm.height() == 26
        qimg = pm.toImage().convertToFormat(fpc.QImage.Format_RGBA8888)
        arr = np.frombuffer(qimg.constBits(), dtype=np.uint8).reshape((26, 26, 4)).copy()
        rgb = arr[:, :, :3]
        alpha = arr[:, :, 3]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat_px = hsv[(alpha > 180) & (hsv[:, :, 1] > 120)]
        assert len(sat_px) >= 40, f"彩虹元件本體應包含明顯高飽和彩條像素，實得 {len(sat_px)}"
        hue_bins = len(set(int(h // 25) for h in sat_px[:, 0]))
        assert hue_bins >= 4, f"彩虹本體應涵蓋多段色相（紅橘黃綠藍紫），實得 {hue_bins} 段"

        # 2) 建立擬真高解析深色電感場景（黑綠底板 + 深灰電感本體 + 上下亮橘焊盤 + 綠 PIN1 點 + 右側亮白鄰件）
        def _draw_ind_scene(canvas, cx, cy, dot_dx=-16, dot_dy=+44, add_neighbor=True):
            cx, cy = int(cx), int(cy)
            # 上下亮橘焊盤（模擬會誤導普通分割的金屬反光焊盤）
            cv2.rectangle(canvas, (cx - 34, cy - 96), (cx + 34, cy - 74), (35, 140, 230), -1)
            cv2.rectangle(canvas, (cx - 34, cy + 74), (cx + 34, cy + 96), (35, 140, 230), -1)
            # 深炭綠電感本體（100x150 px）
            cv2.rectangle(canvas, (cx - 50, cy - 75), (cx + 50, cy + 75), (56, 62, 54), -1)
            cv2.rectangle(canvas, (cx - 50, cy - 75), (cx + 50, cy + 75), (78, 86, 76), 2)
            cv2.rectangle(canvas, (cx - 34, cy - 20), (cx + 34, cy + 20), (66, 74, 64), -1)
            # 亮綠 PIN1 極性點
            cv2.circle(canvas, (cx + dot_dx, cy + dot_dy), 12, (40, 210, 48), -1)
            cv2.circle(canvas, (cx + dot_dx - 2, cy + dot_dy - 2), 4, (130, 245, 130), -1)
            if add_neighbor:
                # 右側相鄰高反差亮白電容（不可被誤當目標本體）
                cv2.rectangle(canvas, (cx + 76, cy - 58), (cx + 122, cy + 58), (226, 228, 224), -1)
                cv2.rectangle(canvas, (cx + 76, cy - 58), (cx + 122, cy - 42), (175, 185, 195), -1)
                cv2.rectangle(canvas, (cx + 76, cy + 42), (cx + 122, cy + 58), (175, 185, 195), -1)

        patch = np.full((260, 260, 3), (15, 20, 16), dtype=np.uint8)
        _draw_ind_scene(patch, 128, 131, dot_dx=-16, dot_dy=+44, add_neighbor=True)
        true_body_rect = [78, 56, 178, 206]
        true_pin1_rect = [98, 161, 126, 189]
        init_orange = (66, 48, 166, 198)  # 故意偏位（-12, -8）

        body_cands = fpc.extract_rainbow_shape_candidates(
            patch, roi_rect=(12, 10, 248, 250), orange_rect=init_orange,
            ppm_x=100.0, ppm_y=100.0, target_mode="body", max_items=16,
        )
        assert 2 <= len(body_cands) <= 16, f"body 模式應回傳 2~16 種去重候選，實得 {len(body_cands)}"
        # 驗證同通道無過度重疊重複格
        for i in range(len(body_cands)):
            for j in range(i + 1, len(body_cands)):
                if body_cands[i]["channel"] == body_cands[j]["channel"]:
                    assert fpc._rect_iou(body_cands[i]["rect"], body_cands[j]["rect"]) < 0.82
        # 驗證 `lab_no_pad` 候選能精準框到純深色本體（排除亮橘焊盤）
        nopad_cands = [c for c in body_cands if c["channel"] == "lab_no_pad"]
        assert nopad_cands, f"應包含 lab_no_pad 候選：{[c['channel'] for c in body_cands]}"
        best_nopad_iou = max(fpc._rect_iou(c["rect"], true_body_rect) for c in nopad_cands)
        assert best_nopad_iou >= 0.78, f"lab_no_pad 應精準分離純本體（不含上下亮橘焊盤），實得 IoU={best_nopad_iou:.3f}, rects={[c['rect'] for c in nopad_cands]}"

        pin1_cands = fpc.extract_rainbow_shape_candidates(
            patch, roi_rect=true_body_rect, orange_rect=true_body_rect,
            ppm_x=100.0, ppm_y=100.0, target_mode="pin1", max_items=16,
        )
        assert 1 <= len(pin1_cands) <= 16, f"pin1 模式應回傳候選極性點，實得 {len(pin1_cands)}"
        best_pin1_cand = max(pin1_cands, key=lambda c: fpc._rect_iou(c["rect"], true_pin1_rect))
        best_pin1_iou = fpc._rect_iou(best_pin1_cand["rect"], true_pin1_rect)
        assert best_pin1_iou >= 0.55, f"pin1 模式應抓到綠色極性點，實得 IoU={best_pin1_iou:.3f}, rect={best_pin1_cand['rect']}"

        # 若實機使用者截圖存在於磁碟，亦抽驗執行零報錯且能抽出有效形狀
        real_photo = "/home/antigravity/upload/6f4f9347-d7ef-4b90-b530-00f9457d4062/image.png"
        if os.path.isfile(real_photo):
            rim = fpc.imread_any(real_photo)
            if rim is not None and rim.shape[0] > 200 and rim.shape[1] > 200:
                rh_r, rw_r = rim.shape[:2]
                sub_r = rim[int(rh_r * 0.25):int(rh_r * 0.75), int(rw_r * 0.25):int(rw_r * 0.75)]
                rc = fpc.extract_rainbow_shape_candidates(sub_r, ppm_x=100.0, ppm_y=100.0, target_mode="body", max_items=16)
                assert 1 <= len(rc) <= 16

        # 3) 端到端 GUI 測試：彩虹小按鈕 → 16 宮格浮動視窗 → 套用本體與 PIN1 → 綁定品名色差通道 → 群組追中與實機比對
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_RB16")
        win.ed_bd.setText("BD01")
        win.ppm = win.ppm_x = win.ppm_y = 100.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(2)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(3.1)
        win.sp_uh.setValue(2.8)
        win.sp_pitch_x.setValue(3.5)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentText("左上 lt")
        win.ck_fy.setChecked(False)
        win.ck_fx.setChecked(False)
        win.ck_r90.setChecked(False)
        spec_ind = "PIND_0605_2P_0.47uH"
        win.recipe["coords"]["rows"] = [
            {"ref": "L1600", "x": 0.80, "y": 1.34, "rot": 0.0, "spec": spec_ind, "need_pin1": True},
            {"ref": "L1601", "x": 2.44, "y": 1.36, "rot": 0.0, "spec": spec_ind, "need_pin1": True},
        ]
        win.ed_crop.setText("L=1.0")
        win.box = (40.0, 30.0, 660.0, 280.0)
        win.ck_auto_blob_snap.setChecked(False)  # 先故意不拉正，保留偏位讓彩虹 16 宮格大顯身手
        win.ui_to_recipe()
        win.img = np.full((340, 740, 3), (15, 20, 16), dtype=np.uint8)
        win.ensure_geo()
        ur1 = win.unit_rect_by_no(1)
        ur2 = win.unit_rect_by_no(2)

        board_g = np.full((340, 740, 3), (15, 20, 16), dtype=np.uint8)
        for ur in (ur1, ur2):
            ux_i, uy_i = int(round(ur[0])), int(round(ur[1]))
            cv2.rectangle(board_g, (ux_i + 4, uy_i + 4), (ux_i + 306, uy_i + 276), (70, 80, 70), 3)
            cv2.circle(board_g, (ux_i + 20, uy_i + 22), 8, (50, 200, 220), -1)
            cv2.circle(board_g, (ux_i + 290, uy_i + 258), 8, (50, 200, 220), -1)
            # L1600 實物中心 (ux+90, uy+140)（偏離 CAD +10, +6）；L1601 實物中心 (ux+230, uy+140)（偏離 CAD -14, +4）
            _draw_ind_scene(board_g, ux_i + 90, uy_i + 140, dot_dx=-16, dot_dy=+44, add_neighbor=False)
            _draw_ind_scene(board_g, ux_i + 230, uy_i + 140, dot_dx=-16, dot_dy=+44, add_neighbor=False)
        img_gp = os.path.join(tmp, "rb_gold.png")
        fpc.imwrite_any(img_gp, board_g)
        win.load_image(img_gp)
        win.box = (40.0, 30.0, 660.0, 280.0)
        win.ensure_geo()
        win.save_recipe(save_as=False)
        win.build_golden()

        # 開啟 L1600 的橘／藍框編輯視窗
        win.crop_win.open_for_alt(
            "L1600", patch, part_no=spec_ind, src_label="test", unit_no=1,
            orange_rect=init_orange, cur_w_mm=1.0, cur_h_mm=1.5, ppm_x=100.0, ppm_y=100.0, search_mm=0.55,
            rot_deg=0.0,
        )
        app.processEvents()
        assert win.crop_win.isVisible()
        assert win.crop_win.btn_rainbow_shapes.isVisible() and not win.crop_win.btn_rainbow_shapes.icon().isNull()
        assert win.crop_win.btn_rainbow_pin1.isVisible() and not win.crop_win.shape_picker_win.isVisible()

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            win.crop_win.grab().save(os.path.join(shot_dir, "v21_crop_win_rainbow_btn.png"))

        # 點擊彩虹被動元件小按鈕 → 開啟 4×4 十六宮格浮動視窗
        win.crop_win.btn_rainbow_shapes.click()
        app.processEvents()
        spw = win.crop_win.shape_picker_win
        assert spw.isVisible() and spw._target_mode == "body"
        n_cands = len(spw._candidates)
        assert 2 <= n_cands <= 16
        assert all(spw.tiles[i].isEnabled() for i in range(n_cands))
        assert all(not spw.tiles[i].isEnabled() and spw.tiles[i].lb_img.text() == "—" for i in range(n_cands, 16))
        if shot_dir:
            spw.grab().save(os.path.join(shot_dir, "v21_rainbow_16grid_picker.png"))

        # 選取 `lab_no_pad` 候選並套用 → 橘框即時對齊純深色本體，且綁定 `body_channel="lab_no_pad"` 至品名規格
        nopad_idx = max(
            (i for i, c in enumerate(spw._candidates) if c["channel"] == "lab_no_pad"),
            key=lambda i: fpc._rect_iou(spw._candidates[i]["rect"], true_body_rect),
        )
        spw._on_tile_selected(nopad_idx)
        assert spw.ck_bind_spec.isChecked()
        assert spw._apply_current() is True
        assert not spw.isVisible(), "套用後 16 宮格應自動關閉"
        assert win.crop_win._orange_dragged is True
        assert fpc._rect_iou(win.crop_win._orange_rect, true_body_rect) >= 0.78
        sk, bch, pch = win._get_spec_channels("L1600")
        assert sk == spec_ind and bch == "lab_no_pad" and pch == ""
        assert fpc.rainbow_channel_label("lab_no_pad") in win.crop_win.lb_spec_rule_key.text()

        # 切換到 PIN1 彩虹按鈕 → 於橘框內抓綠點並套用綁定 pin1_channel
        win.crop_win.btn_rainbow_pin1.click()
        app.processEvents()
        assert spw.isVisible() and spw._target_mode == "pin1" and len(spw._candidates) >= 1
        pin1_idx = max(
            range(len(spw._candidates)),
            key=lambda i: fpc._rect_iou(spw._candidates[i]["rect"], true_pin1_rect),
        )
        spw._on_tile_selected(pin1_idx)
        chosen_pin1_ch = spw._candidates[pin1_idx]["channel"]
        assert spw._apply_current() is True
        assert win.crop_win._alt_feat_rect is not None
        assert fpc._rect_iou(win.crop_win._alt_feat_rect, true_pin1_rect) >= 0.50
        sk2, bch2, pch2 = win._get_spec_channels("L1600")
        assert sk2 == spec_ind and bch2 == "lab_no_pad" and pch2 == chosen_pin1_ch

        # 修改偏移／特徵分數規格 → 驗證已綁定的 body_channel 與 pin1_channel 絕不被覆寫清空，且寫入 recipe.json！
        win._set_spec_rule(spec_ind, max_offset_px=12.0, feat_min_score=0.58)
        _, bch3, pch3 = win._get_spec_channels("L1601")
        assert bch3 == "lab_no_pad" and pch3 == chosen_pin1_ch, f"_set_spec_rule 不得清掉色差綁定：{(bch3, pch3)}"
        with open(os.path.join(win.bd_dir(create=False), "recipe.json"), "r", encoding="utf-8") as f:
            disk_rec = json.load(f)
        disk_sr = disk_rec["compare"]["spec_rules"][spec_ind]
        assert disk_sr["body_channel"] == "lab_no_pad" and disk_sr["pin1_channel"] == chosen_pin1_ch
        assert disk_sr["max_offset_px"] == 12.0 and disk_sr["feat_min_score"] == 0.58

        # 驗證關閉編輯視窗會連動關閉 16 宮格浮動視窗
        win.crop_win.btn_rainbow_shapes.click()
        assert spw.isVisible()
        win.crop_win.close()
        assert not spw.isVisible()

        # 4) 驗證綁定 `lab_no_pad` 後，群組自動追色差拉正 L1601（原本偏 -14px）精準鎖中本體並同步 PIN1，且實機比對同極性過、180°反向必NG！
        u1x, u1y = int(round(ur1[0])), int(round(ur1[1]))
        l1600_gold_patch = board_g[u1y + 140 - 75:u1y + 140 + 75, u1x + 90 - 50:u1x + 90 + 50].copy()
        assert win.update_ref_orange_box(
            "L1600", 1.0, 1.5, 0.45,
            sync_refs=["L1600", "L1601"],
            center_shift_mm=(0.10, 0.06),  # 把 L1600 從 (0.80,1.34) 拉到實物 (0.90,1.40)
            unit_no=1, reopen_win=False,
            pin1_feature={
                "name": "PIN1", "min_score": 0.58,
                "rect": [18, 103, 50, 135],
                "src_shape": (150, 100),
                "img": l1600_gold_patch[103:135, 18:50].copy(),
            },
            sync_center_shift=False, auto_snap_body=True,
        )
        # 確認 L1601 已被 `lab_no_pad` 群組自動拉正回實物中心（原本 x=2.44 -> 應自動往左拉約 -0.14 mm）
        l1601_off = win.recipe["coords"].get("ref_offset_mm", {}).get("L1601", [0.0, 0.0])
        assert -0.22 <= float(l1601_off[0]) <= -0.08, f"L1601 應沿用綁定 lab_no_pad 通道自動拉正，實得 ref_offset_mm={l1601_off}"

        # 實機比對：Unit 1 L1600/L1601 正常（L1601 綠點同極性橫移 +28px）；Unit 2 L1600 正常、L1601 180° 反向（必判 NG！）
        board_live = np.full((340, 740, 3), (15, 20, 16), dtype=np.uint8)
        for u_no, ur in ((1, ur1), (2, ur2)):
            ux_i, uy_i = int(round(ur[0])), int(round(ur[1]))
            cv2.rectangle(board_live, (ux_i + 4, uy_i + 4), (ux_i + 306, uy_i + 276), (70, 80, 70), 3)
            cv2.circle(board_live, (ux_i + 20, uy_i + 22), 8, (50, 200, 220), -1)
            cv2.circle(board_live, (ux_i + 290, uy_i + 258), 8, (50, 200, 220), -1)
            _draw_ind_scene(board_live, ux_i + 90, uy_i + 140, dot_dx=-16, dot_dy=+44, add_neighbor=False)
            if u_no == 1:
                _draw_ind_scene(board_live, ux_i + 230, uy_i + 140, dot_dx=+12, dot_dy=+44, add_neighbor=False)  # 同極性端橫移 (良品)
            else:
                _draw_ind_scene(board_live, ux_i + 230, uy_i + 140, dot_dx=+16, dot_dy=-44, add_neighbor=False)  # 180° 反向 (不良!)
        img_lp = os.path.join(tmp, "rb_live.png")
        fpc.imwrite_any(img_lp, board_live)
        win.load_image(img_lp, source="compare")
        win.box = (40.0, 30.0, 660.0, 280.0)
        win.ensure_geo()
        win.ck_multi_light.setChecked(False)
        win.run_compare()

        rmap = {(r["unit"], r["ref"]): r for r in win.results}
        assert rmap[(1, "L1600")]["status"] == "OK", rmap[(1, "L1600")]
        assert rmap[(1, "L1601")]["status"] == "OK" and rmap[(1, "L1601")]["feat_ok"] is True, rmap[(1, "L1601")]
        assert rmap[(2, "L1601")]["status"] == "NG" and rmap[(2, "L1601")]["feat_ok"] is False, f"180° 反向絕不可誤過：{rmap[(2, 'L1601')]}"

        win.close()
        print("[PASS] 彩虹色小被動元件按鈕 + 4×4 十六宮格色差選形(本體/PIN1雙模式去重) + 品名色差通道綁定持久化 + 群組拉正與實機比對 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_black_body_chip_resistor_2term_detection_and_snap():
    """驗證黑體雙端 SMD 晶片電阻（01005/0201/0402/0603）完整抓取與鎖中（修復「電阻抓不到／只抓到單端白帽」）：
    1. 直向 0° 黑體電阻（中間純黑 L≈1 與黑底同色 + 上下白銀帽 + 外緣青綠焊腳 + 旁有微弱綠銅線）：
       - 16 宮格 #1 直接抓出完整雙端電阻本體 (`chip_2term`)，另提供「雙端含焊腳」(`chip_2term_pad`) 與「中間黑體」；
       - 嚴格跨通道 NMS 去重（任兩格 IoU < 0.78），徹底杜絕單端白帽佔滿十幾格；
       - 預設自動追中 (`body_channel=""`) 與綁定 `chip_2term` 皆精準拉正回電阻正中心，不被微弱綠銅線或單帽拉偏。
    2. 橫向 90° 帶白色「103」絲印字體的黑體電阻：不被小白字阻擋，仍完整合體抓取。
    3. 密集並排 3 顆直向電阻與 2 顆上下疊放橫向電阻：1-to-1 配對精準各自合體，絕不橫跨誤配鄰件。
    4. 45° 斜向黑體電阻：斜向備援偵測完整合體。
    5. 端到端 GUI 選取 `chip_2term` 綁定品名 → 群組自動拉正 90° 旋轉同品名電阻 → 實機比對（完整電阻 PASS，單帽墓碑／缺件必判 NG）。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_res2term_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        def _draw_black_resistor(canvas, cx, cy, w_short=16, h_long=40, vertical=True, with_fillet=True, silk_text=False):
            cx, cy = int(round(cx)), int(round(cy))
            cap_t = max(6, int(round(h_long * 0.27)))
            half_s = w_short // 2
            half_l = h_long // 2
            if vertical:
                if with_fillet:
                    cv2.rectangle(canvas, (cx - half_s, cy - half_l - 6), (cx + half_s, cy - half_l), (110, 145, 78), -1)
                    cv2.rectangle(canvas, (cx - half_s, cy + half_l), (cx + half_s, cy + half_l + 6), (110, 145, 78), -1)
                # 純黑電阻中體（L≈1，與黑底板完全同暗！）
                cv2.rectangle(canvas, (cx - half_s, cy - half_l + cap_t), (cx + half_s, cy + half_l - cap_t), (1, 1, 2), -1)
                # 上下亮白銀金屬端帽
                cv2.rectangle(canvas, (cx - half_s, cy - half_l), (cx + half_s, cy - half_l + cap_t), (228, 240, 244), -1)
                cv2.rectangle(canvas, (cx - half_s, cy + half_l - cap_t), (cx + half_s, cy + half_l), (228, 240, 244), -1)
                if silk_text:
                    cv2.rectangle(canvas, (cx - 2, cy - 2), (cx + 2, cy + 2), (220, 220, 220), -1)
            else:
                if with_fillet:
                    cv2.rectangle(canvas, (cx - half_l - 6, cy - half_s), (cx - half_l, cy + half_s), (110, 145, 78), -1)
                    cv2.rectangle(canvas, (cx + half_l, cy - half_s), (cx + half_l + 6, cy + half_s), (110, 145, 78), -1)
                cv2.rectangle(canvas, (cx - half_l + cap_t, cy - half_s), (cx + half_l - cap_t, cy + half_s), (1, 1, 2), -1)
                cv2.rectangle(canvas, (cx - half_l, cy - half_s), (cx - half_l + cap_t, cy + half_s), (228, 240, 244), -1)
                cv2.rectangle(canvas, (cx + half_l - cap_t, cy - half_s), (cx + half_l, cy + half_s), (228, 240, 244), -1)
                if silk_text:
                    # 模擬 0603/0805 電阻黑體中央小白字「103」
                    cv2.putText(canvas, "103", (cx - 10, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (235, 235, 235), 1, cv2.LINE_AA)

        # 1) 直向 0° 01005 黑體電阻 + 旁有微弱暗綠 PCB 銅線
        roi_v = np.full((110, 70, 3), (2, 3, 2), dtype=np.uint8)
        cv2.rectangle(roi_v, (18, 0), (30, 110), (4, 18, 9), -1)  # 模擬實際板面貫穿整圖的微弱暗綠銅線
        _draw_black_resistor(roi_v, 36, 56, w_short=16, h_long=40, vertical=True, with_fillet=True)
        true_v_rect = [28, 36, 44, 76]
        cands_v = fpc.extract_rainbow_shape_candidates(
            roi_v, roi_rect=(0, 0, 70, 110), orange_rect=(26, 34, 46, 78),
            ppm_x=80.0, ppm_y=80.0, target_mode="body", max_items=16,
        )
        assert len(cands_v) >= 3
        assert cands_v[0]["channel"] == "chip_2term" and cands_v[0]["shape_tag"] == "雙端電阻本體", f"#1 應為雙端電阻本體：{cands_v[:3]}"
        assert fpc._rect_iou(cands_v[0]["rect"], true_v_rect) >= 0.85, f"雙端電阻本體框應精準包覆整顆電阻：{cands_v[0]['rect']} vs {true_v_rect}"
        assert any(c["channel"] == "chip_2term_pad" for c in cands_v), "應提供雙端含焊腳選項"
        assert any(c["shape_tag"] == "中間黑體" for c in cands_v), "應提供中間黑體選項"
        # 驗證嚴格跨通道去重（絕不再出現 7 格重複下焊帽！）
        for i in range(len(cands_v)):
            for j in range(i + 1, len(cands_v)):
                assert fpc._rect_iou(cands_v[i]["rect"], cands_v[j]["rect"]) < 0.78, (
                    f"16 宮格不應出現過度重疊重複格：#{i+1} {cands_v[i]['rect']} vs #{j+1} {cands_v[j]['rect']}"
                )
        # 驗證偏位鎖中：不論預設空通道、chip_2term（去焊腳 16×40）或 chip_2term_pad（含焊腳 16×52），都能把偏位 (-5, -7) 精準拉回整顆電阻正中心（不滑去微弱綠銅線！）
        for ch_k, bw_k, bh_k in (("", 16, 40), ("chip_2term", 16, 40), ("chip_2term_pad", 16, 52)):
            sdx, sdy, ssc, stag = fpc._snap_component_body_near_coord(
                roi_v, 36.0 - 5.0, 56.0 - 7.0, bw_k, bh_k, ppm_x=80.0, ppm_y=80.0, body_channel=ch_k,
            )
            assert stag != "none" and abs(sdx - 5.0) <= 2.5 and abs(sdy - 7.0) <= 3.0, (
                f"電阻鎖中失敗(ch={ch_k!r})：expected (+5,+7), got ({sdx:+.1f},{sdy:+.1f}), tag={stag}"
            )

        # 2) 橫向 90° 帶白色絲印「103」黑體電阻（0603/0805）
        roi_h = np.full((90, 140, 3), (3, 4, 3), dtype=np.uint8)
        _draw_black_resistor(roi_h, 72, 46, w_short=30, h_long=74, vertical=False, with_fillet=False, silk_text=True)
        true_h_rect = [35, 31, 109, 61]
        pairs_h, _ = fpc._find_two_terminal_chip_pairs(roi_h, level="tight")
        assert len(pairs_h) == 1 and pairs_h[0]["orient"] == "H", f"帶白字 103 橫向電阻應準確合體：{pairs_h}"
        assert fpc._rect_iou(pairs_h[0]["rect"], true_h_rect) >= 0.85

        # 3) 密集並排 3 顆直向電阻 & 2 顆上下疊放橫向電阻：絕不跨鄰件誤配！
        arr_v = np.full((110, 120, 3), (2, 3, 2), dtype=np.uint8)
        for rx_c in (28, 56, 84):
            _draw_black_resistor(arr_v, rx_c, 55, w_short=16, h_long=42, vertical=True, with_fillet=False)
        pv, _ = fpc._find_two_terminal_chip_pairs(arr_v, level="tight")
        assert len(pv) == 3 and all(p["orient"] == "V" for p in pv), f"並排 3 顆直向電阻應各自獨立直向合體：{pv}"

        arr_h = np.full((120, 110, 3), (2, 3, 2), dtype=np.uint8)
        for ry_c in (36, 74):
            _draw_black_resistor(arr_h, 55, ry_c, w_short=16, h_long=42, vertical=False, with_fillet=False)
        ph, _ = fpc._find_two_terminal_chip_pairs(arr_h, level="tight")
        assert len(ph) == 2 and all(p["orient"] == "H" for p in ph), f"上下 2 顆橫向電阻應各自橫向合體不可縱向誤配：{ph}"

        # 4) 45° 斜向黑體電阻
        rot_im = np.full((120, 120, 3), (2, 3, 2), dtype=np.uint8)
        _draw_black_resistor(rot_im, 60, 60, w_short=18, h_long=46, vertical=True, with_fillet=False)
        M45 = cv2.getRotationMatrix2D((60.0, 60.0), 45.0, 1.0)
        rot_45 = cv2.warpAffine(rot_im, M45, (120, 120), borderValue=(2, 3, 2))
        p45, _ = fpc._find_two_terminal_chip_pairs(rot_45, level="tight")
        assert len(p45) == 1 and p45[0]["orient"] == "D", f"45° 斜向黑體電阻應由斜向備援完整偵測：{p45}"

        # 5) 實機端到端：GUI 選取 chip_2term → 綁定品名 → 群組自動拉正 90° 旋轉同品名電阻 → 比對（完整過、單帽墓碑必 NG！）
        shared = os.path.join(tmp, "shared")
        os.makedirs(shared, exist_ok=True)
        win = fpc.Main()
        win.ed_root.setText(shared)
        win.ed_device.setText("DEV_RES")
        win.ed_bd.setText("BD01")
        win.ppm = win.ppm_x = win.ppm_y = 80.0
        win.ppm_is_preview = False
        win.sp_rows.setValue(1)
        win.sp_cols.setValue(2)
        win.sp_blocks.setValue(1)
        win.sp_uw.setValue(2.5)
        win.sp_uh.setValue(2.0)
        win.sp_pitch_x.setValue(3.0)
        win.cb_unit.setCurrentText("mm")
        win.cb_origin.setCurrentText("左上 lt")
        win.ck_fy.setChecked(False)
        win.ck_fx.setChecked(False)
        win.ck_r90.setChecked(False)
        spec_res = "RES_01005_2P_100Ohm_1%_T=0.13"
        # R0602(0° 直向，偏離 CAD +5,+6 px)，R0603(90° 橫向，偏離 CAD -7,+4 px)
        win.recipe["coords"]["rows"] = [
            {"ref": "R0602", "x": 0.70, "y": 0.90, "rot": 0.0, "spec": spec_res},
            {"ref": "R0603", "x": 1.80, "y": 0.95, "rot": 90.0, "spec": spec_res},
        ]
        win.ed_crop.setText("R=0.22x0.50")
        win.box = (30.0, 20.0, 440.0, 160.0)
        win.ck_auto_blob_snap.setChecked(False)
        win.ui_to_recipe()
        win.img = np.full((220, 520, 3), (2, 3, 2), dtype=np.uint8)
        win.ensure_geo()
        ur1 = win.unit_rect_by_no(1)
        ur2 = win.unit_rect_by_no(2)

        bg_gold = np.full((220, 520, 3), (2, 3, 2), dtype=np.uint8)
        for ur in (ur1, ur2):
            ux_i, uy_i = int(round(ur[0])), int(round(ur[1]))
            cv2.rectangle(bg_gold, (ux_i + 3, uy_i + 3), (ux_i + 196, uy_i + 156), (65, 75, 65), 2)
            cv2.circle(bg_gold, (ux_i + 16, uy_i + 16), 5, (50, 200, 220), -1)
            cv2.circle(bg_gold, (ux_i + 184, uy_i + 144), 5, (50, 200, 220), -1)
            _draw_black_resistor(bg_gold, ux_i + 61, uy_i + 78, w_short=16, h_long=40, vertical=True, with_fillet=True)
            _draw_black_resistor(bg_gold, ux_i + 137, uy_i + 80, w_short=16, h_long=40, vertical=False, with_fillet=True)
        gp_res = os.path.join(tmp, "res_gold.png")
        fpc.imwrite_any(gp_res, bg_gold)
        win.load_image(gp_res)
        win.box = (30.0, 20.0, 440.0, 160.0)
        win.ensure_geo()
        win.save_recipe(save_as=False)
        win.build_golden()

        # GUI 點彩虹鈕選 #1 雙端晶片(去焊腳) 並綁定至 RES_01005 品名
        win.crop_win.open_for_alt(
            "R0602", roi_v, part_no=spec_res, orange_rect=(26, 34, 46, 78),
            cur_w_mm=0.25, cur_h_mm=0.55, ppm_x=80.0, ppm_y=80.0, search_mm=0.45,
        )
        win.crop_win.btn_rainbow_shapes.click()
        app.processEvents()
        spw = win.crop_win.shape_picker_win
        assert spw.isVisible() and spw._candidates[0]["channel"] == "chip_2term"
        assert spw._apply_current() is True
        _, bch_r, _ = win._get_spec_channels("R0603")
        assert bch_r == "chip_2term"
        win.crop_win.close()

        # 群組同步 R0602 + R0603 → R0603（90° 橫向，原偏 -7,+4）應沿用 chip_2term 自動拉正！
        assert win.update_ref_orange_box(
            "R0602", 0.22, 0.50, 0.35, sync_refs=["R0602", "R0603"],
            center_shift_mm=(5.0 / 80.0, 6.0 / 80.0), unit_no=1, reopen_win=False,
            sync_center_shift=False, auto_snap_body=True,
        )
        r603_off = win.recipe["coords"].get("ref_offset_mm", {}).get("R0603", [0.0, 0.0])
        assert -0.15 <= float(r603_off[0]) <= -0.04, f"90° 橫向 R0603 應沿用 chip_2term 自動拉正，實得 {r603_off}"

        # 實機比對：Unit 1 兩顆皆完整 PASS；Unit 2 R0602 模擬單端立碑／缺右半邊（只剩一端白帽）必須判 NG！
        bg_live = bg_gold.copy()
        u2x, u2y = int(round(ur2[0])), int(round(ur2[1]))
        cv2.rectangle(bg_live, (u2x + 48, u2y + 72), (u2x + 74, u2y + 110), (2, 3, 2), -1)  # 抹掉 Unit 2 R0602 下半端帽（模擬墓碑／缺件）
        lp_res = os.path.join(tmp, "res_live.png")
        fpc.imwrite_any(lp_res, bg_live)
        win.load_image(lp_res, source="compare")
        win.box = (30.0, 20.0, 440.0, 160.0)
        win.ensure_geo()
        win.ck_multi_light.setChecked(False)
        win.run_compare()

        rmap = {(r["unit"], r["ref"]): r for r in win.results}
        assert rmap[(1, "R0602")]["status"] == "OK", rmap[(1, "R0602")]
        assert rmap[(1, "R0603")]["status"] == "OK", rmap[(1, "R0603")]
        assert rmap[(2, "R0602")]["status"] == "NG", f"單端缺帽墓碑電阻必須判 NG：{rmap[(2, 'R0602')]}"

        win.close()
        print("[PASS] 黑體雙端晶片電阻 16 宮格合體抓取(0°/90°含103絲印/45°/並排防誤配) + 跨通道嚴格NMS去重 + 自動鎖中與墓碑NG比對 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_expanded_virtual_lights_and_16light_pure_preview():
    """驗證擴充虛擬 AOI 光源（全系統統一）＋ 16 宮格「純光源視圖（16光源）」：
    1. RGB_CHANNELS(13)、MULTI_LIGHT_CHANNELS(12)、RAINBOW_SEG_CHANNELS(24)、PURE_LIGHT_GALLERY_16(16) 全數對齊。
    2. 驗證 6 組新虛擬光源光學物理效果：
       - NO_GREEN 壓黑綠漆銅線、保留銅／銀本體；
       - CYAN_CAP 壓黑橘銅焊盤、保留白銀帽；
       - GOLD_PAD 凸顯綠底金點並可供金點對位 locate_align_mark 精準命中；
       - SPEC_FREE 抑制爆白反光並維持色塊對比；
       - DARK_GAMMA 強力拉抬深黑 IC 暗部細節；
       - DARKFIELD (DoG) 壓黑平坦底板並點亮雷雕字與外框。
    3. 12 光源多光譜二次檢光譜多樣性防護：錯色料不可僅憑純亮度／邊緣通道 (CLAHE+DARK_GAMMA+DARKFIELD) 誤過。
    4. 16 宮格「純光源視圖」UI：16 格全亮顯示無框濾鏡預覽、綁定本體光源顯示 ★本體、綁定 PIN1 光源顯示 ★PIN1、「以此光源算形狀」優先排前列。
    """
    app = QApplication.instance() or QApplication([])
    fpc.apply_google_light_theme(app)
    tmp = tempfile.mkdtemp(prefix="pin1_vlights_")
    old_local = fpc.LOCAL_CONFIG_PATH
    fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "config.json")
    try:
        # 1) 驗證光源表數量與鍵值完整度
        assert len(fpc.RGB_CHANNELS) == 13
        assert len(fpc.MULTI_LIGHT_CHANNELS) == 12
        assert len(fpc.RAINBOW_SEG_CHANNELS) == 24
        assert len(fpc.PURE_LIGHT_GALLERY_16) == 16
        assert len({k for k, _, _ in fpc.PURE_LIGHT_GALLERY_16}) == 16
        assert all(k in fpc.RAINBOW_CHANNEL_LABELS for k, _, _ in fpc.PURE_LIGHT_GALLERY_16)

        # 2) 光學物理特性驗證：建立含綠漆底板、金點、亮橘銅焊盤、白銀帽、爆白反光與極暗黑體 IC 雷雕之複合測試圖
        im = np.full((180, 220, 3), (12, 42, 14), dtype=np.uint8)  # 暗綠防焊漆底板
        cv2.rectangle(im, (10, 0), (26, 180), (14, 65, 18), -1)     # 綠色銅線走線
        cv2.rectangle(im, (45, 20), (85, 60), (35, 145, 235), -1)   # 暖橘銅焊盤
        cv2.rectangle(im, (105, 20), (145, 60), (235, 245, 238), -1)# 冷白銀帽
        cv2.circle(im, (182, 42), 14, (45, 205, 235), -1)           # 金色對位圓點
        # 深黑 IC 本體 (BGR=16,18,16) + 淡灰雷雕字與凹點 (BGR=34,36,34)
        cv2.rectangle(im, (45, 85), (135, 160), (16, 18, 16), -1)
        cv2.circle(im, (62, 102), 6, (38, 40, 38), -1)
        cv2.putText(im, "A1", (76, 138), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (36, 38, 36), 2, cv2.LINE_AA)
        # 帶鏡面爆白眩光的棕色電容
        cv2.rectangle(im, (152, 92), (206, 152), (55, 115, 165), -1)
        cv2.rectangle(im, (168, 108), (190, 134), (252, 252, 252), -1)

        ch_ng = fpc.extract_channel_image(im, "NO_GREEN")
        assert float(np.mean(ch_ng[20:60, 12:24])) < 45.0, "NO_GREEN 應把綠銅線壓暗"
        assert float(np.mean(ch_ng[25:55, 50:80])) > 120.0, "NO_GREEN 應保留暖橘／銅焊盤高亮"

        ch_cy = fpc.extract_channel_image(im, "CYAN_CAP")
        assert float(np.mean(ch_cy[25:55, 50:80])) < 45.0, "CYAN_CAP 應徹底抑制暖橘銅焊盤"
        assert float(np.mean(ch_cy[25:55, 110:140])) > 130.0, "CYAN_CAP 應讓白銀帽保持明亮"

        ch_gd = fpc.extract_channel_image(im, "GOLD_PAD")
        assert float(np.mean(ch_gd[34:50, 174:190])) > 200.0, "GOLD_PAD 應讓金色對位點極亮"
        assert float(np.mean(ch_gd[2:16, 100:120])) < 40.0, "GOLD_PAD 綠漆底板應暗"
        # 用 GOLD_PAD 實際執行金點對位定位 locate_align_mark
        gold_tpl = im[24:60, 164:200].copy()
        loc = fpc.locate_align_mark(im, gold_tpl, (140, 10, 218, 80), {"rgb_channel": "GOLD_PAD", "binarize": True, "bin_mode": "otsu", "min_score": 0.70})
        assert loc["ok"] and abs(loc["cx"] - 182.0) <= 1.5 and abs(loc["cy"] - 42.0) <= 1.5, loc

        ch_dg = fpc.extract_channel_image(im, "DARK_GAMMA")
        raw_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        assert float(np.mean(ch_dg[95:150, 55:125])) - float(np.mean(raw_gray[95:150, 55:125])) >= 45.0, "DARK_GAMMA 應顯著提亮黑體 IC 暗部"

        ch_df = fpc.extract_channel_image(im, "DARKFIELD")
        assert float(np.mean(ch_df[4:16, 150:165])) < 18.0, "DARKFIELD 平坦底板應壓黑"
        assert float(np.max(ch_df[82:162, 42:138])) > 120.0, "DARKFIELD 應點亮黑體 IC 邊框與雷雕字"

        ch_sf = fpc.extract_channel_image(im, "SPEC_FREE")
        assert ch_sf.shape == (180, 220) and float(np.std(ch_sf)) > 20.0

        # 3) 驗證 12 光源二次檢光譜防護：相同幾何形狀但錯色料（棕紅電容 vs 亮綠電容）不可被純亮度／邊緣通道誤救回！
        ref_cap = np.full((60, 60, 3), (12, 18, 12), dtype=np.uint8)
        cv2.rectangle(ref_cap, (10, 8), (50, 52), (40, 85, 195), -1)   # 紅棕本體
        cv2.rectangle(ref_cap, (14, 18), (46, 42), (55, 100, 210), -1)
        wrong_board = np.full((120, 120, 3), (12, 18, 12), dtype=np.uint8)
        cv2.rectangle(wrong_board, (40, 38), (80, 82), (40, 195, 45), -1)  # 同外型但換成亮綠錯色料！
        cv2.rectangle(wrong_board, (44, 48), (76, 72), (55, 210, 60), -1)
        re_wrong = fpc.multi_light_recheck_component(
            refs=[ref_cap], feats=[], primary_tu=wrong_board, sec_unit_tuples=[],
            cx=60.0, cy=60.0, sw=60.0, sh=60.0, search_px_x=8.0, search_px_y=8.0,
            sec_thr=0.78, enable_spectral=True,
        )
        assert re_wrong["rescued"] is False, f"12 光源二次檢不可因純亮度／邊緣通道誤救錯色料：{re_wrong}"

        # 4) 驗證 GUI：金點頁 RGB 下拉含全部 13 光源 + 16 宮格「純光源視圖（16光源）」切換、綁定與切回算形狀
        win = fpc.Main()
        assert win.align_ui["panel"]["cb_rgb"].count() == 13
        assert win.align_ui["unit"]["cb_rgb"].count() == 13
        assert "12 光源" in win.lb_sec_lights.text()

        # 建立貼近實機的黑體電感 + 亮橘焊盤 + 綠點影像供純光源 16 宮格截圖目檢
        demo = np.full((220, 220, 3), (10, 26, 12), dtype=np.uint8)
        cv2.rectangle(demo, (20, 0), (36, 220), (8, 38, 14), -1)          # 綠銅線
        cv2.rectangle(demo, (72, 26), (148, 48), (35, 140, 230), -1)      # 上亮橘焊盤
        cv2.rectangle(demo, (72, 172), (148, 194), (35, 140, 230), -1)    # 下亮橘焊盤
        cv2.rectangle(demo, (62, 48), (158, 172), (38, 42, 36), -1)       # 深暗電感本體
        cv2.circle(demo, (92, 146), 11, (40, 210, 48), -1)                # 綠 PIN1 點
        cv2.putText(demo, "R47", (82, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (62, 66, 60), 2, cv2.LINE_AA)
        cv2.rectangle(demo, (118, 62), (142, 80), (248, 248, 248), -1)    # 模擬局部爆白眩光

        win.recipe["coords"]["rows"] = [{"ref": "L1600", "x": 1.0, "y": 1.0, "rot": 0.0, "spec": "PIND_0605_VLIGHT"}]
        win.crop_win.open_for_alt(
            "L1600", demo, part_no="PIND_0605_VLIGHT",
            orange_rect=(62, 48, 158, 172), cur_w_mm=1.0, cur_h_mm=1.3, ppm_x=96.0, ppm_y=96.0, search_mm=0.45,
        )
        win.crop_win.open_rainbow_shape_picker("lights")
        app.processEvents()
        spw = win.crop_win.shape_picker_win
        assert spw.isVisible() and spw._target_mode == "lights"
        assert len(spw._candidates) == 16 and all(t.isEnabled() for t in spw.tiles)
        assert spw.btn_bind_body_light.isVisible() and spw.btn_bind_pin1_light.isVisible() and spw.btn_scan_with_light.isVisible()
        assert not spw.btn_apply.isVisible() and not spw.ck_bind_spec.isVisible()

        # 選 #5 dark_gamma 綁定本體光源 → 立刻切換主預覽畫布＋16宮格切回本體模式以 dark_gamma 重算橘框
        dg_idx = next(i for i, c in enumerate(spw._candidates) if c["channel"] == "dark_gamma")
        spw._on_tile_selected(dg_idx)
        assert spw._bind_selected_light("body") is True
        assert spw._target_mode == "body" and spw.btn_apply.isVisible()
        assert win.crop_win._active_display_light_ch == "dark_gamma"
        assert len(spw._candidates) >= 1 and spw._candidates[0]["channel"] == "dark_gamma"
        assert spw._candidates[0].get("light_view_channel") == "dark_gamma"
        _, bch, pch = win._get_spec_channels("L1600")
        assert bch == "dark_gamma" and pch == ""
        assert fpc.rainbow_channel_label("dark_gamma") in win.crop_win.lb_spec_rule_key.text()

        # 切回純光源視圖 → 確認 #5 顯示 ★本體，再選 #6 darkfield_dog 綁定 PIN1 光源 → 立刻切 PIN1 重算紅框
        spw.scan_and_show("lights")
        assert "★本體" in spw.tiles[dg_idx].lb_title.text()
        df_idx = next(i for i, c in enumerate(spw._candidates) if c["channel"] == "darkfield_dog")
        spw._on_tile_selected(df_idx)
        assert spw._bind_selected_light("pin1") is True
        assert spw._target_mode == "pin1" and spw.btn_apply.isVisible()
        _, bch2, pch2 = win._get_spec_channels("L1600")
        assert bch2 == "dark_gamma" and pch2 == "darkfield_dog"

        # 切回純光源視圖驗證同時標示 ★本體 與 ★PIN1
        spw.scan_and_show("lights")
        assert "★本體" in spw.tiles[dg_idx].lb_title.text()
        assert "★PIN1" in spw.tiles[df_idx].lb_title.text()

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            app.processEvents()
            spw.grab().save(os.path.join(shot_dir, "v23_pure_16_lights_gallery.png"))

        # 點「以此光源試算(不綁定)」→ 切回元件本體形狀模式且以選定光源畫面算圖並排最前列
        spw._on_tile_selected(dg_idx)
        spw._scan_shapes_with_selected_light()
        assert spw._target_mode == "body" and spw.btn_apply.isVisible()
        assert len(spw._candidates) >= 1 and spw._candidates[0]["channel"] == "dark_gamma"

        win.crop_win.close()
        win.close()
        print("[PASS] 擴充 6 組虛擬 AOI 光源(去綠漆/青銀帽/黃銅金點/偏光去眩光/暗場提亮/暗場浮雕) + 12 光源二次檢錯色防護 + 16 宮格純光源視圖 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_crop_preview_full_fit_and_4corner_drag_resize():
    """測試 #23：元件編輯浮動視窗上方預覽框完整顯示不裁切（無捲軸遮擋）＋四角落藍白拖曳角點可按住放大視圖與雙擊切換。"""
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="pin1_crop_4corner_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "cfg.json")
        win = fpc.Main()
        win.recipe["coords"]["rows"] = [{"ref": "R2921", "x": 10.0, "y": 10.0, "rot": 90.0, "spec": "RES_0201_10K"}]

        # 建立貼近實機 R2921 的高長型電阻切片（140x240，過去因未 fit_full 導致上半部與橘／藍框遭截斷）
        patch = np.full((240, 140, 3), (36, 48, 38), dtype=np.uint8)
        cv2.rectangle(patch, (10, 6), (130, 34), (48, 62, 50), -1)       # 上方鄰近走線
        cv2.rectangle(patch, (46, 70), (94, 98), (195, 200, 205), -1)    # 上銀焊端
        cv2.rectangle(patch, (50, 96), (90, 144), (34, 36, 38), -1)      # 中央黑體電阻本體
        cv2.rectangle(patch, (46, 142), (94, 170), (190, 196, 202), -1)  # 下銀焊端
        cv2.rectangle(patch, (56, 76), (84, 88), (225, 228, 232), -1)    # 焊端亮反光

        cw = win.crop_win
        cw.open_for_alt(
            "R2921", patch, part_no="RES_0201_10K",
            orange_rect=(46, 70, 94, 170), cur_w_mm=0.30, cur_h_mm=0.63,
            ppm_x=158.0, ppm_y=158.0, search_mm=0.30, rot_deg=90.0,
        )
        for _ in range(4):
            app.processEvents()

        # 1) 驗證完全停用捲軸且 0..w, 0..h 整張元件圖（含上方藍搜尋框與橘框）100% 落在視口內零裁切
        assert cw.canvas.verticalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        assert cw.canvas.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
        vp = cw.canvas.viewport().rect()
        pt_tl = cw.canvas.mapFromScene(0.0, 0.0)
        pt_br = cw.canvas.mapFromScene(140.0, 240.0)
        assert pt_tl.x() >= 0 and pt_tl.y() >= 0, f"預覽左上角被裁切：{pt_tl} vs {vp}"
        assert pt_br.x() <= vp.width() and pt_br.y() <= vp.height(), f"預覽右下角被裁切：{pt_br} vs {vp}"

        # 2) 驗證四角拖曳 UI 皆已顯示、位於四個正確角落且具備對應對角縮放游標
        pf = cw.preview_frame
        assert set(pf.grips.keys()) == {"tl", "tr", "bl", "br"}
        for c, g in pf.grips.items():
            assert g.isVisible(), f"角點 {c} 應可見"
            exp_cur = Qt.SizeFDiagCursor if c in ("tl", "br") else Qt.SizeBDiagCursor
            assert g.cursor().shape() == exp_cur
        assert pf.grips["tl"].x() < pf.grips["tr"].x()
        assert pf.grips["bl"].x() < pf.grips["br"].x()
        assert pf.grips["tl"].y() < pf.grips["bl"].y()
        assert pf.grips["tr"].y() < pf.grips["br"].y()

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            cw.grab().save(os.path.join(shot_dir, "v25_crop_preview_4corners_normal.png"))

        orig_pf_h = pf.height()
        orig_win_w = cw.width()
        orig_scale = float(cw.canvas.transform().m11())

        # 3) 模擬按住右下角 (br) 向外拖曳 (+180, +190) → 預覽視圖與視窗同步放大，元件縮放倍率顯著提升且依然 100% 全顯
        cw._on_preview_grip_start("br", QPoint(100, 100))
        cw._on_preview_grip_move("br", 180, 190)
        app.processEvents()
        assert "預覽視圖" in pf.lb_grip_hint.text()
        cw._on_preview_grip_end("br")
        for _ in range(4):
            app.processEvents()

        new_pf_h = pf.height()
        new_win_w = cw.width()
        new_scale = float(cw.canvas.transform().m11())
        assert new_pf_h >= orig_pf_h + 130, f"拖曳右下角後預覽高度應大幅增加：{orig_pf_h} -> {new_pf_h}"
        assert new_win_w >= orig_win_w + 130, f"拖曳右下角後視窗寬度應增加：{orig_win_w} -> {new_win_w}"
        assert new_scale > orig_scale * 1.35, f"放大視圖後元件顯示倍率應顯著變大：{orig_scale:.3f} -> {new_scale:.3f}"

        vp2 = cw.canvas.viewport().rect()
        pt_tl2 = cw.canvas.mapFromScene(0.0, 0.0)
        pt_br2 = cw.canvas.mapFromScene(140.0, 240.0)
        assert pt_tl2.x() >= 0 and pt_tl2.y() >= 0 and pt_br2.x() <= vp2.width() and pt_br2.y() <= vp2.height()

        if shot_dir:
            cw.grab().save(os.path.join(shot_dir, "v25_crop_preview_4corners_expanded.png"))

        # 4) 模擬按住左上角 (tl) 向外拖曳 (-60, -60) → 可再擴大視窗與預覽框
        w_before_tl = cw.width()
        h_before_tl = pf.height()
        cw._on_preview_grip_start("tl", QPoint(200, 200))
        cw._on_preview_grip_move("tl", -60, -60)
        cw._on_preview_grip_end("tl")
        for _ in range(3):
            app.processEvents()
        assert cw.width() >= w_before_tl + 40 and pf.height() >= h_before_tl + 30

        # 5) 驗證雙擊角點快速切換還原與放大
        cw.toggle_preview_expand()  # 目前已處於放大態 → 還原
        for _ in range(3):
            app.processEvents()
        restored_h = pf.height()
        assert restored_h < new_pf_h - 80, f"雙擊應可還原預覽高度：{new_pf_h} -> {restored_h}"

        cw.toggle_preview_expand()  # 再雙擊 → 一鍵放大
        for _ in range(3):
            app.processEvents()
        assert pf.height() >= 340, f"雙擊一鍵放大後預覽高度應 ≥340：{pf.height()}"

        # 6) 驗證四角拖曳元件不影響畫布內原本的橘框選取，且 feature 模式亦零裁切
        cw._on_rect_selected(44, 68, 96, 172)
        assert cw._orange_rect == (44, 68, 96, 172) and cw._orange_dragged is True
        cw.open_for_feature("R2921", patch[70:170, 46:94].copy(), rot_deg=90.0)
        for _ in range(3):
            app.processEvents()
        vp3 = cw.canvas.viewport().rect()
        f_tl = cw.canvas.mapFromScene(0.0, 0.0)
        f_br = cw.canvas.mapFromScene(48.0, 100.0)
        assert f_tl.x() >= 0 and f_tl.y() >= 0 and f_br.x() <= vp3.width() and f_br.y() <= vp3.height()

        cw.close()
        win.close()
        print("[PASS] 元件預覽框完整全顯零裁切 + 四角落拖曳放大視圖(TL/TR/BL/BR) + 雙擊快速切換 全部通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


def test_bound_light_preview_sync_and_recompute_on_dark_ic():
    """測試 #24：綁定本體虛擬光源（如暗場提亮 Gamma）後：
    1) 主框選視窗 (PatchCropFloatingWindow) 上方預覽畫布立刻切換成該光源畫面（且支援一鍵切回原圖，存檔仍取原始 RGB）；
    2) 16 宮格立刻跳轉至「元件本體（套橘框）」，以該光源為底圖並直接對該光源重算暗體 IC 橘框，#1 準確鎖住深黑 DSBGA IC 本體；
    3) 後續點「元件本體（套橘框）」或重開同品名元件，皆自動套用已綁定光源畫面與重算。
    """
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    tmp = tempfile.mkdtemp(prefix="pin1_bound_light_ic_")
    old_local = fpc.LOCAL_CONFIG_PATH
    try:
        fpc.LOCAL_CONFIG_PATH = os.path.join(tmp, "cfg.json")
        win = fpc.Main()
        win.recipe["coords"]["rows"] = [
            {"ref": "U3301", "x": 10.0, "y": 10.0, "rot": 0.0, "spec": "IC_SW_4P_DSBGA_TPS22916CNYFPR"},
            {"ref": "U3302", "x": 20.0, "y": 10.0, "rot": 0.0, "spec": "IC_SW_4P_DSBGA_TPS22916CNYFPR"},
        ]

        # 模擬實機 U3301：周邊有亮綠銅線與亮銀／亮橘焊盤，中央為幾乎純黑的 DSBGA IC（原圖看不清，暗場提亮 Gamma 才清楚）
        patch = np.full((220, 200, 3), (38, 92, 46), dtype=np.uint8)
        # 周圍亮焊盤與金屬走線
        for py in (26, 62, 102, 142, 178):
            cv2.rectangle(patch, (14, py), (38, py + 20), (175, 225, 210), -1)
            cv2.rectangle(patch, (162, py), (186, py + 20), (165, 215, 205), -1)
        cv2.rectangle(patch, (56, 12), (144, 30), (120, 195, 175), -1)
        cv2.rectangle(patch, (56, 190), (144, 208), (110, 185, 165), -1)
        # 中央深黑 DSBGA IC 本體 [52, 46, 148, 174]（寬 96 × 高 128）含極暗雷雕字
        true_ic = (52, 46, 148, 174)
        cv2.rectangle(patch, (true_ic[0], true_ic[1]), (true_ic[2], true_ic[3]), (12, 14, 13), -1)
        cv2.putText(patch, "22916", (64, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (28, 30, 29), 2, cv2.LINE_AA)
        cv2.circle(patch, (66, 62), 6, (30, 33, 31), -1)

        cw = win.crop_win
        cw.open_for_alt(
            "U3301", patch, part_no="IC_SW_4P_DSBGA_TPS22916CNYFPR",
            orange_rect=(46, 40, 154, 180), cur_w_mm=1.08, cur_h_mm=1.40,
            ppm_x=100.0, ppm_y=100.0, search_mm=0.45, rot_deg=0.0,
        )
        for _ in range(3):
            app.processEvents()

        # 綁定前：無綁定光源，切換鈕隱藏，畫面為原始暗圖
        assert cw._active_display_light_ch == ""
        assert not cw.btn_toggle_light_preview.isVisible()
        raw_center_mean = float(np.mean(cw._patch_bgr[70:150, 70:130]))

        # 開 16 宮格純光源視圖 → 選 #5 暗場提亮(Gamma) → 點「綁定本體光源並重算橘框」
        cw.open_rainbow_shape_picker("lights")
        app.processEvents()
        spw = cw.shape_picker_win
        dg_idx = next(i for i, c in enumerate(spw._candidates) if c["channel"] == "dark_gamma")
        spw._on_tile_selected(dg_idx)
        assert spw._bind_selected_light("body") is True
        for _ in range(3):
            app.processEvents()

        # 1) 驗證主框選視窗 (crop_win) 立刻套用暗場提亮(Gamma)顯示，畫面明顯變亮，且原始 _patch_bgr 像素完全不被污染
        assert cw._active_display_light_ch == "dark_gamma"
        assert cw.btn_toggle_light_preview.isVisible()
        assert "暗場提亮" in cw.btn_toggle_light_preview.text()
        disp_after = cw._get_display_patch_bgr()
        disp_center_mean = float(np.mean(disp_after[70:150, 70:130]))
        assert disp_center_mean > raw_center_mean * 2.5, f"套用暗場提亮後中央黑 IC 預覽亮度應大幅提升：{raw_center_mean:.1f} -> {disp_center_mean:.1f}"
        assert abs(float(np.mean(cw._patch_bgr[70:150, 70:130])) - raw_center_mean) < 1e-6, "原始 _patch_bgr 不可被預覽濾鏡修改"

        # 2) 驗證 16 宮格已自動切到「元件本體（套橘框）」，以 dark_gamma 為預覽底圖並直接重算出暗體 IC 橘框在 #1！
        assert spw._target_mode == "body"
        assert spw.ck_use_bound_light.isVisible() and spw.ck_use_bound_light.isChecked()
        assert len(spw._candidates) >= 1
        top1 = spw._candidates[0]
        assert top1["channel"] == "dark_gamma" and top1.get("from_bound_light") is True
        assert top1.get("light_view_channel") == "dark_gamma"
        iou_ic = fpc._rect_iou(top1["rect"], list(true_ic))
        assert iou_ic >= 0.80, f"以暗場提亮重算後 #1 應精準鎖住深黑 DSBGA IC 本體（IoU={iou_ic:.3f}, rect={top1['rect']} vs {true_ic}）"

        shot_dir = os.environ.get("SAVE_UI_SCREENSHOTS", "")
        if shot_dir:
            os.makedirs(shot_dir, exist_ok=True)
            cw.grab().save(os.path.join(shot_dir, "v26_crop_win_bound_dark_gamma.png"))
            spw.grab().save(os.path.join(shot_dir, "v26_16grid_bound_dark_gamma_recompute.png"))

        # 3) 驗證使用者點「元件本體（套橘框）」分頁鈕（不傳 prefer_channel）仍自動沿用綁定光源畫面與重算
        spw.scan_and_show("body")
        assert spw._candidates[0]["channel"] == "dark_gamma"
        assert spw._candidates[0].get("light_view_channel") == "dark_gamma"

        # 4) 驗證一鍵切回原圖預覽與還原光源預覽
        cw.btn_toggle_light_preview.click()
        app.processEvents()
        assert cw._preview_use_bound_light is False and cw._active_display_light_ch == ""
        cw.btn_toggle_light_preview.click()
        app.processEvents()
        assert cw._preview_use_bound_light is True and cw._active_display_light_ch == "dark_gamma"

        # 5) 驗證 16 宮格取消勾選「以綁定光源重算」可暫切回原始 RGB 全 24 光源掃描
        spw.ck_use_bound_light.setChecked(False)
        app.processEvents()
        assert spw._candidates[0].get("light_view_channel") == ""
        spw.ck_use_bound_light.setChecked(True)
        app.processEvents()
        assert spw._candidates[0].get("light_view_channel") == "dark_gamma"

        # 6) 驗證開啟同品名另一顆元件 U3302 時自動帶入已綁定本體光源預覽
        cw.open_for_alt(
            "U3302", patch, part_no="IC_SW_4P_DSBGA_TPS22916CNYFPR",
            orange_rect=(46, 40, 154, 180), cur_w_mm=1.08, cur_h_mm=1.40,
            ppm_x=100.0, ppm_y=100.0, search_mm=0.45, rot_deg=0.0,
        )
        assert cw._active_display_light_ch == "dark_gamma" and cw.btn_toggle_light_preview.isVisible()

        spw.close()
        cw.close()
        win.close()
        print("[PASS] 綁定本體虛擬光源即時切換主預覽畫布(原圖像素零污染) + 16宮格自動套用光源畫面並重算暗體IC橘框 全數通過")
    finally:
        fpc.LOCAL_CONFIG_PATH = old_local
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_4seg_naming_fuzzy_and_config_path()
    test_offline_hybrid_vision_engine_vs_legacy()
    test_fullboard_mask_ignore_mark_and_stretch()
    test_gui_v6_end_to_end()
    test_variable_block_cols_geometry_and_ui()
    test_unified_program_create_unit_pitch_and_fiducials()
    test_smd_bom_import_nc_filter_and_pin1_tags()
    test_breathing_first_unit_localize_then_box_then_array()
    test_fullboard_array_sync_and_bfs_unit_fiducials()
    test_orange_box_center_safe_sync_and_pin1_search()
    test_edge_main_crop_rotation_adapt_and_exact_spec_sync()
    test_group_pin1_sync_blue_button_and_feature_mode()
    test_fast_recipe_open_golden_pack_and_ssd_cache()
    test_golden_progress_alert_guide_and_component_library()
    test_compare_progress_bar_never_premature_100()
    test_red_x_callout_spec_rules_refilter_and_map_single_adjust()
    test_rotation_coord_fullboard_group_sync_and_pin1_no_drift()
    test_compare_first_ui_floating_builder_lock_and_color_blob_snap()
    test_inductor_body_lock_polarity_pin1_and_review_ng_stepping()
    test_rainbow_passive_16grid_shape_picker_and_spec_channel_binding()
    test_black_body_chip_resistor_2term_detection_and_snap()
    test_expanded_virtual_lights_and_16light_pure_preview()
    test_crop_preview_full_fit_and_4corner_drag_resize()
    test_bound_light_preview_sync_and_recompute_on_dark_ic()
    print("ALL TESTS PASSED!")
