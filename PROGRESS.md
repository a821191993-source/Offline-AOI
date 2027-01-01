# Offline-AOI 進度交接（PROGRESS.md）

> **給所有 AI / 開發者：開工前必讀，收工前必更新。**
> 1. 開工前：`git pull` 取得最新版，閱讀本檔「最新進度」與 `git log -n 10`，確認要做的事沒人做過。
> 2. 收工前：在「進度紀錄」最上方新增一筆（日期、做了什麼、修改哪些函式/類別、測試結果、未完成事項），然後 commit + push。
> 3. 測試指令：`QT_QPA_PLATFORM=offscreen python3 -u test_core.py`（目前 24/24 通過）

## 專案概要
- 主程式：`first_piece_compare.py`（PySide6 + OpenCV，100% 離線 CPU）
- 測試：`test_core.py`；打包：`build_exe.bat`
- 設計約束：不使用阻塞式 Qt 對話框（QMessageBox/QInputDialog/QDialog/QMenu）、Google-light Fusion 主題、WheelLockFilter、設定檔放在 .exe 旁、啟動只記住公用槽根目錄、兩列式標題列。

## 進度紀錄（新的寫在最上面）

### 2027-01-01 — Antigravity
- 「程式建立」按鈕更名為「程式維護」（`btn_open_builder`、`btn_mode_create`、builder 視窗標題）；內部 `prog_tabs` 第 0 頁仍叫「程式建立」（測試有驗證，刻意保留）。
- 綁定本體/PIN1 光源後，預覽會切換成綁定光源的畫面並重算橘框/紅框（`_extract_bound_light_masks`、`extract_rainbow_shape_candidates(use_bound_light_view=True)`、`_bind_selected_light(auto_rescan=True)`、`_toggle_light_preview`）。
- 最上方元件預覽框：完整縮放顯示，四角可以拖曳放大（`_CropCornerGrip`、`_ResizableCropPreviewFrame`、`PatchCropFloatingWindow` 的 QSplitter）。
- 更早完成：電阻偵測修正、新增光源選項、「程式名稱」移到「清除篩選」右邊、啟動 .exe 時只記住公用槽根目錄。
- 測試：24/24 通過（#22–#24 涵蓋上述功能）。
- 未完成：無。
