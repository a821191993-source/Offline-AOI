# 首顆自動比對 原型 — 除錯交接文件（給其他 AI）

程式：`first_piece_compare.py`（單一檔案，PySide6 + OpenCV + numpy + openpyxl，約 1370 行，build `proto 2026-09-26h`）
說明：`README_first_piece_compare.txt`
執行：`python first_piece_compare.py`
打包（單行）：`set QT_API=pyside6 && python -m PyInstaller --onedir --windowed --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module qtpy first_piece_compare.py`

---

## 1. 專案目的

SMT 工程批首顆自動比對：
1. 工程批首次作業的首顆（一個 unit）由人工對 BD 確認後，存成「標準件」（整片 unit 影像 + 每個位號的參考小圖）。
2. 之後換線／再作業時，把 AOI 掃出的整張拼板大圖（FOV 大圖，含數十個 unit）自動切成 unit → 再依座標檔切成每顆元件 → 與標準件同位號比對（NCC 相似度），超門檻列為異常給人覆判。
3. 代料：每個位號可有主料 + 多張代料參考圖（含料號／誰／何時），比對取最高分。
4. NG 清單切圖：拖入 AOI/SPI 的 NG csv（有 BoardNo/Unit、Compname），經 Compname→REFDES 對照表切出該顆並與標準件並排輸出。
5. 資料庫放公用槽（NAS），用「資料夾 + JSON」而非 SQLite：`<root>/<程式名稱>/recipe.json`、`<root>/<程式名稱>/<機台>/golden/`、`.../results/`。機台電腦可讀寫 NAS。

## 2. 現場條件（必須納入）

- **很多台 AOI 機台、機差大**：解析度不同、掃描範圍不同；同一程式會在不同機台掃。
- **像素很可能不是正方形**：使用者實測一台約 X 16 um/px、Y 12 um/px（線掃描相機常見）。
- 拼板陣列數每個程式不同；板序規則：第 1 片在右下、先直排（整欄由下往上）、不蛇行（每欄都從底端開始）、Block 連續編號、背面鏡像。
- 座標檔格式多種：標題字眼會變、空白會消失，但一定有 位號／X／Y／Rotate 對應欄；可能有 `----` 或 `====` 分隔線；單位 um（原點板中心、有負值）。範例三份附在同資料夾。
- 本次測試板：3 列 × 10 欄 = 30 片，1 個 Block。圖面值：單片 W 約 10.0–12.7（使用者不確定，DWG 一度填 10.65 / 10.0）、H 40.95 mm、鋼板圖 PITCH X 23 / Y 50 mm（**但這組 pitch 與影像完全對不上**，影像上片與片間隙只有 2–3 mm；疑似 DWG 的 PITCH 定義不同）。
- 影像背景為近黑、板體為亮。

## 3. 目前程式架構（重點函式）

| 區塊 | 函式 | 說明 |
|---|---|---|
| 座標檔 | `parse_coords`, `guess_roles`, `norm_header` | 自適應標題、分隔線跳過、單位推測（跨度>2000→um） |
| 板序 | `unit_numbering(rows, cols, blocks, corner, col_first, serpentine, mirror, block_continuous)` → `{(r,c): n}` | 影像座標 r=0 最上列、c=0 最左欄 |
| 自動陣列偵測 | `detect_grid(img, rows, cols, roi)` → `(cols_runs, rows_runs)` | 亮度投影 + 多門檻掃描，取 n 段長度最一致者 |
| 幾何 | `Geometry(recipe, ppm_x, ppm_y, box=None, grid=None)` | 比例永遠來自比例尺；位置來自 grid（偵測中心）或 box（對角兩點反推）；unit 框 = 圖面 W/H × ppm |
| 比例尺 | `solve_scale(measures)` | 水平線定 X、垂直線定 Y；只有一條時另一軸假設相同 |
| 元件像素位置 | `Geometry.comp_center(urect, xmm, ymm, coord_cfg)` | origin center/lb/lt + flip_x/flip_y/rot90 + off_x/off_y |
| 比對 | `align_shift`（phaseCorrelate 整片平移）, `match_score`（matchTemplate TM_CCOEFF_NORMED） | 待測片先 `to_golden_res` 以 X/Y 各自倍率縮到標準件解析度 |
| GUI | `Main`：4 分頁 Recipe／標準件／比對／NG 清單切圖；`ImageView` 可縮放、兩點框選（有洋紅預覽線/框） | |

Recipe 頁操作順序（現行設計）：載圖 → ① 比例尺定義（填實際 mm，點兩點）→ ② 自動偵測陣列 或 手動對角定位 → ③ 疊元件座標（翻轉/旋轉/平移微調）→ 建標準件 → 比對。

## 4. 開發過程踩過的坑（依時間）

1. **第一版靠 pitch 把框平均切開**：使用者填 DWG 的 pitch 23/50，影像完全排不出來（單片 10 mm 卻間距 23，框寬變 1/3）。結論：不能信任 pitch，改從影像找位置。
2. **疊元件座標「沒反應」**：其實有畫，但座標檔長邊（X 跨 40 mm）與單片方向（直的 41 mm）差 90°，142 顆全散到片外；且 1 mm 框在縮圖下只有 2–3 px 看不見。已改：自動放大到該片、框最小 6 px、方向相反時自動勾「旋轉 90°」、狀態列顯示「落在片外 N 顆」。
3. **量測解析度點到整個陣列**：算出 0.78 um/px（實際約 12–16），每片放大 5 倍、編號字爆大。已限字體大小並加警告。
4. **自動偵測陣列成功**（30 片／36 片都對），但單片 W/H 與偵測到的亮區比例差 24%（1132×3645 px，比例 3.22；圖面 10×40.95，比例 4.1）。一度改「以單片高為準反推寬」→ 元件疊圖仍差約 0.7 倍。
5. **發現像素非正方形**：各截圖反推 X≈16、Y≈12 um/px。加「混合模式」：位置取影像中心、X/Y 比例各自用「偵測像素間距 ÷ 圖面 pitch」。但圖面 pitch 本身不可信（見 2），所以此模式又錯。
6. **最後改版（2026-09-26g/h）**：比例與位置徹底拆開。「比例尺定義」區塊：使用者輸入實際 mm，在圖上點兩點（有預覽線），可多筆，水平定 X、垂直定 Y，表格列出每筆 um/px、矛盾警告、<150 px 的線標紅。「驗證」按鈕可量任兩點看 mm。
7. **使用者最新回報（build h）：「功能看起來可以，結果上完全失效，比例不對」**。從截圖看：使用者在 DWG 量的是 0.4717 mm 的小段（連接器 pad 斜線），影像上僅數十 px；而且用斜線。理論上誤差來源是量短線，但**尚未排除程式本身有 bug**——這是需要你協助除錯的重點。

## 5. 待確認／懷疑點（給除錯 AI）

- `Geometry.__init__` 以 box 反推 pitch 時假設 `box` 是「左上片左上角 → 右下片右下角」，並扣掉 `(blocks-1)*bar`；請檢查 `cpb`、`bar` 在 blocks=1 時是否為 0 影響。
- `solve_scale`：斜線（dx、dy 皆非 4 倍以上）在兩軸都未知時直接用 `hypot/mm` 當正方像素；一條斜線 + 像素非正方會算錯——需確認 UI 是否有明確擋下或提示。
- `ImageView.mousePressEvent` 回傳 scene 座標 `mapToScene(e.position().toPoint())`：`toPoint()` 會先四捨五入到 viewport 整數再映射，放大時沒問題，但縮小檢視時 1 viewport px ≈ 多個 scene px，量測精度會掉——建議改用 `e.position()` 直接 `mapToScene(QPointF)`，或強制使用者放大。
- `cal_refresh` 把量測列為 X/Y 之後呼叫 `rebuild_geo()` 再 `draw_units()`；若 `self.grid` 是舊偵測結果而比例尺剛改，unit 框尺寸會變但中心不變——這是設計上的預期，但使用者看到的「框比片大一圈」可能被誤判為比例錯。
- `comp_px_list` 使用 `self.recipe["coords"]["unit"]`（um/mil/mm）× `UNIT_TO_MM`；`load_coords` 會把推測單位寫回下拉；請確認 `ui_to_recipe()` 在 `draw_comps` 前有被呼叫（`ensure_geo` → `rebuild_geo` → `ui_to_recipe`），否則翻轉/旋轉勾選不生效。
- `golden_comp_local` 用 `fake = Geometry(recipe, ppm_x_g, ppm_y_g, box=(0,0,w*cols,h*rows))`：這個 box 不是真的對角，只是為了拿 `comp_center`；若 `unit_rect` 被呼叫會錯。請確認只用 `comp_center`。
- 使用者桌面環境：Windows 11、Python 3.14、PyInstaller 6.20，同時裝 PyQt5/PyQt6/PySide6；防毒擋 `pyinstaller.exe`，需用 `python -m PyInstaller`。
- 深色 Windows 主題下 UI 字色要可見（使用者公司有這情況）。

## 6. 測試素材（同資料夾或對話中）

- 座標檔三份：`SMD_SUB1_AAH@A356670002-0*.txt`（Tab、含 `----`/`====` 分隔線、REFDES/SYM_CENTER_X/Y/SYM_ROTATE）
- 大圖：`IMG_8229.jpeg`（2 塊 × 9×2 = 36 片）；使用者實機測試圖為 3×10 的 `20260913232315_5031(2026-09-13)_SB9UNUNNA_01415_rgb.jpg`（未附）
- NG 清單欄位（截圖）：來源檔案、條號、掃描次序、StationID、Compname(ANT2/ANT3)、Type、Area(%)、Height、Volume(%)、XOffset、YOffset、PadSize…、右側有 BoardNo/Unit。

## 7. 核心邏輯離線自檢（已通過）

- `parse_coords`：三種分隔線／標題寫法都對到正確欄位並猜 um。
- `unit_numbering(3,10,1,"RB",True,False,False,True)` → 右下 1、整欄由下往上、下一欄從底端重新開始。
- `detect_grid` 對 IMG_8229（2×18）與 3×10 截圖皆抓到全部片，寬度誤差 ≤1 px。
- 合成 36 片板（故意拿掉第 5 片 R1）：只抓到那一顆；跨機台 X 0.7×／Y 1.25× 縮放 + 亮度 0.8× 仍正確（0.99 vs −0.16）。
- 以上自檢腳本（test_core.py）當時用 stub 取代 PySide6 只測核心函式；本次交接未附，可依上述重建。
