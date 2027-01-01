@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ================================================================
echo   首顆自動比對系統 v6.0 — 單一執行檔 (.exe) 自動封裝腳本
echo   (將 ONNX 深度特徵模型直接包進單顆 .exe，複製 .exe 即跟著走！)
echo ================================================================

if not exist "models" mkdir "models"

:: 若打包機尚未產生內嵌 ONNX，自動於打包前匯出免費開源 MobileNetV3-Small 特徵模型 (約 6MB)
if not exist "models\mobilenet_v3_small_embed.onnx" (
    echo [1/2] 正在匯出內嵌用免費開源 MobileNetV3-Small ONNX 特徵模型...
    python -c "import torch, torchvision.models as M; m=M.mobilenet_v3_small(weights=M.MobileNet_V3_Small_Weights.DEFAULT); m.classifier=torch.nn.Identity(); m.eval(); torch.onnx.export(m, torch.randn(1,3,128,128), 'models/mobilenet_v3_small_embed.onnx', input_names=['input'], output_names=['feat'], opset_version=12); print('ONNX exported OK')" 2>nul
    if not exist "models\mobilenet_v3_small_embed.onnx" (
        echo [提示] 此打包機未安裝 torch/torchvision，將僅封裝內建「離線AOI多模態引擎 v6」進入 .exe（無須 ONNX 亦可完整離線運行）。
    )
) else (
    echo [1/2] 已偵測到 models\mobilenet_v3_small_embed.onnx，準備直接封裝進 .exe 內部。
)

echo [2/2] 正在使用 PyInstaller 封裝單一執行檔 dist\first_piece_compare.exe ...
pyinstaller --noconfirm --clean --onefile --windowed --name "first_piece_compare" --hidden-import openpyxl --exclude-module torch --exclude-module torchvision --exclude-module onnx --add-data "models;models" first_piece_compare.py

echo.
if exist "dist\first_piece_compare.exe" (
    echo [完成] 單一執行檔已產出：dist\first_piece_compare.exe
    echo 部署至各台離線 AOI 電腦時，只需複製此單顆 first_piece_compare.exe 即可（模型已內建跟隨，本機記憶體比對）！
) else (
    echo [錯誤] 封裝失敗，請確認打包電腦已安裝 pyinstaller (pip install pyinstaller)。
)
pause
