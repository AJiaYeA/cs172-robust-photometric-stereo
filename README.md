# 鲁棒光度立体

在 `FinalProject` 目录下用 PowerShell 执行。

```powershell
# 首次配置
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 检查环境
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import cv2, matplotlib, numpy, pandas, scipy.io, streamlit, yaml; print('OK')"
```
