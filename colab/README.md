# HY3D Colab 工作臺

用 Hunyuan3D 2.1 從圖片生成 GLB、為角色綁骨、修復局部網格破損，或匯出 3D 列印用 GLB 和 STL。工作臺在自己的 Colab 執行階段運行，模型、快取和產出會存入自己的 Google Drive。

| 筆記本 | 用途 |
|---|---|
| [03 HY3D 工作臺](https://colab.research.google.com/github/stevenke1981/hy3d/blob/main/colab/03-HY3D-Studio.ipynb) | 從前端上傳圖片或 GLB，預覽動畫，選擇修復或列印輸出 |
| [01 HY3D 部署](https://colab.research.google.com/github/stevenke1981/hy3d/blob/main/colab/01-HY3D-Deploy.ipynb) | 依序執行圖生網格與選用的 PBR 貼圖 |
| [02 HY3D ComfyUI](https://colab.research.google.com/github/stevenke1981/hy3d/blob/main/colab/02-HY3D-ComfyUI.ipynb) | 開啟 ComfyUI，執行隨附工作流 |

## 啟動工作臺

1. 開啟 **03 HY3D 工作臺**。在 Colab 的「執行階段」選用 NVIDIA GPU，再執行「啟動 HY3D 角色工作臺」。
2. 授權掛載自己的 Google Drive。預設使用 `MyDrive/HY3D-Colab/`，可在啟動格改用其他資料夾名稱。
3. 在下方介面選擇圖片生成、一鍵綁骨或一鍵修復。成果存入 `studio-outputs/<工作 ID>/`。

啟動格會下載固定 Git 提交中的工作臺程式並核對 SHA-256。第一次生成幾何時下載約 7.4 GB 的權重。首次啟用 PBR 會再取得約 11.5 GB 的權重，並需要至少 21 GiB 可用顯存。使用顯存較小的 GPU 時可在介面關閉 PBR。後續執行使用同一個 Drive 快取。

### 預檢、續跑與匯出檢查

- **資源預檢**會依生成用途、PBR 開關與權重快取，顯示 GPU 可用顯存、Drive 容量與預估需求。Colab 掛載回報的容量可能和帳號配額不同。若要依帳號配額檢查，可從 Drive「儲存空間」查剩餘 GB，填入啟動格的 `drive_account_free_gb`（預設 `-1` 代表未知）。工作取得執行權時會再次檢查。
- **斷線續跑**會將原始輸入、幾何、貼圖與匯出階段存到 `studio-outputs/.in-progress/`，並用 SHA-256 驗證。若掛載中斷，請在 Colab 重新掛載 Drive。使用同一個資料夾啟動工作臺，在「待續跑的工作」繼續圖片生成或 GLB 綁骨。系統從最新可驗證的階段接續，並重新執行中斷時尚未儲存的階段。
- **動漫角色預設**帶入 `384` 網格、PBR 目標 100,000 面與霧面基本色材質。可以個別調整設定，選擇開啟 PBR 時才使用霧面貼圖設定。
- **匯出檢查**隨 GLB 提供正面、側面、頭部近照及網格統計，動畫與列印用途有各自的檢查資料。示意圖由匯出的模型以 Blender CPU 渲染，供人工檢視材質、五官與輪廓。開放邊與相交缺陷有不同成因，請搭配模型用途判讀結果。已匯出的模型及報告會保存在 Drive。

### 綁骨與修復

- **綁骨**接受 32 MB 內的未綁骨 GLB。人形與犬貓型四足可套用待機、追趕、跑、跳、蹲或躺臥，人形另有揮手。
- **修復**接受 64 MB 內的 GLB，含已綁骨的模型。可清除重複面與退化面，封補符合條件的小孔。修復版保留既有材質、貼圖、骨架與動畫。原始檔和修復報告會一起保存。
- **GPT‑6.2 Sol 診斷**為選用。在 Colab 左側「密鑰」加入 `OPENAI_API_KEY`，授權筆記本後啟動工作臺。只有網格與缺陷計數會送出。OpenAI 按用量計費。API 出錯時，工作臺會顯示原因並改用本機修復。 [OpenAI 模型文件](https://developers.openai.com/api/docs/models/gpt-6.2-sol)

大片缺損、五官變形或缺失的貼圖需要重建或人工修補。列印版可先用切片器確認厚度、方向及支撐設定。

## 維護與驗證

`studio/` 包含工作臺 API、前端與修復工具。 `character_pipeline/` 負責 Blender 骨架、動作與列印匯出。 `models.json` 記錄權重來源、大小與 SHA‑256。

以獨立的 Python 3.12 環境執行修復與啟動流程測試。

```sh
cd colab
python -m pip install aiohttp==3.13.2 onnxruntime==1.23.2 Pillow==12.0.0
python -m unittest discover -s studio/tests -v
```

更新工作臺來源後，先提交要提供給 Colab 的執行檔案，再把該提交的完整 SHA 寫入 `studio-source-revision.txt`，執行 `python build_notebooks.py`。產生器從該提交的 Git 內容計算工作臺啟動格使用的校驗值。

## 上游元件

- ComfyUI 工作流取自 Comfy Org 的固定版本，附 [MIT 授權副本](assets/Comfy-workflow-templates-LICENSE.txt)。 [ComfyUI Hunyuan3D 教學](https://docs.comfy.org/tutorials/3d/hunyuan3D-2#hunyuan3d-21-single-view-workflow)
- 3D 預覽使用固定版 `@google/model-viewer@4.4.0`，附 [Apache-2.0 授權副本](studio/static/model-viewer-LICENSE.txt)。 [model-viewer](https://github.com/google/model-viewer)
- 權重由各上游提供。使用前請查閱相應授權。 [Hunyuan3D 2.1](https://huggingface.co/tencent/Hunyuan3D-2.1/blob/0b94677654c57bb9a6b6845cd7b704ccf551d327/LICENSE) · [Comfy Org 幾何權重](https://huggingface.co/Comfy-Org/Hunyuan-3D-2.1) · [DINOv2](https://huggingface.co/facebook/dinov2-giant) · [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)
