# 粵語配音

將普通話或英文內容（語音檔或文字）轉成**口語粵語**配音 MP3。附本機網頁介面，打開就用得，唔使打命令、唔使註冊。

流程：聽寫（faster-whisper large-v3）→ 改寫成口語粵語 → 合成語音（edge-tts 粵語神經聲線）→ 用 ffmpeg 接合。

## 安裝

1. 安裝 Python 3.10 或以上。
2. 安裝 [ffmpeg](https://ffmpeg.org/download.html)，並確保 `ffmpeg` 喺 PATH 入面（終端機打 `ffmpeg -version` 有反應）。
3. 安裝套件：

   ```
   pip install -r requirements.txt
   ```

   有 NVIDIA 顯示卡想用 GPU 聽寫，改為：

   ```
   pip install -r requirements-gpu.txt
   ```

   Windows 上程式會喺匯入 faster-whisper 之前，自動將 `site-packages/nvidia/*/bin` 加入 PATH 同 `os.add_dll_directory`，避免搵唔到 `cublas64_12.dll`。GPU 載入或者聽寫失敗會自動轉用 CPU。

## 使用

- Windows：雙擊 `start.bat`。
- 其他系統：執行 `python app.py`。

瀏覽器會自動打開 `http://127.0.0.1:7860/`（端口被佔用會自動用下一個）。喺頁面：

1. 拖放或者揀音訊檔（mp3、wav、m4a），或者轉去「貼上文字」。
2. 揀原文語言（文字模式一定要揀普通話或英文）、語氣、聲線、輸出檔名。
3. 撳「開始配音」。頁面會顯示目前步驟同進度。
4. 完成後可以直接播放、下載 MP3，原文稿同粵語稿可以複製。粵語稿可以人手修改，再撳「用修改後嘅粵語稿重新合成」。
5. 失敗時頁面會顯示原因，撳「再試」會由中斷嘅地方繼續：已完成嘅聽寫、粵語稿同每一段已生成嘅配音都會沿用。

每次配音嘅檔案都保存喺 `output/<時間>_<編號>/`：

| 檔案 | 內容 |
| --- | --- |
| `粵語配音.mp3`（或自訂檔名） | 成品 |
| `原文稿.txt`、`原文時間戳.srt`、`transcript.json` | 原文轉寫（含時間戳；json 同時保留 Whisper 原始輸出） |
| `粵語稿.txt`、`cantonese.json` | 粵語稿 |
| `segments/` | 每句配音（已生成而且大小正常嘅會自動跳過） |

## 語氣

| 語氣 | 語速 | 音高 | 停頓 |
| --- | --- | --- | --- |
| 旁白 | -8% | +0Hz | 句與句、段與段之間約 0.28 秒 |
| 教授授課 | -16% | -2Hz | 句與句之間約 0.42 秒，段與段之間約 0.78 秒 |

每一句獨立合成再接合，所以停頓長短由程式控制（edge-tts 自己喺句號嘅停頓會被剪走）。

## 改寫粵語

預設用 Google 翻譯嘅粵語（yue）目標語言改寫，唔使帳號。輸出已經係口語粵語（嘅、喺、咗、冇、點解……），程式再做以下處理：

- 逐句送出，避免長句被漏譯；
- 補做口語化（例如「什麼」→「咩」、「沒有」→「冇」），轉做香港繁體；
- 按 `glossary.txt` 保持專有名詞準確，並更正常見語音辨識錯字。

`glossary.txt` 可以自行增刪（佛學術語、人名、經名等），格式見檔案入面嘅說明。詞表亦會用嚟提示 Whisper 聽寫。

### 可選：用本機或自選嘅大型語言模型

想要更貼近人手改寫（例如自動更正同音錯字），可以設定任何 OpenAI 相容嘅聊天介面，例如本機 [Ollama](https://ollama.com/)：

```
set LLM_BASE_URL=http://localhost:11434/v1
set LLM_MODEL=qwen2.5:14b
python app.py
```

（macOS／Linux 用 `export`。如果介面需要金鑰，再設定 `LLM_API_KEY`。）設定咗就會優先用 LLM，失敗會自動退回 Google 粵語翻譯。冇網絡時普通話會用離線規則改寫（質素較低），英文就一定要網絡。

## 其他設定

| 環境變數 | 用途 |
| --- | --- |
| `WHISPER_COMPUTE_TYPE` | 覆寫 Whisper 運算精度。預設 GPU 用 `float16`、CPU 用 `int16`。 |

命令列參數：`python app.py --port 8000 --no-browser`。

## 注意

- 第一次聽寫會自動下載 large-v3 模型（約 3GB）。
- 用 CPU 聽寫需要大約 7GB 可用記憶體（`int16`）。記憶體不足時會自動釋放並改用 `int8`（約 6GB），但 `int8` 有時會喺普通話原文夾雜英文字，請留意原文稿。模型喺每次聽寫完就會釋放，唔會一直佔住記憶體。
- 長音訊會每 10 分鐘左右喺停頓位分節聽寫，避免一次過計算成條音訊嘅頻譜而用盡記憶體。
- 用 CPU 聽寫大約同音訊長度差唔多時間。
- 音訊一律用 ffmpeg 解成 16kHz、單聲道、float32 先送入 Whisper，唔經 PyAV。
- edge-tts 同 Google 翻譯都需要網絡；配音請求失敗會自動重試。
