# F5-TTS 数据准备结果说明

这些 `prepare_*.py` 脚本的作用，是把不同格式的原始 TTS 数据集整理成 F5-TTS 训练时统一可读的格式。

无论原始数据来自 LJSpeech、LibriTTS，还是 Emilia，最终都要整理成这样的样本结构：

```python
{
    "audio_path": "/path/to/audio.wav",
    "text": "对应的文本转写",
    "duration": 3.52
}
```

其中：

- `audio_path`：音频文件路径，训练时 dataloader 会根据这个路径读取真实音频。
- `text`：音频对应的文本，可以是字符文本，也可以是拼音化后的文本，取决于 tokenizer 设置。
- `duration`：音频时长，单位是秒。

预处理完成后，一般会在 `data/{dataset_name}/` 下面生成三个文件：

```text
raw.arrow
duration.json
vocab.txt
```

## raw.arrow

`raw.arrow` 是最核心的数据文件。

它保存所有训练样本，每条样本包含：

```python
audio_path, text, duration
```

可以把它理解成一张训练样本表：

| audio_path | text | duration |
|---|---|---|
| `/data/a.wav` | `hello world` | `1.23` |
| `/data/b.wav` | `good morning` | `2.87` |

它通常不直接保存音频内容，而是保存音频路径。训练时再根据路径读取音频。

## duration.json

`duration.json` 只保存所有样本的时长列表，例如：

```json
{
  "duration": [1.23, 2.87, 5.41, 0.96]
}
```

这些时长其实在 `raw.arrow` 里也有，所以它是冗余保存的一份信息。

之所以单独保存，是为了方便训练时做动态 batch。TTS 数据里音频长短差异很大，训练器可以先读取 `duration.json`，根据音频长度把样本更合理地分组，从而减少 padding，节省显存并提高训练效率。

简单说：

```text
raw.arrow     = 完整样本表
duration.json = 单独抽出来的时长索引/cache
```

## vocab.txt

`vocab.txt` 是从所有训练文本中统计出来的字符表或 token 表。

例如字符级 tokenizer 可能会包含：

```text
a
b
c
你
好
，
。
```

训练时，文本会根据 `vocab.txt` 转成数字 ID：

```text
"你好" -> [23, 105]
```

因此 `vocab.txt` 的作用是告诉模型：训练文本里有哪些字符或 token 需要学习。

## 总结

最终数据准备的目标就是：

```text
原始数据集
  -> 找到音频
  -> 找到对应文本
  -> 计算音频时长
  -> 过滤异常样本
  -> 统计词表
  -> 保存成 raw.arrow、duration.json、vocab.txt
```

其中最重要的是 `raw.arrow`，它记录了训练所需的完整样本信息；`duration.json` 是为了动态 batch 更方便；`vocab.txt` 是为了文本 tokenizer 编码使用。
