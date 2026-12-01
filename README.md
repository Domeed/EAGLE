# EAGLE

EAGLE detects financial statement fraud by combining firm financial attributes with local relationships and higher-order motifs in corporate disclosure graphs. It encodes complete two-hop neighborhoods with GINE and subgraph contrastive learning, then propagates fused representations through 13 weighted motif channels.

![EAGLE framework](framework.png)

## Run

Download and extract the [complete package with the processed graph](https://github.com/Domeed/EAGLE/releases/latest/download/EAGLE_full_2hop_submission.zip). Inside the extracted folder, run with Python 3.10:

```bash
python -m pip install -r requirements.txt
python train.py --check
python train.py --seeds 42
```

The script constructs full two-hop neighborhoods and motif matrices from the graph at runtime.
