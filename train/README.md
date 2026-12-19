# NNUE Training on Kaggle (GPU)

This guide runs `train/train.py` on a free Kaggle GPU notebook (PyTorch and NumPy are preinstalled).

## 1. Upload your dataset to Kaggle

1. Generate your training `.bin` file locally (for example, `train1.bin`).
2. Go to [kaggle.com/datasets](https://www.kaggle.com/datasets) → **New Dataset**.
3. Upload `train1.bin` and name the dataset (e.g., `chess-nnue-data-v1`).
4. Set visibility to **Private** (or Public if desired) and click **Create**.

## 2. Create a Kaggle Notebook & attach the dataset

1. Go to **Code → New Notebook**.
2. In the right sidebar under **Notebook options**:
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`).
   - **Internet:** not required (PyTorch + NumPy are preinstalled).
3. Under **Input**, click **+ Add Input**, select your uploaded dataset (`chess-nnue-data-v1`).
   Your file will be mounted at:
   `/kaggle/input/chess-nnue-data-v1/train1.bin`
   (or run `!ls -lh /kaggle/input/*/` to confirm the exact path).
4. Upload `train/train.py` either:
   - As part of the same Kaggle dataset (e.g., `/kaggle/input/chess-nnue-data-v1/train.py`), **or**
   - Paste its contents into a cell with `%%writefile train.py`.

## 3. Run training

Run the following in a notebook cell (adjust the dataset slug and epochs as needed):

```bash
!python /kaggle/input/chess-nnue-data-v1/train.py \
    --data /kaggle/input/chess-nnue-data-v1/train1.bin \
    --epochs 10 \
    --batch-size 16384 \
    --lr 1e-3 \
    --lambda 0.7 \
    --device cuda \
    --out /kaggle/working/net1.nnue
```

If you used `%%writefile train.py` instead, replace the script path with `train.py`:

```bash
!python train.py \
    --data /kaggle/input/chess-nnue-data-v1/train1.bin \
    --epochs 10 \
    --out /kaggle/working/net1.nnue \
    --device cuda
```

Optional flags:
- `--max-records N` — quick smoke test on the first `N` records
- `--weight-decay 1e-4` — AdamW weight decay (default `1e-4`)
- `--seed 42` — split/shuffle/initialization seed (default `42`)

### Quick smoke test (optional)

Before a full run, verify everything end-to-end on 100k records:

```bash
!python train.py \
    --data /kaggle/input/chess-nnue-data-v1/train1.bin \
    --max-records 100000 \
    --epochs 2 \
    --out /kaggle/working/smoke.nnue \
    --device cuda
```

## 4. What to expect in output

- Each epoch prints: `train_loss`, `val_loss`, `rec/s`, elapsed seconds, current learning rate, and `*` whenever a new best validation loss is saved.
- At the end of training, the trainer reloads the best-validation checkpoint, writes `/kaggle/working/net1.nnue` (`857,508` bytes), and runs a self-test checking that reference `.nnue` inference matches PyTorch output within `1e-3` cp on 100 random records.

## 5. Download the trained network

The exported file lands at:

```
/kaggle/working/net1.nnue
```

You can download it from the right sidebar under **Output → `/kaggle/working/net1.nnue` → Download**, or click **Save Version → Save & Run All** and download it from the version's **Output** tab.
