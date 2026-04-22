# Discharge Summary Simplifier — Implementation Guide
### NLP Course Project | Built From Scratch

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Dataset & Preprocessing](#3-dataset--preprocessing)
4. [Core NLP Components (Built From Scratch)](#4-core-nlp-components-built-from-scratch)
5. [Model Architecture](#5-model-architecture)
6. [Training Pipeline](#6-training-pipeline)
7. [Evaluation](#7-evaluation)
8. [Project Structure](#8-project-structure)
9. [Implementation Roadmap](#9-implementation-roadmap)

---

## 1. Project Overview

**Goal:** Build a system that takes a clinical discharge summary note and rewrites it in plain English a patient can understand — handling both summarization (condensing long notes) and paraphrasing (simplifying complex medical sentences).

**Dataset:** `medalpaca/medical_meadow_medical_flashcards` variant / MIMIC-III derived dataset  
- 158,114 (note, question, answer, task) pairs  
- Tasks include: Paraphrasing, Summarization, QA, etc.  
- **Filter to tasks:** `Paraphrasing` and `Summarization` for this project

**Constraints:**
- No end-to-end pretrained generation models (no BART, T5, GPT-2 fine-tuning, etc.)
- Word embeddings (GloVe, FastText, or similar) **are permitted**
- All model architecture must be implemented from scratch in PyTorch

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    INPUT PIPELINE                           │
│  Raw Discharge Note → Sentence Splitter → Tokenizer        │
└────────────────────────────┬────────────────────────────────┘
                             │
                ┌────────────▼────────────┐
                │   TEXT CLASSIFIER       │  ← built from scratch
                │  (Sentence complexity   │     BiLSTM or TextCNN
                │   + medical jargon      │
                │   detection)            │
                └────────────┬────────────┘
          ┌──────────────────┼──────────────────┐
          │                  │                  │
    ┌─────▼──────┐   ┌───────▼──────┐   ┌──────▼──────┐
    │ SIMPLE     │   │ PARAPHRASER  │   │ SUMMARIZER  │
    │ (pass-thru)│   │ (Seq2Seq     │   │ (Extractive │
    │            │   │ with Attn.)  │   │ + Abstractive│
    └─────┬──────┘   └───────┬──────┘   └──────┬──────┘
          └──────────────────┼──────────────────┘
                             │
                ┌────────────▼────────────┐
                │   POST-PROCESSOR        │
                │  (Fluency check,        │
                │   sentence reorder)     │
                └────────────┬────────────┘
                             │
                ┌────────────▼────────────┐
                │   SIMPLIFIED OUTPUT     │
                └─────────────────────────┘
```

---

## 3. Dataset & Preprocessing

### 3.1 Filtering the Dataset

```python
from datasets import load_dataset

ds = load_dataset("medalpaca/medical_meadow_medical_flashcards")

# Filter to relevant tasks only
relevant_tasks = ['Paraphrasing', 'Summarization']
filtered = ds.filter(lambda x: x['task'] in relevant_tasks)

# Split: 80/10/10
split = filtered.train_test_split(test_size=0.2, seed=42)
val_test = split['test'].train_test_split(test_size=0.5, seed=42)
```

> **Tip:** You'll have roughly ~30–50k rows after filtering for Paraphrasing + Summarization tasks. That's plenty for training.

### 3.2 Vocabulary Building (From Scratch)

Build your own vocabulary — do **not** use a HuggingFace tokenizer.

```python
from collections import Counter
import re

class Vocabulary:
    def __init__(self, min_freq=2):
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        self.idx2word = {v: k for k, v in self.word2idx.items()}
        self.freq = Counter()

    def tokenize(self, text):
        # Simple but effective medical-aware tokenizer
        text = text.lower()
        text = re.sub(r'(\d+\.?\d*)', r' \1 ', text)   # isolate numbers
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text) # camelCase
        text = re.sub(r'[^a-z0-9\s\-]', ' ', text)
        return text.split()

    def build(self, texts):
        for text in texts:
            self.freq.update(self.tokenize(text))
        for word, count in self.freq.items():
            if count >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, text, max_len=512):
        tokens = self.tokenize(text)[:max_len]
        return [self.word2idx.get(t, 1) for t in tokens]  # 1 = <UNK>

    def decode(self, indices):
        return ' '.join(self.idx2word.get(i, '<UNK>') for i in indices
                        if i not in (0, 2, 3))  # skip PAD, SOS, EOS

    def __len__(self):
        return len(self.word2idx)
```

### 3.3 GloVe Embedding Matrix

```python
import numpy as np
import torch

def load_glove(glove_path, vocab, embed_dim=100):
    """
    Load GloVe vectors and build an embedding matrix
    aligned to your custom vocabulary.
    """
    glove = {}
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            word = parts[0]
            vec = np.array(parts[1:], dtype=np.float32)
            glove[word] = vec

    emb_matrix = np.random.normal(0, 0.1, (len(vocab), embed_dim))
    emb_matrix[0] = 0  # PAD = zero vector

    hits = 0
    for word, idx in vocab.word2idx.items():
        if word in glove:
            emb_matrix[idx] = glove[word]
            hits += 1

    print(f"GloVe coverage: {hits}/{len(vocab)} ({100*hits/len(vocab):.1f}%)")
    return torch.FloatTensor(emb_matrix)
```

> Download: `glove.6B.100d.txt` from [nlp.stanford.edu/data/glove.6B.zip](https://nlp.stanford.edu/data/glove.6B.zip)  
> You can also use **FastText** (`cc.en.300.bin`) for better subword coverage of rare medical terms.

### 3.4 Data Cleaning & Normalization

```python
import re

# Medical abbreviation expansion dictionary (extend as needed)
MEDICAL_ABBREVS = {
    'ards': 'acute respiratory distress syndrome',
    'hx': 'history',
    'dx': 'diagnosis',
    'tx': 'treatment',
    'rx': 'prescription',
    'pt': 'patient',
    'htn': 'hypertension',
    'dm': 'diabetes mellitus',
    'sob': 'shortness of breath',
    'cp': 'chest pain',
    'bid': 'twice daily',
    'tid': 'three times daily',
    'qid': 'four times daily',
    'prn': 'as needed',
    'po': 'by mouth',
    'iv': 'intravenous',
    'o2': 'oxygen',
    'bp': 'blood pressure',
    'hr': 'heart rate',
    'rr': 'respiratory rate',
}

def normalize_text(text):
    text = text.lower().strip()
    # Expand abbreviations
    for abbr, expansion in MEDICAL_ABBREVS.items():
        text = re.sub(rf'\b{abbr}\b', expansion, text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    return text
```

---

## 4. Core NLP Components (Built From Scratch)

### 4.1 Sentence Splitter

Split discharge notes into individual sentences for sentence-level classification.

```python
import re

def split_sentences(text):
    # Handle medical abbreviations that use periods (e.g., "Dr.", "Fig.")
    text = re.sub(r'(Dr|Mr|Mrs|Ms|Prof|Fig|vs|etc|No)\.\s', r'\1<PERIOD> ', text)
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.replace('<PERIOD>', '.').strip() for s in sentences if s.strip()]
    return sentences
```

### 4.2 Sentence Complexity Classifier (BiLSTM — From Scratch)

Classify each sentence as **simple** (no rewriting needed) or **complex** (needs paraphrasing). This avoids over-generating on already-clear text.

```python
import torch
import torch.nn as nn

class SentenceComplexityClassifier(nn.Module):
    """
    Binary classifier: 0 = simple, 1 = complex/medical jargon.
    Architecture: Embedding → BiLSTM → Mean Pool → FC
    """
    def __init__(self, vocab_size, embed_dim, hidden_dim,
                 pretrained_embeddings=None, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight = nn.Parameter(pretrained_embeddings)
            self.embedding.weight.requires_grad = True  # fine-tune

        self.bilstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True,
                              bidirectional=True, num_layers=2,
                              dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )

    def forward(self, x, lengths):
        emb = self.dropout(self.embedding(x))
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.bilstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        # Mean pooling over non-padded tokens
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.fc(self.dropout(pooled))
```

> **Training signal:** You can create pseudo-labels using readability scores. Sentences with Flesch-Kincaid grade level > 10 → complex; ≤ 10 → simple.

```python
import textstat

def label_complexity(sentence):
    fk = textstat.flesch_kincaid_grade(sentence)
    return 1 if fk > 10 else 0
```

---

## 5. Model Architecture

### 5.1 Seq2Seq with Attention (Core Paraphraser)

This is the **heart** of the project. Built entirely from scratch using PyTorch.

#### Encoder

```python
class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim,
                 pretrained_embeddings=None, n_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight = nn.Parameter(pretrained_embeddings)

        self.rnn = nn.LSTM(embed_dim, hidden_dim, n_layers,
                           batch_first=True, bidirectional=True,
                           dropout=dropout)
        # Project bidirectional hidden to decoder hidden size
        self.fc_h = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_c = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lengths):
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, (hidden, cell) = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        # outputs: [B, T, hidden*2]
        # Merge bidirectional: take last layer forward + backward
        hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)
        cell   = torch.cat([cell[-2],   cell[-1]],   dim=1)
        hidden = torch.tanh(self.fc_h(hidden))
        cell   = torch.tanh(self.fc_c(cell))
        return outputs, hidden, cell
```

#### Bahdanau (Additive) Attention

```python
class BahdanauAttention(nn.Module):
    def __init__(self, enc_hidden_dim, dec_hidden_dim):
        super().__init__()
        # enc outputs are bidirectional → enc_hidden_dim * 2
        self.W_enc = nn.Linear(enc_hidden_dim * 2, dec_hidden_dim, bias=False)
        self.W_dec = nn.Linear(dec_hidden_dim,     dec_hidden_dim, bias=False)
        self.v     = nn.Linear(dec_hidden_dim,     1,              bias=False)

    def forward(self, dec_hidden, enc_outputs, mask=None):
        # dec_hidden: [B, dec_hidden]
        # enc_outputs: [B, T, enc_hidden*2]
        T = enc_outputs.size(1)
        dec_hidden = dec_hidden.unsqueeze(1).repeat(1, T, 1)  # [B, T, dec_hidden]
        energy = torch.tanh(self.W_enc(enc_outputs) + self.W_dec(dec_hidden))
        scores = self.v(energy).squeeze(-1)  # [B, T]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=-1)  # [B, T]
        context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)  # [B, enc_hidden*2]
        return context, weights
```

#### Decoder

```python
class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim,
                 enc_hidden_dim, attention, dropout=0.3):
        super().__init__()
        self.attention = attention
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        # Input: embedded token + context vector
        self.rnn = nn.LSTM(embed_dim + enc_hidden_dim * 2, hidden_dim,
                           batch_first=True)
        self.fc_out = nn.Linear(hidden_dim + enc_hidden_dim * 2 + embed_dim,
                                vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tgt_token, hidden, cell, enc_outputs, mask=None):
        # tgt_token: [B]
        embedded = self.dropout(self.embedding(tgt_token.unsqueeze(1)))  # [B,1,E]
        context, attn_weights = self.attention(hidden, enc_outputs, mask)
        context = context.unsqueeze(1)                         # [B,1,enc*2]
        rnn_input = torch.cat([embedded, context], dim=-1)    # [B,1,E+enc*2]
        output, (hidden, cell) = self.rnn(rnn_input, (hidden.unsqueeze(0),
                                                       cell.unsqueeze(0)))
        hidden = hidden.squeeze(0)
        cell   = cell.squeeze(0)
        # Concat output, context, embedding for prediction (Luong-style)
        pred = self.fc_out(torch.cat([output.squeeze(1), context.squeeze(1),
                                       embedded.squeeze(1)], dim=-1))
        return pred, hidden, cell, attn_weights
```

#### Seq2Seq Wrapper

```python
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, src_pad_idx, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_pad_idx = src_pad_idx
        self.device = device

    def make_mask(self, src):
        return (src != self.src_pad_idx)  # [B, T]

    def forward(self, src, src_lengths, tgt, teacher_forcing_ratio=0.5):
        B, T_tgt = tgt.shape
        vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(B, T_tgt, vocab_size).to(self.device)

        enc_outputs, hidden, cell = self.encoder(src, src_lengths)
        mask = self.make_mask(src)
        token = tgt[:, 0]  # <SOS>

        for t in range(1, T_tgt):
            pred, hidden, cell, _ = self.decoder(
                token, hidden, cell, enc_outputs, mask)
            outputs[:, t] = pred
            # Teacher forcing
            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            token = tgt[:, t] if use_teacher else pred.argmax(dim=-1)

        return outputs

    @torch.no_grad()
    def generate(self, src, src_lengths, vocab, max_len=128, beam_size=4):
        """Beam search decoding."""
        self.eval()
        enc_outputs, hidden, cell = self.encoder(src, src_lengths)
        mask = self.make_mask(src)
        sos_idx = vocab.word2idx['<SOS>']
        eos_idx = vocab.word2idx['<EOS>']

        # Beam: list of (score, token_sequence, hidden, cell)
        beams = [(0.0, [sos_idx], hidden, cell)]
        completed = []

        for _ in range(max_len):
            candidates = []
            for score, seq, h, c in beams:
                if seq[-1] == eos_idx:
                    completed.append((score, seq))
                    continue
                token = torch.tensor([seq[-1]]).to(self.device)
                pred, h_new, c_new, _ = self.decoder(token, h, c, enc_outputs, mask)
                log_probs = torch.log_softmax(pred, dim=-1).squeeze(0)
                top_scores, top_tokens = log_probs.topk(beam_size)
                for s, t in zip(top_scores.tolist(), top_tokens.tolist()):
                    candidates.append((score + s, seq + [t], h_new, c_new))
            if not candidates:
                break
            beams = sorted(candidates, key=lambda x: x[0], reverse=True)[:beam_size]

        if completed:
            best = max(completed, key=lambda x: x[0] / len(x[1]))
        else:
            best = max(beams, key=lambda x: x[0] / len(x[1]))

        return vocab.decode(best[1][1:])  # strip <SOS>
```

### 5.2 Extractive Summarizer (From Scratch)

For long notes, first **extract** the most important sentences, then **paraphrase** them. Use TF-IDF scoring (no sklearn — implement it).

```python
import math
from collections import Counter

class TFIDFExtractor:
    """
    Extractive summarizer using TF-IDF + sentence scoring.
    No sklearn. Pure Python + NumPy.
    """
    def __init__(self):
        self.idf = {}

    def _tokenize(self, text):
        return re.sub(r'[^a-z\s]', '', text.lower()).split()

    def fit(self, corpus):
        """corpus: list of documents (strings)"""
        N = len(corpus)
        df = Counter()
        for doc in corpus:
            words = set(self._tokenize(doc))
            df.update(words)
        self.idf = {w: math.log((N + 1) / (f + 1)) + 1
                    for w, f in df.items()}

    def _tf(self, tokens):
        count = Counter(tokens)
        total = len(tokens)
        return {w: c / total for w, c in count.items()}

    def score_sentences(self, sentences):
        scores = []
        for sent in sentences:
            tokens = self._tokenize(sent)
            tf = self._tf(tokens)
            score = sum(tf.get(w, 0) * self.idf.get(w, 0) for w in tokens)
            score = score / (len(tokens) + 1e-8)
            scores.append(score)
        return scores

    def summarize(self, text, ratio=0.4):
        sentences = split_sentences(text)
        if len(sentences) <= 2:
            return text
        scores = self.score_sentences(sentences)
        n_keep = max(1, int(len(sentences) * ratio))
        # Keep top-scoring sentences in their ORIGINAL ORDER
        top_indices = sorted(
            sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n_keep]
        )
        return ' '.join(sentences[i] for i in top_indices)
```

> **Extension:** Replace TF-IDF scores with sentence embeddings from your trained encoder (mean-pool the hidden states) for **neural extractive summarization** — this is a good experiment to mention in your report.

---

## 6. Training Pipeline

### 6.1 Dataset Class

```python
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

class DischargeSummaryDataset(Dataset):
    def __init__(self, data, vocab, max_src=300, max_tgt=128):
        self.data    = data
        self.vocab   = vocab
        self.max_src = max_src
        self.max_tgt = max_tgt

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        note   = self.data[idx]['note']
        answer = self.data[idx]['answer']
        task   = self.data[idx]['task']

        if task == 'Summarization':
            # For summarization: source = full note, target = simplified answer
            src = self.vocab.encode(note, self.max_src)
        else:
            # For paraphrasing: source = question sentence extracted, target = answer
            question = self.data[idx]['question']
            # Extract the sentence to paraphrase from the question
            match = re.search(r"'(.+?)'", question)
            src_text = match.group(1) if match else note
            src = self.vocab.encode(src_text, self.max_src)

        sos = self.vocab.word2idx['<SOS>']
        eos = self.vocab.word2idx['<EOS>']
        tgt = [sos] + self.vocab.encode(answer, self.max_tgt - 2) + [eos]

        return (torch.tensor(src, dtype=torch.long),
                torch.tensor(tgt, dtype=torch.long),
                len(src))

def collate_fn(batch):
    srcs, tgts, lengths = zip(*batch)
    max_src = max(s.size(0) for s in srcs)
    max_tgt = max(t.size(0) for t in tgts)
    src_padded = torch.stack([F.pad(s, (0, max_src - s.size(0))) for s in srcs])
    tgt_padded = torch.stack([F.pad(t, (0, max_tgt - t.size(0))) for t in tgts])
    return src_padded, tgt_padded, torch.tensor(lengths)
```

### 6.2 Training Loop

```python
import torch.optim as optim

def train_epoch(model, dataloader, optimizer, criterion, clip=1.0,
                teacher_forcing=0.5, device='cuda'):
    model.train()
    total_loss = 0
    for src, tgt, lengths in dataloader:
        src, tgt, lengths = src.to(device), tgt.to(device), lengths
        optimizer.zero_grad()
        output = model(src, lengths, tgt, teacher_forcing)
        # output: [B, T, vocab] — skip first token (<SOS>)
        output = output[:, 1:].reshape(-1, output.size(-1))
        target = tgt[:, 1:].reshape(-1)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

# Label smoothing loss — helps generalization
class LabelSmoothingLoss(nn.Module):
    def __init__(self, vocab_size, pad_idx, smoothing=0.1):
        super().__init__()
        self.smoothing  = smoothing
        self.pad_idx    = pad_idx
        self.vocab_size = vocab_size

    def forward(self, pred, target):
        # pred: [N, V], target: [N]
        with torch.no_grad():
            smooth = torch.full_like(pred, self.smoothing / (self.vocab_size - 2))
            smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
            smooth[:, self.pad_idx] = 0
            mask = (target == self.pad_idx)
            smooth[mask] = 0
        return F.kl_div(F.log_softmax(pred, dim=-1), smooth,
                        reduction='batchmean')
```

### 6.3 Hyperparameters & Training Config

```python
CONFIG = {
    # Model
    'embed_dim':    100,      # match GloVe dimension
    'hidden_dim':   256,
    'enc_layers':   2,
    'dropout':      0.3,

    # Training
    'batch_size':   64,
    'epochs':       20,
    'lr':           3e-4,
    'clip':         1.0,
    'teacher_forcing_start': 0.8,
    'teacher_forcing_end':   0.3,   # anneal over epochs
    'label_smoothing': 0.1,

    # Decoding
    'beam_size':    4,
    'max_gen_len':  128,

    # Data
    'max_src_len':  300,
    'max_tgt_len':  128,
    'min_word_freq': 2,
}
```

### 6.4 Learning Rate Scheduling

```python
# Warm-up + cosine decay
scheduler = optim.lr_scheduler.OneCycleLR(
    optimizer,
    max_lr=CONFIG['lr'],
    steps_per_epoch=len(train_loader),
    epochs=CONFIG['epochs'],
    pct_start=0.1
)
```

---

## 7. Evaluation

### 7.1 ROUGE Score (From Scratch)

```python
from collections import Counter

def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))

def rouge_n(hypothesis, reference, n=1):
    hyp_tokens = hypothesis.lower().split()
    ref_tokens  = reference.lower().split()
    hyp_ng = ngrams(hyp_tokens, n)
    ref_ng = ngrams(ref_tokens, n)
    overlap = sum((hyp_ng & ref_ng).values())
    precision = overlap / max(sum(hyp_ng.values()), 1)
    recall    = overlap / max(sum(ref_ng.values()), 1)
    f1 = (2 * precision * recall / (precision + recall + 1e-8))
    return {'precision': precision, 'recall': recall, 'f1': f1}

def rouge_l(hypothesis, reference):
    """Longest Common Subsequence based ROUGE-L"""
    hyp = hypothesis.lower().split()
    ref = reference.lower().split()
    m, n = len(hyp), len(ref)
    # LCS via DP
    dp = [[0] * (n+1) for _ in range(m+1)]
    for i in range(1, m+1):
        for j in range(1, n+1):
            if hyp[i-1] == ref[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    precision = lcs / max(m, 1)
    recall    = lcs / max(n, 1)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return {'precision': precision, 'recall': recall, 'f1': f1}
```

### 7.2 Flesch-Kincaid Readability

```python
def count_syllables(word):
    word = word.lower()
    vowels = 'aeiouy'
    count  = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    if word.endswith('e') and count > 1:
        count -= 1
    return max(1, count)

def flesch_kincaid_grade(text):
    sentences = split_sentences(text)
    words = text.split()
    if not sentences or not words:
        return 0
    n_sentences = len(sentences)
    n_words     = len(words)
    n_syllables = sum(count_syllables(w) for w in words)
    asl = n_words / n_sentences          # avg sentence length
    asw = n_syllables / n_words          # avg syllables per word
    fk  = 0.39 * asl + 11.8 * asw - 15.59
    return round(fk, 2)

def flesch_reading_ease(text):
    sentences = split_sentences(text)
    words = text.split()
    if not sentences or not words:
        return 0
    n_syllables = sum(count_syllables(w) for w in words)
    asl = len(words)  / len(sentences)
    asw = n_syllables / len(words)
    return round(206.835 - 1.015 * asl - 84.6 * asw, 2)
```

### 7.3 BERTScore (Semantic Preservation)

This is the one place you **can** use a pretrained model — purely for evaluation, not for training.

```python
from bert_score import score as bert_score

def evaluate_semantic(predictions, references):
    P, R, F1 = bert_score(predictions, references,
                          lang='en', model_type='distilbert-base-uncased',
                          verbose=False)
    return {
        'bertscore_precision': P.mean().item(),
        'bertscore_recall':    R.mean().item(),
        'bertscore_f1':        F1.mean().item()
    }
```

### 7.4 Full Evaluation Suite

```python
def evaluate_model(model, dataloader, vocab, device):
    model.eval()
    all_preds, all_refs = [], []
    fk_before, fk_after = [], []

    with torch.no_grad():
        for src, tgt, lengths in dataloader:
            src = src.to(device)
            for i in range(src.size(0)):
                s = src[i:i+1]
                l = lengths[i:i+1]
                pred = model.generate(s, l, vocab, beam_size=4)
                ref  = vocab.decode(tgt[i].tolist())
                all_preds.append(pred)
                all_refs.append(ref)
                # Readability delta
                fk_before.append(flesch_kincaid_grade(vocab.decode(src[i].tolist())))
                fk_after.append(flesch_kincaid_grade(pred))

    r1 = np.mean([rouge_n(p, r, 1)['f1'] for p, r in zip(all_preds, all_refs)])
    r2 = np.mean([rouge_n(p, r, 2)['f1'] for p, r in zip(all_preds, all_refs)])
    rl = np.mean([rouge_l(p, r)['f1']    for p, r in zip(all_preds, all_refs)])
    sem = evaluate_semantic(all_preds, all_refs)

    return {
        'ROUGE-1': round(r1, 4),
        'ROUGE-2': round(r2, 4),
        'ROUGE-L': round(rl, 4),
        'FK Grade (before)': round(np.mean(fk_before), 2),
        'FK Grade (after)':  round(np.mean(fk_after),  2),
        'FK Reduction':      round(np.mean(fk_before) - np.mean(fk_after), 2),
        **sem
    }
```

---

## 8. Project Structure

```
discharge_simplifier/
├── data/
│   ├── glove.6B.100d.txt          # GloVe embeddings
│   └── processed/
│       ├── train.pt
│       ├── val.pt
│       └── test.pt
│
├── src/
│   ├── vocab.py                   # Vocabulary + tokenizer
│   ├── dataset.py                 # Dataset class + collate_fn
│   ├── embeddings.py              # GloVe loader
│   ├── models/
│   │   ├── encoder.py
│   │   ├── attention.py
│   │   ├── decoder.py
│   │   ├── seq2seq.py
│   │   ├── complexity_classifier.py
│   │   └── tfidf_extractor.py
│   ├── train.py                   # Training loop + scheduler
│   ├── evaluate.py                # ROUGE + FK + BERTScore
│   ├── generate.py                # Beam search + inference
│   └── utils.py                  # Misc helpers
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_evaluation_analysis.ipynb
│
├── checkpoints/
│   ├── best_model.pt
│   └── complexity_clf.pt
│
├── results/
│   └── evaluation_results.json
│
├── requirements.txt
└── README.md
```

---

## 9. Implementation Roadmap

### Phase 1 — Data & Vocab (Week 1)
- [ ] Load and filter dataset (keep Paraphrasing + Summarization tasks)
- [ ] Build custom `Vocabulary` class; tokenize all notes + answers
- [ ] Load GloVe → build embedding matrix; check coverage
- [ ] Build `DischargeSummaryDataset` + `DataLoader` with `collate_fn`
- [ ] Build TF-IDF extractor and test on 5–10 sample notes

### Phase 2 — Complexity Classifier (Week 1–2)
- [ ] Auto-label sentences using Flesch-Kincaid grade threshold
- [ ] Train `SentenceComplexityClassifier` (BiLSTM)
- [ ] Evaluate on held-out set; aim for >80% accuracy

### Phase 3 — Seq2Seq Core (Week 2–3)
- [ ] Implement `Encoder`, `BahdanauAttention`, `Decoder`, `Seq2Seq`
- [ ] Train with teacher forcing annealing + label smoothing loss
- [ ] Implement beam search decoding
- [ ] Check outputs qualitatively on 10 samples

### Phase 4 — Full Pipeline (Week 3)
- [ ] Connect extractor → paraphraser into an end-to-end pipeline
- [ ] For long notes: TF-IDF extract → Seq2Seq paraphrase each sentence
- [ ] For short notes / single sentences: Seq2Seq directly

### Phase 5 — Evaluation & Report (Week 4)
- [ ] Run full eval suite: ROUGE, Flesch-Kincaid delta, BERTScore
- [ ] Error analysis: where does the model fail? (numeric values, rare drugs, negation)
- [ ] Ablation: with vs without attention, with vs without GloVe, beam vs greedy
- [ ] Write report

---

## Appendix: Baseline Comparisons

For your report, compare your model against at least two baselines:

| System | Description |
|---|---|
| **Copy baseline** | Output the source sentence unchanged |
| **Lead-N** | Take the first N sentences of the note |
| **TF-IDF only** | Extractive summary, no paraphrasing |
| **Your Seq2Seq (greedy)** | Your model with greedy decoding |
| **Your Seq2Seq (beam=4)** | Your model with beam search |

---

## Appendix: Tips & Common Pitfalls

1. **Exploding gradients:** Always clip gradients (`clip=1.0`). Medical text has long sequences.
2. **Out-of-vocabulary drug names:** Use character-level fallback or FastText (handles subwords).
3. **Repetition in output:** Add a simple repetition penalty in beam search — if a trigram has already appeared, penalize its score.
4. **Teacher forcing decay:** Start at 0.8, linearly decay to 0.3 by epoch 15. Too much early on → slow learning; too little → train/test mismatch.
5. **Vocab size:** Aim for ~20–30k words. Larger vocab → sparser gradients for the output projection.
6. **Batch size:** Use at least 32–64. Smaller batches make the loss very noisy for seq2seq.
7. **Checkpointing:** Save the best model by validation ROUGE-L, not training loss.
