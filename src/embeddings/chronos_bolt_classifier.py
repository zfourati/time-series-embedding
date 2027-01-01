"""
Fine-tune Chronos-Bolt or original Chronos (T5) as a time-series CLASSIFIER (encoder + linear head).

Chronos is a forecaster, so there is no built-in classification head. We take the
pretrained T5 encoder, mean-pool its patch (Bolt) or time-step (T5) embeddings, and add a
small head trained with cross-entropy (optionally class-weighted).

Requires: pip install chronos-forecasting  (e.g. amazon/chronos-bolt-small or amazon/chronos-t5-small)
NOTE: the checkpoint family is detected from its config. Chronos-2 has a different
architecture and would need a different encoder hook.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


class ChronosBoltClassifier(nn.Module):
    def __init__(self, n_classes, model_id="amazon/chronos-bolt-small",
                 device="cuda", dropout=0.1):
        super().__init__()
        from transformers import AutoConfig
        from chronos import ChronosBoltPipeline, ChronosPipeline

        # Original Chronos (T5) configs declare a tokenizer; Chronos-Bolt configs don't.
        cfg = AutoConfig.from_pretrained(model_id)
        self.is_bolt = "tokenizer_class" not in cfg.chronos_config

        cls = ChronosBoltPipeline if self.is_bolt else ChronosPipeline
        pipe = cls.from_pretrained(model_id, device_map=device, torch_dtype=torch.float32)

        if self.is_bolt:
            self.backbone = pipe.model                  # ChronosBoltModelForForecasting
        else:
            self.tokenizer = pipe.tokenizer             # value -> bin token IDs
            self.backbone = pipe.model.model.encoder    # T5 encoder only
        d_model = cfg.d_model

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

        # Bolt: capture the encoder output with a forward hook, which reuses
        # Chronos' own normalisation/patching code.
        self._enc_out = None
        if self.is_bolt:
            self.backbone.encoder.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        self._enc_out = output.last_hidden_state       # (B, n_patches [+reg], d_model)

    def forward(self, x):
        # x: (B, T) float tensor. NaNs are allowed (treated as missing by Chronos).
        if self.is_bolt:
            self.backbone(context=x)                   # decoder output is ignored
            h = self._enc_out.mean(dim=1)              # mean-pool over patches
        else:
            # The tokenizer works on CPU; move the token IDs to the model afterwards.
            ids, mask, _ = self.tokenizer.context_input_transform(x.cpu())
            ids, mask = ids.to(x.device), mask.to(x.device)
            out = self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(out.dtype)       # skip missing values when pooling
            h = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        return self.head(h)

    def set_backbone_trainable(self, trainable: bool):
        for p in self.backbone.parameters():
            p.requires_grad = trainable


def _to_len(X, target_len):
    """Optional: resample each series to target_len (like your to_mantis_input)."""
    if target_len is None:
        return X
    t = torch.as_tensor(X, dtype=torch.float32).unsqueeze(1)
    return F.interpolate(t, size=target_len, mode="linear", align_corners=False).squeeze(1).numpy()


@torch.no_grad()
def chronos_bolt_classifier_predict(model, X, device="cuda", batch_size=64, target_len=None, return_proba=False):
    model.eval()
    X = _to_len(np.asarray(X, dtype=np.float32), target_len)
    out = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], device=device)
        out.append(F.softmax(model(xb), dim=-1).cpu())
    proba = torch.cat(out).numpy()
    return proba if return_proba else proba.argmax(1)


def chronos_bolt_classifier_fit_classifier(X_train, y_train, X_val=None, y_val=None, n_classes=None,
                   model_id="amazon/chronos-bolt-small", device="cuda",
                   epochs=30, batch_size=32, head_lr=1e-3, backbone_lr=1e-5,
                   head_only_epochs=3, weight_decay=0.01, class_weighted=True,
                   target_len=None, seed=42):
    """
    Two-phase training:
      1) `head_only_epochs`: backbone frozen, only the head learns (stabilises the new head)
      2) remaining epochs: everything trains, backbone at a much lower LR
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    X_train = _to_len(np.asarray(X_train, dtype=np.float32), target_len)
    y_train = np.asarray(y_train, dtype=np.int64)
    n_classes = n_classes or int(y_train.max()) + 1

    model = ChronosBoltClassifier(n_classes, model_id, device).to(device)

    weight = None
    if class_weighted:
        present = np.unique(y_train)
        w = np.ones(n_classes, dtype=np.float32)
        w[present] = compute_class_weight("balanced", classes=present, y=y_train)
        weight = torch.tensor(w, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    optim = torch.optim.AdamW([
        {"params": model.head.parameters(), "lr": head_lr},
        {"params": model.backbone.parameters(), "lr": backbone_lr},
    ], weight_decay=weight_decay)

    history = []
    for epoch in range(epochs):
        model.set_backbone_trainable(epoch >= head_only_epochs)
        model.train()
        perm = rng.permutation(len(X_train))
        total = 0.0
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            xb = torch.as_tensor(X_train[idx], device=device)
            yb = torch.as_tensor(y_train[idx], device=device)
            loss = criterion(model(xb), yb)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.item() * len(idx)

        row = {"epoch": epoch + 1, "train_loss": total / len(perm)}
        if X_val is not None:
            p = chronos_bolt_classifier_predict(model, X_val, device, target_len=target_len)
            row["val_acc"] = accuracy_score(y_val, p)
            row["val_bal_acc"] = balanced_accuracy_score(y_val, p)
            row["val_f1_macro"] = f1_score(y_val, p, average="macro")
        history.append(row)
        print(row)
    return model, history


def chronos_bolt_classifier_save_classifier(model, path, meta=None):
    """Save only tensors (no pickled modules), so it avoids the lambda-pickling error."""
    import json
    torch.save(model.state_dict(), f"{path}_state.pt")
    if meta is not None:
        json.dump(meta, open(f"{path}_meta.json", "w"))


def chronos_bolt_classifier_load_classifier(path, n_classes, model_id="amazon/chronos-bolt-small", device="cuda"):
    model = ChronosBoltClassifier(n_classes, model_id, device).to(device)
    model.load_state_dict(torch.load(f"{path}_state.pt", map_location=device))
    model.eval()
    return model

@torch.no_grad()
def chronos_bolt_classifier_embedding(model, X, device="cuda", batch_size=64, target_len=None):
    """Return the (N, d_model) mean-pooled embeddings that feed the head."""
    model.eval()
    X = _to_len(np.asarray(X, dtype=np.float32), target_len)

    captured = []
    handle = model.head.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].float().cpu())
    )
    try:
        for i in range(0, len(X), batch_size):
            model(torch.as_tensor(X[i:i + batch_size], device=device))
    finally:
        handle.remove()  # leaves no hook behind on the model

    return torch.cat(captured).numpy()


# ----------------------------------------------------------------------------
# Usage with your variables (inside your feature / d_window loop):
#
#   from chronos_bolt_classifier import chronos_bolt_classifier_fit_classifier, chronos_bolt_classifier_predict, chronos_bolt_classifier_save_classifier, chronos_bolt_classifier_load_classifier
#
#   model, hist = chronos_bolt_classifier_fit_classifier(
#       X_train_norm.values, y_train,
#       X_val_norm.values,  y_val,
#       n_classes=len(feature_dict[feature]),
#       model_id="amazon/chronos-bolt-small", device=str(device),
#       epochs=30, target_len=None)      # try target_len=64 or 128 for the very short 7-day windows
#
#   preds = chronos_bolt_classifier_predict(model, X_val_norm.values, str(device))
#
#   tag = f"ft_checkpoints/chronos_{feature}_{d_window}"
#   chronos_bolt_classifier_save_classifier(model, tag, meta={"feature": feature, "d_window": d_window,
#                                     "n_classes": len(feature_dict[feature]),
#                                     "classes": feature_dict[feature]})
#   model = chronos_bolt_classifier_load_classifier(tag, len(feature_dict[feature]), device=str(device))
# ----------------------------------------------------------------------------