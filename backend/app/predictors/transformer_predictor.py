"""backend/app/predictors/transformer_predictor.py — Transformer 深度学习预测器"""

import json
import logging
import os
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session
from sklearn.preprocessing import StandardScaler

from app.predictors.base import BasePredictor
from app.crud.price_record import get_price_history_by_product
from app.config import TRANSFORMER_DEFAULT_PARAMS, MODELS_DIR

logger = logging.getLogger(__name__)

# Optional dependency
PYTORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
except ImportError:
    logger.warning("PyTorch not installed, TransformerPredictor unavailable")


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for time series."""

    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]


class TimeSeriesTransformer(nn.Module):
    """Encoder-only Transformer for time-series prediction with product embedding.

    Global model architecture: one model for all products, differentiated by embedding.

    Input: (batch, seq_len, input_dim) + product_ids (batch,)
    Output: (batch, 1) — predicted next value
    """

    def __init__(
        self,
        input_dim: int,
        num_products: int = 1,
        embedding_dim: int = 32,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_products = num_products
        self.embedding_dim = embedding_dim
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers

        # Product Embedding layer (new)
        self.product_embedding = nn.Embedding(num_products, embedding_dim)

        # Input projection (includes embedding dimension)
        self.input_proj = nn.Linear(input_dim + embedding_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, 1)

    def forward(self, x, product_ids=None):
        """
        Args:
            x: (batch, seq_len, input_dim) time series features
            product_ids: (batch,) product ID tensor for embedding lookup
        Returns:
            (batch,) predicted price
        """
        batch_size, seq_len, _ = x.shape

        # Handle legacy calls without product_ids (for backward compatibility)
        if product_ids is None:
            # Use zero embedding for legacy mode
            product_emb = torch.zeros(batch_size, self.embedding_dim, device=x.device)
        else:
            # Get product embedding
            product_emb = self.product_embedding(product_ids)  # (batch, embedding_dim)

        # Expand embedding to each timestep
        product_emb = product_emb.unsqueeze(1).expand(-1, seq_len, -1)  # (batch, seq_len, embedding_dim)

        # Concatenate time features + embedding
        x = torch.cat([x, product_emb], dim=-1)  # (batch, seq_len, input_dim + embedding_dim)

        # Project + Transformer Encoder
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)

        # Use last timestep output
        x = x[:, -1, :]
        return self.fc(x).squeeze(-1)

    def save_to_pth(self, path: str):
        """Save model as .pth with architecture config."""
        torch.save(
            {
                "model_state_dict": self.state_dict(),
                "input_dim": self.input_dim,
                "num_products": self.num_products,
                "embedding_dim": self.embedding_dim,
                "d_model": self.d_model,
                "nhead": self.nhead,
                "num_layers": self.num_layers,
            },
            path,
        )

    @classmethod
    def load_from_pth(cls, path: str):
        """Load model from .pth checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        model = cls(
            input_dim=checkpoint["input_dim"],
            num_products=checkpoint.get("num_products", 1),
            embedding_dim=checkpoint.get("embedding_dim", 32),
            d_model=checkpoint["d_model"],
            nhead=checkpoint["nhead"],
            num_layers=checkpoint["num_layers"],
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return model


class TransformerPredictor(BasePredictor):
    """Transformer predictor supporting pre-train → fine-tune two-stage."""

    MODEL_TYPE = "transformer"

    def __init__(self, product_id: int, db: Optional[Session] = None):
        super().__init__(product_id, db)
        self.params = TRANSFORMER_DEFAULT_PARAMS
        self.scaler = StandardScaler()
        self._feature_dim = None

    def _prepare_data(self, db: Session) -> pd.DataFrame:
        records = get_price_history_by_product(db, self.product_id)
        if len(records) < self.params["seq_len"] + 1:
            raise ValueError(
                f"数据不足: product_id={self.product_id}, "
                f"需要至少 {self.params['seq_len'] + 1} 条记录"
            )

        df = pd.DataFrame([{
            "record_date": r.record_date,
            "purchase_price": r.purchase_price,
            "market_price": r.market_price or r.purchase_price,
            "order_quantity": r.order_quantity or 0,
            "shipping_cost": r.shipping_cost or 0,
        } for r in records])

        df = self._add_time_features(df)
        df = self._add_lag_features(df, "purchase_price", lags=[1, 2, 3])
        df = self._add_ma_features(df, "purchase_price", windows=[3])

        return df.dropna().reset_index(drop=True)

    def _df_to_sequences(self, df: pd.DataFrame):
        """Convert DataFrame to sliding window sequences."""
        feature_cols = [c for c in df.columns if c not in ("record_date", "purchase_price")]
        self._feature_names = feature_cols

        values = df[feature_cols].values.astype(np.float64)
        targets = df["purchase_price"].values.astype(np.float64)

        # Scale features
        values_scaled = self.scaler.fit_transform(values)

        seq_len = self.params["seq_len"]
        X, y = [], []
        for i in range(len(values_scaled) - seq_len):
            X.append(values_scaled[i : i + seq_len])
            y.append(targets[i + seq_len])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    def _build_model(self):
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")
        return TimeSeriesTransformer(
            input_dim=self._feature_dim,
            d_model=self.params["d_model"],
            nhead=self.params["nhead"],
            num_layers=self.params["num_layers"],
        )

    def train(self, db: Session, df: pd.DataFrame):
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed. Run: pip install torch")

        X, y = self._df_to_sequences(df)
        self._feature_dim = X.shape[2]

        # Time-based split
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        model = self._build_model()
        optimizer = optim.Adam(model.parameters(), lr=self.params["learning_rate"])
        loss_fn = nn.MSELoss()

        train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)

        epochs = self.params["finetune_epochs"]
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                output = model(batch_X)
                loss = loss_fn(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 20 == 0:
                logger.info(f"[Transformer] Epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")

        self.model = model

        # Evaluate
        model.eval()
        with torch.no_grad():
            y_pred = model(torch.from_numpy(X_test)).numpy()
        self._compute_metrics(y_test, y_pred)

    def predict(self, db: Session, months: int = 1) -> dict:
        if self.model is None:
            raise RuntimeError("模型未训练，请先调用 train()")

        df = self._prepare_data(db)
        X, _ = self._df_to_sequences(df)

        self.model.eval()
        with torch.no_grad():
            last_seq = torch.from_numpy(X[-1:]).float()
            predicted = float(self.model(last_seq).numpy()[0])

        return {
            "predict_date": (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d"),
            "predicted_price": round(predicted, 2),
            "confidence_lower": round(predicted * 0.85, 2),
            "confidence_upper": round(predicted * 1.15, 2),
        }

    def _serialize_model(self) -> bytes:
        if self.model is None:
            raise RuntimeError("No model to serialize")
        import io
        buffer = io.BytesIO()
        self.model.save_to_pth(buffer)
        buffer.seek(0)
        model_bytes = buffer.read()

        # Also serialize scaler and metadata
        import pickle
        scaler_data = pickle.dumps(self.scaler)
        meta = json.dumps({
            "feature_names": self._feature_names,
            "metrics": self._metrics,
            "feature_dim": self._feature_dim,
        }).encode()

        # Format: len(scaler):scaler + len(meta):meta + len(model):model
        # Use length prefix to avoid delimiter issues (pickle/pth may contain ':')
        result = bytearray()
        result.extend(f"{len(scaler_data)}:".encode())
        result.extend(scaler_data)
        result.extend(f"{len(meta)}:".encode())
        result.extend(meta)
        result.extend(f"{len(model_bytes)}:".encode())
        result.extend(model_bytes)
        return bytes(result)

    def _deserialize_model(self, model_data: bytes):
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        import io
        import pickle

        # Parse format: len(scaler):scaler + len(meta):meta + len(model):model
        def read_length_prefixed(data: bytes, start: int) -> tuple[bytes, int]:
            """Read length-prefixed data block, returns (block_data, next_start)."""
            # Find the ':' separator after length
            colon_idx = data.find(b":", start)
            if colon_idx == -1:
                raise ValueError("Invalid model data format: missing length separator")
            length = int(data[start:colon_idx].decode())
            block_data = data[colon_idx + 1 : colon_idx + 1 + length]
            return block_data, colon_idx + 1 + length

        # Read scaler
        scaler_data, next_start = read_length_prefixed(model_data, 0)
        self.scaler = pickle.loads(scaler_data)

        # Read meta
        meta_data, next_start = read_length_prefixed(model_data, next_start)
        meta = json.loads(meta_data.decode())

        # Read model
        model_bytes, _ = read_length_prefixed(model_data, next_start)

        self._feature_names = meta["feature_names"]
        self._metrics = meta.get("metrics", {})
        self._feature_dim = meta["feature_dim"]

        buffer = io.BytesIO(model_bytes)
        self.model = TimeSeriesTransformer.load_from_pth(buffer)

    def _get_file_extension(self) -> str:
        return ".pth"

    # ── Pre-train / Fine-tune API ──

    @classmethod
    def pretrain(cls, db: Session, product_ids: list[int] = None):
        """Pre-train on all products' data."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        from app.models.product import Product

        products = db.query(Product).filter(Product.status == "active").all()
        if product_ids:
            products = [p for p in products if p.id in product_ids]

        all_X, all_y = [], []
        predictor = cls(0)
        for prod in products:
            predictor.product_id = prod.id
            try:
                df = predictor._prepare_data(db)
                X, y = predictor._df_to_sequences(df)
                all_X.append(X)
                all_y.append(y)
            except (ValueError, Exception) as e:
                logger.warning(f"跳过 product_id={prod.id}: {e}")

        if not all_X:
            raise ValueError("没有足够的训练数据")

        X_all = np.concatenate(all_X, axis=0)
        y_all = np.concatenate(all_y, axis=0)
        predictor._feature_dim = X_all.shape[2]

        model = predictor._build_model()
        optimizer = optim.Adam(model.parameters(), lr=predictor.params["learning_rate"])
        loss_fn = nn.MSELoss()

        dataset = TensorDataset(torch.from_numpy(X_all), torch.from_numpy(y_all))
        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        epochs = predictor.params["pretrain_epochs"]
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                output = model(batch_X)
                loss = loss_fn(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 50 == 0:
                logger.info(f"[Pre-train] Epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")

        # Save pre-trained model
        save_dir = os.path.join(MODELS_DIR, "pretrained", "transformer")
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "base_model.pth")
        model.save_to_pth(path)
        logger.info(f"[Pre-train] 预训练模型已保存至 {path}")
        return path

    def load_pretrained(self, path: str = None):
        """Load pre-trained model for fine-tuning."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")
        if path is None:
            path = os.path.join(MODELS_DIR, "pretrained", "transformer", "base_model.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"预训练模型不存在: {path}")
        self.model = TimeSeriesTransformer.load_from_pth(path)
        self.is_trained = True
        logger.info(f"[Transformer] 预训练模型已加载: {path}")


# ── Global Transformer Predictor ──


class GlobalTransformerPredictor:
    """Global Transformer predictor for all products.

    One model with product embeddings to differentiate products.
    """

    GLOBAL_DIR = os.path.join(MODELS_DIR, "global", "transformer")

    def __init__(self, db: Optional[Session] = None):
        self.db = db
        self.model = None
        self.scaler = StandardScaler()
        self.product_encoder = {}  # product_id -> embedding_index
        self._metrics = {}
        self._feature_names = []
        self._feature_dim = None
        self.params = TRANSFORMER_DEFAULT_PARAMS

    def collect_global_training_data(self, db: Session) -> dict:
        """Collect training data from all products.

        Returns:
            dict with X, y, product_indices, product_encoder, num_products
        """
        from app.models.product import Product

        products = db.query(Product).filter(Product.status == "active").all()
        product_ids = [p.id for p in products]

        logger.info(f"[Global] 查询到 {len(products)} 个活跃商品")

        # Create product_id -> embedding_index mapping
        self.product_encoder = {pid: idx for idx, pid in enumerate(product_ids)}

        all_sequences = []
        all_targets = []
        all_product_indices = []
        skipped_products = []

        # Use a temporary predictor for data preparation
        temp_predictor = TransformerPredictor(0)

        for product in products:
            temp_predictor.product_id = product.id
            try:
                df = temp_predictor._prepare_data(db)
                X, y = temp_predictor._df_to_sequences(df)

                # Record each sample's product embedding index
                product_idx = self.product_encoder[product.id]
                for i in range(len(X)):
                    all_sequences.append(X[i])
                    all_targets.append(y[i])
                    all_product_indices.append(product_idx)
            except ValueError as e:
                skipped_products.append(product.id)
                logger.warning(f"跳过 product_id={product.id}: {e}")

        if skipped_products:
            logger.info(f"[Global] 跳过 {len(skipped_products)} 个商品（数据不足）: {skipped_products[:10]}...")

        if not all_sequences:
            raise ValueError("没有足够的训练数据")

        self._feature_names = temp_predictor._feature_names
        self._feature_dim = all_sequences[0].shape[1]

        logger.info(f"[Global] 成功收集 {len(all_sequences)} 个样本，来自 {len(product_ids) - len(skipped_products)} 个商品")

        return {
            "X": np.array(all_sequences, dtype=np.float32),
            "y": np.array(all_targets, dtype=np.float32),
            "product_indices": np.array(all_product_indices, dtype=np.int64),
            "product_encoder": self.product_encoder,
            "num_products": len(product_ids),
        }

    def train_global(self, db: Session) -> dict:
        """Train global transformer model on all products."""
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed. Run: pip install torch")

        import pickle

        logger.info("[Global] 开始收集训练数据...")

        # Collect data
        data = self.collect_global_training_data(db)
        X = data["X"]
        y = data["y"]
        product_indices = data["product_indices"]
        num_products = data["num_products"]

        logger.info(f"[Global] 数据收集完成: {len(X)} 个样本, {num_products} 个商品, 特征维度: {self._feature_dim}")

        # Fit global scaler
        logger.info("[Global] 正在拟合全局 StandardScaler...")
        X_flat = X.reshape(-1, X.shape[-1])
        self.scaler.fit(X_flat)
        X_scaled = self.scaler.transform(X_flat).reshape(X.shape)

        # Time-based split
        split = int(len(X_scaled) * 0.8)
        X_train, X_test = X_scaled[:split], X_scaled[split:]
        y_train, y_test = y[:split], y[split:]
        idx_train, idx_test = product_indices[:split], product_indices[split:]

        logger.info(f"[Global] 数据划分: 训练集 {len(X_train)} 条, 测试集 {len(X_test)} 条")

        # Build model with embedding
        embedding_dim = self.params.get("embedding_dim", 32)
        logger.info(f"[Global] 构建模型: embedding_dim={embedding_dim}, d_model={self.params['d_model']}, nhead={self.params['nhead']}, num_layers={self.params['num_layers']}")

        self.model = TimeSeriesTransformer(
            input_dim=self._feature_dim,
            num_products=num_products,
            embedding_dim=embedding_dim,
            d_model=self.params["d_model"],
            nhead=self.params["nhead"],
            num_layers=self.params["num_layers"],
        )

        optimizer = optim.Adam(self.model.parameters(), lr=self.params["learning_rate"])
        loss_fn = nn.MSELoss()

        train_dataset = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train),
            torch.from_numpy(idx_train),
        )
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

        epochs = self.params["pretrain_epochs"]
        logger.info(f"[Global] 开始训练，总 epochs={epochs}...")

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            for batch_X, batch_y, batch_idx in train_loader:
                optimizer.zero_grad()
                output = self.model(batch_X, batch_idx)
                loss = loss_fn(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 10 == 0:
                logger.info(f"[Global] Epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")

        logger.info("[Global] 训练完成，开始评估...")

        # Evaluate overall metrics
        self.model.eval()
        with torch.no_grad():
            y_pred = self.model(
                torch.from_numpy(X_test),
                torch.from_numpy(idx_test),
            ).numpy()
        self._compute_metrics(y_test, y_pred)

        logger.info(f"[Global] 评估结果: MAE={self._metrics['mae']}, RMSE={self._metrics['rmse']}, MAPE={self._metrics['mape']}%, R2={self._metrics['r2']}")

        # Per-product metrics
        per_product_metrics = {}
        unique_products = np.unique(idx_test)
        for prod_idx in unique_products:
            mask = idx_test == prod_idx
            if mask.sum() > 0:
                prod_y_true = y_test[mask]
                prod_y_pred = y_pred[mask]
                prod_mae = float(np.mean(np.abs(prod_y_true - prod_y_pred)))
                prod_rmse = float(np.sqrt(np.mean((prod_y_true - prod_y_pred) ** 2)))
                # Find original product_id
                product_id = next(
                    pid for pid, idx in self.product_encoder.items() if idx == prod_idx
                )
                per_product_metrics[str(product_id)] = {
                    "mae": round(prod_mae, 4),
                    "rmse": round(prod_rmse, 4),
                    "samples": int(mask.sum()),
                }

        # Save global model
        self._save_global_model()

        return {
            "model_type": "transformer_global",
            "num_products": num_products,
            "total_samples": len(X),
            "metrics": {
                "overall": self._metrics,
                "per_product": per_product_metrics,
            },
        }

    def incremental_update(
        self, db: Session, freeze_embedding: bool = True, epochs: int = 10
    ) -> dict:
        """Incremental update with new data.

        Args:
            freeze_embedding: Whether to freeze embedding layer during update
            epochs: Number of epochs for incremental training
        """
        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        import pickle

        from app.models.price_record import PriceRecord

        logger.info("[Incremental] ========== 开始增量更新 Transformer ========== ")
        logger.info(f"[Incremental] 配置: freeze_embedding={freeze_embedding}, epochs={epochs}")

        # Load existing model
        self._load_global_model()
        logger.info("[Incremental] 已加载现有全局模型")

        # Check for new data (records created after last training)
        metadata = self._load_metadata()
        last_training_time = metadata.get("last_training_time")
        if last_training_time:
            last_dt = datetime.fromisoformat(last_training_time.replace("Z", "+00:00"))
            new_records = db.query(PriceRecord).filter(
                PriceRecord.created_at > last_dt
            ).all()
            logger.info(f"[Incremental] 检测到 {len(new_records)} 条新记录（自 {last_training_time}）")
        else:
            new_records = []
            logger.info("[Incremental] 无上次训练时间记录，使用所有商品数据")

        affected_products = set(r.product_id for r in new_records)
        new_products = []

        # Check for products not in encoder
        for product_id in affected_products:
            if product_id not in self.product_encoder:
                # New product: extend embedding table
                new_idx = len(self.product_encoder)
                self.product_encoder[product_id] = new_idx
                new_products.append(product_id)

        if new_products:
            logger.info(f"[Incremental] 发现 {len(new_products)} 个新商品: {new_products[:10]}...")
            # Need to rebuild model with larger embedding table
            old_num_products = self.model.num_products
            new_num_products = len(self.product_encoder)
            logger.info(f"[Incremental] 扩展 embedding 表: {old_num_products} -> {new_num_products}")

            # Create new model with extended embedding
            new_model = TimeSeriesTransformer(
                input_dim=self.model.input_dim,
                num_products=new_num_products,
                embedding_dim=self.model.embedding_dim,
                d_model=self.model.d_model,
                nhead=self.model.nhead,
                num_layers=self.model.num_layers,
            )

            # Copy weights (except embedding)
            old_state = self.model.state_dict()
            new_state = new_model.state_dict()

            # Copy Transformer encoder weights
            for key in old_state:
                if not key.startswith("product_embedding"):
                    new_state[key] = old_state[key]

            # Copy existing embeddings for old products
            old_emb = old_state["product_embedding.weight"]
            new_state["product_embedding.weight"][:old_num_products] = old_emb

            new_model.load_state_dict(new_state)
            self.model = new_model
            logger.info("[Incremental] 已完成 embedding 表扩展")

        # Collect data for affected products
        logger.info(f"[Incremental] 收集受影响商品的训练数据: {len(affected_products)} 个商品")
        temp_predictor = TransformerPredictor(0)
        sequences = []
        targets = []
        product_indices = []

        for product_id in affected_products:
            temp_predictor.product_id = product_id
            try:
                df = temp_predictor._prepare_data(db)
                X, y = temp_predictor._df_to_sequences(df)

                product_idx = self.product_encoder[product_id]
                for i in range(len(X)):
                    sequences.append(X[i])
                    targets.append(y[i])
                    product_indices.append(product_idx)
            except ValueError as e:
                logger.warning(f"跳过 product_id={product_id}: {e}")

        if not sequences:
            logger.info("[Incremental] 没有新数据需要更新")
            return {"message": "没有新数据", "affected_products": list(affected_products)}

        X = np.array(sequences, dtype=np.float32)
        y = np.array(targets, dtype=np.float32)
        product_indices = np.array(product_indices, dtype=np.int64)

        logger.info(f"[Incremental] 数据准备完成: {len(sequences)} 个样本")

        # Scale
        X_scaled = self.scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        # Training with freeze option
        if freeze_embedding:
            # Freeze embedding layer
            for param in self.model.product_embedding.parameters():
                param.requires_grad = False
            logger.info("[Incremental] 已冻结 embedding 层")

        optimizer = optim.Adam(
            self.model.parameters(), lr=0.0001  # Small learning rate for incremental
        )
        loss_fn = nn.MSELoss()

        dataset = TensorDataset(
            torch.from_numpy(X_scaled),
            torch.from_numpy(y),
            torch.from_numpy(product_indices),
        )
        loader = DataLoader(dataset, batch_size=16, shuffle=True)

        logger.info("[Incremental] 开始增量训练...")
        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for batch_X, batch_y, batch_idx in loader:
                optimizer.zero_grad()
                output = self.model(batch_X, batch_idx)
                loss = loss_fn(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if (epoch + 1) % 5 == 0:
                logger.info(f"[Incremental] Epoch {epoch+1}/{epochs}, loss={total_loss:.4f}")

        # Unfreeze embedding
        if freeze_embedding:
            for param in self.model.product_embedding.parameters():
                param.requires_grad = True

        # Save updated model
        logger.info("[Incremental] 正在保存更新后的模型...")
        self._save_global_model(is_incremental=True)

        logger.info("[Incremental] ========== 增量更新完成 ========== ")

        return {
            "affected_products": list(affected_products),
            "new_products": new_products,
            "epochs": epochs,
            "samples": len(sequences),
        }

    def predict_single(self, db: Session, product_id: int) -> dict:
        """Predict single product using global model."""
        if self.model is None:
            self._load_global_model()

        if product_id not in self.product_encoder:
            raise ValueError(f"商品 {product_id} 不在全局模型训练范围内")

        product_idx = self.product_encoder[product_id]

        # Prepare data
        temp_predictor = TransformerPredictor(product_id)
        df = temp_predictor._prepare_data(db)
        X, _ = temp_predictor._df_to_sequences(df)
        last_seq = X[-1:]  # Last sequence

        # Scale
        X_scaled = self.scaler.transform(last_seq.reshape(-1, last_seq.shape[-1])).reshape(
            last_seq.shape
        )

        # Predict
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.from_numpy(X_scaled).float()
            idx_tensor = torch.tensor([product_idx])
            predicted = float(self.model(X_tensor, idx_tensor).numpy()[0])

        return {
            "predict_date": (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d"),
            "predicted_price": round(predicted, 2),
            "confidence_lower": round(predicted * 0.85, 2),
            "confidence_upper": round(predicted * 1.15, 2),
        }

    def predict_batch(self, db: Session, product_ids: list[int]) -> list[dict]:
        """Batch predict multiple products."""
        results = []
        for product_id in product_ids:
            try:
                result = self.predict_single(db, product_id)
                result["product_id"] = product_id
                results.append(result)
            except ValueError as e:
                results.append({"product_id": product_id, "error": str(e)})
        return results

    def get_global_status(self) -> dict:
        """Get global model status."""
        if not os.path.exists(self.GLOBAL_DIR):
            return {"exists": False}

        metadata = self._load_metadata()
        return {
            "exists": True,
            "model_type": "transformer_global",
            "num_products": metadata.get("num_products", 0),
            "total_samples": metadata.get("total_samples", 0),
            "metrics": metadata.get("metrics", {}),
            "last_training_time": metadata.get("last_training_time"),
            "model_version": metadata.get("model_version"),
        }

    # ── Internal Methods ──

    def _compute_metrics(self, y_true, y_pred) -> dict:
        """Compute MAE, RMSE, MAPE, R2."""
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        mask = y_true != 0
        mape = (
            float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
            if mask.any()
            else 0.0
        )

        r2 = float(r2_score(y_true, y_pred))

        self._metrics = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 2),
            "r2": round(r2, 4),
        }
        return self._metrics

    def _save_global_model(self, is_incremental: bool = False):
        """Save global model to disk."""
        import pickle

        os.makedirs(self.GLOBAL_DIR, exist_ok=True)

        # Save model
        model_path = os.path.join(self.GLOBAL_DIR, "model.pth")
        self.model.save_to_pth(model_path)

        # Save scaler
        scaler_path = os.path.join(self.GLOBAL_DIR, "scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(self.scaler, f)

        # Save product encoder
        encoder_path = os.path.join(self.GLOBAL_DIR, "product_encoder.pkl")
        with open(encoder_path, "wb") as f:
            pickle.dump(self.product_encoder, f)

        # Save metadata
        metadata = {
            "model_type": "transformer_global",
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"),
            "num_products": len(self.product_encoder),
            "embedding_dim": self.model.embedding_dim,
            "d_model": self.model.d_model,
            "nhead": self.model.nhead,
            "num_layers": self.model.num_layers,
            "seq_len": self.params["seq_len"],
            "total_samples": getattr(self, "_total_samples", 0),
            "metrics": self._metrics,
            "feature_names": self._feature_names,
            "last_training_time": datetime.now(timezone.utc).isoformat(),
            "is_incremental": is_incremental,
        }
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"[Global] 全局模型已保存至 {self.GLOBAL_DIR}")

    def _load_global_model(self):
        """Load global model from disk."""
        import pickle

        if not PYTORCH_AVAILABLE:
            raise ImportError("PyTorch not installed")

        # Load model
        model_path = os.path.join(self.GLOBAL_DIR, "model.pth")
        if not os.path.exists(model_path):
            raise FileNotFoundError("全局 Transformer 模型不存在")

        self.model = TimeSeriesTransformer.load_from_pth(model_path)

        # Load scaler
        scaler_path = os.path.join(self.GLOBAL_DIR, "scaler.pkl")
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        # Load product encoder
        encoder_path = os.path.join(self.GLOBAL_DIR, "product_encoder.pkl")
        with open(encoder_path, "rb") as f:
            self.product_encoder = pickle.load(f)

        # Load metadata
        metadata = self._load_metadata()
        self._metrics = metadata.get("metrics", {})
        self._feature_names = metadata.get("feature_names", [])

        logger.info(f"[Global] 全局模型已加载: {self.GLOBAL_DIR}")

    def _load_metadata(self) -> dict:
        """Load metadata from disk."""
        meta_path = os.path.join(self.GLOBAL_DIR, "metadata.json")
        if not os.path.exists(meta_path):
            return {}
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)